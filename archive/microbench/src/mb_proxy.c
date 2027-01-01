/*
 * mb_proxy.c — standalone dense-f32 "layout-only proxy" microbenchmark.
 *
 * Clearly labeled proxy: same expert GEMM shapes as Qwen4-35B-A3B expert
 * (3 matrices per expert: gate 512x2048, up 512x2048, down 2048x512; the
 * gate/up pair is stored contiguously as the fused gate_up block), same row
 * counts, same active-expert sets, same bundle layout and address arithmetic
 * as the faithful ggml path, but weights are dense f32 instead of IQ3_XXS.
 * It exists so layout-only measurements remain possible when no
 * llama.cpp/ggml build is available. Absolute times and the memory/compute
 * crossover are NOT transferable to IQ3_XXS; see README.md.
 */
#define _POSIX_C_SOURCE 200809L

#include "mb_cli.h"
#include "mb_core.h"
#include "mb_pool.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#define PROXY_APPROACH "proxy"

/* per-matrix f32 sizes: 512*2048 and 2048*512 are both 4 MiB */
#define MAT_BYTES_DENSE ((size_t)MB_INTERMEDIATE * (size_t)MB_HIDDEN * sizeof(float))

/* ------------------------------------------------------------------ */
/* Arena                                                               */
/* ------------------------------------------------------------------ */

static void * arena_map(size_t bytes, char * err, size_t errlen) {
    if (bytes == 0 || bytes > (1ULL << 46)) {
        snprintf(err, errlen, "arena size %zu bytes out of supported range", bytes);
        return NULL;
    }
    void * p = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) {
        snprintf(err, errlen, "mmap(%zu) failed: %s", bytes, strerror(errno));
        return NULL;
    }
    return p;
}

/* ------------------------------------------------------------------ */
/* Dense kernel                                                        */
/* ------------------------------------------------------------------ */

typedef struct {
    const float * W; /* [out][in] row-major */
    const float * X; /* [in][rows] feature-major */
    float * Y;       /* [out][rows] feature-major */
    int in;
    int out;
    int rows;
    int nthreads;
} gemm_arg;

static void gemm_work(void * vp, int tid) {
    gemm_arg * a = (gemm_arg *)vp;
    const int rows = a->rows;
    const int64_t o0 = (int64_t)a->out * tid / a->nthreads;
    const int64_t o1 = (int64_t)a->out * (tid + 1) / a->nthreads;
    if (rows == 1) {
        for (int64_t o = o0; o < o1; o++) {
            const float * w = a->W + (size_t)o * (size_t)a->in;
            const float * x = a->X;
            float s = 0.0f;
            for (int i = 0; i < a->in; i++) s += w[i] * x[i];
            a->Y[o] = s;
        }
    } else {
        for (int64_t o = o0; o < o1; o++) {
            const float * restrict w = a->W + (size_t)o * (size_t)a->in;
            float s[MB_MAX_ROWS];
            for (int r = 0; r < rows; r++) s[r] = 0.0f;
            for (int i = 0; i < a->in; i++) {
                const float wi = w[i];
                const float * restrict xi = a->X + (size_t)i * (size_t)rows;
                for (int r = 0; r < rows; r++) s[r] += wi * xi[r];
            }
            float * restrict yo = a->Y + (size_t)o * (size_t)rows;
            for (int r = 0; r < rows; r++) yo[r] = s[r];
        }
    }
}

typedef struct {
    const float * gate; /* [n_inter][rows] */
    const float * up;   /* [n_inter][rows] */
    float * out;        /* [n_inter][rows] */
    int n_inter;
    int rows;
    int nthreads;
} silu_arg;

static void silu_work(void * vp, int tid) {
    silu_arg * a = (silu_arg *)vp;
    const int rows = a->rows;
    const int n = a->n_inter;
    const int i0 = n * tid / a->nthreads;
    const int i1 = n * (tid + 1) / a->nthreads;
    for (int i = i0; i < i1; i++) {
        const float * g = a->gate + (size_t)i * (size_t)rows;
        const float * u = a->up + (size_t)i * (size_t)rows;
        float * o = a->out + (size_t)i * (size_t)rows;
        for (int r = 0; r < rows; r++) {
            const float gv = g[r];
            o[r] = (gv / (1.0f + expf(-gv))) * u[r];
        }
    }
}

static void gemm_run(mb_pool * pool, const float * W, const float * X, float * Y,
                     int in, int out, int rows) {
    gemm_arg a = { W, X, Y, in, out, rows, mb_pool_nthreads(pool) };
    mb_pool_run(pool, gemm_work, &a);
}

static void silu_run(mb_pool * pool, const float * gate, const float * up, float * out,
                     int n_inter, int rows) {
    silu_arg a = { gate, up, out, n_inter, rows, mb_pool_nthreads(pool) };
    mb_pool_run(pool, silu_work, &a);
}

/* ------------------------------------------------------------------ */
/* Weight templates + rotated-row copy                                 */
/* ------------------------------------------------------------------ */

static float * make_template(mb_rng * rng, size_t n) {
    float * t = (float *)malloc(n * sizeof(float));
    if (!t) return NULL;
    for (size_t i = 0; i < n; i++) {
        uint32_t v = (uint32_t)(mb_rng_next(rng) & 0xFFFFu);
        t[i] = ((float)v / 65535.0f - 0.5f) * 0.04f; /* [-0.02, 0.02) */
    }
    return t;
}

static void copy_rotated_rows(float * dst, const float * tpl, int out_rows, int in_cols,
                              int layer, int expert) {
    const size_t row_floats = (size_t)in_cols;
    const size_t rot = (size_t)(((uint64_t)layer * 131u + (uint64_t)expert * 17u)
                                % (uint64_t)out_rows);
    for (int r = 0; r < out_rows; r++) {
        size_t src = ((size_t)r + rot) % (size_t)out_rows;
        memcpy(dst + (size_t)r * row_floats, tpl + src * row_floats,
               row_floats * sizeof(float));
    }
}

/* ------------------------------------------------------------------ */
/* Expert work                                                         */
/* ------------------------------------------------------------------ */

typedef struct {
    const float * W_gate; /* [512][2048]  */
    const float * W_up;   /* [512][2048]  */
    const float * W_down; /* [2048][512]  */
    const float * x;      /* [2048][rows] */
    float * gate;         /* [512][rows]  */
    float * up;           /* [512][rows]  */
    float * inter;        /* [512][rows]  */
    float * y;            /* [2048][rows] */
    int rows;
    mb_pool * pool;
} expert_arg;

static void run_expert(expert_arg * e) {
    gemm_run(e->pool, e->W_gate, e->x, e->gate, MB_HIDDEN, MB_INTERMEDIATE, e->rows);
    gemm_run(e->pool, e->W_up, e->x, e->up, MB_HIDDEN, MB_INTERMEDIATE, e->rows);
    silu_run(e->pool, e->gate, e->up, e->inter, MB_INTERMEDIATE, e->rows);
    gemm_run(e->pool, e->W_down, e->inter, e->y, MB_INTERMEDIATE, MB_DOWN_OUT, e->rows);
}

/* ------------------------------------------------------------------ */
/* Probes                                                              */
/* ------------------------------------------------------------------ */

static void emit_probe_rows(FILE * out, const mb_options * opt, mb_pool * pool, int threads) {
    if (opt->bw_probe_mb > 0) {
        size_t bytes = (size_t)opt->bw_probe_mb * 1024u * 1024u;
        mb_bw_probe_result bw;
        if (mb_bw_probe(pool, bytes, 3, &bw) == 0) {
            mb_result_row r;
            memset(&r, 0, sizeof(r));
            r.approach = PROXY_APPROACH;
            r.kind = "bandwidth";
            r.mode = "read-sum";
            r.threads = threads;
            r.iters = bw.reps;
            r.time_ms_per_layer = bw.best_ms;
            r.bytes_touched_weights_per_iter = bw.bytes;
            r.effective_gbps = bw.gbps;
            mb_csv_write_row(out, &r);
        }
    }

    /* per-expert fixed overhead probe: 3 tiny GEMM dispatches + silu, mirroring
     * the dispatch structure of one expert call */
    {
        const int in0 = 256, out0 = 4, in1 = 2, out1 = 4, rows = 1;
        float W0[256 * 4], W1[256 * 4], W2[2 * 4], x0[256];
        float gate[4], up[4], inter[2], y[4];
        for (int i = 0; i < 256 * 4; i++) W0[i] = W1[i] = 0.001f + (float)(i & 7) * 1e-4f;
        for (int i = 0; i < 2 * 4; i++) W2[i] = 0.001f + (float)(i & 7) * 1e-4f;
        for (int i = 0; i < 256; i++) x0[i] = 0.001f;
        const int reps = 200;
        const int E = opt->experts;
        double t0 = mb_now_ms();
        for (int rep = 0; rep < reps; rep++) {
            for (int e = 0; e < E; e++) {
                gemm_run(pool, W0, x0, gate, in0, out0, rows);
                gemm_run(pool, W1, x0, up, in0, out0, rows);
                silu_run(pool, gate, up, inter, 2, rows);
                gemm_run(pool, W2, inter, y, in1, out1, rows);
            }
        }
        double t1 = mb_now_ms();
        double total_ms = t1 - t0;
        mb_result_row r;
        memset(&r, 0, sizeof(r));
        r.approach = PROXY_APPROACH;
        r.kind = "overhead";
        r.mode = "tiny-gemm";
        r.threads = threads;
        r.layers = opt->layers;
        r.experts_per_layer = E;
        r.rows = 1;
        r.bundles = opt->bundles;
        r.bundle_k = opt->bundle_k;
        r.bundle_m = opt->bundle_m;
        r.iters = reps;
        r.time_ms_per_expert = total_ms / (double)(reps * E);
        r.time_ms_per_layer = total_ms / (double)reps;
        r.bytes_per_expert_weights = (double)(in0 * out0 * 2 + in1 * out1) * sizeof(float);
        mb_csv_write_row(out, &r);
    }
}

/* ------------------------------------------------------------------ */
/* Benchmark loop                                                      */
/* ------------------------------------------------------------------ */

static int run_mode(FILE * out, const mb_options * opt, int mode,
                    const float * tpl_gate, const float * tpl_up, const float * tpl_down) {
    mb_bundle_cfg cfg = { opt->bundles, opt->bundle_k, opt->bundle_m,
                          MB_BUNDLE_DEFAULT_ROTATION };
    mb_exec_entry * plan = NULL;
    int n_plan = mb_build_exec_plan(mode, &cfg, opt->seed, opt->layers, opt->experts, &plan);
    if (n_plan < 0) {
        fprintf(stderr, "mb_proxy: failed to build execution plan for mode %s\n",
                mb_mode_name(mode));
        return -1;
    }

    mb_layout lay;
    memset(&lay, 0, sizeof(lay));
    lay.expert_bytes = mb_expert_bytes_dense();
    lay.layers = opt->layers;
    lay.num_experts = MB_NUM_EXPERTS;
    lay.bundle = cfg;

    size_t arena_bytes = (mode == MB_MODE_SCATTERED)
                         ? mb_layout_scattered_bytes(&lay)
                         : mb_layout_bundle_bytes(&lay);
    char err[256];
    void * arena = arena_map(arena_bytes, err, sizeof(err));
    if (!arena) {
        fprintf(stderr, "mb_proxy: %s\n", err);
        free(plan);
        return -1;
    }

    /* Initialize only touched expert copies (deterministic data per (layer, expert)). */
    const size_t gate_bytes = MAT_BYTES_DENSE;
    const size_t up_bytes = MAT_BYTES_DENSE;
    const size_t down_offset = gate_bytes + up_bytes;
    for (int i = 0; i < n_plan; i++) {
        size_t off = (mode == MB_MODE_SCATTERED)
                     ? mb_offset_scattered(&lay, plan[i].layer, plan[i].expert)
                     : mb_offset_bundle(&lay, plan[i].layer, plan[i].bundle, plan[i].slot);
        char * base = (char *)arena + off;
        copy_rotated_rows((float *)base, tpl_gate, MB_INTERMEDIATE, MB_HIDDEN,
                          plan[i].layer, plan[i].expert);
        copy_rotated_rows((float *)(base + gate_bytes), tpl_up, MB_INTERMEDIATE, MB_HIDDEN,
                          plan[i].layer, plan[i].expert);
        copy_rotated_rows((float *)(base + down_offset), tpl_down, MB_DOWN_OUT,
                          MB_INTERMEDIATE, plan[i].layer, plan[i].expert);
    }

    double rounds = mb_plan_mean_rounds(mode, &cfg, opt->seed, opt->layers, opt->experts);

    const size_t mat_elems = (size_t)MB_INTERMEDIATE * (size_t)MB_MAX_ROWS;
    const size_t y_elems = (size_t)MB_DOWN_OUT * (size_t)MB_MAX_ROWS;
    const size_t x_elems = (size_t)MB_HIDDEN * (size_t)MB_MAX_ROWS;
    float * x = (float *)malloc(x_elems * sizeof(float));
    float * gate = (float *)malloc(mat_elems * sizeof(float));
    float * up = (float *)malloc(mat_elems * sizeof(float));
    float * inter = (float *)malloc(mat_elems * sizeof(float));
    float * y = (float *)malloc(y_elems * sizeof(float));
    if (!x || !gate || !up || !inter || !y) {
        fprintf(stderr, "mb_proxy: out of memory\n");
        free(x); free(gate); free(up); free(inter); free(y);
        munmap(arena, arena_bytes);
        free(plan);
        return -1;
    }
    for (size_t i = 0; i < x_elems; i++) {
        x[i] = 0.02f * (float)((int)(i % 17u) - 8);
    }

    int rc = 0;
    for (int ti = 0; ti < opt->n_threads && rc == 0; ti++) {
        const int threads = opt->threads[ti];
        mb_pool * pool = mb_pool_create(threads);
        if (!pool) {
            fprintf(stderr, "mb_proxy: failed to create pool with %d threads\n", threads);
            rc = -1;
            break;
        }
        for (int ri = 0; ri < opt->n_rows && rc == 0; ri++) {
            const int rows = opt->rows[ri];
            expert_arg earg;
            earg.x = x;
            earg.gate = gate;
            earg.up = up;
            earg.inter = inter;
            earg.y = y;
            earg.rows = rows;
            earg.pool = pool;

            /* helper macro-like inline wrapper */
            #define PREP_ENTRY(idx) do { \
                size_t _off = (mode == MB_MODE_SCATTERED) \
                    ? mb_offset_scattered(&lay, plan[idx].layer, plan[idx].expert) \
                    : mb_offset_bundle(&lay, plan[idx].layer, plan[idx].bundle, plan[idx].slot); \
                const char * _base = (const char *)arena + _off; \
                earg.W_gate = (const float *)_base; \
                earg.W_up   = (const float *)(_base + gate_bytes); \
                earg.W_down = (const float *)(_base + down_offset); \
            } while (0)

            for (int w = 0; w < opt->warmup; w++) {
                for (int i = 0; i < n_plan; i++) {
                    PREP_ENTRY(i);
                    run_expert(&earg);
                }
            }

            int iters = opt->iters;
            double total_ms = 0.0;
            if (iters == 0) {
                double t0 = mb_now_ms();
                for (int i = 0; i < n_plan; i++) {
                    PREP_ENTRY(i);
                    run_expert(&earg);
                }
                double t1 = mb_now_ms();
                double one = t1 - t0;
                if (one < 1e-4) one = 1e-4;
                iters = (int)((double)opt->target_ms / one + 0.5);
                if (iters < 2) iters = 2;
                if (iters > 500) iters = 500;
            }

            {
                double t0 = mb_now_ms();
                for (int it = 0; it < iters; it++) {
                    for (int i = 0; i < n_plan; i++) {
                        PREP_ENTRY(i);
                        run_expert(&earg);
                    }
                }
                double t1 = mb_now_ms();
                total_ms = t1 - t0;
                if (total_ms < 1e-6) total_ms = 1e-6;
            }

            const double calls = (double)iters * (double)n_plan;
            const double time_ms_per_expert = total_ms / calls;
            const double time_ms_per_layer = total_ms / (double)iters;
            const double experts_per_sec = calls / (total_ms / 1000.0);
            const double rows_per_sec = experts_per_sec * (double)rows;
            const double w_dense = (double)mb_expert_bytes_dense();
            const double w_quant = (double)mb_expert_bytes_quant();
            const double bytes_per_iter = (double)n_plan * w_dense;
            const double gbps = bytes_per_iter * (double)iters / (total_ms / 1000.0) / 1e9;
            const double flops = (double)MB_FLOPS_PER_ROW_PER_EXPERT * (double)rows * calls;
            const double gflops = flops / (total_ms / 1000.0) / 1e9;

            /* verification/checksum pass in canonical (layer, expert) order,
             * independent of layout and thread partition */
            double checksum = 0.0;
            {
                mb_exec_entry * sorted = (mb_exec_entry *)malloc((size_t)n_plan * sizeof(*sorted));
                if (sorted) {
                    memcpy(sorted, plan, (size_t)n_plan * sizeof(*sorted));
                    for (int i = 1; i < n_plan; i++) {
                        mb_exec_entry key = sorted[i];
                        int j = i - 1;
                        while (j >= 0 && (sorted[j].layer > key.layer
                                          || (sorted[j].layer == key.layer
                                              && sorted[j].expert > key.expert))) {
                            sorted[j + 1] = sorted[j];
                            j--;
                        }
                        sorted[j + 1] = key;
                    }
                    for (int i = 0; i < n_plan; i++) {
                        size_t off = (mode == MB_MODE_SCATTERED)
                                     ? mb_offset_scattered(&lay, sorted[i].layer, sorted[i].expert)
                                     : mb_offset_bundle(&lay, sorted[i].layer, sorted[i].bundle, sorted[i].slot);
                        const char * base = (const char *)arena + off;
                        earg.W_gate = (const float *)base;
                        earg.W_up   = (const float *)(base + gate_bytes);
                        earg.W_down = (const float *)(base + down_offset);
                        run_expert(&earg);
                        for (size_t k = 0; k < (size_t)MB_DOWN_OUT * (size_t)rows; k++) {
                            checksum += (double)y[k];
                        }
                    }
                    free(sorted);
                }
            }
            #undef PREP_ENTRY

            mb_result_row r;
            memset(&r, 0, sizeof(r));
            r.approach = PROXY_APPROACH;
            r.kind = "bench";
            r.mode = mb_mode_name(mode);
            r.threads = threads;
            r.layers = opt->layers;
            r.experts_per_layer = opt->experts;
            r.rows = rows;
            r.bundles = opt->bundles;
            r.bundle_k = opt->bundle_k;
            r.bundle_m = opt->bundle_m;
            r.iters = iters;
            r.rounds_per_layer = rounds;
            r.time_ms_per_expert = time_ms_per_expert;
            r.time_ms_per_layer = time_ms_per_layer;
            r.experts_per_sec = experts_per_sec;
            r.rows_per_sec = rows_per_sec;
            r.bytes_per_expert_weights = w_dense;
            r.bytes_per_expert_quant_est = w_quant;
            r.bytes_touched_weights_per_iter = bytes_per_iter;
            r.bytes_touched_quant_est_per_iter = (double)n_plan * w_quant;
            r.effective_gbps = gbps;
            r.effective_gflops = gflops;
            r.checksum = checksum;
            mb_csv_write_row(out, &r);
            fflush(out);
        }
        mb_pool_destroy(pool);
    }

    free(x); free(gate); free(up); free(inter); free(y);
    munmap(arena, arena_bytes);
    free(plan);
    return rc;
}

int main(int argc, char ** argv) {
    mb_options opt;
    char err[512] = {0};
    int pr = mb_parse_args(argc, argv, &opt, err, sizeof(err));
    if (pr == 1) return 0;
    if (pr < 0) {
        fprintf(stderr, "mb_proxy: %s\nTry --help.\n", err);
        return 2;
    }
    if (mb_validate_options(&opt, err, sizeof(err)) < 0) {
        fprintf(stderr, "mb_proxy: %s\n", err);
        return 2;
    }

    mb_rng rng;
    mb_rng_seed(&rng, 0x51ee7ULL ^ opt.seed);
    const size_t n_gate = (size_t)MB_INTERMEDIATE * MB_HIDDEN;
    const size_t n_down = (size_t)MB_DOWN_OUT * MB_INTERMEDIATE;
    float * tpl_gate = make_template(&rng, n_gate);
    float * tpl_up = make_template(&rng, n_gate);
    float * tpl_down = make_template(&rng, n_down);
    if (!tpl_gate || !tpl_up || !tpl_down) {
        fprintf(stderr, "mb_proxy: out of memory allocating templates\n");
        free(tpl_gate); free(tpl_up); free(tpl_down);
        return 1;
    }

    FILE * out = stdout;
    if (opt.out_path) {
        out = fopen(opt.out_path, "w");
        if (!out) {
            fprintf(stderr, "mb_proxy: cannot open '%s': %s\n", opt.out_path, strerror(errno));
            free(tpl_gate); free(tpl_up); free(tpl_down);
            return 1;
        }
    }
    mb_csv_write_header(out);

    for (int ti = 0; ti < opt.n_threads; ti++) {
        mb_pool * pool = mb_pool_create(opt.threads[ti]);
        if (!pool) {
            fprintf(stderr, "mb_proxy: failed to create pool with %d threads\n", opt.threads[ti]);
            if (out != stdout) fclose(out);
            free(tpl_gate); free(tpl_up); free(tpl_down);
            return 1;
        }
        emit_probe_rows(out, &opt, pool, opt.threads[ti]);
        mb_pool_destroy(pool);
    }

    int rc = 0;
    for (int mi = 0; mi < opt.n_modes && rc == 0; mi++) {
        rc = run_mode(out, &opt, opt.modes[mi], tpl_gate, tpl_up, tpl_down);
    }

    if (out != stdout) fclose(out);
    free(tpl_gate);
    free(tpl_up);
    free(tpl_down);
    return rc == 0 ? 0 : 1;
}

/*
 * mb_ggml.c — faithful Phase-0 expert-GEMM microbenchmark using llama.cpp's
 * ggml CPU backend with IQ3_XXS (3.0625 bpw) weights.
 *
 * Shapes: Qwen4-35B-A3B expert per expert (3 matrices, stored as the fused
 * gate_up block + down block):
 *   gate  [in=2048, out=512]  IQ3_XXS
 *   up    [in=2048, out=512]  IQ3_XXS
 *   down  [in= 512, out=2048] IQ3_XXS
 * Per-expert weight bytes = 1,204,224 (matches IQ3_XXS at 3.0625 bpw).
 *
 * Layout control: all expert copies live in a sparse mmap arena at explicit
 * addresses (scattered single-copy layout or duplicated contiguous multi-layer
 * bundles). Each weight tensor is placed at its arena address with
 * ggml_backend_cpu_buffer_from_ptr + ggml_backend_tensor_alloc; the graph is
 * executed by ggml's own CPU mul_mat (multithreaded, IQ3_XXS vec_dot path).
 */
#define _POSIX_C_SOURCE 200809L

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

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

#define GGML_APPROACH "ggml"

/* one 512x2048 or 2048x512 matrix in IQ3_XXS = 401,408 bytes */
#define MAT_BYTES_QUANT ((size_t)MB_INTERMEDIATE * (size_t)(MB_IQ3_XXS_TYPE_SIZE * (MB_HIDDEN / MB_IQ3_XXS_BLOCK)))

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
/* Templates + quantized rotated-row copy                              */
/* ------------------------------------------------------------------ */

static float * make_template(mb_rng * rng, size_t n) {
    float * t = (float *)malloc(n * sizeof(float));
    if (!t) return NULL;
    for (size_t i = 0; i < n; i++) {
        uint32_t v = (uint32_t)(mb_rng_next(rng) & 0xFFFFu);
        t[i] = ((float)v / 65535.0f - 0.5f) * 0.04f;
    }
    return t;
}

static void copy_rotated_rows_q(uint8_t * dst, const uint8_t * tpl, int out_rows,
                                size_t row_bytes, int layer, int expert) {
    const size_t rot = (size_t)(((uint64_t)layer * 131u + (uint64_t)expert * 17u)
                                % (uint64_t)out_rows);
    for (int r = 0; r < out_rows; r++) {
        size_t src = ((size_t)r + rot) % (size_t)out_rows;
        memcpy(dst + (size_t)r * row_bytes, tpl + src * row_bytes, row_bytes);
    }
}

/* ------------------------------------------------------------------ */
/* Probes                                                              */
/* ------------------------------------------------------------------ */

static void emit_probe_rows(FILE * out, const mb_options * opt, int threads,
                            ggml_backend_t backend, const uint8_t * tiny_q,
                            size_t tiny_row_bytes) {
    /* streaming read bandwidth probe (independent of ggml) */
    if (opt->bw_probe_mb > 0) {
        mb_pool * pool = mb_pool_create(threads);
        if (pool) {
            size_t bytes = (size_t)opt->bw_probe_mb * 1024u * 1024u;
            mb_bw_probe_result bw;
            if (mb_bw_probe(pool, bytes, 3, &bw) == 0) {
                mb_result_row r;
                memset(&r, 0, sizeof(r));
                r.approach = GGML_APPROACH;
                r.kind = "bandwidth";
                r.mode = "read-sum";
                r.threads = threads;
                r.iters = bw.reps;
                r.time_ms_per_layer = bw.best_ms;
                r.bytes_touched_weights_per_iter = bw.bytes;
                r.effective_gbps = bw.gbps;
                mb_csv_write_row(out, &r);
            }
            mb_pool_destroy(pool);
        }
    }

    /* per-expert fixed overhead probe on tiny IQ3_XXS matmuls (same 5-node
     * per-expert graph shape: 3 mul_mat + silu + mul) */
    {
        const int E = opt->experts;
        const size_t nodes = (size_t)E * 8 + 128;
        const size_t gsize = nodes < 2048 ? 2048 : nodes;
        size_t cctx_mem = (size_t)8 * 1024 * 1024 + (size_t)E * 3 * 4096;
        struct ggml_init_params ip = { cctx_mem, NULL, true };
        struct ggml_context * ctx = ggml_init(ip);
        if (!ctx) return;
        ggml_backend_cpu_set_n_threads(backend, threads);
        struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 1);
        struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, gsize, false);
        struct ggml_tensor ** ys = (struct ggml_tensor **)calloc((size_t)E, sizeof(*ys));
        struct ggml_tensor ** ws = (struct ggml_tensor **)calloc((size_t)E * 3, sizeof(*ws));
        if (!ys || !ws) {
            free(ys); free(ws);
            ggml_free(ctx);
            return;
        }
        for (int e = 0; e < E; e++) {
            struct ggml_tensor * wg = ggml_new_tensor_2d(ctx, GGML_TYPE_IQ3_XXS, 256, 1);
            struct ggml_tensor * wu = ggml_new_tensor_2d(ctx, GGML_TYPE_IQ3_XXS, 256, 1);
            struct ggml_tensor * wd = ggml_new_tensor_2d(ctx, GGML_TYPE_IQ3_XXS, 256, 1);
            ws[e * 3 + 0] = wg;
            ws[e * 3 + 1] = wu;
            ws[e * 3 + 2] = wd;
            struct ggml_tensor * g = ggml_mul_mat(ctx, wg, x);
            struct ggml_tensor * u = ggml_mul_mat(ctx, wu, x);
            struct ggml_tensor * a = ggml_mul(ctx, ggml_silu(ctx, g), u);
            struct ggml_tensor * d = ggml_mul_mat(ctx, wd, x);
            ys[e] = d;
            /* same 5-node per-expert shape as the benchmark graph:
             * mul_mat gate, mul_mat up, silu, mul, mul_mat down */
            ggml_build_forward_expand(gf, a);
            ggml_build_forward_expand(gf, d);
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (buf) {
            float * xf = (float *)calloc(256, sizeof(float));
            if (xf) {
                for (int i = 0; i < 256; i++) xf[i] = 0.001f;
                ggml_backend_tensor_set(x, xf, 0, ggml_nbytes(x));
                free(xf);
            }
            for (int i = 0; i < E * 3; i++) {
                ggml_backend_tensor_set(ws[i], tiny_q, 0, ggml_nbytes(ws[i]));
            }
            /* warmup */
            for (int w = 0; w < 3; w++) {
                ggml_backend_graph_compute(backend, gf);
            }
            const int reps = 100;
            double t0 = mb_now_ms();
            for (int rep = 0; rep < reps; rep++) {
                ggml_backend_graph_compute(backend, gf);
            }
            double t1 = mb_now_ms();
            double total_ms = t1 - t0;
            mb_result_row r;
            memset(&r, 0, sizeof(r));
            r.approach = GGML_APPROACH;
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
            r.bytes_per_expert_weights = (double)(3 * tiny_row_bytes);
            mb_csv_write_row(out, &r);
            ggml_backend_buffer_free(buf);
        }
        free(ys);
        free(ws);
        ggml_free(ctx);
    }
}

/* ------------------------------------------------------------------ */
/* Benchmark loop                                                      */
/* ------------------------------------------------------------------ */

static int run_mode(FILE * out, const mb_options * opt, int mode, ggml_backend_t backend,
                    const uint8_t * q_gate, const uint8_t * q_up, const uint8_t * q_down) {
    mb_bundle_cfg cfg = { opt->bundles, opt->bundle_k, opt->bundle_m,
                          MB_BUNDLE_DEFAULT_ROTATION };
    mb_exec_entry * plan = NULL;
    int n_plan = mb_build_exec_plan(mode, &cfg, opt->seed, opt->layers, opt->experts, &plan);
    if (n_plan < 0) {
        fprintf(stderr, "mb_ggml: failed to build execution plan for mode %s\n",
                mb_mode_name(mode));
        return -1;
    }

    mb_layout lay;
    memset(&lay, 0, sizeof(lay));
    lay.expert_bytes = mb_expert_bytes_quant();
    lay.layers = opt->layers;
    lay.num_experts = MB_NUM_EXPERTS;
    lay.bundle = cfg;

    size_t arena_bytes = (mode == MB_MODE_SCATTERED)
                         ? mb_layout_scattered_bytes(&lay)
                         : mb_layout_bundle_bytes(&lay);
    char err[256];
    void * arena = arena_map(arena_bytes, err, sizeof(err));
    if (!arena) {
        fprintf(stderr, "mb_ggml: %s\n", err);
        free(plan);
        return -1;
    }

    ggml_backend_buffer_t wbuf = ggml_backend_cpu_buffer_from_ptr(arena, arena_bytes);
    if (!wbuf) {
        fprintf(stderr, "mb_ggml: ggml_backend_cpu_buffer_from_ptr failed\n");
        munmap(arena, arena_bytes);
        free(plan);
        return -1;
    }

    size_t wctx_mem = (size_t)16 * 1024 * 1024 + (size_t)n_plan * 3 * 4096;
    struct ggml_init_params wip = { wctx_mem, NULL, true };
    struct ggml_context * wctx = ggml_init(wip);
    if (!wctx) {
        fprintf(stderr, "mb_ggml: ggml_init(weight ctx) failed\n");
        ggml_backend_buffer_free(wbuf);
        munmap(arena, arena_bytes);
        free(plan);
        return -1;
    }
    struct ggml_tensor ** t_gate = (struct ggml_tensor **)calloc((size_t)n_plan, sizeof(*t_gate));
    struct ggml_tensor ** t_up = (struct ggml_tensor **)calloc((size_t)n_plan, sizeof(*t_up));
    struct ggml_tensor ** t_down = (struct ggml_tensor **)calloc((size_t)n_plan, sizeof(*t_down));
    if (!t_gate || !t_up || !t_down) {
        fprintf(stderr, "mb_ggml: out of memory\n");
        free(t_gate); free(t_up); free(t_down);
        ggml_free(wctx);
        ggml_backend_buffer_free(wbuf);
        munmap(arena, arena_bytes);
        free(plan);
        return -1;
    }

    int rc = 0;
    const size_t row_bytes_in = (size_t)MB_IQ3_XXS_TYPE_SIZE * (MB_HIDDEN / MB_IQ3_XXS_BLOCK);
    const size_t row_bytes_inter = (size_t)MB_IQ3_XXS_TYPE_SIZE * (MB_INTERMEDIATE / MB_IQ3_XXS_BLOCK);

    for (int i = 0; i < n_plan; i++) {
        size_t off = (mode == MB_MODE_SCATTERED)
                     ? mb_offset_scattered(&lay, plan[i].layer, plan[i].expert)
                     : mb_offset_bundle(&lay, plan[i].layer, plan[i].bundle, plan[i].slot);
        char * base = (char *)arena + off;
        copy_rotated_rows_q((uint8_t *)base, q_gate, MB_INTERMEDIATE, row_bytes_in,
                            plan[i].layer, plan[i].expert);
        copy_rotated_rows_q((uint8_t *)(base + MAT_BYTES_QUANT), q_up, MB_INTERMEDIATE,
                            row_bytes_in, plan[i].layer, plan[i].expert);
        copy_rotated_rows_q((uint8_t *)(base + 2 * MAT_BYTES_QUANT), q_down, MB_DOWN_OUT,
                            row_bytes_inter, plan[i].layer, plan[i].expert);

        t_gate[i] = ggml_new_tensor_2d(wctx, GGML_TYPE_IQ3_XXS, MB_HIDDEN, MB_INTERMEDIATE);
        t_up[i] = ggml_new_tensor_2d(wctx, GGML_TYPE_IQ3_XXS, MB_HIDDEN, MB_INTERMEDIATE);
        t_down[i] = ggml_new_tensor_2d(wctx, GGML_TYPE_IQ3_XXS, MB_INTERMEDIATE, MB_DOWN_OUT);
        if (!t_gate[i] || !t_up[i] || !t_down[i]) { rc = -1; break; }
        if (ggml_nbytes(t_gate[i]) != MAT_BYTES_QUANT || ggml_nbytes(t_down[i]) != MAT_BYTES_QUANT) {
            fprintf(stderr, "mb_ggml: unexpected IQ3_XXS byte size (%zu)\n", ggml_nbytes(t_gate[i]));
            rc = -1;
            break;
        }
        if (ggml_backend_tensor_alloc(wbuf, t_gate[i], base) != GGML_STATUS_SUCCESS ||
            ggml_backend_tensor_alloc(wbuf, t_up[i], base + MAT_BYTES_QUANT) != GGML_STATUS_SUCCESS ||
            ggml_backend_tensor_alloc(wbuf, t_down[i], base + 2 * MAT_BYTES_QUANT) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "mb_ggml: ggml_backend_tensor_alloc failed\n");
            rc = -1;
            break;
        }
    }

    double rounds = mb_plan_mean_rounds(mode, &cfg, opt->seed, opt->layers, opt->experts);
    /* canonical verification order: (layer, expert) */
    mb_exec_entry * sorted = NULL;
    if (rc == 0) {
        sorted = (mb_exec_entry *)malloc((size_t)n_plan * sizeof(*sorted));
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
        }
    }

    for (int ti = 0; ti < opt->n_threads && rc == 0; ti++) {
        const int threads = opt->threads[ti];
        ggml_backend_cpu_set_n_threads(backend, threads);
        for (int ri = 0; ri < opt->n_rows && rc == 0; ri++) {
            const int rows = opt->rows[ri];

            size_t cctx_mem = (size_t)64 * 1024 * 1024 + (size_t)n_plan * 16 * 1024;
            struct ggml_init_params cip = { cctx_mem, NULL, true };
            struct ggml_context * cctx = ggml_init(cip);
            if (!cctx) { rc = -1; break; }

            struct ggml_tensor * x = ggml_new_tensor_2d(cctx, GGML_TYPE_F32, MB_HIDDEN, rows);
            size_t need_nodes = (size_t)n_plan * 8 + 512;
            size_t gsize = need_nodes < 2048 ? 2048 : need_nodes;
            struct ggml_cgraph * gf = ggml_new_graph_custom(cctx, gsize, false);
            struct ggml_tensor ** y_out = (struct ggml_tensor **)calloc((size_t)n_plan, sizeof(*y_out));
            if (!x || !gf || !y_out) {
                free(y_out);
                ggml_free(cctx);
                rc = -1;
                break;
            }
            for (int i = 0; i < n_plan; i++) {
                struct ggml_tensor * g = ggml_mul_mat(cctx, t_gate[i], x);
                struct ggml_tensor * u = ggml_mul_mat(cctx, t_up[i], x);
                struct ggml_tensor * a = ggml_mul(cctx, ggml_silu(cctx, g), u);
                struct ggml_tensor * d = ggml_mul_mat(cctx, t_down[i], a);
                y_out[i] = d;
                ggml_build_forward_expand(gf, d);
            }
            ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(cctx, backend);
            if (!cbuf) {
                fprintf(stderr, "mb_ggml: ggml_backend_alloc_ctx_tensors failed\n");
                free(y_out);
                ggml_free(cctx);
                rc = -1;
                break;
            }

            float * x_host = (float *)malloc((size_t)MB_HIDDEN * (size_t)rows * sizeof(float));
            if (!x_host) {
                ggml_backend_buffer_free(cbuf);
                free(y_out);
                ggml_free(cctx);
                rc = -1;
                break;
            }
            for (size_t k = 0; k < (size_t)MB_HIDDEN * (size_t)rows; k++) {
                x_host[k] = 0.02f * (float)((int)(k % 17u) - 8);
            }
            ggml_backend_tensor_set(x, x_host, 0, ggml_nbytes(x));
            free(x_host);

            for (int w = 0; w < opt->warmup; w++) {
                if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                    fprintf(stderr, "mb_ggml: graph compute failed during warmup\n");
                    rc = -1;
                    break;
                }
            }
            if (rc != 0) {
                ggml_backend_buffer_free(cbuf);
                free(y_out);
                ggml_free(cctx);
                break;
            }

            int iters = opt->iters;
            double total_ms = 0.0;
            if (iters == 0) {
                double t0 = mb_now_ms();
                if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                    fprintf(stderr, "mb_ggml: graph compute failed during calibration\n");
                    rc = -1;
                }
                double t1 = mb_now_ms();
                double one = t1 - t0;
                if (one < 1e-4) one = 1e-4;
                iters = (int)((double)opt->target_ms / one + 0.5);
                if (iters < 2) iters = 2;
                if (iters > 500) iters = 500;
            }
            if (rc == 0) {
                double t0 = mb_now_ms();
                for (int it = 0; it < iters; it++) {
                    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                        fprintf(stderr, "mb_ggml: graph compute failed\n");
                        rc = -1;
                        break;
                    }
                }
                double t1 = mb_now_ms();
                total_ms = t1 - t0;
                if (total_ms < 1e-6) total_ms = 1e-6;
            }

            if (rc == 0) {
                const double calls = (double)iters * (double)n_plan;
                const double time_ms_per_expert = total_ms / calls;
                const double time_ms_per_layer = total_ms / (double)iters;
                const double experts_per_sec = calls / (total_ms / 1000.0);
                const double rows_per_sec = experts_per_sec * (double)rows;
                const double w_quant = (double)mb_expert_bytes_quant();
                const double bytes_per_iter = (double)n_plan * w_quant;
                const double gbps = bytes_per_iter * (double)iters / (total_ms / 1000.0) / 1e9;
                const double flops = (double)MB_FLOPS_PER_ROW_PER_EXPERT * (double)rows * calls;
                const double gflops = flops / (total_ms / 1000.0) / 1e9;

                /* checksum outputs in canonical (layer, expert) order */
                double checksum = 0.0;
                if (sorted) {
                    for (int k = 0; k < n_plan; k++) {
                        int idx = -1;
                        for (int i = 0; i < n_plan; i++) {
                            if (plan[i].layer == sorted[k].layer
                                && plan[i].expert == sorted[k].expert) {
                                idx = i;
                                break;
                            }
                        }
                        if (idx < 0) continue;
                        const float * yp = (const float *)y_out[idx]->data;
                        size_t ne = (size_t)ggml_nelements(y_out[idx]);
                        for (size_t j = 0; j < ne; j++) checksum += (double)yp[j];
                    }
                }

                mb_result_row r;
                memset(&r, 0, sizeof(r));
                r.approach = GGML_APPROACH;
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
                r.bytes_per_expert_weights = w_quant;
                r.bytes_per_expert_quant_est = w_quant;
                r.bytes_touched_weights_per_iter = bytes_per_iter;
                r.bytes_touched_quant_est_per_iter = bytes_per_iter;
                r.effective_gbps = gbps;
                r.effective_gflops = gflops;
                r.checksum = checksum;
                mb_csv_write_row(out, &r);
                fflush(out);
            }

            ggml_backend_buffer_free(cbuf);
            free(y_out);
            ggml_free(cctx);
        }
    }

    free(sorted);
    free(t_gate);
    free(t_up);
    free(t_down);
    ggml_free(wctx);
    ggml_backend_buffer_free(wbuf);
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
        fprintf(stderr, "mb_ggml: %s\nTry --help.\n", err);
        return 2;
    }
    if (mb_validate_options(&opt, err, sizeof(err)) < 0) {
        fprintf(stderr, "mb_ggml: %s\n", err);
        return 2;
    }

    /* verify ggml's IQ3_XXS geometry matches our static layout math */
    if (ggml_blck_size(GGML_TYPE_IQ3_XXS) != MB_IQ3_XXS_BLOCK ||
        ggml_type_size(GGML_TYPE_IQ3_XXS) != MB_IQ3_XXS_TYPE_SIZE ||
        ggml_row_size(GGML_TYPE_IQ3_XXS, MB_HIDDEN) !=
            (size_t)MB_IQ3_XXS_TYPE_SIZE * (MB_HIDDEN / MB_IQ3_XXS_BLOCK) ||
        ggml_row_size(GGML_TYPE_IQ3_XXS, MB_INTERMEDIATE) !=
            (size_t)MB_IQ3_XXS_TYPE_SIZE * (MB_INTERMEDIATE / MB_IQ3_XXS_BLOCK)) {
        fprintf(stderr, "mb_ggml: ggml IQ3_XXS geometry mismatch (blck=%lld size=%zu)\n",
                (long long)ggml_blck_size(GGML_TYPE_IQ3_XXS), ggml_type_size(GGML_TYPE_IQ3_XXS));
        return 1;
    }
    if (mb_expert_bytes_quant() != 3 * MAT_BYTES_QUANT) {
        fprintf(stderr, "mb_ggml: internal byte-size mismatch\n");
        return 1;
    }

    /* quantized templates (gate, up, down) */
    mb_rng rng;
    mb_rng_seed(&rng, 0x51ee7ULL ^ opt.seed);
    const size_t n_mat = (size_t)MB_INTERMEDIATE * MB_HIDDEN;
    float * f_gate = make_template(&rng, n_mat);
    float * f_up = make_template(&rng, n_mat);
    float * f_down = make_template(&rng, n_mat);
    uint8_t * q_gate = (uint8_t *)malloc(MAT_BYTES_QUANT);
    uint8_t * q_up = (uint8_t *)malloc(MAT_BYTES_QUANT);
    uint8_t * q_down = (uint8_t *)malloc(MAT_BYTES_QUANT);
    if (!f_gate || !f_up || !f_down || !q_gate || !q_up || !q_down) {
        fprintf(stderr, "mb_ggml: out of memory allocating templates\n");
        free(f_gate); free(f_up); free(f_down);
        free(q_gate); free(q_up); free(q_down);
        return 1;
    }
    size_t sz_g = ggml_quantize_chunk(GGML_TYPE_IQ3_XXS, f_gate, q_gate, 0,
                                      MB_INTERMEDIATE, MB_HIDDEN, NULL);
    size_t sz_u = ggml_quantize_chunk(GGML_TYPE_IQ3_XXS, f_up, q_up, 0,
                                      MB_INTERMEDIATE, MB_HIDDEN, NULL);
    size_t sz_d = ggml_quantize_chunk(GGML_TYPE_IQ3_XXS, f_down, q_down, 0,
                                      MB_DOWN_OUT, MB_INTERMEDIATE, NULL);
    free(f_gate); free(f_up); free(f_down);
    if (sz_g != MAT_BYTES_QUANT || sz_u != MAT_BYTES_QUANT || sz_d != MAT_BYTES_QUANT) {
        fprintf(stderr, "mb_ggml: quantize_chunk sizes %zu/%zu/%zu != %zu\n",
                sz_g, sz_u, sz_d, MAT_BYTES_QUANT);
        free(q_gate); free(q_up); free(q_down);
        return 1;
    }

    ggml_backend_t backend = ggml_backend_cpu_init();
    if (!backend) {
        fprintf(stderr, "mb_ggml: ggml_backend_cpu_init failed\n");
        free(q_gate); free(q_up); free(q_down);
        return 1;
    }

    /* tiny quantized template for the overhead probe */
    const size_t tiny_row_bytes = (size_t)MB_IQ3_XXS_TYPE_SIZE;
    uint8_t * tiny_q = (uint8_t *)calloc(1, tiny_row_bytes);
    if (!tiny_q) {
        fprintf(stderr, "mb_ggml: out of memory\n");
        ggml_backend_free(backend);
        free(q_gate); free(q_up); free(q_down);
        return 1;
    }
    float tiny_f[256];
    for (int i = 0; i < 256; i++) tiny_f[i] = 0.001f + (float)(i & 7) * 1e-5f;
    ggml_quantize_chunk(GGML_TYPE_IQ3_XXS, tiny_f, tiny_q, 0, 1, 256, NULL);

    FILE * out = stdout;
    if (opt.out_path) {
        out = fopen(opt.out_path, "w");
        if (!out) {
            fprintf(stderr, "mb_ggml: cannot open '%s': %s\n", opt.out_path, strerror(errno));
            ggml_backend_free(backend);
            free(tiny_q); free(q_gate); free(q_up); free(q_down);
            return 1;
        }
    }
    mb_csv_write_header(out);

    for (int ti = 0; ti < opt.n_threads; ti++) {
        emit_probe_rows(out, &opt, opt.threads[ti], backend, tiny_q, tiny_row_bytes);
    }

    int rc = 0;
    for (int mi = 0; mi < opt.n_modes && rc == 0; mi++) {
        rc = run_mode(out, &opt, opt.modes[mi], backend, q_gate, q_up, q_down);
    }

    if (out != stdout) fclose(out);
    ggml_backend_free(backend);
    free(tiny_q);
    free(q_gate);
    free(q_up);
    free(q_down);
    return rc == 0 ? 0 : 1;
}

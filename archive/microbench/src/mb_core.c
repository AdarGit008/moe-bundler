#define _POSIX_C_SOURCE 200809L

#include "mb_core.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ------------------------------------------------------------------ */
/* Names                                                               */
/* ------------------------------------------------------------------ */

const char * mb_mode_name(int mode) {
    switch (mode) {
        case MB_MODE_SCATTERED:  return "scattered";
        case MB_MODE_BUNDLE:     return "bundle";
        case MB_MODE_BUNDLE_HOT: return "bundle-hot";
        default:                 return "unknown";
    }
}

int mb_mode_from_name(const char * s) {
    if (s == NULL) return -1;
    if (strcmp(s, "scattered") == 0)  return MB_MODE_SCATTERED;
    if (strcmp(s, "bundle") == 0)     return MB_MODE_BUNDLE;
    if (strcmp(s, "bundle-hot") == 0) return MB_MODE_BUNDLE_HOT;
    return -1;
}

/* ------------------------------------------------------------------ */
/* Byte sizes                                                          */
/* ------------------------------------------------------------------ */

size_t mb_iq3_xxs_row_bytes(int64_t n_elems) {
    if (n_elems <= 0 || (n_elems % MB_IQ3_XXS_BLOCK) != 0) return 0;
    return (size_t)(n_elems / MB_IQ3_XXS_BLOCK) * MB_IQ3_XXS_TYPE_SIZE;
}

size_t mb_gate_up_bytes_quant(void) {
    /* [in=2048, out=1024] row-major by out rows */
    return (size_t)MB_GATE_UP_OUT * mb_iq3_xxs_row_bytes(MB_HIDDEN);
}

size_t mb_down_bytes_quant(void) {
    /* [in=512, out=2048] row-major by out rows */
    return (size_t)MB_DOWN_OUT * mb_iq3_xxs_row_bytes(MB_INTERMEDIATE);
}

size_t mb_expert_bytes_quant(void) {
    return mb_gate_up_bytes_quant() + mb_down_bytes_quant();
}

size_t mb_gate_up_bytes_dense(void) {
    return (size_t)MB_GATE_UP_OUT * MB_HIDDEN * sizeof(float);
}

size_t mb_down_bytes_dense(void) {
    return (size_t)MB_DOWN_OUT * MB_INTERMEDIATE * sizeof(float);
}

size_t mb_expert_bytes_dense(void) {
    return mb_gate_up_bytes_dense() + mb_down_bytes_dense();
}

/* ------------------------------------------------------------------ */
/* RNG                                                                 */
/* ------------------------------------------------------------------ */

void mb_rng_seed(mb_rng * r, uint64_t seed) {
    r->state = seed ? seed : 0x9e3779b97f4a7c15ULL;
}

uint64_t mb_rng_next(mb_rng * r) {
    uint64_t z = (r->state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

uint32_t mb_rng_below(mb_rng * r, uint32_t n) {
    if (n == 0) return 0;
    return (uint32_t)(mb_rng_next(r) % (uint64_t)n);
}

static int cmp_int(const void * a, const void * b) {
    const int x = *(const int *)a;
    const int y = *(const int *)b;
    return (x > y) - (x < y);
}

void mb_active_experts_layer(uint64_t seed, int layer, int experts, int * out) {
    if (experts <= 0 || experts > MB_NUM_EXPERTS) {
        for (int i = 0; i < experts; i++) out[i] = -1;
        return;
    }
    int pool[MB_NUM_EXPERTS];
    for (int i = 0; i < MB_NUM_EXPERTS; i++) pool[i] = i;

    uint64_t s = seed ^ (0x9e3779b97f4a7c15ULL * (uint64_t)(layer + 1)) ^ 0x243f6a8885a308d3ULL;
    mb_rng rng;
    mb_rng_seed(&rng, s);
    for (int i = 0; i < experts; i++) {
        uint32_t j = (uint32_t)i + mb_rng_below(&rng, (uint32_t)(MB_NUM_EXPERTS - i));
        int t = pool[i];
        pool[i] = pool[j];
        pool[j] = t;
    }
    for (int i = 0; i < experts; i++) out[i] = pool[i];
    qsort(out, (size_t)experts, sizeof(int), cmp_int);
}

/* ------------------------------------------------------------------ */
/* Bundle layout + greedy chooser                                      */
/* ------------------------------------------------------------------ */

void mb_bundle_cfg_default(mb_bundle_cfg * cfg) {
    cfg->bundles = 32;
    cfg->k = 16;
    cfg->m = 4;
    cfg->rotation = MB_BUNDLE_DEFAULT_ROTATION;
}

int mb_bundle_cfg_valid(const mb_bundle_cfg * cfg) {
    if (cfg == NULL) return 0;
    if (cfg->bundles <= 0) return 0;
    if (cfg->k <= 0 || cfg->k > MB_NUM_EXPERTS) return 0;
    if (cfg->m <= 0) return 0;
    if ((long long)cfg->bundles * cfg->k < MB_NUM_EXPERTS) return 0;
    return 1;
}

static int mod256(long long v) {
    int m = (int)(v % MB_NUM_EXPERTS);
    if (m < 0) m += MB_NUM_EXPERTS;
    return m;
}

int mb_bundle_expert_at(const mb_bundle_cfg * cfg, int layer, int bundle, int slot) {
    long long v = (long long)bundle * cfg->k + (long long)layer * cfg->rotation + slot;
    return mod256(v);
}

int mb_bundle_slot_of(const mb_bundle_cfg * cfg, int layer, int bundle, int expert) {
    int base = mod256((long long)bundle * cfg->k + (long long)layer * cfg->rotation);
    int d = expert - base;
    d %= MB_NUM_EXPERTS;
    if (d < 0) d += MB_NUM_EXPERTS;
    return d < cfg->k ? d : -1;
}

int mb_bundle_coverage(const mb_bundle_cfg * cfg, int layer, int expert) {
    int count = 0;
    for (int b = 0; b < cfg->bundles; b++) {
        if (mb_bundle_slot_of(cfg, layer, b, expert) >= 0) count++;
    }
    return count;
}

int mb_bundle_plan_layer(const mb_bundle_cfg * cfg, int layer,
                         const int * active, int n_active,
                         int * bundle_out, int * slot_out) {
    if (n_active < 0 || n_active > MB_NUM_EXPERTS) return -1;
    int done[MB_NUM_EXPERTS];
    for (int i = 0; i < n_active; i++) {
        done[i] = 0;
        bundle_out[i] = -1;
        slot_out[i] = -1;
    }
    int remaining = n_active;
    int rounds = 0;
    while (remaining > 0) {
        int best_b = -1;
        int best_score = 0;
        for (int b = 0; b < cfg->bundles; b++) {
            int score = 0;
            for (int i = 0; i < n_active; i++) {
                if (done[i]) continue;
                if (mb_bundle_slot_of(cfg, layer, b, active[i]) >= 0) score++;
            }
            if (score > best_score) {
                best_score = score;
                best_b = b;
            }
        }
        if (best_b < 0 || best_score <= 0) return -1;
        for (int i = 0; i < n_active; i++) {
            if (done[i]) continue;
            int s = mb_bundle_slot_of(cfg, layer, best_b, active[i]);
            if (s >= 0) {
                bundle_out[i] = best_b;
                slot_out[i] = s;
                done[i] = 1;
                remaining--;
            }
        }
        rounds++;
    }
    return rounds;
}

void mb_hot_slots_layer(uint64_t seed, int layer, int k, int experts, int * slots_out) {
    if (k <= 0 || k > MB_NUM_EXPERTS) return;
    int n = experts < k ? experts : k;
    int pool[MB_NUM_EXPERTS];
    for (int i = 0; i < k; i++) pool[i] = i;
    uint64_t s = seed ^ (0xbf58476d1ce4e5b9ULL * (uint64_t)(layer + 1)) ^ 0x13198a2e03707344ULL;
    mb_rng rng;
    mb_rng_seed(&rng, s);
    for (int i = 0; i < n; i++) {
        uint32_t j = (uint32_t)i + mb_rng_below(&rng, (uint32_t)(k - i));
        int t = pool[i];
        pool[i] = pool[j];
        pool[j] = t;
    }
    for (int i = 0; i < n; i++) slots_out[i] = pool[i];
    qsort(slots_out, (size_t)n, sizeof(int), cmp_int);
}

typedef struct {
    int bundle;
    int slot;
    int expert;
} plan_sort_item;

static int cmp_plan_item(const void * a, const void * b) {
    const plan_sort_item * x = (const plan_sort_item *)a;
    const plan_sort_item * y = (const plan_sort_item *)b;
    if (x->bundle != y->bundle) return (x->bundle > y->bundle) - (x->bundle < y->bundle);
    if (x->slot != y->slot) return (x->slot > y->slot) - (x->slot < y->slot);
    return (x->expert > y->expert) - (x->expert < y->expert);
}

int mb_build_exec_plan(int mode, const mb_bundle_cfg * cfg, uint64_t seed,
                       int layers, int experts, mb_exec_entry ** out) {
    if (out == NULL) return -1;
    *out = NULL;
    if (layers <= 0 || experts <= 0 || experts > MB_NUM_EXPERTS) return -1;
    if (mode != MB_MODE_SCATTERED) {
        if (cfg == NULL || !mb_bundle_cfg_valid(cfg)) return -1;
        if (mode == MB_MODE_BUNDLE_HOT && experts > cfg->k) return -1;
    }
    if (layers > 1000000) return -1;
    size_t n_total = (size_t)layers * (size_t)experts;
    mb_exec_entry * plan = (mb_exec_entry *)malloc(n_total * sizeof(mb_exec_entry));
    if (plan == NULL) return -1;

    int active[MB_NUM_EXPERTS];
    int bundle_of[MB_NUM_EXPERTS];
    int slot_of[MB_NUM_EXPERTS];
    int slots[MB_NUM_EXPERTS];

    for (int l = 0; l < layers; l++) {
        mb_exec_entry * base = plan + (size_t)l * (size_t)experts;
        if (mode == MB_MODE_SCATTERED) {
            mb_active_experts_layer(seed, l, experts, active);
            for (int i = 0; i < experts; i++) {
                base[i].layer = l;
                base[i].expert = active[i];
                base[i].bundle = -1;
                base[i].slot = -1;
            }
        } else if (mode == MB_MODE_BUNDLE) {
            mb_active_experts_layer(seed, l, experts, active);
            int rounds = mb_bundle_plan_layer(cfg, l, active, experts, bundle_of, slot_of);
            if (rounds < 0) {
                free(plan);
                return -1;
            }
            plan_sort_item items[MB_NUM_EXPERTS];
            for (int i = 0; i < experts; i++) {
                items[i].bundle = bundle_of[i];
                items[i].slot = slot_of[i];
                items[i].expert = active[i];
            }
            qsort(items, (size_t)experts, sizeof(plan_sort_item), cmp_plan_item);
            for (int i = 0; i < experts; i++) {
                base[i].layer = l;
                base[i].expert = items[i].expert;
                base[i].bundle = items[i].bundle;
                base[i].slot = items[i].slot;
            }
        } else { /* MB_MODE_BUNDLE_HOT */
            mb_hot_slots_layer(seed, l, cfg->k, experts, slots);
            for (int i = 0; i < experts; i++) {
                base[i].layer = l;
                base[i].slot = slots[i];
                base[i].bundle = 0;
                base[i].expert = mb_bundle_expert_at(cfg, l, 0, slots[i]);
            }
        }
    }
    *out = plan;
    return (int)n_total;
}

double mb_plan_mean_rounds(int mode, const mb_bundle_cfg * cfg, uint64_t seed,
                           int layers, int experts) {
    if (layers <= 0 || experts <= 0 || experts > MB_NUM_EXPERTS) return NAN;
    if (mode == MB_MODE_SCATTERED) return 0.0;
    if (mode == MB_MODE_BUNDLE_HOT) return 1.0;
    if (mode != MB_MODE_BUNDLE || !mb_bundle_cfg_valid(cfg)) return NAN;
    double sum = 0.0;
    int active[MB_NUM_EXPERTS];
    int bundle_of[MB_NUM_EXPERTS];
    int slot_of[MB_NUM_EXPERTS];
    for (int l = 0; l < layers; l++) {
        mb_active_experts_layer(seed, l, experts, active);
        int rounds = mb_bundle_plan_layer(cfg, l, active, experts, bundle_of, slot_of);
        if (rounds < 0) return NAN;
        sum += (double)rounds;
    }
    return sum / (double)layers;
}

/* ------------------------------------------------------------------ */
/* Layout addresses                                                    */
/* ------------------------------------------------------------------ */

size_t mb_layout_scattered_bytes(const mb_layout * l) {
    return (size_t)l->layers * (size_t)l->num_experts * l->expert_bytes;
}

size_t mb_layout_bundle_bytes(const mb_layout * l) {
    int sectors = (l->layers + l->bundle.m - 1) / l->bundle.m;
    return (size_t)sectors * (size_t)l->bundle.bundles * (size_t)l->bundle.m
           * (size_t)l->bundle.k * l->expert_bytes;
}

size_t mb_offset_scattered(const mb_layout * l, int layer, int expert) {
    return ((size_t)layer * (size_t)l->num_experts + (size_t)expert) * l->expert_bytes;
}

size_t mb_offset_bundle(const mb_layout * l, int layer, int bundle, int slot) {
    int sector = layer / l->bundle.m;
    int j = layer % l->bundle.m;
    size_t block_index = ((size_t)sector * (size_t)l->bundle.bundles + (size_t)bundle)
                         * (size_t)l->bundle.m + (size_t)j;
    size_t copy_index = block_index * (size_t)l->bundle.k + (size_t)slot;
    return copy_index * l->expert_bytes;
}

/* ------------------------------------------------------------------ */
/* Linear fit + cost model                                             */
/* ------------------------------------------------------------------ */

int mb_linear_fit(const double * x, const double * y, int n,
                  double * intercept, double * slope, double * r2) {
    if (n < 2 || intercept == NULL || slope == NULL) return -1;
    double mx = 0.0, my = 0.0;
    for (int i = 0; i < n; i++) {
        mx += x[i];
        my += y[i];
    }
    mx /= (double)n;
    my /= (double)n;
    double sxx = 0.0, sxy = 0.0, syy = 0.0;
    for (int i = 0; i < n; i++) {
        double dx = x[i] - mx;
        double dy = y[i] - my;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    if (!(sxx > 0.0)) return -1;
    double b = sxy / sxx;
    double a = my - b * mx;
    *intercept = a;
    *slope = b;
    if (r2 != NULL) {
        *r2 = (syy > 0.0) ? (sxy * sxy) / (sxx * syy) : 1.0;
    }
    return 0;
}

double mb_effective_bw_gbps(double bytes, double intercept_ms, double t_fixed_ms) {
    if (!(bytes > 0.0) || !isfinite(intercept_ms) || !isfinite(t_fixed_ms)) return NAN;
    double denom = intercept_ms - t_fixed_ms;
    if (!(denom > 0.0)) return NAN;
    return bytes / (denom * 1e6);
}

double mb_effective_gflops(double flops_per_row, double slope_ms) {
    if (!(flops_per_row > 0.0) || !isfinite(slope_ms) || !(slope_ms > 0.0)) return NAN;
    return flops_per_row / (slope_ms * 1e6);
}

double mb_cost_model_expert_ms(double w_bytes, double bw_gbps, double t_fixed_ms,
                               double rows, double flops_per_row, double gflops) {
    if (!(w_bytes >= 0.0) || !isfinite(bw_gbps) || !(bw_gbps > 0.0)
        || !isfinite(t_fixed_ms) || !isfinite(rows) || rows < 0.0
        || !(flops_per_row >= 0.0) || !isfinite(gflops) || !(gflops > 0.0)) {
        return NAN;
    }
    return w_bytes / (bw_gbps * 1e6) + t_fixed_ms
           + rows * flops_per_row / (gflops * 1e6);
}

double mb_crossover_rows(double w_bytes, double bw_gbps, double t_fixed_ms,
                         double flops_per_row, double gflops) {
    if (!(w_bytes >= 0.0) || !isfinite(bw_gbps) || !(bw_gbps > 0.0)
        || !isfinite(t_fixed_ms) || !(flops_per_row > 0.0)
        || !isfinite(gflops) || !(gflops > 0.0)) {
        return NAN;
    }
    double base = w_bytes / (bw_gbps * 1e6) + t_fixed_ms;
    double per_row = flops_per_row / (gflops * 1e6);
    if (!(per_row > 0.0)) return NAN;
    return base / per_row;
}

/* ------------------------------------------------------------------ */
/* Clock + CSV                                                         */
/* ------------------------------------------------------------------ */

double mb_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static const char * mb_csv_header =
    "approach,kind,mode,threads,layers,experts_per_layer,rows,bundles,bundle_k,"
    "bundle_m,iters,rounds_per_layer,time_ms_per_expert,time_ms_per_layer,"
    "experts_per_sec,rows_per_sec,bytes_per_expert_weights,"
    "bytes_per_expert_quant_est,bytes_touched_weights_per_iter,"
    "bytes_touched_quant_est_per_iter,effective_gbps,effective_gflops,checksum";

const char * mb_csv_header_line(void) {
    return mb_csv_header;
}

void mb_csv_write_header(FILE * f) {
    fprintf(f, "%s\n", mb_csv_header);
}

static const char * s_or_empty(const char * s) {
    return s ? s : "";
}

void mb_csv_write_row(FILE * f, const mb_result_row * r) {
    fprintf(f,
            "%s,%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%.9g,%.12g,%.12g,%.12g,%.12g,"
            "%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.17g\n",
            s_or_empty(r->approach),
            s_or_empty(r->kind),
            s_or_empty(r->mode),
            r->threads,
            r->layers,
            r->experts_per_layer,
            r->rows,
            r->bundles,
            r->bundle_k,
            r->bundle_m,
            r->iters,
            r->rounds_per_layer,
            r->time_ms_per_expert,
            r->time_ms_per_layer,
            r->experts_per_sec,
            r->rows_per_sec,
            r->bytes_per_expert_weights,
            r->bytes_per_expert_quant_est,
            r->bytes_touched_weights_per_iter,
            r->bytes_touched_quant_est_per_iter,
            r->effective_gbps,
            r->effective_gflops,
            r->checksum);
}

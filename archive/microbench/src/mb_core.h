#ifndef MB_CORE_H
#define MB_CORE_H

/*
 * mb_core.h — shared constants, deterministic layout model, bundle chooser
 * and cost-model helpers for the Phase-0 expert-GEMM microbenchmark.
 *
 * This module is independent of both execution paths (dense proxy and
 * ggml/IQ3_XXS faithful) so both use exactly the same shapes, active-expert
 * sets, bundle layout and address arithmetic.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/* Qwen4-35B-A3B MoE reference geometry (see docs/SSOT.md) */
#define MB_HIDDEN            2048
#define MB_INTERMEDIATE      512
#define MB_GATE_UP_OUT       (2 * MB_INTERMEDIATE) /* 1024 */
#define MB_DOWN_OUT          MB_HIDDEN             /* 2048 */
#define MB_NUM_EXPERTS       256
#define MB_TOP_K             8
#define MB_NUM_MODEL_LAYERS  40

/* Per-expert parameter count: gate_up 1024*2048 + down 2048*512 */
#define MB_EXPERT_PARAMS     3145728LL
#define MB_FLOPS_PER_ROW_PER_EXPERT (2LL * MB_EXPERT_PARAMS) /* 6,291,456 */

/* IQ3_XXS geometry: 256 weights per block, 98 bytes per block = 3.0625 bpw */
#define MB_IQ3_XXS_BLOCK     256
#define MB_IQ3_XXS_TYPE_SIZE 98

/* Maximum rows supported by the kernels (task asks for 1..32). */
#define MB_MAX_ROWS          64

/* Execution modes / memory layouts */
enum {
    MB_MODE_SCATTERED  = 0, /* baseline: single-copy scattered experts */
    MB_MODE_BUNDLE     = 1, /* duplicated contiguous multi-layer bundles */
    MB_MODE_BUNDLE_HOT = 2  /* all active experts in one hot bundle copy  */
};

const char * mb_mode_name(int mode);
int mb_mode_from_name(const char * s); /* returns mode or -1 */

/* ------------------------------------------------------------------ */
/* Byte-size helpers                                                   */
/* ------------------------------------------------------------------ */

size_t mb_iq3_xxs_row_bytes(int64_t n_elems);
size_t mb_gate_up_bytes_quant(void); /* IQ3_XXS gate_up [2048 in, 1024 out] */
size_t mb_down_bytes_quant(void);    /* IQ3_XXS down    [ 512 in, 2048 out] */
size_t mb_expert_bytes_quant(void);  /* sum of the two                      */

size_t mb_gate_up_bytes_dense(void); /* f32 gate_up = 8 MiB */
size_t mb_down_bytes_dense(void);    /* f32 down    = 4 MiB */
size_t mb_expert_bytes_dense(void);  /* sum = 12 MiB        */

/* ------------------------------------------------------------------ */
/* Deterministic RNG / active-set generation                           */
/* ------------------------------------------------------------------ */

typedef struct {
    uint64_t state;
} mb_rng;

void mb_rng_seed(mb_rng * r, uint64_t seed);
uint64_t mb_rng_next(mb_rng * r);
uint32_t mb_rng_below(mb_rng * r, uint32_t n);

/* Deterministic sorted set of `experts` distinct ids in [0,256). The same
 * seed/layer/experts always gives the same ids so scattered and bundle modes
 * touch exactly the same experts. */
void mb_active_experts_layer(uint64_t seed, int layer, int experts, int * out);

/*
 * Bundle layout model:
 *   - `bundles` (B) bundles, each holding `k` (K) consecutive expert slots
 *     per layer for `m` consecutive layers.
 *   - At layer l, bundle b covers experts
 *         (b*K + l*rotation + slot) mod 256,  slot in [0, K).
 *   - Requires K <= 256 and B*K >= 256 so every expert is covered.
 *   - Physical order: sectors of m layers; within a sector, bundles are laid
 *     out sequentially; within a bundle, layer blocks are sequential; within a
 *     layer block, slots are sequential. All copies are contiguous.
 */
typedef struct {
    int bundles;
    int k;
    int m;
    int rotation;
} mb_bundle_cfg;

#define MB_BUNDLE_DEFAULT_ROTATION 37

void mb_bundle_cfg_default(mb_bundle_cfg * cfg);
int mb_bundle_cfg_valid(const mb_bundle_cfg * cfg);

int mb_bundle_expert_at(const mb_bundle_cfg * cfg, int layer, int bundle, int slot);
/* Returns slot in [0, K) or -1 if the bundle does not cover `expert`. */
int mb_bundle_slot_of(const mb_bundle_cfg * cfg, int layer, int bundle, int expert);
/* Number of bundles covering `expert` at `layer`. */
int mb_bundle_coverage(const mb_bundle_cfg * cfg, int layer, int expert);

/*
 * Greedy max-coverage bundle chooser for one layer.
 * On entry `active` holds `n_active` distinct expert ids.
 * On success fills bundle_out[i]/slot_out[i] for each active[i], returns the
 * number of bundles (rounds) used, or -1 if some expert is not covered by any
 * bundle (or no assignment was found).
 */
int mb_bundle_plan_layer(const mb_bundle_cfg * cfg, int layer,
                         const int * active, int n_active,
                         int * bundle_out, int * slot_out);

/* Deterministic sorted distinct slot indices in [0, k) for the hot-bundle case. */
void mb_hot_slots_layer(uint64_t seed, int layer, int k, int experts, int * slots_out);

/* Ordered execution list shared by both approaches. */
typedef struct {
    int layer;
    int expert;
    int bundle; /* -1 in scattered mode */
    int slot;   /* -1 in scattered mode */
} mb_exec_entry;

/* Returns entries count (layers*experts) or -1 on error. Caller frees *out. */
int mb_build_exec_plan(int mode, const mb_bundle_cfg * cfg, uint64_t seed,
                       int layers, int experts, mb_exec_entry ** out);

/* Mean number of bundle rounds per layer for the plan (0 for scattered, 1 for hot). */
double mb_plan_mean_rounds(int mode, const mb_bundle_cfg * cfg, uint64_t seed,
                           int layers, int experts);

/* ------------------------------------------------------------------ */
/* Explicit virtual address layout                                     */
/* ------------------------------------------------------------------ */

typedef struct {
    size_t expert_bytes;
    int layers;
    int num_experts;
    mb_bundle_cfg bundle;
} mb_layout;

size_t mb_layout_scattered_bytes(const mb_layout * l);
size_t mb_layout_bundle_bytes(const mb_layout * l);

size_t mb_offset_scattered(const mb_layout * l, int layer, int expert);
size_t mb_offset_bundle(const mb_layout * l, int layer, int bundle, int slot);

/* ------------------------------------------------------------------ */
/* Linear fit + simple cost model                                      */
/* ------------------------------------------------------------------ */

/* Ordinary least squares y = intercept + slope*x. Returns 0 on success. */
int mb_linear_fit(const double * x, const double * y, int n,
                  double * intercept, double * slope, double * r2);

/* Effective bandwidth (GB/s) from the measured constant term:
 *   intercept_ms = t_fixed_ms + bytes / (bw_gbps * 1e6)  ->  bw_gbps
 * Returns NAN if the denominator is <= 0. */
double mb_effective_bw_gbps(double bytes, double intercept_ms, double t_fixed_ms);

/* Effective compute rate (GFLOP/s) from the measured per-row slope:
 *   slope_ms = flops_per_row / (gflops * 1e6)
 * Returns NAN if slope <= 0. */
double mb_effective_gflops(double flops_per_row, double slope_ms);

/* T_expert_ms(rows) = bytes/(bw_gbps*1e6) + t_fixed_ms
 *                     + rows*flops_per_row/(gflops*1e6) */
double mb_cost_model_expert_ms(double w_bytes, double bw_gbps, double t_fixed_ms,
                               double rows, double flops_per_row, double gflops);

/* Rows where the per-row compute term equals the memory+fixed term; NAN if undefined. */
double mb_crossover_rows(double w_bytes, double bw_gbps, double t_fixed_ms,
                         double flops_per_row, double gflops);

/* ------------------------------------------------------------------ */
/* Clock + result CSV                                                  */
/* ------------------------------------------------------------------ */

double mb_now_ms(void);

typedef struct {
    const char * approach; /* "proxy" | "ggml" */
    const char * kind;     /* "bench" | "bandwidth" | "overhead" */
    const char * mode;     /* scattered | bundle | bundle-hot | read-sum | tiny-gemm */
    int threads;
    int layers;
    int experts_per_layer;
    int rows;
    int bundles;
    int bundle_k;
    int bundle_m;
    int iters;
    double rounds_per_layer;
    double time_ms_per_expert;
    double time_ms_per_layer;
    double experts_per_sec;
    double rows_per_sec;
    double bytes_per_expert_weights;
    double bytes_per_expert_quant_est;
    double bytes_touched_weights_per_iter;
    double bytes_touched_quant_est_per_iter;
    double effective_gbps;
    double effective_gflops;
    double checksum;
} mb_result_row;

const char * mb_csv_header_line(void);
void mb_csv_write_header(FILE * f);
void mb_csv_write_row(FILE * f, const mb_result_row * r);

#endif /* MB_CORE_H */

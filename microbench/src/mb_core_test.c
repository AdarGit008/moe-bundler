/* Unit tests for the shared core: byte math, layout, bundle chooser, cost model. */
#include "mb_core.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fail = 0;
static int g_count = 0;

#define CHECK(cond) do { \
    g_count++; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        g_fail++; \
    } \
} while (0)

#define CHECK_NEAR(a, b, tol) do { \
    double _a = (a), _b = (b); \
    g_count++; \
    if (!(fabs(_a - _b) <= (tol))) { \
        fprintf(stderr, "FAIL %s:%d: %s=%.12g != %s=%.12g (tol %g)\n", \
                __FILE__, __LINE__, #a, _a, #b, _b, (double)(tol)); \
        g_fail++; \
    } \
} while (0)

static void test_byte_math(void) {
    CHECK(mb_iq3_xxs_row_bytes(2048) == 784);   /* 8 blocks * 98 */
    CHECK(mb_iq3_xxs_row_bytes(512) == 196);    /* 2 blocks * 98 */
    CHECK(mb_gate_up_bytes_quant() == 802816);
    CHECK(mb_down_bytes_quant() == 401408);
    CHECK(mb_expert_bytes_quant() == 1204224);  /* 1.1484 MiB, 3.0625 bpw */
    CHECK(mb_gate_up_bytes_dense() == 1024u * 2048u * 4u);
    CHECK(mb_down_bytes_dense() == 2048u * 512u * 4u);
    CHECK(mb_expert_bytes_dense() == 12582912u);
    /* 3.0625 bpw sanity: bytes*8/params == 3.0625 */
    CHECK_NEAR((double)mb_expert_bytes_quant() * 8.0 / (double)MB_EXPERT_PARAMS, 3.0625, 1e-12);
    CHECK(strcmp(mb_mode_name(MB_MODE_SCATTERED), "scattered") == 0);
    CHECK(strcmp(mb_mode_name(MB_MODE_BUNDLE), "bundle") == 0);
    CHECK(strcmp(mb_mode_name(MB_MODE_BUNDLE_HOT), "bundle-hot") == 0);
    CHECK(mb_mode_from_name("bundle-hot") == MB_MODE_BUNDLE_HOT);
    CHECK(mb_mode_from_name("nope") == -1);
}

static void test_active_sets(void) {
    int a[8], b[8];
    mb_active_experts_layer(1234, 3, 8, a);
    mb_active_experts_layer(1234, 3, 8, b);
    CHECK(memcmp(a, b, sizeof(a)) == 0);
    /* sorted and distinct */
    for (int i = 0; i < 8; i++) {
        CHECK(a[i] >= 0 && a[i] < MB_NUM_EXPERTS);
        if (i > 0) CHECK(a[i] > a[i - 1]);
    }
    /* different layers differ (deterministic but varying) */
    int c[8];
    mb_active_experts_layer(1234, 4, 8, c);
    CHECK(memcmp(a, c, sizeof(a)) != 0);
}

static void test_bundle_cfg(void) {
    mb_bundle_cfg cfg;
    mb_bundle_cfg_default(&cfg);
    CHECK(cfg.bundles == 32 && cfg.k == 16 && cfg.m == 4);
    CHECK(mb_bundle_cfg_valid(&cfg));

    mb_bundle_cfg bad = cfg;
    bad.k = 0;
    CHECK(!mb_bundle_cfg_valid(&bad));
    bad = cfg;
    bad.bundles = 8; /* 8*16 = 128 < 256 -> incomplete coverage */
    CHECK(!mb_bundle_cfg_valid(&bad));

    /* default: every expert covered exactly r = B*K/256 = 2 times per layer */
    for (int layer = 0; layer < 5; layer++) {
        for (int e = 0; e < MB_NUM_EXPERTS; e++) {
            CHECK(mb_bundle_coverage(&cfg, layer, e) == 2);
        }
    }

    /* each (layer, bundle) block has K distinct experts, and slot_of roundtrips */
    for (int layer = 0; layer < 3; layer++) {
        for (int b = 0; b < cfg.bundles; b += 7) {
            for (int s = 0; s < cfg.k; s++) {
                int e = mb_bundle_expert_at(&cfg, layer, b, s);
                CHECK(e >= 0 && e < MB_NUM_EXPERTS);
                CHECK(mb_bundle_slot_of(&cfg, layer, b, e) == s);
                for (int s2 = s + 1; s2 < cfg.k; s2++) {
                    CHECK(mb_bundle_expert_at(&cfg, layer, b, s2) != e);
                }
            }
        }
    }
    /* K=32,B=16 -> B*K=512; blocks tile >256 so expert lookups still valid */
    mb_bundle_cfg cfg2 = { 16, 32, 4, MB_BUNDLE_DEFAULT_ROTATION };
    CHECK(mb_bundle_cfg_valid(&cfg2));
    for (int e = 0; e < MB_NUM_EXPERTS; e++) {
        CHECK(mb_bundle_coverage(&cfg2, 1, e) == 2);
    }
}

static void test_bundle_plan(void) {
    mb_bundle_cfg cfg;
    mb_bundle_cfg_default(&cfg);
    int active[8];
    mb_active_experts_layer(1234, 0, 8, active);
    int bundles[8], slots[8];
    int rounds = mb_bundle_plan_layer(&cfg, 0, active, 8, bundles, slots);
    CHECK(rounds >= 1 && rounds <= 8);
    int covered = 0;
    for (int i = 0; i < 8; i++) {
        CHECK(bundles[i] >= 0 && bundles[i] < cfg.bundles);
        CHECK(slots[i] >= 0 && slots[i] < cfg.k);
        CHECK(mb_bundle_expert_at(&cfg, 0, bundles[i], slots[i]) == active[i]);
        if (mb_bundle_slot_of(&cfg, 0, bundles[i], active[i]) == slots[i]) covered++;
    }
    CHECK(covered == 8);
    /* greedy rounds cannot exceed the number of active experts */
    CHECK(rounds <= 8);

    /* hot slots: distinct, sorted, within [0,k) */
    int slots_hot[8];
    mb_hot_slots_layer(1234, 0, cfg.k, 8, slots_hot);
    for (int i = 0; i < 8; i++) {
        CHECK(slots_hot[i] >= 0 && slots_hot[i] < cfg.k);
        if (i > 0) CHECK(slots_hot[i] > slots_hot[i - 1]);
    }
    /* E > K is invalid; represent by clamping result count to k? We require E<=K at CLI. */
}

static void test_layout_offsets(void) {
    mb_layout lay;
    memset(&lay, 0, sizeof(lay));
    lay.expert_bytes = mb_expert_bytes_quant();
    lay.layers = 4;
    lay.num_experts = MB_NUM_EXPERTS;
    mb_bundle_cfg_default(&lay.bundle);
    lay.bundle.m = 4;

    size_t scat = mb_layout_scattered_bytes(&lay);
    CHECK(scat == (size_t)4 * 256 * lay.expert_bytes);
    CHECK(mb_offset_scattered(&lay, 0, 0) == 0);
    CHECK(mb_offset_scattered(&lay, 1, 0) == (size_t)256 * lay.expert_bytes);
    CHECK(mb_offset_scattered(&lay, 3, 255) + lay.expert_bytes == scat);
    /* no overlap between different (layer, expert) in scattered */
    CHECK(mb_offset_scattered(&lay, 2, 7) != mb_offset_scattered(&lay, 2, 8));

    size_t bun = mb_layout_bundle_bytes(&lay);
    /* sectors = ceil(layers/m) = 1; B*m*K*expert_bytes */
    CHECK(bun == (size_t)lay.bundle.bundles * lay.bundle.m * lay.bundle.k * lay.expert_bytes);
    CHECK(mb_offset_bundle(&lay, 0, 0, 0) == 0);
    CHECK(mb_offset_bundle(&lay, 1, 0, 0) == (size_t)lay.bundle.k * lay.expert_bytes);
    CHECK(mb_offset_bundle(&lay, 0, 1, 0) ==
          (size_t)lay.bundle.m * lay.bundle.k * lay.expert_bytes);
    /* last byte of last copy is the end of the arena */
    CHECK(mb_offset_bundle(&lay, 3, lay.bundle.bundles - 1, lay.bundle.k - 1) + lay.expert_bytes == bun);

    /* multi-sector extension: layers=6, m=4 -> 2 sectors */
    lay.layers = 6;
    size_t bun2 = mb_layout_bundle_bytes(&lay);
    CHECK(bun2 == (size_t)2 * lay.bundle.bundles * lay.bundle.m * lay.bundle.k * lay.expert_bytes);
    /* layer 4 is sector 1, in-bundle layer 0, bundle 0 */
    CHECK(mb_offset_bundle(&lay, 4, 0, 0) ==
          (size_t)lay.bundle.bundles * lay.bundle.m * lay.bundle.k * lay.expert_bytes);
    /* the final partial sector still reserves all m layer blocks, so the end of
     * the arena is the last slot of layer block m-1 of the last bundle */
    CHECK(mb_offset_bundle(&lay, 2 * lay.bundle.m - 1, lay.bundle.bundles - 1,
                           lay.bundle.k - 1) + lay.expert_bytes == bun2);
}

static void test_exec_plan(void) {
    mb_bundle_cfg cfg;
    mb_bundle_cfg_default(&cfg);
    mb_exec_entry * plan = NULL;
    int n = mb_build_exec_plan(MB_MODE_SCATTERED, &cfg, 1234, 4, 8, &plan);
    CHECK(n == 32);
    if (n == 32) {
        for (int i = 0; i < n; i++) {
            CHECK(plan[i].bundle == -1 && plan[i].slot == -1);
            CHECK(plan[i].layer == i / 8);
        }
        free(plan);
    }

    /* bundle plan touches exactly the same (layer, expert) pairs as scattered */
    mb_exec_entry * scat = NULL;
    mb_exec_entry * bun = NULL;
    int ns = mb_build_exec_plan(MB_MODE_SCATTERED, &cfg, 1234, 4, 8, &scat);
    int nb = mb_build_exec_plan(MB_MODE_BUNDLE, &cfg, 1234, 4, 8, &bun);
    CHECK(ns == 32 && nb == 32);
    if (ns == 32 && nb == 32) {
        int scat_seen[4][256];
        int bun_seen[4][256];
        memset(scat_seen, 0, sizeof(scat_seen));
        memset(bun_seen, 0, sizeof(bun_seen));
        for (int i = 0; i < 32; i++) {
            scat_seen[scat[i].layer][scat[i].expert]++;
            bun_seen[bun[i].layer][bun[i].expert]++;
            CHECK(bun[i].bundle >= 0 && bun[i].bundle < cfg.bundles);
            CHECK(bun[i].slot >= 0 && bun[i].slot < cfg.k);
            CHECK(mb_bundle_expert_at(&cfg, bun[i].layer, bun[i].bundle, bun[i].slot) == bun[i].expert);
        }
        for (int l = 0; l < 4; l++) {
            for (int e = 0; e < 256; e++) {
                CHECK(scat_seen[l][e] == bun_seen[l][e]);
            }
        }
    }
    free(scat);
    free(bun);

    /* hot plan: all experts per layer within bundle 0 */
    mb_exec_entry * hot = NULL;
    int nh = mb_build_exec_plan(MB_MODE_BUNDLE_HOT, &cfg, 1234, 4, 8, &hot);
    CHECK(nh == 32);
    if (nh == 32) {
        for (int i = 0; i < nh; i++) {
            CHECK(hot[i].bundle == 0);
            CHECK(hot[i].slot >= 0 && hot[i].slot < cfg.k);
            CHECK(mb_bundle_expert_at(&cfg, hot[i].layer, 0, hot[i].slot) == hot[i].expert);
        }
        free(hot);
    }

    double r_scat = mb_plan_mean_rounds(MB_MODE_SCATTERED, &cfg, 1234, 4, 8);
    double r_bun = mb_plan_mean_rounds(MB_MODE_BUNDLE, &cfg, 1234, 4, 8);
    double r_hot = mb_plan_mean_rounds(MB_MODE_BUNDLE_HOT, &cfg, 1234, 4, 8);
    CHECK(r_scat == 0.0);
    CHECK(r_hot == 1.0);
    CHECK(r_bun >= 1.0 && r_bun <= 8.0);
}

static void test_cost_model(void) {
    double xs[6] = { 1, 2, 4, 8, 16, 32 };
    double ys[6];
    double a = 1.25, b = 0.375;
    for (int i = 0; i < 6; i++) ys[i] = a + b * xs[i];
    double I = 0, S = 0, r2 = 0;
    CHECK(mb_linear_fit(xs, ys, 6, &I, &S, &r2) == 0);
    CHECK_NEAR(I, a, 1e-9);
    CHECK_NEAR(S, b, 1e-9);
    CHECK_NEAR(r2, 1.0, 1e-9);

    double w = (double)mb_expert_bytes_quant();
    double bw = 10.0;      /* GB/s */
    double tfix = 0.02;    /* ms */
    double flip = (double)MB_FLOPS_PER_ROW_PER_EXPERT;
    double gf = 50.0;
    double t1 = mb_cost_model_expert_ms(w, bw, tfix, 1.0, flip, gf);
    double expected = w / (bw * 1e6) + tfix + 1.0 * flip / (gf * 1e6);
    CHECK_NEAR(t1, expected, 1e-12);

    /* effective bw from intercept: I = tfix + w/(bw*1e6) */
    double inter = tfix + w / (bw * 1e6);
    double slope = flip / (gf * 1e6);
    CHECK_NEAR(mb_effective_bw_gbps(w, inter, tfix), bw, 1e-9);
    CHECK_NEAR(mb_effective_gflops(flip, slope), gf, 1e-9);
    CHECK(isnan(mb_effective_bw_gbps(w, 0.01, 0.02)));
    CHECK(isnan(mb_effective_gflops(flip, 0.0)));

    /* crossover rows where compute == mem + fixed */
    double cross = mb_crossover_rows(w, bw, tfix, flip, gf);
    double t_at = mb_cost_model_expert_ms(w, bw, tfix, cross, flip, gf);
    double base = mb_cost_model_expert_ms(w, bw, tfix, 0.0, flip, gf);
    CHECK_NEAR(t_at - base, base, 1e-9);
    CHECK(cross > 0);
}

static void test_csv_header(void) {
    CHECK(strncmp(mb_csv_header_line(), "approach,kind,mode,threads,", 27) == 0);
    CHECK(strstr(mb_csv_header_line(), "effective_gbps") != NULL);
    CHECK(strstr(mb_csv_header_line(), "checksum") != NULL);
}

int main(void) {
    test_byte_math();
    test_active_sets();
    test_bundle_cfg();
    test_bundle_plan();
    test_layout_offsets();
    test_exec_plan();
    test_cost_model();
    test_csv_header();
    printf("%d checks, %d failures\n", g_count, g_fail);
    return g_fail == 0 ? 0 : 1;
}

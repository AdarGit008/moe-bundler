#include "mb_cli.h"
#include "mb_core.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

void mb_options_default(mb_options * o) {
    memset(o, 0, sizeof(*o));
    o->rows[0] = 1; o->rows[1] = 2; o->rows[2] = 4;
    o->rows[3] = 8; o->rows[4] = 16; o->rows[5] = 32;
    o->n_rows = 6;
    o->layers = 4;
    o->experts = MB_TOP_K;
    o->threads[0] = 1; o->threads[1] = 2; o->threads[2] = 4; o->threads[3] = 8;
    o->n_threads = 4;
    o->modes[0] = MB_MODE_SCATTERED;
    o->modes[1] = MB_MODE_BUNDLE;
    o->modes[2] = MB_MODE_BUNDLE_HOT;
    o->n_modes = 3;
    o->bundles = 32;
    o->bundle_k = 16;
    o->bundle_m = 4;
    o->seed = 1234;
    o->iters = 0;
    o->warmup = 2;
    o->target_ms = 200;
    o->bw_probe_mb = 256;
    o->out_path = NULL;
}

static int parse_long(const char * s, long * out) {
    if (s == NULL || *s == '\0') return -1;
    char * end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return -1;
    *out = v;
    return 0;
}

static int parse_ull(const char * s, unsigned long long * out) {
    if (s == NULL || *s == '\0') return -1;
    char * end = NULL;
    errno = 0;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return -1;
    *out = v;
    return 0;
}

static int parse_int_list(const char * s, int * out, int max, int * n_out, char * err,
                          size_t errlen, const char * opt) {
    if (s == NULL || *s == '\0') {
        snprintf(err, errlen, "option %s requires a non-empty comma-separated list", opt);
        return -1;
    }
    int n = 0;
    const char * p = s;
    while (*p != '\0') {
        char * end = NULL;
        errno = 0;
        long v = strtol(p, &end, 10);
        if (errno != 0 || end == p) {
            snprintf(err, errlen, "option %s: invalid integer in '%s'", opt, s);
            return -1;
        }
        if (n >= max) {
            snprintf(err, errlen, "option %s: too many list entries (max %d)", opt, max);
            return -1;
        }
        out[n++] = (int)v;
        if (*end == ',') {
            p = end + 1;
            if (*p == '\0') {
                snprintf(err, errlen, "option %s: trailing comma in '%s'", opt, s);
                return -1;
            }
        } else if (*end == '\0') {
            break;
        } else {
            snprintf(err, errlen, "option %s: invalid list '%s'", opt, s);
            return -1;
        }
    }
    *n_out = n;
    return 0;
}

static int dedupe_ints(int * a, int n) {
    /* keep first occurrence order */
    int keep = 0;
    for (int i = 0; i < n; i++) {
        int dup = 0;
        for (int j = 0; j < keep; j++) {
            if (a[j] == a[i]) { dup = 1; break; }
        }
        if (!dup) a[keep++] = a[i];
    }
    return keep;
}

static int parse_threads(const char * s, mb_options * o, char * err, size_t errlen) {
    if (strcmp(s, "auto") == 0) {
        long hw = sysconf(_SC_NPROCESSORS_ONLN);
        if (hw < 1) hw = 1;
        int cand[MB_MAX_LIST];
        int n = 0;
        int base[] = { 1, 2, 4, 8 };
        for (size_t i = 0; i < sizeof(base) / sizeof(base[0]); i++) {
            if (base[i] <= hw) cand[n++] = base[i];
        }
        int full = (int)(hw > 256 ? 256 : hw);
        cand[n++] = full;
        if (full > 8) cand[n++] = 12 <= full ? 12 : full;
        o->n_threads = dedupe_ints(cand, n);
        for (int i = 0; i < o->n_threads; i++) o->threads[i] = cand[i];
        return 0;
    }
    return parse_int_list(s, o->threads, MB_MAX_LIST, &o->n_threads, err, errlen, "--threads");
}

void mb_usage(const char * prog) {
    printf(
        "Usage: %s [options]\n"
        "Qwen4-35B-A3B expert-GEMM memory-layout microbenchmark.\n"
        "\n"
        "Options:\n"
        "  --rows LIST         rows per expert GEMM (comma list, 1..%d) [1,2,4,8,16,32]\n"
        "  --layers N          decoder layers per timed iteration          [4]\n"
        "  --experts N         active experts per layer (one token's top-8) [8]\n"
        "  --threads LIST      worker threads, comma list or 'auto'        [1,2,4,8]\n"
        "  --modes LIST        scattered,bundle,bundle-hot                 [all]\n"
        "  --bundles N         bundle layout: number of bundles B         [32]\n"
        "  --bundle-k N        bundle layout: experts per layer per bundle [16]\n"
        "  --bundle-m N        bundle layout: layers per bundle m          [4]\n"
        "  --seed N            deterministic seed for active sets          [1234]\n"
        "  --iters N           timed iterations, 0 = auto target           [0]\n"
        "  --warmup N          warmup iterations per config                [2]\n"
        "  --target-ms N       auto-iteration target time per config (ms)  [200]\n"
        "  --bw-probe-mb N     streaming read-bandwidth probe size in MiB  [256]\n"
        "  --out PATH          write CSV here (default: stdout)\n"
        "  --help              show this help\n"
        "\n"
        "Requires: bundle_k <= 256, bundles*bundle_k >= 256, experts <= bundle_k\n"
        "for --modes bundle-hot. 64-bit Linux, POSIX threads.\n",
        prog, MB_MAX_ROWS);
}

int mb_parse_args(int argc, char ** argv, mb_options * o, char * err, size_t errlen) {
    mb_options_default(o);
    for (int i = 1; i < argc; i++) {
        const char * a = argv[i];
        if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) {
            mb_usage(argv[0]);
            return 1;
        }
        if (strncmp(a, "--", 2) != 0) {
            snprintf(err, errlen, "unexpected argument '%s'", a);
            return -1;
        }
        if (i + 1 >= argc) {
            snprintf(err, errlen, "option %s requires a value", a);
            return -1;
        }
        const char * v = argv[++i];
        long lv = 0;
        unsigned long long uv = 0;

        if (strcmp(a, "--rows") == 0) {
            if (parse_int_list(v, o->rows, MB_MAX_LIST, &o->n_rows, err, errlen, "--rows") != 0)
                return -1;
        } else if (strcmp(a, "--threads") == 0) {
            if (parse_threads(v, o, err, errlen) != 0) return -1;
        } else if (strcmp(a, "--modes") == 0) {
            int n = 0;
            const char * p = v;
            if (*p == '\0') { snprintf(err, errlen, "--modes requires a value"); return -1; }
            while (*p != '\0') {
                const char * comma = strchr(p, ',');
                size_t len = comma ? (size_t)(comma - p) : strlen(p);
                char name[32];
                if (len >= sizeof(name)) { snprintf(err, errlen, "unknown mode in '%s'", v); return -1; }
                memcpy(name, p, len);
                name[len] = '\0';
                int m = mb_mode_from_name(name);
                if (m < 0) { snprintf(err, errlen, "unknown mode '%s'", name); return -1; }
                if (n < (int)(sizeof(o->modes) / sizeof(o->modes[0]))) o->modes[n++] = m;
                if (!comma) break;
                p = comma + 1;
                if (*p == '\0') { snprintf(err, errlen, "trailing comma in --modes"); return -1; }
            }
            o->n_modes = n;
        } else if (strcmp(a, "--layers") == 0) {
            if (parse_long(v, &lv) != 0) { snprintf(err, errlen, "invalid --layers '%s'", v); return -1; }
            o->layers = (int)lv;
        } else if (strcmp(a, "--experts") == 0) {
            if (parse_long(v, &lv) != 0) { snprintf(err, errlen, "invalid --experts '%s'", v); return -1; }
            o->experts = (int)lv;
        } else if (strcmp(a, "--bundles") == 0) {
            if (parse_long(v, &lv) != 0) { snprintf(err, errlen, "invalid --bundles '%s'", v); return -1; }
            o->bundles = (int)lv;
        } else if (strcmp(a, "--bundle-k") == 0) {
            if (parse_long(v, &lv) != 0) { snprintf(err, errlen, "invalid --bundle-k '%s'", v); return -1; }
            o->bundle_k = (int)lv;
        } else if (strcmp(a, "--bundle-m") == 0) {
            if (parse_long(v, &lv) != 0) { snprintf(err, errlen, "invalid --bundle-m '%s'", v); return -1; }
            o->bundle_m = (int)lv;
        } else if (strcmp(a, "--seed") == 0) {
            if (parse_ull(v, &uv) != 0) { snprintf(err, errlen, "invalid --seed '%s'", v); return -1; }
            o->seed = uv;
        } else if (strcmp(a, "--iters") == 0) {
            if (parse_long(v, &lv) != 0) { snprintf(err, errlen, "invalid --iters '%s'", v); return -1; }
            o->iters = (int)lv;
        } else if (strcmp(a, "--warmup") == 0) {
            if (parse_long(v, &lv) != 0) { snprintf(err, errlen, "invalid --warmup '%s'", v); return -1; }
            o->warmup = (int)lv;
        } else if (strcmp(a, "--target-ms") == 0) {
            if (parse_long(v, &lv) != 0) { snprintf(err, errlen, "invalid --target-ms '%s'", v); return -1; }
            o->target_ms = (int)lv;
        } else if (strcmp(a, "--bw-probe-mb") == 0) {
            if (parse_long(v, &lv) != 0) { snprintf(err, errlen, "invalid --bw-probe-mb '%s'", v); return -1; }
            o->bw_probe_mb = (int)lv;
        } else if (strcmp(a, "--out") == 0) {
            o->out_path = v;
        } else {
            snprintf(err, errlen, "unknown option '%s'", a);
            return -1;
        }
    }
    return 0;
}

/* Shared semantic validation plus a couple of option-specific errors. */
int mb_validate_options(const mb_options * o, char * err, size_t errlen) {
    if (o->n_rows <= 0) { snprintf(err, errlen, "no --rows given"); return -1; }
    for (int i = 0; i < o->n_rows; i++) {
        if (o->rows[i] < 1 || o->rows[i] > MB_MAX_ROWS) {
            snprintf(err, errlen, "rows must be in [1,%d] (got %d)", MB_MAX_ROWS, o->rows[i]);
            return -1;
        }
    }
    if (o->n_threads <= 0) { snprintf(err, errlen, "no --threads given"); return -1; }
    for (int i = 0; i < o->n_threads; i++) {
        if (o->threads[i] < 1 || o->threads[i] > 1024) {
            snprintf(err, errlen, "threads must be in [1,1024] (got %d)", o->threads[i]);
            return -1;
        }
    }
    if (o->layers < 1) { snprintf(err, errlen, "--layers must be >= 1"); return -1; }
    if (o->experts < 1 || o->experts > MB_NUM_EXPERTS) {
        snprintf(err, errlen, "--experts must be in [1,%d]", MB_NUM_EXPERTS);
        return -1;
    }
    if (o->n_modes <= 0) { snprintf(err, errlen, "no --modes given"); return -1; }
    mb_bundle_cfg cfg = { o->bundles, o->bundle_k, o->bundle_m,
                          MB_BUNDLE_DEFAULT_ROTATION };
    if (!mb_bundle_cfg_valid(&cfg)) {
        snprintf(err, errlen,
                 "invalid bundle layout B=%d K=%d m=%d (need 1<=K<=256, m>=1, B*K>=256)",
                 o->bundles, o->bundle_k, o->bundle_m);
        return -1;
    }
    for (int i = 0; i < o->n_modes; i++) {
        if (o->modes[i] == MB_MODE_BUNDLE_HOT && o->experts > o->bundle_k) {
            snprintf(err, errlen, "bundle-hot requires --experts <= --bundle-k (got %d > %d)",
                     o->experts, o->bundle_k);
            return -1;
        }
    }
    if (o->iters < 0) { snprintf(err, errlen, "--iters must be >= 0"); return -1; }
    if (o->warmup < 0) { snprintf(err, errlen, "--warmup must be >= 0"); return -1; }
    if (o->target_ms < 1) { snprintf(err, errlen, "--target-ms must be >= 1"); return -1; }
    if (o->bw_probe_mb < 0) { snprintf(err, errlen, "--bw-probe-mb must be >= 0"); return -1; }
    return 0;
}

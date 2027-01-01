#ifndef MB_CLI_H
#define MB_CLI_H

#include <stddef.h>

#define MB_MAX_LIST 64

typedef struct {
    int rows[MB_MAX_LIST];
    int n_rows;
    int layers;
    int experts;
    int threads[MB_MAX_LIST];
    int n_threads;
    int modes[8];
    int n_modes;
    int bundles;
    int bundle_k;
    int bundle_m;
    unsigned long long seed;
    int iters;      /* 0 = auto-calibrated */
    int warmup;
    int target_ms;
    int bw_probe_mb;
    const char * out_path; /* NULL -> stdout */
} mb_options;

void mb_options_default(mb_options * o);

/*
 * Parse CLI arguments. Returns 0 on success, -1 on error (writes message to
 * err), or 1 when --help was requested (prints usage to stdout).
 */
int mb_parse_args(int argc, char ** argv, mb_options * o, char * err, size_t errlen);
int mb_validate_options(const mb_options * o, char * err, size_t errlen);
void mb_usage(const char * prog);

#endif /* MB_CLI_H */

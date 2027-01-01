#ifndef MB_POOL_H
#define MB_POOL_H

#include <stddef.h>

typedef void (*mb_work_fn)(void * arg, int tid);

typedef struct mb_pool mb_pool;

/* nthreads >= 1; tid 0 is the caller thread, workers are 1..nthreads-1. */
mb_pool * mb_pool_create(int nthreads);
void mb_pool_destroy(mb_pool * p);
int mb_pool_nthreads(const mb_pool * p);
void mb_pool_run(mb_pool * p, mb_work_fn fn, void * arg);

/* Streaming read-only bandwidth probe (sum of floats over a buffer). */
typedef struct {
    double bytes;
    double gbps;     /* best (max) GB/s observed across reps */
    double mean_gbps;
    double best_ms;
    int reps;
} mb_bw_probe_result;

int mb_bw_probe(mb_pool * pool, size_t bytes, int reps, mb_bw_probe_result * out);

#endif /* MB_POOL_H */

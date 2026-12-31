#define _POSIX_C_SOURCE 200809L

#include "mb_pool.h"
#include "mb_core.h"

#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct worker_arg {
    struct mb_pool * p;
    int tid;
};

struct mb_pool {
    int n;
    pthread_t * threads;
    struct worker_arg * wargs;
    atomic_int gen;
    atomic_int done;
    atomic_int stop;
    mb_work_fn fn;
    void * arg;
};

static inline void cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    sched_yield();
#endif
}

static void * worker_main(void * vp) {
    struct worker_arg * wa = (struct worker_arg *)vp;
    mb_pool * p = wa->p;
    const int tid = wa->tid;
    int seen = 0;
    uint64_t spins = 0;
    for (;;) {
        if (atomic_load_explicit(&p->stop, memory_order_acquire)) break;
        int g = atomic_load_explicit(&p->gen, memory_order_acquire);
        if (g == seen) {
            if (++spins < 200000) {
                cpu_relax();
            } else {
                sched_yield();
            }
            continue;
        }
        spins = 0;
        seen = g;
        mb_work_fn fn = p->fn;
        void * arg = p->arg;
        fn(arg, tid);
        atomic_fetch_add_explicit(&p->done, 1, memory_order_release);
    }
    return NULL;
}

mb_pool * mb_pool_create(int nthreads) {
    if (nthreads < 1) nthreads = 1;
    mb_pool * p = (mb_pool *)calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->n = nthreads;
    atomic_init(&p->gen, 0);
    atomic_init(&p->done, 0);
    atomic_init(&p->stop, 0);
    p->fn = NULL;
    p->arg = NULL;
    if (nthreads > 1) {
        p->threads = (pthread_t *)calloc((size_t)(nthreads - 1), sizeof(pthread_t));
        p->wargs = (struct worker_arg *)calloc((size_t)(nthreads - 1), sizeof(struct worker_arg));
        if (!p->threads || !p->wargs) {
            free(p->threads);
            free(p->wargs);
            free(p);
            return NULL;
        }
        for (int i = 1; i < nthreads; i++) {
            p->wargs[i - 1].p = p;
            p->wargs[i - 1].tid = i;
            if (pthread_create(&p->threads[i - 1], NULL, worker_main, &p->wargs[i - 1]) != 0) {
                /* signal already created workers to stop */
                atomic_store(&p->stop, 1);
                atomic_fetch_add(&p->gen, 1);
                for (int j = 1; j < i; j++) pthread_join(p->threads[j - 1], NULL);
                free(p->threads);
                free(p->wargs);
                free(p);
                return NULL;
            }
        }
    }
    return p;
}

void mb_pool_destroy(mb_pool * p) {
    if (!p) return;
    if (p->n > 1) {
        atomic_store_explicit(&p->stop, 1, memory_order_release);
        atomic_fetch_add_explicit(&p->gen, 1, memory_order_release);
        for (int i = 0; i < p->n - 1; i++) {
            pthread_join(p->threads[i], NULL);
        }
        free(p->threads);
        free(p->wargs);
    }
    free(p);
}

int mb_pool_nthreads(const mb_pool * p) {
    return p ? p->n : 1;
}

void mb_pool_run(mb_pool * p, mb_work_fn fn, void * arg) {
    if (p == NULL || p->n <= 1) {
        fn(arg, 0);
        return;
    }
    p->fn = fn;
    p->arg = arg;
    atomic_store_explicit(&p->done, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&p->gen, 1, memory_order_release);
    fn(arg, 0);
    uint64_t spins = 0;
    while (atomic_load_explicit(&p->done, memory_order_acquire) < p->n - 1) {
        if (++spins < 200000) {
            cpu_relax();
        } else {
            sched_yield();
        }
    }
}

/* ------------------------------------------------------------------ */
/* Streaming read bandwidth probe                                      */
/* ------------------------------------------------------------------ */

static volatile double g_bw_sink = 0.0;

typedef struct {
    const float * buf;
    size_t nfloats;
    double * partial;
    int nthreads;
} bw_arg2;

static void bw_work2(void * vp, int tid) {
    bw_arg2 * a = (bw_arg2 *)vp;
    const size_t n = a->nfloats;
    size_t start = (size_t)((uint64_t)n * (uint64_t)tid / (uint64_t)a->nthreads);
    size_t end = (size_t)((uint64_t)n * (uint64_t)(tid + 1) / (uint64_t)a->nthreads);
    const float * b = a->buf;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    size_t i = start;
    for (; i + 3 < end; i += 4) {
        s0 += b[i];
        s1 += b[i + 1];
        s2 += b[i + 2];
        s3 += b[i + 3];
    }
    for (; i < end; i++) s0 += b[i];
    a->partial[tid] = (double)s0 + (double)s1 + (double)s2 + (double)s3;
}

int mb_bw_probe(mb_pool * pool, size_t bytes, int reps, mb_bw_probe_result * out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (bytes < 4096 || reps < 1) return -1;
    size_t nfloats = bytes / sizeof(float);
    float * buf = (float *)malloc(nfloats * sizeof(float));
    if (!buf) return -1;
    for (size_t i = 0; i < nfloats; i++) {
        buf[i] = 0.5f + (float)(i & 7) * 0.125f;
    }
    int nt = mb_pool_nthreads(pool);
    double * partial = (double *)calloc((size_t)nt, sizeof(double));
    if (!partial) {
        free(buf);
        return -1;
    }
    bw_arg2 arg = { buf, nfloats, partial, nt };
    double best_ms = 0.0, sum_gbps = 0.0, best_gbps = 0.0;
    for (int r = 0; r < reps; r++) {
        double t0 = mb_now_ms();
        mb_pool_run(pool, bw_work2, &arg);
        double t1 = mb_now_ms();
        double sum = 0.0;
        for (int i = 0; i < nt; i++) sum += partial[i];
        g_bw_sink += sum;
        double ms = t1 - t0;
        if (ms < 1e-6) ms = 1e-6;
        double gbps = (double)nfloats * sizeof(float) / (ms * 1e6);
        sum_gbps += gbps;
        if (gbps > best_gbps) {
            best_gbps = gbps;
            best_ms = ms;
        }
    }
    out->bytes = (double)nfloats * (double)sizeof(float);
    out->gbps = best_gbps;
    out->mean_gbps = sum_gbps / (double)reps;
    out->best_ms = best_ms;
    out->reps = reps;
    free(partial);
    free(buf);
    return 0;
}

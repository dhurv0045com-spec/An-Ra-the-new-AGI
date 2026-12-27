/* Xavier 15 — Aligned arena, xoshiro128++ RNG, FNV-1a64, and persistent thread pool (C17). */
#if !defined(_WIN32)
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#endif
#include "x15_types.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <pthread.h>
#include <time.h>
#include <unistd.h>
#endif

#ifndef X15_PI
#define X15_PI 3.14159265358979323846
#endif

const char* x15_status_str(X15Status st) {
    switch (st) {
        case X15_OK: return "OK";
        case X15_ERR_NULL: return "NULL_PTR";
        case X15_ERR_OOM: return "OOM";
        case X15_ERR_SHAPE: return "BAD_SHAPE";
        case X15_ERR_BOUNDS: return "OUT_OF_BOUNDS";
        case X15_ERR_IO: return "IO_ERROR";
        case X15_ERR_MAGIC: return "BAD_MAGIC";
        case X15_ERR_CORRUPT: return "CORRUPT_CHECKSUM";
        case X15_ERR_NAN: return "NON_FINITE";
        case X15_ERR_CUDA: return "CUDA_ERROR";
        default: return "UNKNOWN";
    }
}

const char* x15_backend_name(X15Backend bk) {
    return (bk == X15_BACKEND_SCALAR_REF) ? "c17_scalar_ref" : "c17_avx2_fma";
}

double x15_now_ms(void) {
#if defined(_WIN32)
    static LARGE_INTEGER freq;
    static int init = 0;
    if (!init) { QueryPerformanceFrequency(&freq); init = 1; }
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

void* x15_aligned_alloc(size_t bytes, size_t alignment) {
    if (bytes == 0) bytes = 1;
    if (alignment < sizeof(void*)) alignment = sizeof(void*);
#if defined(_WIN32)
    return _aligned_malloc(bytes, alignment);
#else
    void* ptr = NULL;
    if (posix_memalign(&ptr, alignment, bytes) != 0) return NULL;
    return ptr;
#endif
}

void x15_aligned_free(void* ptr) {
    if (!ptr) return;
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

uint64_t x15_fnv1a64(const void* data, size_t nbytes, uint64_t seed) {
    const uint8_t* p = (const uint8_t*)data;
    uint64_t h = (seed == 0) ? 14695981039346656037ULL : seed;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t x15_hash_f32(const float* data, size_t count) {
    if (!data || count == 0) return 0;
    return x15_fnv1a64(data, count * sizeof(float), 14695981039346656037ULL);
}

int x15_all_finite_f32(const float* data, size_t count) {
    if (!data) return 0;
    for (size_t i = 0; i < count; ++i) {
        if (!isfinite(data[i])) return 0;
    }
    return 1;
}

/* Bump arena */
X15Status x15_arena_init(X15Arena* a, size_t capacity) {
    if (!a) return X15_ERR_NULL;
    memset(a, 0, sizeof(*a));
    if (capacity == 0) return X15_OK;
    a->base = (uint8_t*)x15_aligned_alloc(capacity, X15_ALIGN);
    if (!a->base) return X15_ERR_OOM;
    a->capacity = capacity;
    return X15_OK;
}

void x15_arena_free(X15Arena* a) {
    if (!a) return;
    x15_aligned_free(a->base);
    memset(a, 0, sizeof(*a));
}

void x15_arena_reset(X15Arena* a) { if (a) a->offset = 0; }
size_t x15_arena_mark(const X15Arena* a) { return a ? a->offset : 0; }
void x15_arena_rewind(X15Arena* a, size_t mark) { if (a && mark <= a->offset) a->offset = mark; }

void* x15_arena_alloc(X15Arena* a, size_t bytes, size_t alignment) {
    if (!a || !a->base) return NULL;
    if (alignment == 0) alignment = X15_ALIGN;
    size_t mask = alignment - 1u;
    size_t cur = (a->offset + mask) & ~mask;
    if (cur > a->capacity || bytes > a->capacity - cur) return NULL;
    void* ptr = a->base + cur;
    a->offset = cur + bytes;
    if (a->offset > a->peak) a->peak = a->offset;
    a->alloc_count++;
    return ptr;
}

float* x15_arena_alloc_f32(X15Arena* a, size_t count) {
    if (count > (SIZE_MAX / sizeof(float))) return NULL;
    return (float*)x15_arena_alloc(a, count * sizeof(float), X15_ALIGN);
}

int32_t* x15_arena_alloc_i32(X15Arena* a, size_t count) {
    if (count > (SIZE_MAX / sizeof(int32_t))) return NULL;
    return (int32_t*)x15_arena_alloc(a, count * sizeof(int32_t), X15_ALIGN);
}

/* xoshiro128++ / xoroshiro128++ RNG */
static uint64_t splitmix64(uint64_t* x) {
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

void x15_rng_seed(X15Rng* r, uint64_t seed) {
    uint64_t x = seed ^ 0xD1B54A32D192ED03ULL;
    r->s[0] = splitmix64(&x);
    r->s[1] = splitmix64(&x);
    if (r->s[0] == 0 && r->s[1] == 0) r->s[0] = 1;
    r->has_spare = 0;
    r->spare = 0.0;
}

uint64_t x15_rng_u64(X15Rng* r) {
    uint64_t s0 = r->s[0], s1 = r->s[1];
    uint64_t res = rotl64(s0 + s1, 17) + s0;
    s1 ^= s0;
    r->s[0] = rotl64(s0, 49) ^ s1 ^ (s1 << 21);
    r->s[1] = rotl64(s1, 28);
    return res;
}

double x15_rng_uniform01(X15Rng* r) {
    return (double)(x15_rng_u64(r) >> 11) * (1.0 / 9007199254740992.0);
}

float x15_rng_uniform_f32(X15Rng* r, float lo, float hi) {
    return lo + (float)x15_rng_uniform01(r) * (hi - lo);
}

double x15_rng_normal01(X15Rng* r) {
    if (r->has_spare) { r->has_spare = 0; return r->spare; }
    double u1 = x15_rng_uniform01(r);
    double u2 = x15_rng_uniform01(r);
    if (u1 < 1e-12) u1 = 1e-12;
    double mag = sqrt(-2.0 * log(u1));
    r->spare = mag * sin(2.0 * X15_PI * u2);
    r->has_spare = 1;
    return mag * cos(2.0 * X15_PI * u2);
}

size_t x15_rng_index(X15Rng* r, size_t n) {
    return (n == 0) ? 0 : (size_t)(x15_rng_u64(r) % (uint64_t)n);
}

/* Persistent bounded thread pool */
#define X15_MAX_POOL_THREADS 16u

struct X15ThreadPool {
    size_t num_threads;
    size_t spawned;
    int shutdown;
    uint64_t job_epoch;
    X15WorkFn cur_fn;
    void* cur_ctx;
    size_t cur_n;
    size_t cur_grain;
    size_t next_idx;
    size_t active_done;
#if defined(_WIN32)
    CRITICAL_SECTION lock;
    CONDITION_VARIABLE cv_work;
    CONDITION_VARIABLE cv_done;
    HANDLE threads[X15_MAX_POOL_THREADS];
#else
    pthread_mutex_t lock;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    pthread_t threads[X15_MAX_POOL_THREADS];
#endif
};

typedef struct X15WorkerArg {
    X15ThreadPool* pool;
    size_t wid;
} X15WorkerArg;

static X15WorkerArg g_x15_wargs[X15_MAX_POOL_THREADS];

static size_t detect_hw_threads(void) {
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return (si.dwNumberOfProcessors > 0) ? (size_t)si.dwNumberOfProcessors : 1u;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return (n > 0) ? (size_t)n : 1u;
#endif
}

static void pool_run_chunks(X15ThreadPool* p, size_t wid) {
    for (;;) {
        size_t s = 0, e = 0;
#if defined(_WIN32)
        EnterCriticalSection(&p->lock);
        if (p->next_idx < p->cur_n) {
            s = p->next_idx;
            e = s + p->cur_grain;
            if (e > p->cur_n) e = p->cur_n;
            p->next_idx = e;
        }
        X15WorkFn fn = p->cur_fn;
        void* ctx = p->cur_ctx;
        LeaveCriticalSection(&p->lock);
#else
        pthread_mutex_lock(&p->lock);
        if (p->next_idx < p->cur_n) {
            s = p->next_idx;
            e = s + p->cur_grain;
            if (e > p->cur_n) e = p->cur_n;
            p->next_idx = e;
        }
        X15WorkFn fn = p->cur_fn;
        void* ctx = p->cur_ctx;
        pthread_mutex_unlock(&p->lock);
#endif
        if (s >= e) break;
        fn(ctx, s, e, wid);
    }
}

#if defined(_WIN32)
static DWORD WINAPI x15_worker_main(LPVOID arg) {
    X15WorkerArg* wa = (X15WorkerArg*)arg;
    X15ThreadPool* p = wa->pool;
    uint64_t seen = 0;
    for (;;) {
        EnterCriticalSection(&p->lock);
        while (!p->shutdown && p->job_epoch == seen) {
            SleepConditionVariableCS(&p->cv_work, &p->lock, INFINITE);
        }
        if (p->shutdown) { LeaveCriticalSection(&p->lock); break; }
        seen = p->job_epoch;
        LeaveCriticalSection(&p->lock);
        pool_run_chunks(p, wa->wid);
        EnterCriticalSection(&p->lock);
        p->active_done++;
        if (p->active_done == p->spawned) WakeConditionVariable(&p->cv_done);
        LeaveCriticalSection(&p->lock);
    }
    return 0;
}
#else
static void* x15_worker_main(void* arg) {
    X15WorkerArg* wa = (X15WorkerArg*)arg;
    X15ThreadPool* p = wa->pool;
    uint64_t seen = 0;
    for (;;) {
        pthread_mutex_lock(&p->lock);
        while (!p->shutdown && p->job_epoch == seen) {
            pthread_cond_wait(&p->cv_work, &p->lock);
        }
        if (p->shutdown) { pthread_mutex_unlock(&p->lock); break; }
        seen = p->job_epoch;
        pthread_mutex_unlock(&p->lock);
        pool_run_chunks(p, wa->wid);
        pthread_mutex_lock(&p->lock);
        p->active_done++;
        if (p->active_done == p->spawned) pthread_cond_signal(&p->cv_done);
        pthread_mutex_unlock(&p->lock);
    }
    return NULL;
}
#endif

X15ThreadPool* x15_pool_create(size_t num_threads) {
    if (num_threads == 0) {
        size_t hw = detect_hw_threads();
        num_threads = (hw > 8u) ? 8u : hw;
    }
    if (num_threads > X15_MAX_POOL_THREADS) num_threads = X15_MAX_POOL_THREADS;
    if (num_threads < 1u) num_threads = 1u;
    X15ThreadPool* p = (X15ThreadPool*)calloc(1, sizeof(X15ThreadPool));
    if (!p) return NULL;
    p->num_threads = num_threads;
    p->spawned = num_threads - 1u;
#if defined(_WIN32)
    InitializeCriticalSection(&p->lock);
    InitializeConditionVariable(&p->cv_work);
    InitializeConditionVariable(&p->cv_done);
    for (size_t i = 0; i < p->spawned; ++i) {
        g_x15_wargs[i].pool = p;
        g_x15_wargs[i].wid = i + 1u;
        p->threads[i] = CreateThread(NULL, 0, x15_worker_main, &g_x15_wargs[i], 0, NULL);
    }
#else
    pthread_mutex_init(&p->lock, NULL);
    pthread_cond_init(&p->cv_work, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    for (size_t i = 0; i < p->spawned; ++i) {
        g_x15_wargs[i].pool = p;
        g_x15_wargs[i].wid = i + 1u;
        pthread_create(&p->threads[i], NULL, x15_worker_main, &g_x15_wargs[i]);
    }
#endif
    return p;
}

void x15_pool_destroy(X15ThreadPool* p) {
    if (!p) return;
#if defined(_WIN32)
    if (p->spawned > 0) {
        EnterCriticalSection(&p->lock);
        p->shutdown = 1;
        WakeAllConditionVariable(&p->cv_work);
        LeaveCriticalSection(&p->lock);
        WaitForMultipleObjects((DWORD)p->spawned, p->threads, TRUE, INFINITE);
        for (size_t i = 0; i < p->spawned; ++i) {
            if (p->threads[i]) CloseHandle(p->threads[i]);
        }
    }
    DeleteCriticalSection(&p->lock);
#else
    if (p->spawned > 0) {
        pthread_mutex_lock(&p->lock);
        p->shutdown = 1;
        pthread_cond_broadcast(&p->cv_work);
        pthread_mutex_unlock(&p->lock);
        for (size_t i = 0; i < p->spawned; ++i) pthread_join(p->threads[i], NULL);
    }
    pthread_cond_destroy(&p->cv_done);
    pthread_cond_destroy(&p->cv_work);
    pthread_mutex_destroy(&p->lock);
#endif
    free(p);
}

size_t x15_pool_size(const X15ThreadPool* p) { return p ? p->num_threads : 1u; }

void x15_pool_parallel_for(X15ThreadPool* p, size_t n_items, size_t grain, X15WorkFn fn, void* ctx) {
    if (n_items == 0 || !fn) return;
    if (!p || p->spawned == 0 || n_items <= grain) { fn(ctx, 0, n_items, 0); return; }
    if (grain == 0) {
        grain = (n_items + p->num_threads - 1u) / p->num_threads;
        if (grain == 0) grain = 1u;
    }
#if defined(_WIN32)
    EnterCriticalSection(&p->lock);
    p->cur_fn = fn; p->cur_ctx = ctx; p->cur_n = n_items; p->cur_grain = grain;
    p->next_idx = 0; p->active_done = 0; p->job_epoch++;
    WakeAllConditionVariable(&p->cv_work);
    LeaveCriticalSection(&p->lock);
    pool_run_chunks(p, 0);
    EnterCriticalSection(&p->lock);
    while (p->active_done < p->spawned) SleepConditionVariableCS(&p->cv_done, &p->lock, INFINITE);
    LeaveCriticalSection(&p->lock);
#else
    pthread_mutex_lock(&p->lock);
    p->cur_fn = fn; p->cur_ctx = ctx; p->cur_n = n_items; p->cur_grain = grain;
    p->next_idx = 0; p->active_done = 0; p->job_epoch++;
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->lock);
    pool_run_chunks(p, 0);
    pthread_mutex_lock(&p->lock);
    while (p->active_done < p->spawned) pthread_cond_wait(&p->cv_done, &p->lock);
    pthread_mutex_unlock(&p->lock);
#endif
}

void x15_profile_reset(X15Profile* p) { if (p) memset(p, 0, sizeof(*p)); }

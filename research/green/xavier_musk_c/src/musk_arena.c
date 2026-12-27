/* Xavier Musk — Arena, RNG, checksum, timer & persistent bounded thread pool (C17). */
#define _POSIX_C_SOURCE 200809L
#include "musk_types.h"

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

#ifndef MUSK_PI
#define MUSK_PI 3.14159265358979323846
#endif

const char* musk_status_str(MuskStatus st) {
    switch (st) {
        case MUSK_OK: return "OK";
        case MUSK_ERR_NULL: return "ERR_NULL";
        case MUSK_ERR_SHAPE: return "ERR_SHAPE";
        case MUSK_ERR_OOM: return "ERR_OOM";
        case MUSK_ERR_NAN: return "ERR_NAN";
        case MUSK_ERR_IO: return "ERR_IO";
        case MUSK_ERR_MAGIC: return "ERR_MAGIC";
        case MUSK_ERR_CORRUPT: return "ERR_CORRUPT";
        case MUSK_ERR_CUDA: return "ERR_CUDA";
        case MUSK_ERR_UNSUPPORTED: return "ERR_UNSUPPORTED";
        case MUSK_ERR_BOUNDS: return "ERR_BOUNDS";
        default: return "ERR_UNKNOWN";
    }
}

const char* musk_backend_name(MuskBackend bk) {
    switch (bk) {
        case MUSK_BACKEND_SCALAR_REF: return "c17_scalar_ref";
        case MUSK_BACKEND_CPU_AVX2:
#if defined(__AVX2__) && defined(__FMA__)
            return "c17_avx2_fma";
#elif defined(__AVX2__)
            return "c17_avx2";
#else
            return "c17_scalar_fallback";
#endif
        case MUSK_BACKEND_CUDA: return "c17_cuda_cublas_nvrtc";
        default: return "unknown";
    }
}

double musk_now_ms(void) {
#if defined(_WIN32)
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER now;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

void* musk_aligned_alloc(size_t bytes, size_t alignment) {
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

void musk_aligned_free(void* ptr) {
    if (!ptr) return;
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

uint64_t musk_fnv1a64(const void* data, size_t nbytes, uint64_t seed) {
    const uint8_t* p = (const uint8_t*)data;
    uint64_t h = (seed == 0) ? 14695981039346656037ULL : seed;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t musk_hash_f32(const float* data, size_t count) {
    if (!data || count == 0) return 0;
    return musk_fnv1a64(data, count * sizeof(float), 14695981039346656037ULL);
}

/* ---------------------------------------------------------------------------
 * 64-byte aligned bump arena
 * ------------------------------------------------------------------------- */
MuskStatus musk_arena_init(MuskArena* a, size_t capacity) {
    if (!a) return MUSK_ERR_NULL;
    memset(a, 0, sizeof(*a));
    if (capacity == 0) return MUSK_OK;
    a->base = (uint8_t*)musk_aligned_alloc(capacity, MUSK_ALIGN);
    if (!a->base) return MUSK_ERR_OOM;
    a->capacity = capacity;
    return MUSK_OK;
}

void musk_arena_free(MuskArena* a) {
    if (!a) return;
    musk_aligned_free(a->base);
    memset(a, 0, sizeof(*a));
}

void musk_arena_reset(MuskArena* a) {
    if (!a) return;
    a->offset = 0;
}

size_t musk_arena_mark(const MuskArena* a) {
    return a ? a->offset : 0;
}

void musk_arena_rewind(MuskArena* a, size_t mark) {
    if (!a) return;
    if (mark <= a->offset) a->offset = mark;
}

void* musk_arena_alloc(MuskArena* a, size_t bytes, size_t alignment) {
    if (!a || !a->base) return NULL;
    if (alignment == 0) alignment = MUSK_ALIGN;
    size_t mask = alignment - 1u;
    size_t cur = (a->offset + mask) & ~mask;
    if (cur > a->capacity || bytes > a->capacity - cur) return NULL;
    void* ptr = a->base + cur;
    a->offset = cur + bytes;
    if (a->offset > a->peak) a->peak = a->offset;
    a->alloc_count++;
    return ptr;
}

float* musk_arena_alloc_f32(MuskArena* a, size_t count) {
    if (count > (SIZE_MAX / sizeof(float))) return NULL;
    float* p = (float*)musk_arena_alloc(a, count * sizeof(float), MUSK_ALIGN);
    return p;
}

double* musk_arena_alloc_f64(MuskArena* a, size_t count) {
    if (count > (SIZE_MAX / sizeof(double))) return NULL;
    return (double*)musk_arena_alloc(a, count * sizeof(double), MUSK_ALIGN);
}

int32_t* musk_arena_alloc_i32(MuskArena* a, size_t count) {
    if (count > (SIZE_MAX / sizeof(int32_t))) return NULL;
    return (int32_t*)musk_arena_alloc(a, count * sizeof(int32_t), MUSK_ALIGN);
}

/* ---------------------------------------------------------------------------
 * Checked tensor views & finiteness
 * ------------------------------------------------------------------------- */
MuskStatus musk_tensor_view2(MuskTensorF* t, float* data, size_t r, size_t c) {
    if (!t || (!data && r * c > 0)) return MUSK_ERR_NULL;
    if (c > 0 && r > SIZE_MAX / c) return MUSK_ERR_SHAPE;
    memset(t, 0, sizeof(*t));
    t->data = data;
    t->ndim = 2;
    t->dims[0] = r;
    t->dims[1] = c;
    t->strides[0] = c;
    t->strides[1] = 1;
    t->numel = r * c;
    return MUSK_OK;
}

MuskStatus musk_tensor_view3(MuskTensorF* t, float* data, size_t d0, size_t d1, size_t d2) {
    if (!t || (!data && d0 * d1 * d2 > 0)) return MUSK_ERR_NULL;
    if (d2 > 0 && d1 > SIZE_MAX / d2) return MUSK_ERR_SHAPE;
    size_t d12 = d1 * d2;
    if (d12 > 0 && d0 > SIZE_MAX / d12) return MUSK_ERR_SHAPE;
    memset(t, 0, sizeof(*t));
    t->data = data;
    t->ndim = 3;
    t->dims[0] = d0;
    t->dims[1] = d1;
    t->dims[2] = d2;
    t->strides[0] = d12;
    t->strides[1] = d2;
    t->strides[2] = 1;
    t->numel = d0 * d12;
    return MUSK_OK;
}

int musk_all_finite_f32(const float* x, size_t n) {
    if (!x && n > 0) return 0;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(x[i])) return 0;
    }
    return 1;
}

int musk_all_finite_f64(const double* x, size_t n) {
    if (!x && n > 0) return 0;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(x[i])) return 0;
    }
    return 1;
}

/* ---------------------------------------------------------------------------
 * Xoroshiro128++ + Box-Muller RNG
 * ------------------------------------------------------------------------- */
static uint64_t splitmix64(uint64_t* x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

void musk_rng_seed(MuskRng* r, uint64_t seed) {
    uint64_t sm = seed;
    r->s[0] = splitmix64(&sm);
    r->s[1] = splitmix64(&sm);
    if (r->s[0] == 0 && r->s[1] == 0) r->s[0] = 1;
    r->has_spare = 0;
    r->spare = 0.0;
}

uint64_t musk_rng_u64(MuskRng* r) {
    const uint64_t s0 = r->s[0];
    uint64_t s1 = r->s[1];
    const uint64_t result = rotl64(s0 + s1, 17) + s0;
    s1 ^= s0;
    r->s[0] = rotl64(s0, 49) ^ s1 ^ (s1 << 21);
    r->s[1] = rotl64(s1, 28);
    return result;
}

double musk_rng_uniform01(MuskRng* r) {
    return (double)(musk_rng_u64(r) >> 11) * (1.0 / 9007199254740992.0);
}

float musk_rng_uniform_f32(MuskRng* r, float lo, float hi) {
    return lo + (hi - lo) * (float)musk_rng_uniform01(r);
}

double musk_rng_normal01(MuskRng* r) {
    if (r->has_spare) {
        r->has_spare = 0;
        return r->spare;
    }
    double u1 = musk_rng_uniform01(r);
    if (u1 < 1e-15) u1 = 1e-15;
    double u2 = musk_rng_uniform01(r);
    double mag = sqrt(-2.0 * log(u1));
    double ang = 2.0 * MUSK_PI * u2;
    r->spare = mag * sin(ang);
    r->has_spare = 1;
    return mag * cos(ang);
}

size_t musk_rng_index(MuskRng* r, size_t n) {
    if (n == 0) return 0;
    return (size_t)(musk_rng_u64(r) % (uint64_t)n);
}

void musk_rng_shuffle(MuskRng* r, size_t* idx, size_t n) {
    for (size_t i = n; i > 1; --i) {
        size_t j = musk_rng_index(r, i);
        size_t tmp = idx[i - 1];
        idx[i - 1] = idx[j];
        idx[j] = tmp;
    }
}

/* ---------------------------------------------------------------------------
 * Persistent bounded thread pool (Win32 / POSIX)
 * ------------------------------------------------------------------------- */
struct MuskThreadPool {
    size_t num_threads; /* total workers including caller (worker 0) */
    size_t spawned;
    int shutdown;
    uint64_t job_epoch;
    MuskWorkFn cur_fn;
    void* cur_ctx;
    size_t cur_n;
    size_t cur_grain;
    size_t next_idx;
    size_t active_done;
#if defined(_WIN32)
    CRITICAL_SECTION lock;
    CONDITION_VARIABLE cv_work;
    CONDITION_VARIABLE cv_done;
    HANDLE* threads;
#else
    pthread_mutex_t lock;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    pthread_t* threads;
#endif
};

typedef struct MuskWorkerArg {
    MuskThreadPool* pool;
    size_t worker_id;
} MuskWorkerArg;

static MuskWorkerArg g_worker_args[64];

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

static void pool_run_chunks(MuskThreadPool* p, size_t worker_id) {
    for (;;) {
        size_t s = 0, e = 0;
#if defined(_WIN32)
        EnterCriticalSection(&p->lock);
#else
        pthread_mutex_lock(&p->lock);
#endif
        if (p->next_idx < p->cur_n) {
            s = p->next_idx;
            e = s + p->cur_grain;
            if (e > p->cur_n) e = p->cur_n;
            p->next_idx = e;
        }
#if defined(_WIN32)
        LeaveCriticalSection(&p->lock);
#else
        pthread_mutex_unlock(&p->lock);
#endif
        if (s >= e) break;
        p->cur_fn(p->cur_ctx, s, e, worker_id);
    }
}

#if defined(_WIN32)
static DWORD WINAPI pool_worker_main(LPVOID arg) {
    MuskWorkerArg* wa = (MuskWorkerArg*)arg;
    MuskThreadPool* p = wa->pool;
    size_t wid = wa->worker_id;
    uint64_t seen = 0;
    for (;;) {
        EnterCriticalSection(&p->lock);
        while (!p->shutdown && p->job_epoch == seen) {
            SleepConditionVariableCS(&p->cv_work, &p->lock, INFINITE);
        }
        if (p->shutdown) {
            LeaveCriticalSection(&p->lock);
            break;
        }
        seen = p->job_epoch;
        LeaveCriticalSection(&p->lock);

        pool_run_chunks(p, wid);

        EnterCriticalSection(&p->lock);
        p->active_done++;
        if (p->active_done >= p->spawned) {
            WakeConditionVariable(&p->cv_done);
        }
        LeaveCriticalSection(&p->lock);
    }
    return 0;
}
#else
static void* pool_worker_main(void* arg) {
    MuskWorkerArg* wa = (MuskWorkerArg*)arg;
    MuskThreadPool* p = wa->pool;
    size_t wid = wa->worker_id;
    uint64_t seen = 0;
    for (;;) {
        pthread_mutex_lock(&p->lock);
        while (!p->shutdown && p->job_epoch == seen) {
            pthread_cond_wait(&p->cv_work, &p->lock);
        }
        if (p->shutdown) {
            pthread_mutex_unlock(&p->lock);
            break;
        }
        seen = p->job_epoch;
        pthread_mutex_unlock(&p->lock);

        pool_run_chunks(p, wid);

        pthread_mutex_lock(&p->lock);
        p->active_done++;
        if (p->active_done >= p->spawned) {
            pthread_cond_signal(&p->cv_done);
        }
        pthread_mutex_unlock(&p->lock);
    }
    return NULL;
}
#endif

MuskThreadPool* musk_pool_create(size_t num_threads) {
    if (num_threads == 0) num_threads = detect_hw_threads();
    if (num_threads > 64) num_threads = 64;
    MuskThreadPool* p = (MuskThreadPool*)calloc(1, sizeof(MuskThreadPool));
    if (!p) return NULL;
    p->num_threads = num_threads;
    p->spawned = (num_threads > 1) ? (num_threads - 1) : 0;
#if defined(_WIN32)
    InitializeCriticalSection(&p->lock);
    InitializeConditionVariable(&p->cv_work);
    InitializeConditionVariable(&p->cv_done);
    if (p->spawned > 0) {
        p->threads = (HANDLE*)calloc(p->spawned, sizeof(HANDLE));
        if (!p->threads) {
            DeleteCriticalSection(&p->lock);
            free(p);
            return NULL;
        }
        for (size_t i = 0; i < p->spawned; ++i) {
            g_worker_args[i].pool = p;
            g_worker_args[i].worker_id = i + 1;
            p->threads[i] = CreateThread(NULL, 0, pool_worker_main, &g_worker_args[i], 0, NULL);
        }
    }
#else
    pthread_mutex_init(&p->lock, NULL);
    pthread_cond_init(&p->cv_work, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    if (p->spawned > 0) {
        p->threads = (pthread_t*)calloc(p->spawned, sizeof(pthread_t));
        if (!p->threads) {
            pthread_cond_destroy(&p->cv_done);
            pthread_cond_destroy(&p->cv_work);
            pthread_mutex_destroy(&p->lock);
            free(p);
            return NULL;
        }
        for (size_t i = 0; i < p->spawned; ++i) {
            g_worker_args[i].pool = p;
            g_worker_args[i].worker_id = i + 1;
            pthread_create(&p->threads[i], NULL, pool_worker_main, &g_worker_args[i]);
        }
    }
#endif
    return p;
}

void musk_pool_destroy(MuskThreadPool* p) {
    if (!p) return;
#if defined(_WIN32)
    if (p->spawned > 0 && p->threads) {
        EnterCriticalSection(&p->lock);
        p->shutdown = 1;
        WakeAllConditionVariable(&p->cv_work);
        LeaveCriticalSection(&p->lock);
        WaitForMultipleObjects((DWORD)p->spawned, p->threads, TRUE, INFINITE);
        for (size_t i = 0; i < p->spawned; ++i) {
            if (p->threads[i]) CloseHandle(p->threads[i]);
        }
        free(p->threads);
    }
    DeleteCriticalSection(&p->lock);
#else
    if (p->spawned > 0 && p->threads) {
        pthread_mutex_lock(&p->lock);
        p->shutdown = 1;
        pthread_cond_broadcast(&p->cv_work);
        pthread_mutex_unlock(&p->lock);
        for (size_t i = 0; i < p->spawned; ++i) {
            pthread_join(p->threads[i], NULL);
        }
        free(p->threads);
    }
    pthread_cond_destroy(&p->cv_done);
    pthread_cond_destroy(&p->cv_work);
    pthread_mutex_destroy(&p->lock);
#endif
    free(p);
}

size_t musk_pool_size(const MuskThreadPool* p) {
    return p ? p->num_threads : 1u;
}

void musk_pool_parallel_for(MuskThreadPool* p, size_t n_items, size_t grain, MuskWorkFn fn, void* ctx) {
    if (n_items == 0 || !fn) return;
    if (!p || p->spawned == 0 || n_items <= grain) {
        fn(ctx, 0, n_items, 0);
        return;
    }
    if (grain == 0) {
        grain = (n_items + p->num_threads - 1) / p->num_threads;
        if (grain == 0) grain = 1;
    }
#if defined(_WIN32)
    EnterCriticalSection(&p->lock);
    p->cur_fn = fn;
    p->cur_ctx = ctx;
    p->cur_n = n_items;
    p->cur_grain = grain;
    p->next_idx = 0;
    p->active_done = 0;
    p->job_epoch++;
    WakeAllConditionVariable(&p->cv_work);
    LeaveCriticalSection(&p->lock);

    pool_run_chunks(p, 0);

    EnterCriticalSection(&p->lock);
    while (p->active_done < p->spawned) {
        SleepConditionVariableCS(&p->cv_done, &p->lock, INFINITE);
    }
    LeaveCriticalSection(&p->lock);
#else
    pthread_mutex_lock(&p->lock);
    p->cur_fn = fn;
    p->cur_ctx = ctx;
    p->cur_n = n_items;
    p->cur_grain = grain;
    p->next_idx = 0;
    p->active_done = 0;
    p->job_epoch++;
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->lock);

    pool_run_chunks(p, 0);

    pthread_mutex_lock(&p->lock);
    while (p->active_done < p->spawned) {
        pthread_cond_wait(&p->cv_done, &p->lock);
    }
    pthread_mutex_unlock(&p->lock);
#endif
}

void musk_profile_reset(MuskProfile* p) {
    if (p) memset(p, 0, sizeof(*p));
}

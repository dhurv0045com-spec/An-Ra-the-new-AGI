/* Xavier Musk — Pure C17 hardware-native tensor, arena, RNG & thread-pool types. */
#ifndef MUSK_TYPES_H
#define MUSK_TYPES_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MUSK_ALIGN 64u
#define MUSK_MAX_DIMS 4u

typedef enum MuskStatus {
    MUSK_OK = 0,
    MUSK_ERR_NULL = 1,
    MUSK_ERR_SHAPE = 2,
    MUSK_ERR_OOM = 3,
    MUSK_ERR_NAN = 4,
    MUSK_ERR_IO = 5,
    MUSK_ERR_MAGIC = 6,
    MUSK_ERR_CORRUPT = 7,
    MUSK_ERR_CUDA = 8,
    MUSK_ERR_UNSUPPORTED = 9,
    MUSK_ERR_BOUNDS = 10
} MuskStatus;

typedef enum MuskBackend {
    MUSK_BACKEND_SCALAR_REF = 0,
    MUSK_BACKEND_CPU_AVX2 = 1,
    MUSK_BACKEND_CUDA = 2
} MuskBackend;

const char* musk_status_str(MuskStatus st);
const char* musk_backend_name(MuskBackend bk);

/* Monotonic wall-clock time in milliseconds */
double musk_now_ms(void);

/* 64-byte aligned OS allocation helpers */
void* musk_aligned_alloc(size_t bytes, size_t alignment);
void musk_aligned_free(void* ptr);

/* FNV-1a 64-bit checksum for checkpoints & parity verification */
uint64_t musk_fnv1a64(const void* data, size_t nbytes, uint64_t seed);
uint64_t musk_hash_f32(const float* data, size_t count);

/* 64-byte aligned contiguous bump arena (zero malloc/free in hot paths) */
typedef struct MuskArena {
    uint8_t* base;
    size_t capacity;
    size_t offset;
    size_t peak;
    uint64_t alloc_count;
} MuskArena;

MuskStatus musk_arena_init(MuskArena* a, size_t capacity);
void musk_arena_free(MuskArena* a);
void musk_arena_reset(MuskArena* a);
size_t musk_arena_mark(const MuskArena* a);
void musk_arena_rewind(MuskArena* a, size_t mark);
void* musk_arena_alloc(MuskArena* a, size_t bytes, size_t alignment);
float* musk_arena_alloc_f32(MuskArena* a, size_t count);
double* musk_arena_alloc_f64(MuskArena* a, size_t count);
int32_t* musk_arena_alloc_i32(MuskArena* a, size_t count);

/* Checked contiguous row-major tensor view */
typedef struct MuskTensorF {
    float* data;
    size_t dims[MUSK_MAX_DIMS];
    size_t strides[MUSK_MAX_DIMS];
    size_t ndim;
    size_t numel;
} MuskTensorF;

MuskStatus musk_tensor_view2(MuskTensorF* t, float* data, size_t r, size_t c);
MuskStatus musk_tensor_view3(MuskTensorF* t, float* data, size_t d0, size_t d1, size_t d2);
int musk_all_finite_f32(const float* x, size_t n);
int musk_all_finite_f64(const double* x, size_t n);

/* Serializable deterministic PRNG: Xoroshiro128++ + Box-Muller */
typedef struct MuskRng {
    uint64_t s[2];
    int has_spare;
    double spare;
} MuskRng;

void musk_rng_seed(MuskRng* r, uint64_t seed);
uint64_t musk_rng_u64(MuskRng* r);
double musk_rng_uniform01(MuskRng* r);
float musk_rng_uniform_f32(MuskRng* r, float lo, float hi);
double musk_rng_normal01(MuskRng* r);
size_t musk_rng_index(MuskRng* r, size_t n);
void musk_rng_shuffle(MuskRng* r, size_t* idx, size_t n);

/* Persistent bounded thread pool (Win32 threads / POSIX pthreads) */
typedef void (*MuskWorkFn)(void* ctx, size_t idx_start, size_t idx_end, size_t worker_id);

typedef struct MuskThreadPool MuskThreadPool;

MuskThreadPool* musk_pool_create(size_t num_threads);
void musk_pool_destroy(MuskThreadPool* pool);
size_t musk_pool_size(const MuskThreadPool* pool);
void musk_pool_parallel_for(MuskThreadPool* pool, size_t n_items, size_t grain, MuskWorkFn fn, void* ctx);

/* Lightweight per-phase timing accumulator for hardware profiling */
typedef struct MuskProfile {
    double emb_ms;
    double norm_ms;
    double gemm_ms;
    double attn_ms;
    double deltakv_ms;
    double swiglu_ms;
    double loss_ms;
    double opt_ms;
    uint64_t steps;
} MuskProfile;

void musk_profile_reset(MuskProfile* p);

#ifdef __cplusplus
}
#endif

#endif /* MUSK_TYPES_H */

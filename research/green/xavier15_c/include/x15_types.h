/* Xavier 15 — Core portable C17 types, arena, RNG, thread pool, and profiling receipt. */
#ifndef X15_TYPES_H
#define X15_TYPES_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define X15_ALIGN 64u
#define X15_MAX_THOUGHT_STEPS 16u
#define X15_MAX_EXPERTS 16u
#define X15_MAX_KV_HEADS 16u

typedef enum X15Status {
    X15_OK = 0,
    X15_ERR_NULL = 1,
    X15_ERR_OOM = 2,
    X15_ERR_SHAPE = 3,
    X15_ERR_BOUNDS = 4,
    X15_ERR_IO = 5,
    X15_ERR_MAGIC = 6,
    X15_ERR_CORRUPT = 7,
    X15_ERR_NAN = 8,
    X15_ERR_CUDA = 9
} X15Status;

typedef enum X15Backend {
    X15_BACKEND_SCALAR_REF = 0,
    X15_BACKEND_CPU_AVX2 = 1
} X15Backend;

const char* x15_status_str(X15Status st);
const char* x15_backend_name(X15Backend bk);
double x15_now_ms(void);
void* x15_aligned_alloc(size_t bytes, size_t alignment);
void x15_aligned_free(void* ptr);
uint64_t x15_fnv1a64(const void* data, size_t nbytes, uint64_t seed);
uint64_t x15_hash_f32(const float* data, size_t count);
int x15_all_finite_f32(const float* data, size_t count);

/* 64-byte aligned bump arena (zero malloc/free inside hot paths) */
typedef struct X15Arena {
    uint8_t* base;
    size_t capacity;
    size_t offset;
    size_t peak;
    uint64_t alloc_count;
} X15Arena;

X15Status x15_arena_init(X15Arena* a, size_t capacity);
void x15_arena_free(X15Arena* a);
void x15_arena_reset(X15Arena* a);
size_t x15_arena_mark(const X15Arena* a);
void x15_arena_rewind(X15Arena* a, size_t mark);
void* x15_arena_alloc(X15Arena* a, size_t bytes, size_t alignment);
float* x15_arena_alloc_f32(X15Arena* a, size_t count);
int32_t* x15_arena_alloc_i32(X15Arena* a, size_t count);

/* Reproducible xoshiro128++ RNG (explicit serializable state for L10-RESUME) */
typedef struct X15Rng {
    uint64_t s[2];
    int32_t has_spare;
    double spare;
} X15Rng;

void x15_rng_seed(X15Rng* r, uint64_t seed);
uint64_t x15_rng_u64(X15Rng* r);
double x15_rng_uniform01(X15Rng* r);
float x15_rng_uniform_f32(X15Rng* r, float lo, float hi);
double x15_rng_normal01(X15Rng* r);
size_t x15_rng_index(X15Rng* r, size_t n);

/* Persistent bounded thread pool */
typedef struct X15ThreadPool X15ThreadPool;
typedef void (*X15WorkFn)(void* ctx, size_t start, size_t end, size_t worker_id);

X15ThreadPool* x15_pool_create(size_t num_threads);
void x15_pool_destroy(X15ThreadPool* pool);
size_t x15_pool_size(const X15ThreadPool* pool);
void x15_pool_parallel_for(X15ThreadPool* pool, size_t n_items, size_t grain, X15WorkFn fn, void* ctx);

/* Per-operator timing profile matching Palantiri L10 NativeProfileReceipt */
typedef struct X15Profile {
    double conv_ms;
    double norm_ms;
    double gemm_ms;
    double win_attn_ms;
    double mh_deltakv_ms;
    double moe_ms;
    double halt_ms;
    double loss_ms;
    double opt_ms;
    uint64_t steps;
} X15Profile;

void x15_profile_reset(X15Profile* p);

#ifdef __cplusplus
}
#endif

#endif /* X15_TYPES_H */

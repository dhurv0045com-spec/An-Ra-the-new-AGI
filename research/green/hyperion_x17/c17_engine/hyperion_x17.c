#if !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#if !defined(X17_STATIC) && !defined(X17_BUILDING_DLL)
#  define X17_BUILDING_DLL 1
#endif

#include "hyperion_x17.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) && defined(__FMA__)
#  include <immintrin.h>
#endif

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else
#  include <time.h>
#endif

_Static_assert(sizeof(x17_config_t) == 92, "x17_config_t must be 92 bytes");
_Static_assert(sizeof(x17_header_t) == 136, "x17_header_t must be 136 bytes");

/* ============================================================================
 * Utilities: timing, checksums (IEEE CRC-32 + FNV-1a64), activations, arena
 * ============================================================================ */

static double x17_now_ms(void) {
#if defined(_WIN32)
    LARGE_INTEGER freq, ctr;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&ctr);
    return (double)ctr.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

static uint32_t x17_crc32_update(uint32_t crc, const void* data, size_t n) {
    const uint8_t* p = (const uint8_t*)data;
    uint32_t c = ~crc;
    for (size_t i = 0; i < n; ++i) {
        c ^= (uint32_t)p[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = (uint32_t)(-(int32_t)(c & 1u));
            c = (c >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~c;
}

static uint64_t x17_fnv1a64_update(uint64_t seed, const void* data, size_t n) {
    uint64_t h = (seed == 0u) ? 14695981039346656037ULL : seed;
    const uint8_t* p = (const uint8_t*)data;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

static inline float sig_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static void set_err(char* buf, size_t cap, const char* msg) {
    if (buf && cap > 0u) {
        snprintf(buf, cap, "%s", msg);
    }
}

static size_t align32_up(size_t n) {
    return (n + 31u) & ~(size_t)31u;
}

typedef struct {
    void* raw_ptr;
    uint8_t* base;
    size_t capacity;
    size_t offset;
    size_t peak_used;
} x17_arena_t;

static int x17_arena_init(x17_arena_t* a, size_t cap_bytes) {
    memset(a, 0, sizeof(*a));
    size_t aligned_cap = align32_up(cap_bytes);
    if (aligned_cap > SIZE_MAX - 32u) return 0;
    void* raw = malloc(aligned_cap + 32u);
    if (!raw) return 0;
    uintptr_t p = ((uintptr_t)raw + 31u) & ~(uintptr_t)31u;
    a->raw_ptr = raw;
    a->base = (uint8_t*)p;
    a->capacity = aligned_cap;
    a->offset = 0u;
    a->peak_used = 0u;
    return 1;
}

static void x17_arena_destroy(x17_arena_t* a) {
    if (!a) return;
    free(a->raw_ptr);
    memset(a, 0, sizeof(*a));
}

static inline void x17_arena_reset(x17_arena_t* a) {
    a->offset = 0u;
}

static inline size_t x17_arena_mark(const x17_arena_t* a) {
    return a->offset;
}

static inline void x17_arena_restore(x17_arena_t* a, size_t mark) {
    a->offset = mark;
}

static inline void* x17_arena_alloc(x17_arena_t* a, size_t nbytes) {
    size_t aligned = align32_up(nbytes);
    if (aligned < nbytes || a->offset > a->capacity || aligned > a->capacity - a->offset) {
        return NULL;
    }
    void* ptr = a->base + a->offset;
    a->offset += aligned;
    if (a->offset > a->peak_used) {
        a->peak_used = a->offset;
    }
    return ptr;
}

/* ============================================================================
 * Model & State definitions
 * ============================================================================ */

struct X17Model {
    x17_config_t cfg;
    uint64_t n_params;
    void* data_raw;
    float* data;
    float* rope_cos; /* [max_seq, head_dim / 2] */
    float* rope_sin; /* [max_seq, head_dim / 2] */

    /* Stem */
    const float *byte_emb, *conv3_w, *conv3_b, *conv5_w, *conv5_b;
    /* Local block */
    const float *l_n1, *l_qn, *l_kn, *l_wq, *l_wk, *l_wv, *l_wo, *l_ind_scale;
    const float *l_n2, *l_wg, *l_wu, *l_wd;
    /* Global block */
    const float *g_n1, *g_qn, *g_kn, *g_wq, *g_wk, *g_wv, *g_wo, *g_ind_scale;
    const float *g_rela, *g_relb, *g_relo;
    const float *g_mkq, *g_mkk, *g_mkv, *g_mkg, *g_mkrw, *g_mkrb, *g_surp_scale, *g_mko;
    const float *g_n2, *g_wg, *g_wu, *g_wd;
    /* Reasoner block */
    const float *r_n1, *r_qn, *r_kn, *r_wq, *r_wk, *r_wv, *r_wo;
    const float *r_mkq, *r_mkk, *r_mkv, *r_mkg, *r_mkrw, *r_mkrb, *r_surp_scale, *r_mko;
    const float *r_hyp_init_proto, *r_hyp_init_lw;
    const float *r_hyp_obs_w, *r_hyp_cand_w, *r_hyp_cand_b;
    const float *r_hyp_pred_w, *r_hyp_pred_b, *r_hyp_evid_w;
    const float *r_hyp_gx_w, *r_hyp_gx_b, *r_hyp_gh_w;
    const float *r_hyp_out_w, *r_hyp_scalars;
    const float *r_film_hid_w, *r_film_hid_b;
    const float *r_film_in_w, *r_film_in_b;
    const float *r_film_out_w, *r_film_out_b;
    const float *r_n2, *r_cent, *r_wg, *r_wu, *r_wd;
    /* Heads */
    const float *step_emb, *step_film_emb, *halt_w, *halt_b, *verif_w, *verif_b, *halt_vw;
    const float *final_norm, *lm_w, *lm_b, *logit_scale;
    const float *conf_w, *conf_b, *voi_w, *voi_b, *obs0, *obs2;
};

struct x17_state_s {
    const X17Model* model;
    int32_t pos;
    int32_t max_seq_cap;
    int32_t max_k_cap;
    int32_t force_scalar;

    /* Single contiguous 32-byte aligned slab for all persistent state buffers */
    void* slab_raw;
    size_t slab_bytes;

    /* Persistent streaming buffers (pointers into slab) */
    int32_t* tok_hist;        /* [max_seq_cap] clamped token history for causal induction bias */
    float* conv_ring;         /* [5, D] */
    float* loc_k_ring;        /* [window, D_akv] */
    float* loc_v_ring;        /* [window, D_akv] */
    float* glob_k_cache;      /* [max_seq_cap, D_akv] */
    float* glob_v_cache;      /* [max_seq_cap, D_akv] */
    float* reas_k_cache;      /* [max_k_cap, max_seq_cap, D_akv] or NULL if !REASONER_ATTN */
    float* reas_v_cache;      /* [max_k_cap, max_seq_cap, D_akv] or NULL if !REASONER_ATTN */
    uint8_t* reas_valid;      /* [max_k_cap, max_seq_cap] or NULL if !REASONER_ATTN */
    float* g_prev_n1;         /* [D] previous token n1 for global _causal_surprise */
    float* r_prev_n1;         /* [max_k_cap, D] previous token n1 for reasoner _causal_surprise */
    float* S_glob;            /* [Hkv, K, K] */
    float* S_reas;            /* [max_k_cap, Hkv, K, K] */
    float* hyp_H;             /* [M, d_hyp] */
    float* hyp_log_w;         /* [M] */
    float* pool_acc;          /* [max_k_cap, D] */
    int32_t* pool_cnt;        /* [max_k_cap] */
    float* step_sin_emb;      /* [max_k_cap, D] precomputed sinusoidal step embeddings */
    float* step_film_sin_emb; /* [max_k_cap, d_hyp] precomputed sinusoidal FiLM step embeddings */

    /* Reusable pre-allocated scratch arena (zero malloc/free in forward path) */
    x17_arena_t scratch;
};

/* ============================================================================
 * Error strings & AVX2 capability
 * ============================================================================ */

X17_API const char* x17_strerror(x17_status_t status) {
    switch (status) {
        case X17_OK:          return "OK";
        case X17_ERR_IO:      return "I/O error";
        case X17_ERR_MAGIC:   return "Invalid X17H magic";
        case X17_ERR_VERSION: return "Unsupported X17H format version";
        case X17_ERR_CRC:     return "Header or payload checksum mismatch";
        case X17_ERR_DIM:     return "Invalid model dimensions or sequence bounds";
        case X17_ERR_OOM:     return "Out of memory or scratch arena exhausted";
        case X17_ERR_ARG:     return "Invalid argument";
        default:              return "Unknown error";
    }
}

X17_API int32_t x17_has_avx2(void) {
#if defined(__AVX2__) && defined(__FMA__)
    return 1;
#else
    return 0;
#endif
}

/* ============================================================================
 * Separated Math Kernels: Scalar Reference + AVX2/FMA SIMD
 * ============================================================================ */

static inline float x17_dot_scalar(const float* a, const float* b, int32_t n) {
    double acc = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        acc += (double)a[i] * (double)b[i];
    }
    return (float)acc;
}

#if defined(__AVX2__) && defined(__FMA__)
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    __m128 sums = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

static inline float x17_dot_avx2(const float* a, const float* b, int32_t n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 va0 = _mm256_loadu_ps(a + i);
        __m256 vb0 = _mm256_loadu_ps(b + i);
        __m256 va1 = _mm256_loadu_ps(a + i + 8);
        __m256 vb1 = _mm256_loadu_ps(b + i + 8);
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
    }
    float acc = hsum256_ps(acc0);
    for (; i < n; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}
#endif

static inline float x17_dot(const float* a, const float* b, int32_t n, int32_t force_scalar) {
#if defined(__AVX2__) && defined(__FMA__)
    if (!force_scalar) {
        return x17_dot_avx2(a, b, n);
    }
#else
    (void)force_scalar;
#endif
    return x17_dot_scalar(a, b, n);
}

X17_API void x17_matvec_scalar(
    float* out,
    const float* W,
    const float* x,
    const float* bias,
    int32_t out_dim,
    int32_t in_dim
) {
    for (int32_t o = 0; o < out_dim; ++o) {
        const float* row = W + (size_t)o * (size_t)in_dim;
        double acc = 0.0;
        for (int32_t i = 0; i < in_dim; ++i) {
            acc += (double)row[i] * (double)x[i];
        }
        if (bias) acc += (double)bias[o];
        out[o] = (float)acc;
    }
}

X17_API void x17_matvec_avx2(
    float* out,
    const float* W,
    const float* x,
    const float* bias,
    int32_t out_dim,
    int32_t in_dim
) {
#if defined(__AVX2__) && defined(__FMA__)
    int32_t o = 0;
    const size_t stride = (size_t)in_dim;
    for (; o + 4 <= out_dim; o += 4) {
        const float* r0 = W + (size_t)(o + 0) * stride;
        const float* r1 = W + (size_t)(o + 1) * stride;
        const float* r2 = W + (size_t)(o + 2) * stride;
        const float* r3 = W + (size_t)(o + 3) * stride;

        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps();
        __m256 b1 = _mm256_setzero_ps();
        __m256 b2 = _mm256_setzero_ps();
        __m256 b3 = _mm256_setzero_ps();

        int32_t i = 0;
        for (; i + 16 <= in_dim; i += 16) {
            __m256 vx0 = _mm256_loadu_ps(x + i);
            __m256 vx1 = _mm256_loadu_ps(x + i + 8);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i), vx0, a0);
            b0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i + 8), vx1, b0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i), vx0, a1);
            b1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i + 8), vx1, b1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + i), vx0, a2);
            b2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + i + 8), vx1, b2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + i), vx0, a3);
            b3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + i + 8), vx1, b3);
        }
        a0 = _mm256_add_ps(a0, b0);
        a1 = _mm256_add_ps(a1, b1);
        a2 = _mm256_add_ps(a2, b2);
        a3 = _mm256_add_ps(a3, b3);

        for (; i + 8 <= in_dim; i += 8) {
            __m256 vx = _mm256_loadu_ps(x + i);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + i), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + i), vx, a3);
        }

        float s0 = hsum256_ps(a0) + (bias ? bias[o + 0] : 0.0f);
        float s1 = hsum256_ps(a1) + (bias ? bias[o + 1] : 0.0f);
        float s2 = hsum256_ps(a2) + (bias ? bias[o + 2] : 0.0f);
        float s3 = hsum256_ps(a3) + (bias ? bias[o + 3] : 0.0f);

        for (; i < in_dim; ++i) {
            float xi = x[i];
            s0 += r0[i] * xi;
            s1 += r1[i] * xi;
            s2 += r2[i] * xi;
            s3 += r3[i] * xi;
        }
        out[o + 0] = s0;
        out[o + 1] = s1;
        out[o + 2] = s2;
        out[o + 3] = s3;
    }
    for (; o < out_dim; ++o) {
        const float* row = W + (size_t)o * stride;
        out[o] = x17_dot_avx2(row, x, in_dim) + (bias ? bias[o] : 0.0f);
    }
#else
    x17_matvec_scalar(out, W, x, bias, out_dim, in_dim);
#endif
}

X17_API void x17_matvec(
    float* out,
    const float* W,
    const float* x,
    const float* bias,
    int32_t out_dim,
    int32_t in_dim,
    int32_t force_scalar
) {
#if defined(__AVX2__) && defined(__FMA__)
    if (!force_scalar) {
        x17_matvec_avx2(out, W, x, bias, out_dim, in_dim);
        return;
    }
#else
    (void)force_scalar;
#endif
    x17_matvec_scalar(out, W, x, bias, out_dim, in_dim);
}

X17_API void x17_rmsnorm(
    float* out,
    const float* x,
    const float* weight,
    int32_t dim,
    float eps
) {
    float ss = 0.0f;
    for (int32_t i = 0; i < dim; ++i) {
        ss += x[i] * x[i];
    }
    float ir = 1.0f / sqrtf(ss / (float)dim + eps);
    for (int32_t i = 0; i < dim; ++i) {
        out[i] = x[i] * ir * weight[i];
    }
}

X17_API void x17_rope_compute_tables(
    float* cos_tbl,
    float* sin_tbl,
    int32_t max_seq,
    int32_t head_dim,
    float theta
) {
    int32_t half = head_dim / 2;
    double base = (double)theta;
    for (int32_t t = 0; t < max_seq; ++t) {
        float* crow = cos_tbl + (size_t)t * (size_t)half;
        float* srow = sin_tbl + (size_t)t * (size_t)half;
        for (int32_t j = 0; j < half; ++j) {
            double inv = pow(base, -2.0 * (double)j / (double)head_dim);
            double ang = (double)t * inv;
            crow[j] = (float)cos(ang);
            srow[j] = (float)sin(ang);
        }
    }
}

X17_API void x17_rope(
    float* x,
    int32_t n_heads,
    int32_t head_dim,
    const float* cos_row,
    const float* sin_row
) {
    int32_t half = head_dim / 2;
    for (int32_t h = 0; h < n_heads; ++h) {
        float* v = x + (size_t)h * (size_t)head_dim;
        for (int32_t j = 0; j < half; ++j) {
            float c = cos_row[j];
            float s = sin_row[j];
            float a = v[2 * j];
            float b = v[2 * j + 1];
            v[2 * j]     = c * a - s * b;
            v[2 * j + 1] = s * a + c * b;
        }
    }
}

X17_API void x17_causal_conv(
    float* out,
    const float* x_seq,
    const float* weight,
    const float* bias,
    int32_t seq_len,
    int32_t d_model,
    int32_t kernel_size,
    int32_t groups
) {
    int32_t gi = d_model / groups;
    int32_t ch_per_g = d_model / groups;
    for (int32_t t = 0; t < seq_len; ++t) {
        float* ot = out + (size_t)t * (size_t)d_model;
        for (int32_t o = 0; o < d_model; ++o) {
            int32_t g = o / ch_per_g;
            int32_t c0 = g * gi;
            float acc = bias ? bias[o] : 0.0f;
            const float* wo = weight + (size_t)o * (size_t)kernel_size * (size_t)gi;
            for (int32_t tap = 0; tap < kernel_size; ++tap) {
                int32_t st = t - (kernel_size - 1 - tap);
                if (st >= 0) {
                    const float* xs = x_seq + (size_t)st * (size_t)d_model + (size_t)c0;
                    const float* wt = wo + (size_t)tap * (size_t)gi;
                    for (int32_t ic = 0; ic < gi; ++ic) {
                        acc += wt[ic] * xs[ic];
                    }
                }
            }
            ot[o] = acc;
        }
    }
}

static void x17_causal_conv_stem_step(
    float* out_h0,
    const float* conv_ring, /* [5, D] */
    int32_t pos,
    const float* cur_emb,   /* [D] */
    const float* conv3_w,
    const float* conv3_b,
    const float* conv5_w,
    const float* conv5_b,
    int32_t d_model,
    int32_t groups
) {
    int32_t gi = d_model / groups;
    int32_t ch_per_g = d_model / groups;
    for (int32_t o = 0; o < d_model; ++o) {
        int32_t g = o / ch_per_g;
        int32_t c0 = g * gi;
        float s3 = conv3_b[o];
        float s5 = conv5_b[o];
        const float* w3 = conv3_w + (size_t)o * 3u * (size_t)gi;
        const float* w5 = conv5_w + (size_t)o * 5u * (size_t)gi;
        for (int32_t tap = 0; tap < 3; ++tap) {
            int32_t st = pos - (2 - tap);
            if (st >= 0) {
                const float* es = conv_ring + (size_t)(st % 5) * (size_t)d_model + (size_t)c0;
                const float* wt = w3 + (size_t)tap * (size_t)gi;
                for (int32_t ic = 0; ic < gi; ++ic) s3 += wt[ic] * es[ic];
            }
        }
        for (int32_t tap = 0; tap < 5; ++tap) {
            int32_t st = pos - (4 - tap);
            if (st >= 0) {
                const float* es = conv_ring + (size_t)(st % 5) * (size_t)d_model + (size_t)c0;
                const float* wt = w5 + (size_t)tap * (size_t)gi;
                for (int32_t ic = 0; ic < gi; ++ic) s5 += wt[ic] * es[ic];
            }
        }
        out_h0[o] = cur_emb[o] + silu_f(s3 + s5);
    }
}

/* Exact O(1) Delta-State recurrence: S = lam * S + beta * (v - S @ k) @ k^T ; y = S @ q */
X17_API void x17_delta_step(
    float* S,
    float* out_y,
    const float* q_raw,
    const float* k_raw,
    const float* v,
    const float* g_raw,
    const float* r_raw,
    int32_t n_kv_heads,
    int32_t d_kv,
    int32_t use_trust_reset,
    float* scratch_qk
) {
    float stack_qk[256];
    float* q_buf = scratch_qk ? scratch_qk : stack_qk;
    float* k_buf = q_buf + d_kv;
    const size_t kk = (size_t)d_kv * (size_t)d_kv;

    for (int32_t h = 0; h < n_kv_heads; ++h) {
        const float* qr = q_raw + (size_t)h * (size_t)d_kv;
        const float* kr = k_raw + (size_t)h * (size_t)d_kv;
        const float* vh = v     + (size_t)h * (size_t)d_kv;
        float* yh       = out_y + (size_t)h * (size_t)d_kv;

        float qn = 0.0f;
        float kn = 0.0f;
        for (int32_t j = 0; j < d_kv; ++j) {
            qn += qr[j] * qr[j];
            kn += kr[j] * kr[j];
        }
        qn = 1.0f / sqrtf(qn + 1e-6f);
        kn = 1.0f / sqrtf(kn + 1e-6f);
        for (int32_t j = 0; j < d_kv; ++j) {
            q_buf[j] = qr[j] * qn;
            k_buf[j] = kr[j] * kn;
        }

        float lam = 0.5f + 0.49f * sig_f(g_raw[2 * h]);
        if (use_trust_reset && r_raw) {
            lam *= sig_f(r_raw[h]);
        }
        float beta = sig_f(g_raw[2 * h + 1]);

        float* Sh = S + (size_t)h * kk;
        for (int32_t i = 0; i < d_kv; ++i) {
            float* row = Sh + (size_t)i * (size_t)d_kv;
            float pred = 0.0f;
            for (int32_t j = 0; j < d_kv; ++j) {
                row[j] *= lam;
                pred += row[j] * k_buf[j];
            }
            float err = beta * (vh[i] - pred);
            for (int32_t j = 0; j < d_kv; ++j) {
                row[j] += err * k_buf[j];
            }
        }
        for (int32_t i = 0; i < d_kv; ++i) {
            const float* row = Sh + (size_t)i * (size_t)d_kv;
            float acc = 0.0f;
            for (int32_t j = 0; j < d_kv; ++j) {
                acc += row[j] * q_buf[j];
            }
            yh[i] = acc;
        }
    }
}

static void x17_softmax_f32(float* out, const float* in, int32_t n) {
    float mx = -FLT_MAX;
    for (int32_t i = 0; i < n; ++i) {
        if (in[i] > mx) mx = in[i];
    }
    float s = 0.0f;
    for (int32_t i = 0; i < n; ++i) {
        float e = expf(in[i] - mx);
        out[i] = e;
        s += e;
    }
    float inv_s = 1.0f / (s > 1e-30f ? s : 1e-30f);
    for (int32_t i = 0; i < n; ++i) out[i] *= inv_s;
}

static void x17_log_softmax_f32(float* out, const float* in, int32_t n) {
    float mx = -FLT_MAX;
    for (int32_t i = 0; i < n; ++i) {
        if (in[i] > mx) mx = in[i];
    }
    float s = 0.0f;
    for (int32_t i = 0; i < n; ++i) s += expf(in[i] - mx);
    float lse = mx + logf(s > 1e-30f ? s : 1e-30f);
    for (int32_t i = 0; i < n; ++i) out[i] = in[i] - lse;
}

static void x17_hyp_summarize(
    float* out_sum,
    const float* H,
    const float* log_w,
    int32_t M,
    int32_t dh,
    float* tmp_w /* [M] */
) {
    x17_softmax_f32(tmp_w, log_w, M);
    memset(out_sum, 0, (size_t)dh * sizeof(float));
    for (int32_t m = 0; m < M; ++m) {
        float wm = tmp_w[m];
        const float* Hm = H + (size_t)m * (size_t)dh;
        for (int32_t j = 0; j < dh; ++j) out_sum[j] += wm * Hm[j];
    }
}

/* Exact PyTorch _MultiHypothesisBeliefBank update:
 * obs/cand/pred/evid_q + conflict-driven dormant recruitment + >0.85 cosine soft merge. */
X17_API void x17_multi_hyp_step(
    float* H,
    float* log_w,
    float* out_summary,
    float* out_conflict,
    const float* n1,
    const float* obs_w,
    const float* cand_w,
    const float* cand_b,
    const float* pred_w,
    const float* pred_b,
    const float* evid_w,
    const float* gx_w,
    const float* gx_b,
    const float* gh_w,
    const float* scalars,
    int32_t M,
    int32_t dh,
    int32_t d_model,
    int32_t force_scalar,
    float* scratch
) {
    float* obs     = scratch;
    float* cand    = obs     + dh;
    float* obs_q   = cand    + dh;
    float* gx      = obs_q   + dh;
    float* gh      = gx      + dh;
    float* u_gate  = gh      + dh;
    float* pred    = u_gate  + dh;                   /* [M * dh] */
    float* H_upd   = pred    + (size_t)M * (size_t)dh; /* [M * dh] */
    float* H_out   = H_upd   + (size_t)M * (size_t)dh; /* [M * dh] */
    float* H_norm  = H_out   + (size_t)M * (size_t)dh; /* [M * dh] */
    float* err_nrm = H_norm  + (size_t)M * (size_t)dh; /* [M] */
    float* compat  = err_nrm + M;
    float* step_ll = compat  + M;
    float* w_prev  = step_ll + M;
    float* lw_post = w_prev  + M;
    float* w_post  = lw_post + M;
    float* dormant = w_post  + M;
    float* route_w = dormant + M;
    float* lw_new  = route_w + M;
    float* w_cur   = lw_new  + M;
    float* w_merg  = w_cur   + M;
    float* w_fin   = w_merg  + M;
    float* merge_w = w_fin   + M;                    /* [M * M] */

    float err_weight      = fabsf(scalars[0]);
    float log_w_retain_r  = scalars[1];
    float conflict_scale  = fabsf(scalars[2]);
    float conflict_thresh = scalars[3];
    float dormant_temp    = fabsf(scalars[4]);
    float recruit_boost   = scalars[5];
    if (recruit_boost < 0.0f) recruit_boost = 0.0f;
    if (recruit_boost > 3.0f) recruit_boost = 3.0f;

    /* 1. obs, cand, obs_q */
    x17_matvec(obs, obs_w, n1, NULL, dh, d_model, force_scalar);
    for (int32_t j = 0; j < dh; ++j) obs[j] = tanhf(obs[j]);
    x17_matvec(cand, cand_w, n1, cand_b, dh, d_model, force_scalar);
    for (int32_t j = 0; j < dh; ++j) cand[j] = tanhf(cand[j]);
    x17_matvec(obs_q, evid_w, obs, NULL, dh, dh, force_scalar);

    /* 2. Per-slot prediction, MSE error, compatibility, step_ll */
    float inv_sqrt_dh = 1.0f / sqrtf((float)dh);
    float inv_dh = 1.0f / (float)dh;
    for (int32_t m = 0; m < M; ++m) {
        const float* Hm = H + (size_t)m * (size_t)dh;
        float* pm = pred + (size_t)m * (size_t)dh;
        x17_matvec(pm, pred_w, Hm, pred_b, dh, dh, force_scalar);
        float sse = 0.0f;
        for (int32_t j = 0; j < dh; ++j) {
            float d = obs[j] - pm[j];
            sse += d * d;
        }
        err_nrm[m] = sse * inv_dh;
        compat[m] = x17_dot(obs_q, pm, dh, force_scalar) * inv_sqrt_dh;
        step_ll[m] = compat[m] - err_weight * err_nrm[m];
    }

    /* 3. Causal log-Bayes posterior update */
    x17_softmax_f32(w_prev, log_w, M);
    float retain = 0.5f + 0.48f * sig_f(log_w_retain_r);
    for (int32_t m = 0; m < M; ++m) {
        lw_post[m] = retain * log_w[m] + step_ll[m];
    }
    x17_log_softmax_f32(lw_post, lw_post, M);
    x17_softmax_f32(w_post, lw_post, M);

    /* 4. Conflict-driven dormant slot recruitment */
    float active_conflict = 0.0f;
    for (int32_t m = 0; m < M; ++m) active_conflict += w_prev[m] * err_nrm[m];
    if (out_conflict) *out_conflict = active_conflict;
    float conflict_gate = sig_f(conflict_scale * (active_conflict - conflict_thresh));

    if (M > 1) {
        for (int32_t m = 0; m < M; ++m) dormant[m] = -dormant_temp * log_w[m];
        x17_softmax_f32(dormant, dormant, M);
        for (int32_t m = 0; m < M; ++m) {
            route_w[m] = (1.0f - conflict_gate) * w_post[m] + conflict_gate * dormant[m];
            lw_new[m]  = lw_post[m] + conflict_gate * dormant[m] * recruit_boost;
        }
        x17_log_softmax_f32(lw_new, lw_new, M);
    } else {
        route_w[0] = w_post[0];
        lw_new[0]  = lw_post[0];
    }

    /* 5. Split linear gated update */
    x17_matvec(gx, gx_w, n1, gx_b, dh, d_model, force_scalar);
    for (int32_t m = 0; m < M; ++m) {
        const float* Hm = H + (size_t)m * (size_t)dh;
        float* HUm = H_upd + (size_t)m * (size_t)dh;
        x17_matvec(gh, gh_w, Hm, NULL, dh, dh, force_scalar);
        float rw = route_w[m];
        for (int32_t j = 0; j < dh; ++j) {
            float eg = rw * sig_f(gh[j] + gx[j]);
            HUm[j] = (1.0f - eg) * Hm[j] + eg * cand[j];
        }
    }

    /* 6. Soft cosine hypothesis merging (> 0.85) with exact mass conservation */
    if (M > 1) {
        for (int32_t m = 0; m < M; ++m) {
            const float* HUm = H_upd + (size_t)m * (size_t)dh;
            float* HNm = H_norm + (size_t)m * (size_t)dh;
            float ss = 0.0f;
            for (int32_t j = 0; j < dh; ++j) ss += HUm[j] * HUm[j];
            float nrm = sqrtf(ss);
            if (nrm < 1e-6f) nrm = 1e-6f;
            float inv_n = 1.0f / nrm;
            for (int32_t j = 0; j < dh; ++j) HNm[j] = HUm[j] * inv_n;
        }
        x17_softmax_f32(w_cur, lw_new, M);
        for (int32_t i = 0; i < M; ++i) {
            const float* hi = H_norm + (size_t)i * (size_t)dh;
            for (int32_t j = 0; j < M; ++j) {
                float mw = 0.0f;
                if (i != j && w_cur[j] > w_cur[i]) {
                    const float* hj = H_norm + (size_t)j * (size_t)dh;
                    float sim = x17_dot(hi, hj, dh, force_scalar);
                    if (sim > 0.85f) {
                        mw = sim - 0.85f;
                        if (mw > 0.5f) mw = 0.5f;
                    }
                }
                merge_w[(size_t)i * (size_t)M + (size_t)j] = mw;
            }
        }
        for (int32_t i = 0; i < M; ++i) {
            float rsum = 0.0f;
            for (int32_t j = 0; j < M; ++j) rsum += merge_w[(size_t)i * (size_t)M + (size_t)j];
            float stay = 1.0f - rsum;
            if (stay < 0.5f) stay = 0.5f;
            if (stay > 1.0f) stay = 1.0f;
            const float* HUi = H_upd + (size_t)i * (size_t)dh;
            float* HOi = H_out + (size_t)i * (size_t)dh;
            for (int32_t d = 0; d < dh; ++d) HOi[d] = stay * HUi[d];
            for (int32_t j = 0; j < M; ++j) {
                float mw = merge_w[(size_t)i * (size_t)M + (size_t)j];
                if (mw == 0.0f) continue;
                const float* HUj = H_upd + (size_t)j * (size_t)dh;
                for (int32_t d = 0; d < dh; ++d) HOi[d] += mw * HUj[d];
            }
        }
        float wsum = 0.0f;
        for (int32_t i = 0; i < M; ++i) {
            float out_mass = 0.0f;
            float in_mass  = 0.0f;
            for (int32_t j = 0; j < M; ++j) {
                out_mass += merge_w[(size_t)i * (size_t)M + (size_t)j] * w_cur[i];
                in_mass  += merge_w[(size_t)j * (size_t)M + (size_t)i] * w_cur[j];
            }
            float wm = w_cur[i] - out_mass + in_mass;
            if (wm < 1e-6f) wm = 1e-6f;
            w_merg[i] = wm;
            wsum += wm;
        }
        float inv_ws = 1.0f / (wsum > 1e-30f ? wsum : 1e-30f);
        for (int32_t i = 0; i < M; ++i) {
            lw_new[i] = logf(w_merg[i] * inv_ws);
        }
        memcpy(H, H_out, (size_t)M * (size_t)dh * sizeof(float));
    } else {
        memcpy(H, H_upd, (size_t)M * (size_t)dh * sizeof(float));
    }

    memcpy(log_w, lw_new, (size_t)M * sizeof(float));
    x17_hyp_summarize(out_summary, H, log_w, M, dh, w_fin);
}

static void x17_swiglu(
    float* out,
    const float* x,
    const float* wg,
    const float* wu,
    const float* wd,
    int32_t d_model,
    int32_t d_ff,
    int32_t force_scalar,
    float* scratch_2dff
) {
    float* g = scratch_2dff;
    float* u = scratch_2dff + d_ff;
    x17_matvec(g, wg, x, NULL, d_ff, d_model, force_scalar);
    x17_matvec(u, wu, x, NULL, d_ff, d_model, force_scalar);
    for (int32_t i = 0; i < d_ff; ++i) {
        g[i] = silu_f(g[i]) * u[i];
    }
    x17_matvec(out, wd, g, NULL, d_model, d_ff, force_scalar);
}

/* Sparse Top-K Centroid-Routed SwiGLU MoE */
X17_API void x17_sparse_top2_moe(
    float* out,
    const float* x,
    const float* centroids,
    const float* w_gate,
    const float* w_up,
    const float* w_down,
    int32_t d_model,
    int32_t n_experts,
    int32_t top_k,
    int32_t d_ff,
    float rare_expert_floor,
    float moe_grad_eps,
    int32_t use_moe,
    int32_t force_scalar,
    float* scratch,
    float* out_probs
) {
    float* rlog   = scratch;
    float* praw   = rlog   + n_experts;
    float* pfl    = praw   + n_experts;
    float* rprob  = pfl    + n_experts;
    float* chosen = rprob  + n_experts;
    float* sw_buf = chosen + n_experts;          /* 2 * d_ff */
    float* fe     = sw_buf + 2 * d_ff;           /* d_model */

    float inv_sd = 1.0f / sqrtf((float)d_model);
    float mx = -FLT_MAX;
    for (int32_t e = 0; e < n_experts; ++e) {
        const float* ce = centroids + (size_t)e * (size_t)d_model;
        rlog[e] = x17_dot(ce, x, d_model, force_scalar) * inv_sd;
        if (rlog[e] > mx) mx = rlog[e];
    }
    float ds = 0.0f;
    for (int32_t e = 0; e < n_experts; ++e) {
        praw[e] = expf(rlog[e] - mx);
        ds += praw[e];
    }
    for (int32_t e = 0; e < n_experts; ++e) {
        praw[e] /= ds;
        pfl[e] = (1.0f - rare_expert_floor) * praw[e] + rare_expert_floor / (float)n_experts;
    }

    int32_t tk = (top_k < n_experts) ? top_k : n_experts;
    if (use_moe) {
        for (int32_t e = 0; e < n_experts; ++e) chosen[e] = 0.0f;
        float tsum = 0.0f;
        for (int32_t k = 0; k < tk; ++k) {
            int32_t bi = 0;
            float bv = -FLT_MAX;
            for (int32_t e = 0; e < n_experts; ++e) {
                if (chosen[e] == 0.0f && pfl[e] > bv) {
                    bv = pfl[e];
                    bi = e;
                }
            }
            chosen[bi] = 1.0f;
            tsum += bv;
        }
        if (tsum < 1e-6f) tsum = 1e-6f;
        for (int32_t e = 0; e < n_experts; ++e) {
            float sw = (chosen[e] != 0.0f) ? (pfl[e] / tsum) : 0.0f;
            rprob[e] = (1.0f - moe_grad_eps) * sw + moe_grad_eps * pfl[e];
        }
    } else {
        float inv_e = 1.0f / (float)n_experts;
        for (int32_t e = 0; e < n_experts; ++e) rprob[e] = inv_e;
    }

    if (out_probs) {
        memcpy(out_probs, rprob, (size_t)n_experts * sizeof(float));
    }

    memset(out, 0, (size_t)d_model * sizeof(float));
    const size_t e_stride = (size_t)d_ff * (size_t)d_model;
    for (int32_t e = 0; e < n_experts; ++e) {
        float w = rprob[e];
        /* True sparse top-K skipping when weight is zero (e.g. moe_grad_eps == 0) */
        if (w <= 0.0f) continue;
        x17_swiglu(
            fe, x,
            w_gate + (size_t)e * e_stride,
            w_up   + (size_t)e * e_stride,
            w_down + (size_t)e * e_stride,
            d_model, d_ff, force_scalar, sw_buf
        );
        for (int32_t i = 0; i < d_model; ++i) {
            out[i] += w * fe[i];
        }
    }
}

/* ============================================================================
 * Config Validation, Expected Param Count & X17H Binary Loader
 * ============================================================================ */

static int x17_validate_config(const x17_config_t* c) {
    if (!c) return 0;
    if (c->vocab_size <= 0 || c->vocab_size > 262144) return 0;
    if (c->d_model <= 0 || c->d_model > 16384 || (c->d_model % 2) != 0) return 0;
    if (c->n_heads <= 0 || (c->d_model % c->n_heads) != 0) return 0;
    if (((c->d_model / c->n_heads) % 2) != 0) return 0;
    if (c->n_attn_kv_heads <= 0 || (c->n_heads % c->n_attn_kv_heads) != 0) return 0;
    if (c->window <= 0) return 0;
    if (c->n_kv_heads <= 0 || c->d_kv <= 0 || c->d_kv > 128) return 0;
    if (c->n_experts <= 0 || c->top_k <= 0 || c->top_k > c->n_experts) return 0;
    if (c->d_ff <= 0 || c->d_ff_block <= 0) return 0;
    if (c->conv_groups <= 0 || (c->d_model % c->conv_groups) != 0) return 0;
    if (c->rel_rank <= 0) return 0;
    if (c->n_hypotheses <= 0 || c->d_hyp <= 0) return 0;
    if (c->max_thought_steps <= 0 || c->max_seq <= 0 || c->max_seq > 131072) return 0;
    if (!(c->eps > 0.0f) || !(c->rope_theta > 0.0f)) return 0;
    if (c->rare_expert_floor < 0.0f || c->rare_expert_floor > 1.0f) return 0;
    if (c->moe_grad_eps < 0.0f || c->moe_grad_eps > 1.0f) return 0;
    if (!(c->halt_threshold > 0.0f && c->halt_threshold <= 1.0f)) return 0;
    return 1;
}

X17_API uint64_t x17_expected_param_count(const x17_config_t* c) {
    if (!x17_validate_config(c)) return 0u;
    uint64_t V     = (uint64_t)c->vocab_size;
    uint64_t D     = (uint64_t)c->d_model;
    uint64_t H     = (uint64_t)c->n_heads;
    uint64_t H_akv = (uint64_t)c->n_attn_kv_heads;
    uint64_t hd    = D / H;
    uint64_t D_akv = H_akv * hd;
    uint64_t Hkv   = (uint64_t)c->n_kv_heads;
    uint64_t K     = (uint64_t)c->d_kv;
    uint64_t TK    = Hkv * K;
    uint64_t E     = (uint64_t)c->n_experts;
    uint64_t df    = (uint64_t)c->d_ff;
    uint64_t dfb   = (uint64_t)c->d_ff_block;
    uint64_t gi    = D / (uint64_t)c->conv_groups;
    uint64_t rr    = (uint64_t)c->rel_rank;
    uint64_t M     = (uint64_t)c->n_hypotheses;
    uint64_t dh    = (uint64_t)c->d_hyp;
    uint64_t MK    = (uint64_t)c->max_thought_steps;
    uint64_t n_ind = (H < 2u) ? H : 2u;

    uint64_t n = 0u;
    /* Stem */
    n += V * D;
    n += D * 3u * gi + D + D * 5u * gi + D;
    /* Local block */
    n += D + hd + hd + D * D + D_akv * D + D_akv * D + D * D + n_ind;
    n += D + dfb * D + dfb * D + D * dfb;
    /* Global block */
    n += D + hd + hd + D * D + D_akv * D + D_akv * D + D * D + n_ind;
    n += rr * D + rr * D + D * rr;
    n += TK * D + TK * D + TK * D + 2u * Hkv * D + Hkv * D + Hkv + 1u + D * TK;
    n += D + dfb * D + dfb * D + D * dfb;
    /* Reasoner block */
    n += D + hd + hd + D * D + D_akv * D + D_akv * D + D * D;
    n += TK * D + TK * D + TK * D + 2u * Hkv * D + Hkv * D + Hkv + 1u + D * TK;
    /* _MultiHypothesisBeliefBank */
    n += M * dh + M;                                   /* init_prototypes, init_log_w */
    n += dh * D + dh * D + dh + dh * dh + dh + dh * dh;/* obs, cand(w,b), pred(w,b), evid_q */
    n += dh * D + dh + dh * dh + D * dh + 6u;          /* gate_x(w,b), gate_h, out_proj, 6 scalars */
    /* FiLM (film_hid, film_in, film_out) */
    n += (2u * dh) * (2u * dh) + 2u * dh;
    n += (2u * D)  * (2u * dh) + 2u * D;
    n += (2u * D)  * (2u * dh) + 2u * D;
    /* MoE */
    n += D + E * D + E * df * D + E * df * D + E * D * df;
    /* Heads */
    n += MK * D + MK * dh + D + 1u + D + 1u + 1u;
    n += D + V * D + V + 1u;
    n += D + 1u + (uint64_t)X17_VOI_DIM * D + (uint64_t)X17_VOI_DIM;
    n += (D / 2u) * D + D * (D / 2u);
    return n;
}

X17_API x17_status_t x17_load_file(
    const char* path,
    X17Model** out_model,
    char* err_buf,
    size_t err_cap
) {
    if (!path || !out_model) {
        set_err(err_buf, err_cap, "null argument");
        return X17_ERR_ARG;
    }
    *out_model = NULL;

    FILE* f = fopen(path, "rb");
    if (!f) {
        set_err(err_buf, err_cap, "failed to open X17H checkpoint");
        return X17_ERR_IO;
    }

    x17_header_t hdr;
    if (fread(&hdr, 1u, sizeof(hdr), f) != sizeof(hdr)) {
        fclose(f);
        set_err(err_buf, err_cap, "short X17H header");
        return X17_ERR_IO;
    }
    if (memcmp(hdr.magic, X17_MAGIC_STR, 4u) != 0) {
        fclose(f);
        set_err(err_buf, err_cap, "invalid magic (expected X17H)");
        return X17_ERR_MAGIC;
    }
    if (hdr.version != X17_FORMAT_VERSION || hdr.header_size != (uint32_t)sizeof(x17_header_t)) {
        fclose(f);
        set_err(err_buf, err_cap, "unsupported X17H version or header size");
        return X17_ERR_VERSION;
    }

    /* Verify header CRC-32 before trusting n_params or dimensions */
    uint32_t calc_hcrc = x17_crc32_update(0u, &hdr, offsetof(x17_header_t, header_crc32));
    if (calc_hcrc != hdr.header_crc32) {
        fclose(f);
        set_err(err_buf, err_cap, "X17H header CRC-32 mismatch");
        return X17_ERR_CRC;
    }

    x17_config_t cfg = hdr.cfg; /* naturally aligned stack copy */
    if (!x17_validate_config(&cfg)) {
        fclose(f);
        set_err(err_buf, err_cap, "invalid X17H config dimensions");
        return X17_ERR_DIM;
    }
    uint64_t expected = x17_expected_param_count(&cfg);
    if (expected == 0u || expected != hdr.n_params) {
        fclose(f);
        set_err(err_buf, err_cap, "X17H n_params does not match config layout");
        return X17_ERR_DIM;
    }
    if (hdr.n_params > (uint64_t)(SIZE_MAX / sizeof(float) - 32u)) {
        fclose(f);
        set_err(err_buf, err_cap, "payload size overflow");
        return X17_ERR_OOM;
    }

    size_t nbytes = (size_t)hdr.n_params * sizeof(float);
    void* data_raw = malloc(nbytes + 32u);
    if (!data_raw) {
        fclose(f);
        set_err(err_buf, err_cap, "out of memory allocating weights");
        return X17_ERR_OOM;
    }
    float* data = (float*)(((uintptr_t)data_raw + 31u) & ~(uintptr_t)31u);

    if (fread(data, 1u, nbytes, f) != nbytes) {
        free(data_raw);
        fclose(f);
        set_err(err_buf, err_cap, "truncated X17H weight payload");
        return X17_ERR_IO;
    }
    fclose(f);

    uint32_t calc_pcrc = x17_crc32_update(0u, data, nbytes);
    if (calc_pcrc != hdr.payload_crc32) {
        free(data_raw);
        set_err(err_buf, err_cap, "X17H payload CRC-32 mismatch");
        return X17_ERR_CRC;
    }
    uint64_t calc_fnv = x17_fnv1a64_update(0u, &hdr, offsetof(x17_header_t, total_fnv1a64));
    calc_fnv = x17_fnv1a64_update(calc_fnv, data, nbytes);
    if (calc_fnv != hdr.total_fnv1a64) {
        free(data_raw);
        set_err(err_buf, err_cap, "X17H FNV-1a64 checksum mismatch");
        return X17_ERR_CRC;
    }

    X17Model* m = (X17Model*)calloc(1u, sizeof(X17Model));
    if (!m) {
        free(data_raw);
        set_err(err_buf, err_cap, "out of memory allocating model struct");
        return X17_ERR_OOM;
    }
    m->cfg = cfg;
    m->n_params = hdr.n_params;
    m->data_raw = data_raw;
    m->data = data;

    int32_t hd = cfg.d_model / cfg.n_heads;
    int32_t half = hd / 2;
    size_t rope_elems = (size_t)cfg.max_seq * (size_t)half;
    m->rope_cos = (float*)malloc(rope_elems * sizeof(float));
    m->rope_sin = (float*)malloc(rope_elems * sizeof(float));
    if (!m->rope_cos || !m->rope_sin) {
        x17_free(m);
        set_err(err_buf, err_cap, "out of memory allocating RoPE tables");
        return X17_ERR_OOM;
    }
    x17_rope_compute_tables(m->rope_cos, m->rope_sin, cfg.max_seq, hd, cfg.rope_theta);

    size_t V     = (size_t)cfg.vocab_size;
    size_t D     = (size_t)cfg.d_model;
    size_t D_akv = (size_t)cfg.n_attn_kv_heads * (size_t)hd;
    size_t Hkv   = (size_t)cfg.n_kv_heads;
    size_t K     = (size_t)cfg.d_kv;
    size_t TK    = Hkv * K;
    size_t E     = (size_t)cfg.n_experts;
    size_t df    = (size_t)cfg.d_ff;
    size_t dfb   = (size_t)cfg.d_ff_block;
    size_t gi    = D / (size_t)cfg.conv_groups;
    size_t rr    = (size_t)cfg.rel_rank;
    size_t M     = (size_t)cfg.n_hypotheses;
    size_t dh    = (size_t)cfg.d_hyp;
    size_t MK    = (size_t)cfg.max_thought_steps;
    size_t n_ind = ((size_t)cfg.n_heads < 2u) ? (size_t)cfg.n_heads : 2u;

    const float* p = data;
#define TAKE(field, cnt) do { m->field = p; p += (size_t)(cnt); } while (0)
    /* Stem */
    TAKE(byte_emb, V * D);
    TAKE(conv3_w, D * 3u * gi); TAKE(conv3_b, D);
    TAKE(conv5_w, D * 5u * gi); TAKE(conv5_b, D);
    /* Local block */
    TAKE(l_n1, D); TAKE(l_qn, (size_t)hd); TAKE(l_kn, (size_t)hd);
    TAKE(l_wq, D * D); TAKE(l_wk, D_akv * D); TAKE(l_wv, D_akv * D); TAKE(l_wo, D * D);
    TAKE(l_ind_scale, n_ind);
    TAKE(l_n2, D); TAKE(l_wg, dfb * D); TAKE(l_wu, dfb * D); TAKE(l_wd, D * dfb);
    /* Global block */
    TAKE(g_n1, D); TAKE(g_qn, (size_t)hd); TAKE(g_kn, (size_t)hd);
    TAKE(g_wq, D * D); TAKE(g_wk, D_akv * D); TAKE(g_wv, D_akv * D); TAKE(g_wo, D * D);
    TAKE(g_ind_scale, n_ind);
    TAKE(g_rela, rr * D); TAKE(g_relb, rr * D); TAKE(g_relo, D * rr);
    TAKE(g_mkq, TK * D); TAKE(g_mkk, TK * D); TAKE(g_mkv, TK * D);
    TAKE(g_mkg, 2u * Hkv * D); TAKE(g_mkrw, Hkv * D); TAKE(g_mkrb, Hkv); TAKE(g_surp_scale, 1u); TAKE(g_mko, D * TK);
    TAKE(g_n2, D); TAKE(g_wg, dfb * D); TAKE(g_wu, dfb * D); TAKE(g_wd, D * dfb);
    /* Reasoner block */
    TAKE(r_n1, D); TAKE(r_qn, (size_t)hd); TAKE(r_kn, (size_t)hd);
    TAKE(r_wq, D * D); TAKE(r_wk, D_akv * D); TAKE(r_wv, D_akv * D); TAKE(r_wo, D * D);
    TAKE(r_mkq, TK * D); TAKE(r_mkk, TK * D); TAKE(r_mkv, TK * D);
    TAKE(r_mkg, 2u * Hkv * D); TAKE(r_mkrw, Hkv * D); TAKE(r_mkrb, Hkv); TAKE(r_surp_scale, 1u); TAKE(r_mko, D * TK);
    /* Multi-Hypothesis Belief Bank */
    TAKE(r_hyp_init_proto, M * dh); TAKE(r_hyp_init_lw, M);
    TAKE(r_hyp_obs_w, dh * D);
    TAKE(r_hyp_cand_w, dh * D); TAKE(r_hyp_cand_b, dh);
    TAKE(r_hyp_pred_w, dh * dh); TAKE(r_hyp_pred_b, dh);
    TAKE(r_hyp_evid_w, dh * dh);
    TAKE(r_hyp_gx_w, dh * D); TAKE(r_hyp_gx_b, dh);
    TAKE(r_hyp_gh_w, dh * dh);
    TAKE(r_hyp_out_w, D * dh);
    TAKE(r_hyp_scalars, 6u);
    /* FiLM */
    TAKE(r_film_hid_w, (2u * dh) * (2u * dh)); TAKE(r_film_hid_b, 2u * dh);
    TAKE(r_film_in_w,  (2u * D)  * (2u * dh)); TAKE(r_film_in_b,  2u * D);
    TAKE(r_film_out_w, (2u * D)  * (2u * dh)); TAKE(r_film_out_b, 2u * D);
    /* MoE */
    TAKE(r_n2, D); TAKE(r_cent, E * D);
    TAKE(r_wg, E * df * D); TAKE(r_wu, E * df * D); TAKE(r_wd, E * D * df);
    /* Heads */
    TAKE(step_emb, MK * D); TAKE(step_film_emb, MK * dh);
    TAKE(halt_w, D); TAKE(halt_b, 1u);
    TAKE(verif_w, D); TAKE(verif_b, 1u); TAKE(halt_vw, 1u);
    TAKE(final_norm, D); TAKE(lm_w, V * D); TAKE(lm_b, V); TAKE(logit_scale, 1u);
    TAKE(conf_w, D); TAKE(conf_b, 1u);
    TAKE(voi_w, (size_t)X17_VOI_DIM * D); TAKE(voi_b, (size_t)X17_VOI_DIM);
    TAKE(obs0, (D / 2u) * D); TAKE(obs2, D * (D / 2u));
#undef TAKE

    if ((uint64_t)(p - data) != hdr.n_params) {
        x17_free(m);
        set_err(err_buf, err_cap, "internal parameter pointer layout mismatch");
        return X17_ERR_DIM;
    }

    *out_model = m;
    return X17_OK;
}

X17_API void x17_free(X17Model* m) {
    if (!m) return;
    free(m->rope_cos);
    free(m->rope_sin);
    free(m->data_raw);
    free(m);
}

X17_API x17_status_t x17_get_config(const X17Model* m, x17_config_t* out_cfg) {
    if (!m || !out_cfg) return X17_ERR_ARG;
    *out_cfg = m->cfg;
    return X17_OK;
}

X17_API uint64_t x17_param_count(const X17Model* m) {
    return m ? m->n_params : 0u;
}

/* ============================================================================
 * Streaming State & Reusable Scratch Arena Lifecycle
 * ============================================================================ */

static size_t x17_compute_scratch_bytes(const x17_config_t* c, int32_t max_seq_cap) {
    size_t T     = (size_t)max_seq_cap;
    size_t D     = (size_t)c->d_model;
    size_t V     = (size_t)c->vocab_size;
    size_t hd    = D / (size_t)c->n_heads;
    size_t D_akv = (size_t)c->n_attn_kv_heads * hd;
    size_t Hkv   = (size_t)c->n_kv_heads;
    size_t K     = (size_t)c->d_kv;
    size_t TK    = Hkv * K;
    size_t E     = (size_t)c->n_experts;
    size_t df    = (size_t)c->d_ff;
    size_t dfb   = (size_t)c->d_ff_block;
    size_t maxf  = (df > dfb) ? df : dfb;
    size_t rr    = (size_t)c->rel_rank;
    size_t M     = (size_t)c->n_hypotheses;
    size_t dh    = (size_t)c->d_hyp;

    size_t bytes = 0u;
    /* Sequence-level buffers */
    bytes += align32_up(T * D * sizeof(float)) * 5u;       /* emb, h_cur, h_glob, h_mix, aux */
    bytes += align32_up(T * M * dh * sizeof(float));       /* hyp_H_all */
    bytes += align32_up(T * M * sizeof(float));            /* hyp_logw_all */
    bytes += align32_up(T * sizeof(float)) * 2u;           /* rem, exps */
    bytes += align32_up(T * sizeof(uint8_t));              /* halted */
    /* Per-token hot working buffers */
    bytes += align32_up(D * sizeof(float)) * 18u;          /* h0, n1, q, ctx, attn_out, mk_out, b_out, mid, n2, moe_out, h_in, tmp, g_in, b_in, g_out, b_out, etc. */
    bytes += align32_up(D_akv * sizeof(float)) * 2u;       /* k_vec, v_vec */
    bytes += align32_up(2u * maxf * sizeof(float));        /* SwiGLU g, u */
    bytes += align32_up((5u * TK + 3u * Hkv + 2u * K) * sizeof(float)); /* Delta-State proj + scratch */
    bytes += align32_up(2u * rr * sizeof(float));          /* rel_a, rel_b */
    bytes += align32_up((12u * dh + 4u * M * dh + 12u * M + M * M) * sizeof(float)); /* Multi-Hyp + FiLM scratch */
    bytes += align32_up((5u * E + 2u * df + D) * sizeof(float)); /* MoE scratch */
    bytes += align32_up(T * sizeof(float));                /* attention scores */
    bytes += align32_up(V * sizeof(float));                /* greedy gen logits */
    bytes += 4096u;                                        /* alignment slack */
    return bytes;
}

static void x17_init_step_sin_emb(float* dst, int32_t max_k_cap, int32_t dim) {
    int32_t half_d = dim / 2;
    int32_t denom = (half_d > 0) ? half_d : 1;
    double log10k = log(10000.0);
    for (int32_t step = 0; step < max_k_cap; ++step) {
        float* row = dst + (size_t)step * (size_t)dim;
        for (int32_t i = 0; i < dim; ++i) {
            if (i < half_d) {
                float freq = expf(-(float)log10k * (float)i / (float)denom);
                row[i] = sinf((float)(step + 1) * freq) * 0.05f;
            } else if (i < 2 * half_d) {
                int32_t ii = i - half_d;
                float freq = expf(-(float)log10k * (float)ii / (float)denom);
                row[i] = cosf((float)(step + 1) * freq) * 0.05f;
            } else {
                row[i] = 0.0f;
            }
        }
    }
}

static void x17_reset_hyp_slot(const X17Model* m, float* hyp_H, float* hyp_log_w) {
    const x17_config_t* c = &m->cfg;
    size_t M  = (size_t)c->n_hypotheses;
    size_t dh = (size_t)c->d_hyp;
    memcpy(hyp_H, m->r_hyp_init_proto, M * dh * sizeof(float));
    memcpy(hyp_log_w, m->r_hyp_init_lw, M * sizeof(float));
}

X17_API x17_status_t x17_state_create_ex(
    const X17Model* m,
    int32_t max_seq_cap,
    int32_t max_k_cap,
    x17_state_t** out_state
) {
    if (!m || !out_state) return X17_ERR_ARG;
    *out_state = NULL;
    const x17_config_t* c = &m->cfg;

    int32_t seq_cap = (max_seq_cap > 0) ? max_seq_cap : c->max_seq;
    if (seq_cap > c->max_seq) return X17_ERR_DIM;
    int32_t k_cap = (max_k_cap > 0) ? max_k_cap : (c->max_thought_steps > 8 ? c->max_thought_steps : 8);
    if (k_cap < c->max_thought_steps) k_cap = c->max_thought_steps;

    x17_state_t* st = (x17_state_t*)calloc(1u, sizeof(x17_state_t));
    if (!st) return X17_ERR_OOM;
    st->model = m;
    st->max_seq_cap = seq_cap;
    st->max_k_cap = k_cap;
    st->force_scalar = 0;

    size_t D     = (size_t)c->d_model;
    size_t hd    = D / (size_t)c->n_heads;
    size_t D_akv = (size_t)c->n_attn_kv_heads * hd;
    size_t win   = (size_t)c->window;
    size_t Tcap  = (size_t)seq_cap;
    size_t Kcap  = (size_t)k_cap;
    size_t Hkv   = (size_t)c->n_kv_heads;
    size_t K     = (size_t)c->d_kv;
    size_t M     = (size_t)c->n_hypotheses;
    size_t dh    = (size_t)c->d_hyp;
    int use_r_attn = (c->flags & X17_FLAG_REASONER_ATTN) != 0u;

    size_t sz_th    = align32_up(Tcap * sizeof(int32_t));
    size_t sz_conv  = align32_up(5u * D * sizeof(float));
    size_t sz_lk    = align32_up(win * D_akv * sizeof(float));
    size_t sz_lv    = align32_up(win * D_akv * sizeof(float));
    size_t sz_gk    = align32_up(Tcap * D_akv * sizeof(float));
    size_t sz_gv    = align32_up(Tcap * D_akv * sizeof(float));
    size_t sz_rk    = use_r_attn ? align32_up(Kcap * Tcap * D_akv * sizeof(float)) : 0u;
    size_t sz_rv    = use_r_attn ? align32_up(Kcap * Tcap * D_akv * sizeof(float)) : 0u;
    size_t sz_rval  = use_r_attn ? align32_up(Kcap * Tcap * sizeof(uint8_t)) : 0u;
    size_t sz_gp    = align32_up(D * sizeof(float));
    size_t sz_rp    = align32_up(Kcap * D * sizeof(float));
    size_t sz_sg    = align32_up(Hkv * K * K * sizeof(float));
    size_t sz_sr    = align32_up(Kcap * Hkv * K * K * sizeof(float));
    size_t sz_hh    = align32_up(M * dh * sizeof(float));
    size_t sz_hlw   = align32_up(M * sizeof(float));
    size_t sz_pa    = align32_up(Kcap * D * sizeof(float));
    size_t sz_pc    = align32_up(Kcap * sizeof(int32_t));
    size_t sz_sse   = align32_up(Kcap * D * sizeof(float));
    size_t sz_sfs   = align32_up(Kcap * dh * sizeof(float));

    size_t total_slab = sz_th + sz_conv + sz_lk + sz_lv + sz_gk + sz_gv + sz_rk + sz_rv + sz_rval
                      + sz_gp + sz_rp + sz_sg + sz_sr + sz_hh + sz_hlw + sz_pa + sz_pc + sz_sse + sz_sfs;

    void* slab_raw = malloc(total_slab + 32u);
    if (!slab_raw) {
        free(st);
        return X17_ERR_OOM;
    }
    uint8_t* ptr = (uint8_t*)(((uintptr_t)slab_raw + 31u) & ~(uintptr_t)31u);
    st->slab_raw = slab_raw;
    st->slab_bytes = total_slab;

#define SLAB_TAKE(field, type, sz) do { st->field = (sz > 0u) ? (type*)ptr : NULL; ptr += (sz); } while (0)
    SLAB_TAKE(tok_hist,          int32_t, sz_th);
    SLAB_TAKE(conv_ring,         float,   sz_conv);
    SLAB_TAKE(loc_k_ring,        float,   sz_lk);
    SLAB_TAKE(loc_v_ring,        float,   sz_lv);
    SLAB_TAKE(glob_k_cache,      float,   sz_gk);
    SLAB_TAKE(glob_v_cache,      float,   sz_gv);
    SLAB_TAKE(reas_k_cache,      float,   sz_rk);
    SLAB_TAKE(reas_v_cache,      float,   sz_rv);
    SLAB_TAKE(reas_valid,        uint8_t, sz_rval);
    SLAB_TAKE(g_prev_n1,         float,   sz_gp);
    SLAB_TAKE(r_prev_n1,         float,   sz_rp);
    SLAB_TAKE(S_glob,            float,   sz_sg);
    SLAB_TAKE(S_reas,            float,   sz_sr);
    SLAB_TAKE(hyp_H,             float,   sz_hh);
    SLAB_TAKE(hyp_log_w,         float,   sz_hlw);
    SLAB_TAKE(pool_acc,          float,   sz_pa);
    SLAB_TAKE(pool_cnt,          int32_t, sz_pc);
    SLAB_TAKE(step_sin_emb,      float,   sz_sse);
    SLAB_TAKE(step_film_sin_emb, float,   sz_sfs);
#undef SLAB_TAKE

    size_t scratch_bytes = x17_compute_scratch_bytes(c, seq_cap);
    if (!x17_arena_init(&st->scratch, scratch_bytes)) {
        free(st->slab_raw);
        free(st);
        return X17_ERR_OOM;
    }

    x17_init_step_sin_emb(st->step_sin_emb, k_cap, c->d_model);
    x17_init_step_sin_emb(st->step_film_sin_emb, k_cap, c->d_hyp);
    x17_state_reset(st);
    *out_state = st;
    return X17_OK;
}

X17_API x17_status_t x17_state_create(const X17Model* m, x17_state_t** out_state) {
    if (!m || !out_state) return X17_ERR_ARG;
    return x17_state_create_ex(m, m->cfg.max_seq, 0, out_state);
}

X17_API void x17_state_reset(x17_state_t* st) {
    if (!st || !st->model) return;
    const x17_config_t* c = &st->model->cfg;
    size_t D     = (size_t)c->d_model;
    size_t hd    = D / (size_t)c->n_heads;
    size_t D_akv = (size_t)c->n_attn_kv_heads * hd;
    size_t win   = (size_t)c->window;
    size_t Tcap  = (size_t)st->max_seq_cap;
    size_t Kcap  = (size_t)st->max_k_cap;
    size_t Hkv   = (size_t)c->n_kv_heads;
    size_t K     = (size_t)c->d_kv;
    size_t M     = (size_t)c->n_hypotheses;
    size_t dh    = (size_t)c->d_hyp;

    st->pos = 0;
    memset(st->tok_hist, 0xFF, Tcap * sizeof(int32_t));
    memset(st->conv_ring, 0, 5u * D * sizeof(float));
    memset(st->loc_k_ring, 0, win * D_akv * sizeof(float));
    memset(st->loc_v_ring, 0, win * D_akv * sizeof(float));
    memset(st->glob_k_cache, 0, Tcap * D_akv * sizeof(float));
    memset(st->glob_v_cache, 0, Tcap * D_akv * sizeof(float));
    if (st->reas_valid) {
        memset(st->reas_valid, 0, Kcap * Tcap * sizeof(uint8_t));
    }
    memset(st->g_prev_n1, 0, D * sizeof(float));
    memset(st->r_prev_n1, 0, Kcap * D * sizeof(float));
    memset(st->S_glob, 0, Hkv * K * K * sizeof(float));
    memset(st->S_reas, 0, Kcap * Hkv * K * K * sizeof(float));
    (void)M; (void)dh;
    x17_reset_hyp_slot(st->model, st->hyp_H, st->hyp_log_w);
    memset(st->pool_acc, 0, Kcap * D * sizeof(float));
    memset(st->pool_cnt, 0, Kcap * sizeof(int32_t));
    x17_arena_reset(&st->scratch);
}

X17_API void x17_state_free(x17_state_t* st) {
    if (!st) return;
    x17_arena_destroy(&st->scratch);
    free(st->slab_raw);
    free(st);
}

X17_API void x17_state_set_force_scalar(x17_state_t* st, int32_t force_scalar) {
    if (st) st->force_scalar = (force_scalar != 0) ? 1 : 0;
}

X17_API int32_t x17_state_pos(const x17_state_t* st) {
    return st ? st->pos : 0;
}

X17_API size_t x17_state_scratch_peak_bytes(const x17_state_t* st) {
    return st ? st->scratch.peak_used : 0u;
}

X17_API size_t x17_state_scratch_capacity_bytes(const x17_state_t* st) {
    return st ? st->scratch.capacity : 0u;
}

X17_API x17_status_t x17_state_get_belief(
    const x17_state_t* st,
    float* out_H,
    float* out_log_w
) {
    if (!st || !st->model) return X17_ERR_ARG;
    const x17_config_t* c = &st->model->cfg;
    if (out_H) {
        memcpy(out_H, st->hyp_H, (size_t)c->n_hypotheses * (size_t)c->d_hyp * sizeof(float));
    }
    if (out_log_w) {
        memcpy(out_log_w, st->hyp_log_w, (size_t)c->n_hypotheses * sizeof(float));
    }
    return X17_OK;
}

X17_API x17_status_t x17_state_get_delta_states(
    const x17_state_t* st,
    float* out_S_glob,
    float* out_S_reas,
    int32_t step_idx
) {
    if (!st || !st->model) return X17_ERR_ARG;
    const x17_config_t* c = &st->model->cfg;
    size_t sz = (size_t)c->n_kv_heads * (size_t)c->d_kv * (size_t)c->d_kv;
    if (out_S_glob) {
        memcpy(out_S_glob, st->S_glob, sz * sizeof(float));
    }
    if (out_S_reas) {
        if (step_idx < 0 || step_idx >= st->max_k_cap) return X17_ERR_DIM;
        memcpy(out_S_reas, st->S_reas + (size_t)step_idx * sz, sz * sizeof(float));
    }
    return X17_OK;
}

/* ============================================================================
 * Internal Single-Position Block Helpers (Zero malloc/free!)
 * ============================================================================ */

static void x17_gqa_attn_pos(
    float* out_attn,          /* [D] */
    const float* n1,          /* [D] */
    int32_t pos,
    int32_t s0,               /* inclusive start pos */
    int32_t ring_mod,         /* >0 for rolling ring buffer (local), 0 for linear cache */
    const uint8_t* valid_mask,/* NULL if all positions [s0..pos] valid */
    const int32_t* tok_hist,  /* [max_seq_cap], NULL if no induction bias */
    int32_t cur_tok,          /* clamped current token (used if tok_hist && ind_scale) */
    const float* ind_scale,   /* [min(2, H)], NULL if no induction bias */
    int32_t kv_only,          /* nonzero to only populate K/V cache (skip attention read & wo) */
    float* k_cache,           /* [cap, D_akv] */
    float* v_cache,           /* [cap, D_akv] */
    const X17Model* m,
    const float* qn,
    const float* kn,
    const float* wq,
    const float* wk,
    const float* wv,
    const float* wo,
    int32_t force_scalar,
    float* q_buf,             /* [D] */
    float* ctx_buf,           /* [D] */
    float* scores             /* [max_seq_cap] */
) {
    const x17_config_t* c = &m->cfg;
    int32_t D     = c->d_model;
    int32_t H     = c->n_heads;
    int32_t H_akv = c->n_attn_kv_heads;
    int32_t hd    = D / H;
    int32_t D_akv = H_akv * hd;
    int32_t half  = hd / 2;
    int32_t gsz   = H / H_akv;
    float eps     = c->eps;

    int32_t slot = (ring_mod > 0) ? (pos % ring_mod) : pos;
    float* k_dst = k_cache + (size_t)slot * (size_t)D_akv;
    float* v_dst = v_cache + (size_t)slot * (size_t)D_akv;

    if (!kv_only) {
        x17_matvec(q_buf, wq, n1, NULL, D, D, force_scalar);
    }
    x17_matvec(k_dst, wk, n1, NULL, D_akv, D, force_scalar);
    x17_matvec(v_dst, wv, n1, NULL, D_akv, D, force_scalar);

    const float* crow = m->rope_cos + (size_t)pos * (size_t)half;
    const float* srow = m->rope_sin + (size_t)pos * (size_t)half;
    for (int32_t kh = 0; kh < H_akv; ++kh) {
        x17_rmsnorm(k_dst + (size_t)kh * (size_t)hd, k_dst + (size_t)kh * (size_t)hd, kn, hd, eps);
    }
    x17_rope(k_dst, H_akv, hd, crow, srow);

    if (kv_only) {
        return;
    }

    for (int32_t h = 0; h < H; ++h) {
        x17_rmsnorm(q_buf + (size_t)h * (size_t)hd, q_buf + (size_t)h * (size_t)hd, qn, hd, eps);
    }
    x17_rope(q_buf, H, hd, crow, srow);

    float scale = 1.0f / sqrtf((float)hd);
    int32_t n_span = pos - s0 + 1;
    int32_t n_ind = (H < 2) ? H : 2;
    int32_t use_ind = (tok_hist != NULL && ind_scale != NULL) ? 1 : 0;

    for (int32_t h = 0; h < H; ++h) {
        int32_t kh = h / gsz;
        const float* qh = q_buf + (size_t)h * (size_t)hd;
        int32_t h_ind = (use_ind && h < n_ind) ? 1 : 0;
        float h_ind_val = h_ind ? ind_scale[h] : 0.0f;
        float mx = -FLT_MAX;
        for (int32_t idx = 0; idx < n_span; ++idx) {
            int32_t s = s0 + idx;
            if (valid_mask && !valid_mask[s]) {
                scores[idx] = -FLT_MAX;
                continue;
            }
            int32_t s_slot = (ring_mod > 0) ? (s % ring_mod) : s;
            const float* ks = k_cache + (size_t)s_slot * (size_t)D_akv + (size_t)kh * (size_t)hd;
            float sc = x17_dot(qh, ks, hd, force_scalar) * scale;
            if (h_ind && s > 0 && cur_tok == tok_hist[s - 1]) {
                sc += h_ind_val;
            }
            scores[idx] = sc;
            if (sc > mx) mx = sc;
        }
        float denom = 0.0f;
        for (int32_t idx = 0; idx < n_span; ++idx) {
            int32_t s = s0 + idx;
            if (valid_mask && !valid_mask[s]) {
                scores[idx] = 0.0f;
                continue;
            }
            float w = expf(scores[idx] - mx);
            scores[idx] = w;
            denom += w;
        }
        float inv_d = 1.0f / (denom > 1e-30f ? denom : 1e-30f);
        float* ctx_h = ctx_buf + (size_t)h * (size_t)hd;
        for (int32_t j = 0; j < hd; ++j) ctx_h[j] = 0.0f;
        for (int32_t idx = 0; idx < n_span; ++idx) {
            float w = scores[idx] * inv_d;
            if (w == 0.0f) continue;
            int32_t s = s0 + idx;
            int32_t s_slot = (ring_mod > 0) ? (s % ring_mod) : s;
            const float* vs = v_cache + (size_t)s_slot * (size_t)D_akv + (size_t)kh * (size_t)hd;
            for (int32_t j = 0; j < hd; ++j) {
                ctx_h[j] += w * vs[j];
            }
        }
    }

    x17_matvec(out_attn, wo, ctx_buf, NULL, D, D, force_scalar);
}

static void x17_delta_block_pos(
    float* out_mk,            /* [D], NULL if state_only */
    float* S_mat,
    float* prev_n1,           /* [D], updated in-place for _causal_surprise (optional) */
    const float* n1,
    const X17Model* m,
    const float* mq,
    const float* mk,
    const float* mv,
    const float* mg,
    const float* mrw,
    const float* mrb,
    const float* surp_scale,
    const float* mo,
    float extra_conflict,     /* 0.0f for global, 0.5f * conflict for reasoner */
    int32_t ablation_mode,
    int32_t force_scalar,
    float* scratch_delta      /* [5*TK + 3*Hkv + 2*K] */
) {
    const x17_config_t* c = &m->cfg;
    int32_t D   = c->d_model;
    int32_t Hkv = c->n_kv_heads;
    int32_t K   = c->d_kv;
    int32_t TK  = Hkv * K;
    int32_t use_tr  = (c->flags & X17_FLAG_USE_TRUST_RESET) != 0u;
    int32_t use_mem = (c->flags & X17_FLAG_USE_MEMORY) != 0u;

    if (!use_mem || ablation_mode == 1) {
        if (out_mk) memset(out_mk, 0, (size_t)D * sizeof(float));
        if (prev_n1) memcpy(prev_n1, n1, (size_t)D * sizeof(float));
        return;
    }

    float* qr    = scratch_delta;
    float* kr    = qr + TK;
    float* vr    = kr + TK;
    float* y     = vr + TK;
    float* y_eff = y  + TK;
    float* gr    = y_eff + TK;
    float* rr    = gr + 2 * Hkv;
    float* sqk   = rr + Hkv;

    x17_matvec(qr, mq, n1, NULL, TK, D, force_scalar);
    x17_matvec(kr, mk, n1, NULL, TK, D, force_scalar);
    x17_matvec(vr, mv, n1, NULL, TK, D, force_scalar);
    x17_matvec(gr, mg, n1, NULL, 2 * Hkv, D, force_scalar);
    if (use_tr) {
        x17_matvec(rr, mrw, n1, mrb, Hkv, D, force_scalar);
        if (prev_n1 && surp_scale) {
            float ss = 0.0f;
            for (int32_t i = 0; i < D; ++i) {
                float d = n1[i] - prev_n1[i];
                ss += d * d;
            }
            float surp = sqrtf(ss / (float)D + 1e-6f) + extra_conflict;
            float sc = fabsf(surp_scale[0]);
            for (int32_t h = 0; h < Hkv; ++h) {
                rr[h] -= sc * surp;
            }
        }
    }
    if (prev_n1) memcpy(prev_n1, n1, (size_t)D * sizeof(float));

    x17_delta_step(S_mat, y, qr, kr, vr, gr, use_tr ? rr : NULL, Hkv, K, use_tr, sqk);

    if (!out_mk) {
        return;
    }
    if (ablation_mode == 2) {
        for (int32_t h = 0; h < Hkv; ++h) {
            for (int32_t j = 0; j < K; ++j) {
                y_eff[h * K + j] = y[h * K + (j + 1) % K];
            }
        }
    } else {
        memcpy(y_eff, y, (size_t)TK * sizeof(float));
    }
    x17_matvec(out_mk, mo, y_eff, NULL, D, TK, force_scalar);
}

static void x17_final_heads_pos(
    const X17Model* m,
    const float* h_mix,
    float exp_steps_val,
    int32_t force_scalar,
    float* nf_buf,     /* [D] */
    float* obs_hid,    /* [D/2] */
    float* out_logits, /* [V] */
    float* out_conf,   /* optional [1] */
    float* out_exp,    /* optional [1] */
    float* out_voi,    /* optional [5] */
    float* out_obs     /* optional [D] */
) {
    const x17_config_t* c = &m->cfg;
    int32_t D = c->d_model;
    int32_t V = c->vocab_size;

    x17_rmsnorm(nf_buf, h_mix, m->final_norm, D, c->eps);
    float lscale = m->logit_scale[0];
    if (lscale < 0.25f) lscale = 0.25f;
    if (lscale > 8.0f)  lscale = 8.0f;

    x17_matvec(out_logits, m->lm_w, nf_buf, m->lm_b, V, D, force_scalar);
    for (int32_t v = 0; v < V; ++v) {
        out_logits[v] *= lscale;
    }

    if (out_conf) {
        float cdot = x17_dot(m->conf_w, nf_buf, D, force_scalar) + m->conf_b[0];
        *out_conf = sig_f(cdot);
    }
    if (out_exp) {
        *out_exp = exp_steps_val;
    }
    if (out_voi) {
        x17_matvec(out_voi, m->voi_w, nf_buf, m->voi_b, X17_VOI_DIM, D, force_scalar);
    }
    if (out_obs) {
        if (c->flags & X17_FLAG_USE_WORLD_MODEL) {
            int32_t half = D / 2;
            x17_matvec(obs_hid, m->obs0, nf_buf, NULL, half, D, force_scalar);
            for (int32_t j = 0; j < half; ++j) obs_hid[j] = silu_f(obs_hid[j]);
            x17_matvec(out_obs, m->obs2, obs_hid, NULL, D, half, force_scalar);
        } else {
            memset(out_obs, 0, (size_t)D * sizeof(float));
        }
    }
}

/* Shared Reasoner single-position, single-thought-step kernel */
typedef struct {
    float* h_in;
    float* n1;
    float* q_buf;
    float* ctx_buf;
    float* attn_out;
    float* mk_out;
    float* b_bar;
    float* b_eff;
    float* b_out;
    float* mid;
    float* n2;
    float* film_in_buf;   /* [2 * D] */
    float* film_out_buf;  /* [2 * D] */
    float* film_cat;      /* [2 * dh] */
    float* film_hid;      /* [2 * dh] */
    float* moe_out;
    float* scores;
    float* delta_scratch;
    float* hyp_scratch;
    float* moe_scratch;
} x17_reas_work_t;

static void x17_run_moe_dispatch(
    float* out,
    const float* x,
    const X17Model* m,
    int32_t force_scalar,
    float* moe_scratch
) {
    const x17_config_t* c = &m->cfg;
    int32_t D = c->d_model;
    int32_t E = c->n_experts;
    int32_t df = c->d_ff;
    size_t e_stride = (size_t)df * (size_t)D;

    if (c->flags & X17_FLAG_DENSE_SHARED_MOE) {
        x17_swiglu(out, x, m->r_wg, m->r_wu, m->r_wd, D, df, force_scalar, moe_scratch);
        return;
    }
    if (c->flags & X17_FLAG_SOFT_ALL_MOE) {
        float* rlog = moe_scratch;
        float* praw = rlog + E;
        float* sw_buf = praw + E;
        float* fe = sw_buf + 2 * df;
        float inv_sd = 1.0f / sqrtf((float)D);
        for (int32_t e = 0; e < E; ++e) {
            rlog[e] = x17_dot(m->r_cent + (size_t)e * (size_t)D, x, D, force_scalar) * inv_sd;
        }
        x17_softmax_f32(praw, rlog, E);
        memset(out, 0, (size_t)D * sizeof(float));
        for (int32_t e = 0; e < E; ++e) {
            x17_swiglu(
                fe, x,
                m->r_wg + (size_t)e * e_stride,
                m->r_wu + (size_t)e * e_stride,
                m->r_wd + (size_t)e * e_stride,
                D, df, force_scalar, sw_buf
            );
            float w = praw[e];
            for (int32_t i = 0; i < D; ++i) out[i] += w * fe[i];
        }
        return;
    }
    int32_t use_me = (c->flags & X17_FLAG_USE_MOE) != 0u;
    x17_sparse_top2_moe(
        out, x, m->r_cent, m->r_wg, m->r_wu, m->r_wd,
        D, E, c->top_k, df,
        c->rare_expert_floor, c->moe_grad_eps, use_me, force_scalar,
        moe_scratch, NULL
    );
}

static void x17_reasoner_halted_ctx_step(
    const X17Model* m,
    x17_state_t* st,
    int32_t pos,
    int32_t step,
    int32_t ablation_mode,
    const float* h_cur,  /* [D] frozen */
    const x17_reas_work_t* w
) {
    const x17_config_t* c = &m->cfg;
    int32_t D      = c->d_model;
    int32_t Hkv    = c->n_kv_heads;
    int32_t K      = c->d_kv;
    int32_t fsc    = st->force_scalar;
    int32_t use_ra = (c->flags & X17_FLAG_REASONER_ATTN) != 0u;

    /* Halted tokens keep x_r = h_cur (frozen) while still feeding causal KV, S_reas, prev_n1 & pool_acc */
    x17_rmsnorm(w->n1, h_cur, m->r_n1, D, c->eps);
    if (use_ra) {
        size_t hd    = (size_t)(D / c->n_heads);
        size_t D_akv = (size_t)c->n_attn_kv_heads * hd;
        size_t k_off = (size_t)step * (size_t)st->max_seq_cap * D_akv;
        uint8_t* vmask = st->reas_valid + (size_t)step * (size_t)st->max_seq_cap;
        vmask[pos] = 1u;
        x17_gqa_attn_pos(
            w->attn_out, w->n1, pos, 0, 0, vmask, NULL, 0, NULL, 1,
            st->reas_k_cache + k_off, st->reas_v_cache + k_off,
            m, m->r_qn, m->r_kn, m->r_wq, m->r_wk, m->r_wv, m->r_wo,
            fsc, w->q_buf, w->ctx_buf, w->scores
        );
    }
    float* S_step = st->S_reas + (size_t)step * (size_t)Hkv * (size_t)K * (size_t)K;
    float* rp_step = st->r_prev_n1 + (size_t)step * (size_t)D;
    x17_delta_block_pos(
        NULL, S_step, rp_step, w->n1, m,
        m->r_mkq, m->r_mkk, m->r_mkv, m->r_mkg, m->r_mkrw, m->r_mkrb, m->r_surp_scale, m->r_mko,
        0.0f, ablation_mode, fsc, w->delta_scratch
    );
    float* pa = st->pool_acc + (size_t)step * (size_t)D;
    st->pool_cnt[step] += 1;
    for (int32_t i = 0; i < D; ++i) pa[i] += h_cur[i];
}

static void x17_reasoner_pos_step(
    const X17Model* m,
    x17_state_t* st,
    int32_t pos,
    int32_t step,
    int32_t K_max,
    int32_t ablation_mode,
    int32_t defer_tee_finalize, /* nonzero in seq mode for exact sequence-level min check */
    float* h_cur,               /* [D], updated in-place */
    const float* h_glob,        /* [D] */
    float* hyp_H,               /* [M, d_hyp], updated in-place */
    float* hyp_log_w,           /* [M], updated in-place */
    float* h_mix,               /* [D], accumulated in-place */
    float* rem_io,              /* [1], updated in-place */
    float* exps_io,             /* [1], accumulated in-place */
    float* last_pk_out,         /* [1], optional: stores pk for deferred tee check */
    uint8_t* halted_io,         /* [1], updated in-place */
    const x17_reas_work_t* w
) {
    const x17_config_t* c = &m->cfg;
    int32_t D      = c->d_model;
    int32_t Hkv    = c->n_kv_heads;
    int32_t K      = c->d_kv;
    int32_t M      = c->n_hypotheses;
    int32_t dh     = c->d_hyp;
    int32_t fsc    = st->force_scalar;
    int32_t use_ra = (c->flags & X17_FLAG_REASONER_ATTN) != 0u;
    int32_t use_fl = (c->flags & X17_FLAG_USE_FILM) != 0u;
    int32_t fix_d  = (c->flags & X17_FLAG_FIXED_DEPTH) != 0u;
    int32_t fin_st = (c->flags & X17_FLAG_FINAL_STEP) != 0u;
    int32_t use_vs = (c->flags & X17_FLAG_USE_VERIFIER_STOP) != 0u;
    int32_t tok_ad = (c->flags & X17_FLAG_TOKEN_ADAPTIVE) != 0u;
    int32_t tee    = (c->flags & X17_FLAG_TRUE_EARLY_EXIT) != 0u;

    const float* se_base = (step < c->max_thought_steps)
        ? (m->step_emb + (size_t)step * (size_t)D)
        : (m->step_emb + (size_t)(c->max_thought_steps - 1) * (size_t)D);
    const float* se_sin = st->step_sin_emb + (size_t)step * (size_t)D;

    /* 1. Pre-belief hypothesis summary + FiLM(step_film_emb + sin_emb, hyp_prev) */
    if (use_fl) {
        const float* sf_base = (step < c->max_thought_steps)
            ? (m->step_film_emb + (size_t)step * (size_t)dh)
            : (m->step_film_emb + (size_t)(c->max_thought_steps - 1) * (size_t)dh);
        const float* sf_sin = st->step_film_sin_emb + (size_t)step * (size_t)dh;
        for (int32_t j = 0; j < dh; ++j) w->film_cat[j] = sf_base[j] + sf_sin[j];
        x17_hyp_summarize(w->film_cat + dh, hyp_H, hyp_log_w, M, dh, w->hyp_scratch);
        x17_matvec(w->film_hid, m->r_film_hid_w, w->film_cat, m->r_film_hid_b, 2 * dh, 2 * dh, fsc);
        for (int32_t j = 0; j < 2 * dh; ++j) w->film_hid[j] = silu_f(w->film_hid[j]);
        x17_matvec(w->film_in_buf,  m->r_film_in_w,  w->film_hid, m->r_film_in_b,  2 * D, 2 * dh, fsc);
        x17_matvec(w->film_out_buf, m->r_film_out_w, w->film_hid, m->r_film_out_b, 2 * D, 2 * dh, fsc);
        for (int32_t i = 0; i < D; ++i) {
            float g_in = 0.5f * tanhf(w->film_in_buf[i]);
            float b_in = w->film_in_buf[D + i];
            float base_in = h_cur[i] + 0.25f * h_glob[i];
            w->h_in[i] = (1.0f + g_in) * base_in + b_in + se_base[i] + se_sin[i];
        }
    } else {
        for (int32_t i = 0; i < D; ++i) {
            w->h_in[i] = h_cur[i] + 0.25f * h_glob[i] + se_base[i] + se_sin[i];
        }
    }

    x17_rmsnorm(w->n1, w->h_in, m->r_n1, D, c->eps);

    if (use_ra) {
        size_t hd    = (size_t)(D / c->n_heads);
        size_t D_akv = (size_t)c->n_attn_kv_heads * hd;
        size_t k_off = (size_t)step * (size_t)st->max_seq_cap * D_akv;
        uint8_t* vmask = st->reas_valid + (size_t)step * (size_t)st->max_seq_cap;
        vmask[pos] = 1u;
        x17_gqa_attn_pos(
            w->attn_out, w->n1, pos, 0, 0, vmask, NULL, 0, NULL, 0,
            st->reas_k_cache + k_off, st->reas_v_cache + k_off,
            m, m->r_qn, m->r_kn, m->r_wq, m->r_wk, m->r_wv, m->r_wo,
            fsc, w->q_buf, w->ctx_buf, w->scores
        );
    } else {
        memset(w->attn_out, 0, (size_t)D * sizeof(float));
    }

    /* 2. Multi-Hypothesis Belief Bank update (returns active_conflict for reasoner trust_reset!) */
    float conflict = 0.0f;
    x17_multi_hyp_step(
        hyp_H, hyp_log_w, w->b_bar, &conflict, w->n1,
        m->r_hyp_obs_w, m->r_hyp_cand_w, m->r_hyp_cand_b,
        m->r_hyp_pred_w, m->r_hyp_pred_b, m->r_hyp_evid_w,
        m->r_hyp_gx_w, m->r_hyp_gx_b, m->r_hyp_gh_w,
        m->r_hyp_scalars,
        M, dh, D, fsc, w->hyp_scratch
    );

    if (ablation_mode == 1) {
        memset(w->b_eff, 0, (size_t)dh * sizeof(float));
    } else if (ablation_mode == 2) {
        for (int32_t j = 0; j < dh; ++j) w->b_eff[j] = w->b_bar[(j + 1) % dh];
    } else {
        memcpy(w->b_eff, w->b_bar, (size_t)dh * sizeof(float));
    }
    x17_matvec(w->b_out, m->r_hyp_out_w, w->b_eff, NULL, D, dh, fsc);

    /* 3. Delta-State step with surprise + 0.5 * active_conflict */
    float* S_step = st->S_reas + (size_t)step * (size_t)Hkv * (size_t)K * (size_t)K;
    float* rp_step = st->r_prev_n1 + (size_t)step * (size_t)D;
    x17_delta_block_pos(
        w->mk_out, S_step, rp_step, w->n1, m,
        m->r_mkq, m->r_mkk, m->r_mkv, m->r_mkg, m->r_mkrw, m->r_mkrb, m->r_surp_scale, m->r_mko,
        0.5f * conflict, ablation_mode, fsc, w->delta_scratch
    );

    /* 4. Residual + RMSNorm2 + MoE + post-MoE FiLM */
    for (int32_t i = 0; i < D; ++i) {
        w->mid[i] = w->h_in[i] + w->attn_out[i] + w->mk_out[i] + w->b_out[i];
    }
    x17_rmsnorm(w->n2, w->mid, m->r_n2, D, c->eps);
    x17_run_moe_dispatch(w->moe_out, w->n2, m, fsc, w->moe_scratch);

    if (use_fl) {
        for (int32_t i = 0; i < D; ++i) {
            float g_out = 0.5f * tanhf(w->film_out_buf[i]);
            float b_out = w->film_out_buf[D + i];
            h_cur[i] = (1.0f + g_out) * (w->mid[i] + w->moe_out[i]) + b_out;
        }
    } else {
        for (int32_t i = 0; i < D; ++i) {
            h_cur[i] = w->mid[i] + w->moe_out[i];
        }
    }

    /* 5. Halting (matches HyperionX17.forward_with_meta exactly across all 5 depth_modes!) */
    float ve = sig_f(x17_dot(m->verif_w, h_cur, D, fsc) + m->verif_b[0]);
    float pk = 0.0f;
    if (fix_d) {
        pk = 1.0f / (float)K_max;
    } else if (fin_st) {
        pk = (step + 1 == K_max) ? 1.0f : 0.0f;
        if (step + 1 == K_max) {
            memcpy(h_mix, h_cur, (size_t)D * sizeof(float));
            *exps_io = (float)K_max;
        }
        if (last_pk_out) *last_pk_out = pk;
        return;
    } else {
        float* pa = st->pool_acc + (size_t)step * (size_t)D;
        st->pool_cnt[step] += 1;
        float inv_cnt = 1.0f / (float)st->pool_cnt[step];
        float hl = m->halt_b[0];
        for (int32_t i = 0; i < D; ++i) {
            pa[i] += h_cur[i];
            hl += m->halt_w[i] * (pa[i] * inv_cnt);
        }
        if (use_vs) {
            hl += m->halt_vw[0] * (ve - 0.5f);
        }
        float lam = (step + 1 == K_max) ? 1.0f : sig_f(hl);
        if (tok_ad) {
            float pk_raw = (*rem_io) * lam;
            float rem_after = (*rem_io) * (1.0f - lam);
            int32_t newly_halted = (((1.0f - rem_after) >= c->halt_threshold) || (step + 1 == K_max)) ? 1 : 0;
            if (newly_halted) {
                pk = *rem_io;
                *rem_io = 0.0f;
                *halted_io = 1u;
            } else {
                pk = pk_raw;
                *rem_io = rem_after;
            }
        } else {
            pk = (*rem_io) * lam;
            *rem_io = (*rem_io) * (1.0f - lam);
            if (tee && !defer_tee_finalize && (1.0f - *rem_io) >= c->halt_threshold) {
                /* Single-token streaming true_early_exit matching PyTorch break formula */
                float pk_tot = pk + *rem_io;
                for (int32_t i = 0; i < D; ++i) h_mix[i] += pk_tot * h_cur[i];
                *exps_io += pk_tot * (float)(step + 1);
                *halted_io = 1u;
                if (last_pk_out) *last_pk_out = pk_tot;
                return;
            }
        }
    }

    for (int32_t i = 0; i < D; ++i) {
        h_mix[i] += pk * h_cur[i];
    }
    if (!defer_tee_finalize || !tee) {
        *exps_io += pk * (float)(step + 1);
    }
    if (last_pk_out) *last_pk_out = pk;
}

static int x17_alloc_reas_work(x17_arena_t* a, const x17_config_t* c, int32_t max_seq_cap, x17_reas_work_t* w) {
    size_t D   = (size_t)c->d_model;
    size_t Hkv = (size_t)c->n_kv_heads;
    size_t K   = (size_t)c->d_kv;
    size_t TK  = Hkv * K;
    size_t M   = (size_t)c->n_hypotheses;
    size_t dh  = (size_t)c->d_hyp;
    size_t E   = (size_t)c->n_experts;
    size_t df  = (size_t)c->d_ff;

    size_t hyp_sz = 6u * dh + 4u * M * dh + 12u * M + M * M;

    w->h_in          = (float*)x17_arena_alloc(a, D * sizeof(float));
    w->n1            = (float*)x17_arena_alloc(a, D * sizeof(float));
    w->q_buf         = (float*)x17_arena_alloc(a, D * sizeof(float));
    w->ctx_buf       = (float*)x17_arena_alloc(a, D * sizeof(float));
    w->attn_out      = (float*)x17_arena_alloc(a, D * sizeof(float));
    w->mk_out        = (float*)x17_arena_alloc(a, D * sizeof(float));
    w->b_bar         = (float*)x17_arena_alloc(a, dh * sizeof(float));
    w->b_eff         = (float*)x17_arena_alloc(a, dh * sizeof(float));
    w->b_out         = (float*)x17_arena_alloc(a, D * sizeof(float));
    w->mid           = (float*)x17_arena_alloc(a, D * sizeof(float));
    w->n2            = (float*)x17_arena_alloc(a, D * sizeof(float));
    w->film_in_buf   = (float*)x17_arena_alloc(a, 2u * D * sizeof(float));
    w->film_out_buf  = (float*)x17_arena_alloc(a, 2u * D * sizeof(float));
    w->film_cat      = (float*)x17_arena_alloc(a, 2u * dh * sizeof(float));
    w->film_hid      = (float*)x17_arena_alloc(a, 2u * dh * sizeof(float));
    w->moe_out       = (float*)x17_arena_alloc(a, D * sizeof(float));
    w->scores        = (float*)x17_arena_alloc(a, (size_t)max_seq_cap * sizeof(float));
    w->delta_scratch = (float*)x17_arena_alloc(a, (5u * TK + 3u * Hkv + 2u * K) * sizeof(float));
    w->hyp_scratch   = (float*)x17_arena_alloc(a, hyp_sz * sizeof(float));
    w->moe_scratch   = (float*)x17_arena_alloc(a, (5u * E + 2u * df + D) * sizeof(float));

    return (w->h_in && w->n1 && w->q_buf && w->ctx_buf && w->attn_out && w->mk_out &&
            w->b_bar && w->b_eff && w->b_out && w->mid && w->n2 &&
            w->film_in_buf && w->film_out_buf && w->film_cat && w->film_hid &&
            w->moe_out && w->scores && w->delta_scratch && w->hyp_scratch && w->moe_scratch);
}

/* ============================================================================
 * Public Streaming Step: x17_step_token (Zero malloc/free, O(1) Delta-State!)
 * ============================================================================ */

X17_API x17_status_t x17_step_token(
    const X17Model* m,
    x17_state_t* st,
    int32_t token,
    int32_t max_k,
    int32_t ablation_mode,
    float* out_logits,
    float* out_conf,
    float* out_exp_steps,
    float* out_voi_logits,
    float* out_obs_pred
) {
    if (!m || !st || !out_logits) return X17_ERR_ARG;
    if (st->model != m) return X17_ERR_ARG;
    const x17_config_t* c = &m->cfg;
    int32_t pos = st->pos;
    if (pos < 0 || pos >= st->max_seq_cap) return X17_ERR_DIM;

    int32_t K_max = (max_k > 0) ? max_k : c->max_thought_steps;
    if (K_max <= 0 || K_max > st->max_k_cap) return X17_ERR_DIM;

    int32_t D   = c->d_model;
    int32_t V   = c->vocab_size;
    int32_t dfb = c->d_ff_block;
    int32_t rr  = c->rel_rank;
    int32_t M   = c->n_hypotheses;
    int32_t dh  = c->d_hyp;
    int32_t fsc = st->force_scalar;

    int32_t tok = token;
    if (tok < 0) tok = 0;
    if (tok >= V) tok = V - 1;

    size_t mark = x17_arena_mark(&st->scratch);
    x17_reas_work_t w;
    if (!x17_alloc_reas_work(&st->scratch, c, st->max_seq_cap, &w)) {
        x17_arena_restore(&st->scratch, mark);
        return X17_ERR_OOM;
    }
    float* h_cur   = (float*)x17_arena_alloc(&st->scratch, (size_t)D * sizeof(float));
    float* h_glob  = (float*)x17_arena_alloc(&st->scratch, (size_t)D * sizeof(float));
    float* h_mix   = (float*)x17_arena_alloc(&st->scratch, (size_t)D * sizeof(float));
    float* sw_buf  = (float*)x17_arena_alloc(&st->scratch, 2u * (size_t)dfb * sizeof(float));
    float* rel_buf = (float*)x17_arena_alloc(&st->scratch, 2u * (size_t)rr * sizeof(float));
    if (!h_cur || !h_glob || !h_mix || !sw_buf || !rel_buf) {
        x17_arena_restore(&st->scratch, mark);
        return X17_ERR_OOM;
    }

    /* 1. Stem: Byte embedding + optional rolling Causal Conv1d (k=3, 5) */
    st->tok_hist[pos] = tok;
    const float* emb_tok = m->byte_emb + (size_t)tok * (size_t)D;
    memcpy(st->conv_ring + (size_t)(pos % 5) * (size_t)D, emb_tok, (size_t)D * sizeof(float));
    if (c->flags & X17_FLAG_USE_CONV_STEM) {
        x17_causal_conv_stem_step(
            h_cur, st->conv_ring, pos, emb_tok,
            m->conv3_w, m->conv3_b, m->conv5_w, m->conv5_b,
            D, c->conv_groups
        );
    } else {
        memcpy(h_cur, emb_tok, (size_t)D * sizeof(float));
    }

    int32_t use_ind = (c->flags & X17_FLAG_USE_INDUCTION_BIAS) != 0u;

    /* 2. Local Block: rolling window causal GQA RoPE SDPA + SwiGLU */
    x17_rmsnorm(w.n1, h_cur, m->l_n1, D, c->eps);
    int32_t loc_s0 = (pos - c->window + 1 > 0) ? (pos - c->window + 1) : 0;
    x17_gqa_attn_pos(
        w.attn_out, w.n1, pos, loc_s0, c->window, NULL,
        use_ind ? st->tok_hist : NULL, tok, use_ind ? m->l_ind_scale : NULL, 0,
        st->loc_k_ring, st->loc_v_ring,
        m, m->l_qn, m->l_kn, m->l_wq, m->l_wk, m->l_wv, m->l_wo,
        fsc, w.q_buf, w.ctx_buf, w.scores
    );
    for (int32_t i = 0; i < D; ++i) h_cur[i] += w.attn_out[i];
    x17_rmsnorm(w.n2, h_cur, m->l_n2, D, c->eps);
    x17_swiglu(w.moe_out, w.n2, m->l_wg, m->l_wu, m->l_wd, D, dfb, fsc, sw_buf);
    for (int32_t i = 0; i < D; ++i) h_cur[i] += w.moe_out[i];

    /* 3. Global Block: Global GQA SDPA + Bilinear Rel Gate + O(1) Delta-State + SwiGLU */
    x17_rmsnorm(w.n1, h_cur, m->g_n1, D, c->eps);
    x17_gqa_attn_pos(
        w.attn_out, w.n1, pos, 0, 0, NULL,
        use_ind ? st->tok_hist : NULL, tok, use_ind ? m->g_ind_scale : NULL, 0,
        st->glob_k_cache, st->glob_v_cache,
        m, m->g_qn, m->g_kn, m->g_wq, m->g_wk, m->g_wv, m->g_wo,
        fsc, w.q_buf, w.ctx_buf, w.scores
    );
    if (c->flags & X17_FLAG_USE_REL_GATE) {
        float* ra = rel_buf;
        float* rb = rel_buf + rr;
        x17_matvec(ra, m->g_rela, w.n1, NULL, rr, D, fsc);
        x17_matvec(rb, m->g_relb, w.n1, NULL, rr, D, fsc);
        for (int32_t j = 0; j < rr; ++j) ra[j] = silu_f(ra[j]) * rb[j];
        x17_matvec(w.b_out, m->g_relo, ra, NULL, D, rr, fsc);
    } else {
        memset(w.b_out, 0, (size_t)D * sizeof(float));
    }
    x17_delta_block_pos(
        w.mk_out, st->S_glob, st->g_prev_n1, w.n1, m,
        m->g_mkq, m->g_mkk, m->g_mkv, m->g_mkg, m->g_mkrw, m->g_mkrb, m->g_surp_scale, m->g_mko,
        0.0f, ablation_mode, fsc, w.delta_scratch
    );
    for (int32_t i = 0; i < D; ++i) {
        h_glob[i] = h_cur[i] + w.attn_out[i] + w.b_out[i] + w.mk_out[i];
    }
    x17_rmsnorm(w.n2, h_glob, m->g_n2, D, c->eps);
    x17_swiglu(w.moe_out, w.n2, m->g_wg, m->g_wu, m->g_wd, D, dfb, fsc, sw_buf);
    for (int32_t i = 0; i < D; ++i) h_glob[i] += w.moe_out[i];

    /* 4. Shared-Weight Recurrent Reasoner Loop (k = 0 .. K_max - 1) */
    memcpy(h_cur, h_glob, (size_t)D * sizeof(float));
    memset(h_mix, 0, (size_t)D * sizeof(float));
    if (!(c->flags & X17_FLAG_PERSIST_BELIEF)) {
        (void)M; (void)dh;
        x17_reset_hyp_slot(m, st->hyp_H, st->hyp_log_w);
    }

    float rem = 1.0f;
    float exps = 0.0f;
    uint8_t halted = 0u;
    int32_t tok_ad = (c->flags & X17_FLAG_TOKEN_ADAPTIVE) != 0u;

    for (int32_t step = 0; step < K_max; ++step) {
        if (halted) {
            if (tok_ad) {
                /* Match PyTorch token_adaptive frozen-context causal update for future active tokens */
                x17_reasoner_halted_ctx_step(m, st, pos, step, ablation_mode, h_cur, &w);
            } else if (c->flags & X17_FLAG_REASONER_ATTN) {
                st->reas_valid[(size_t)step * (size_t)st->max_seq_cap + (size_t)pos] = 0u;
            }
            continue;
        }
        x17_reasoner_pos_step(
            m, st, pos, step, K_max, ablation_mode, 0,
            h_cur, h_glob, st->hyp_H, st->hyp_log_w,
            h_mix, &rem, &exps, NULL, &halted, &w
        );
    }

    /* 5. Final Heads */
    x17_final_heads_pos(
        m, h_mix, exps, fsc,
        w.n1, w.n2,
        out_logits, out_conf, out_exp_steps, out_voi_logits, out_obs_pred
    );

    st->pos = pos + 1;
    x17_arena_restore(&st->scratch, mark);
    return X17_OK;
}

/* ============================================================================
 * Public Sequence Prefill: x17_forward_seq (Zero malloc/free, Exact Parity!)
 * ============================================================================ */

static x17_status_t x17_forward_seq_internal(
    const X17Model* m,
    x17_state_t* st,
    const int32_t* tokens,
    int32_t seq_len,
    int32_t max_k,
    int32_t ablation_mode,
    int32_t last_token_only,
    float* out_logits,
    float* out_conf,
    float* out_exp_steps,
    float* out_voi_logits,
    float* out_obs_pred
) {
    if (!m || !st || !tokens || !out_logits) return X17_ERR_ARG;
    if (st->model != m) return X17_ERR_ARG;
    if (seq_len <= 0) return X17_ERR_DIM;

    const x17_config_t* c = &m->cfg;
    int32_t t_base = st->pos;
    if (t_base < 0 || t_base > st->max_seq_cap - seq_len) return X17_ERR_DIM;

    int32_t K_max = (max_k > 0) ? max_k : c->max_thought_steps;
    if (K_max <= 0 || K_max > st->max_k_cap) return X17_ERR_DIM;

    int32_t D   = c->d_model;
    int32_t V   = c->vocab_size;
    int32_t dfb = c->d_ff_block;
    int32_t rr  = c->rel_rank;
    int32_t M   = c->n_hypotheses;
    int32_t dh  = c->d_hyp;
    int32_t fsc = st->force_scalar;

    /* Persistent cross-token belief evolves strictly sequentially across tokens */
    if (c->flags & X17_FLAG_PERSIST_BELIEF) {
        size_t mark = x17_arena_mark(&st->scratch);
        float* tmp_logits = last_token_only ? (float*)x17_arena_alloc(&st->scratch, (size_t)V * sizeof(float)) : NULL;
        if (last_token_only && !tmp_logits) {
            x17_arena_restore(&st->scratch, mark);
            return X17_ERR_OOM;
        }
        for (int32_t i = 0; i < seq_len; ++i) {
            int32_t is_last = (i + 1 == seq_len);
            float* lg_dst = last_token_only ? (is_last ? out_logits : tmp_logits)
                                            : (out_logits + (size_t)i * (size_t)V);
            float* cf_dst = out_conf ? (last_token_only ? (is_last ? out_conf : NULL) : (out_conf + i)) : NULL;
            float* ex_dst = out_exp_steps ? (last_token_only ? (is_last ? out_exp_steps : NULL) : (out_exp_steps + i)) : NULL;
            float* vo_dst = out_voi_logits ? (last_token_only ? (is_last ? out_voi_logits : NULL) : (out_voi_logits + (size_t)i * (size_t)X17_VOI_DIM)) : NULL;
            float* ob_dst = out_obs_pred ? (last_token_only ? (is_last ? out_obs_pred : NULL) : (out_obs_pred + (size_t)i * (size_t)D)) : NULL;
            x17_status_t rc = x17_step_token(
                m, st, tokens[i], K_max, ablation_mode,
                lg_dst, cf_dst, ex_dst, vo_dst, ob_dst
            );
            if (rc != X17_OK) {
                x17_arena_restore(&st->scratch, mark);
                return rc;
            }
        }
        x17_arena_restore(&st->scratch, mark);
        return X17_OK;
    }

    size_t mark = x17_arena_mark(&st->scratch);
    x17_reas_work_t w;
    if (!x17_alloc_reas_work(&st->scratch, c, st->max_seq_cap, &w)) {
        x17_arena_restore(&st->scratch, mark);
        return X17_ERR_OOM;
    }

    size_t T = (size_t)seq_len;
    float* h_cur    = (float*)x17_arena_alloc(&st->scratch, T * (size_t)D * sizeof(float));
    float* h_glob   = (float*)x17_arena_alloc(&st->scratch, T * (size_t)D * sizeof(float));
    float* h_mix    = (float*)x17_arena_alloc(&st->scratch, T * (size_t)D * sizeof(float));
    float* hyp_H_s  = (float*)x17_arena_alloc(&st->scratch, T * (size_t)M * (size_t)dh * sizeof(float));
    float* hyp_lw_s = (float*)x17_arena_alloc(&st->scratch, T * (size_t)M * sizeof(float));
    float* rem_s    = (float*)x17_arena_alloc(&st->scratch, T * sizeof(float));
    float* exps_s   = (float*)x17_arena_alloc(&st->scratch, T * sizeof(float));
    float* pk_s     = (float*)x17_arena_alloc(&st->scratch, T * sizeof(float));
    uint8_t* halt_s = (uint8_t*)x17_arena_alloc(&st->scratch, T * sizeof(uint8_t));
    float* sw_buf   = (float*)x17_arena_alloc(&st->scratch, 2u * (size_t)dfb * sizeof(float));
    float* rel_buf  = (float*)x17_arena_alloc(&st->scratch, 2u * (size_t)rr * sizeof(float));

    if (!h_cur || !h_glob || !h_mix || !hyp_H_s || !hyp_lw_s || !rem_s || !exps_s || !pk_s || !halt_s || !sw_buf || !rel_buf) {
        x17_arena_restore(&st->scratch, mark);
        return X17_ERR_OOM;
    }

    int32_t use_conv = (c->flags & X17_FLAG_USE_CONV_STEM) != 0u;
    int32_t use_ind  = (c->flags & X17_FLAG_USE_INDUCTION_BIAS) != 0u;

    /* Stage 1: Stem (Byte embedding + optional causal Conv1d k=3, 5 with rolling ring update) */
    for (int32_t i = 0; i < seq_len; ++i) {
        int32_t pos = t_base + i;
        int32_t tok = tokens[i];
        if (tok < 0) tok = 0;
        if (tok >= V) tok = V - 1;
        st->tok_hist[pos] = tok;
        const float* emb_tok = m->byte_emb + (size_t)tok * (size_t)D;
        memcpy(st->conv_ring + (size_t)(pos % 5) * (size_t)D, emb_tok, (size_t)D * sizeof(float));
        if (use_conv) {
            x17_causal_conv_stem_step(
                h_cur + (size_t)i * (size_t)D,
                st->conv_ring, pos, emb_tok,
                m->conv3_w, m->conv3_b, m->conv5_w, m->conv5_b,
                D, c->conv_groups
            );
        } else {
            memcpy(h_cur + (size_t)i * (size_t)D, emb_tok, (size_t)D * sizeof(float));
        }
    }

    /* Stage 2: Local Block across sequence */
    for (int32_t i = 0; i < seq_len; ++i) {
        int32_t pos = t_base + i;
        float* hi = h_cur + (size_t)i * (size_t)D;
        x17_rmsnorm(w.n1, hi, m->l_n1, D, c->eps);
        int32_t loc_s0 = (pos - c->window + 1 > 0) ? (pos - c->window + 1) : 0;
        x17_gqa_attn_pos(
            w.attn_out, w.n1, pos, loc_s0, c->window, NULL,
            use_ind ? st->tok_hist : NULL, st->tok_hist[pos], use_ind ? m->l_ind_scale : NULL, 0,
            st->loc_k_ring, st->loc_v_ring,
            m, m->l_qn, m->l_kn, m->l_wq, m->l_wk, m->l_wv, m->l_wo,
            fsc, w.q_buf, w.ctx_buf, w.scores
        );
        for (int32_t j = 0; j < D; ++j) hi[j] += w.attn_out[j];
        x17_rmsnorm(w.n2, hi, m->l_n2, D, c->eps);
        x17_swiglu(w.moe_out, w.n2, m->l_wg, m->l_wu, m->l_wd, D, dfb, fsc, sw_buf);
        for (int32_t j = 0; j < D; ++j) hi[j] += w.moe_out[j];
    }

    /* Stage 3: Global Block across sequence */
    for (int32_t i = 0; i < seq_len; ++i) {
        int32_t pos = t_base + i;
        const float* hi = h_cur  + (size_t)i * (size_t)D;
        float* hg       = h_glob + (size_t)i * (size_t)D;
        x17_rmsnorm(w.n1, hi, m->g_n1, D, c->eps);
        x17_gqa_attn_pos(
            w.attn_out, w.n1, pos, 0, 0, NULL,
            use_ind ? st->tok_hist : NULL, st->tok_hist[pos], use_ind ? m->g_ind_scale : NULL, 0,
            st->glob_k_cache, st->glob_v_cache,
            m, m->g_qn, m->g_kn, m->g_wq, m->g_wk, m->g_wv, m->g_wo,
            fsc, w.q_buf, w.ctx_buf, w.scores
        );
        if (c->flags & X17_FLAG_USE_REL_GATE) {
            float* ra = rel_buf;
            float* rb = rel_buf + rr;
            x17_matvec(ra, m->g_rela, w.n1, NULL, rr, D, fsc);
            x17_matvec(rb, m->g_relb, w.n1, NULL, rr, D, fsc);
            for (int32_t j = 0; j < rr; ++j) ra[j] = silu_f(ra[j]) * rb[j];
            x17_matvec(w.b_out, m->g_relo, ra, NULL, D, rr, fsc);
        } else {
            memset(w.b_out, 0, (size_t)D * sizeof(float));
        }
        x17_delta_block_pos(
            w.mk_out, st->S_glob, st->g_prev_n1, w.n1, m,
            m->g_mkq, m->g_mkk, m->g_mkv, m->g_mkg, m->g_mkrw, m->g_mkrb, m->g_surp_scale, m->g_mko,
            0.0f, ablation_mode, fsc, w.delta_scratch
        );
        for (int32_t j = 0; j < D; ++j) {
            hg[j] = hi[j] + w.attn_out[j] + w.b_out[j] + w.mk_out[j];
        }
        x17_rmsnorm(w.n2, hg, m->g_n2, D, c->eps);
        x17_swiglu(w.moe_out, w.n2, m->g_wg, m->g_wu, m->g_wd, D, dfb, fsc, sw_buf);
        for (int32_t j = 0; j < D; ++j) hg[j] += w.moe_out[j];
    }

    /* Stage 4: Shared-Weight Recurrent Reasoner (step-major over sequence) */
    memcpy(h_cur, h_glob, T * (size_t)D * sizeof(float));
    memset(h_mix, 0, T * (size_t)D * sizeof(float));
    for (int32_t i = 0; i < seq_len; ++i) {
        rem_s[i] = 1.0f;
        exps_s[i] = 0.0f;
        pk_s[i] = 0.0f;
        halt_s[i] = 0u;
        x17_reset_hyp_slot(
            m,
            hyp_H_s + (size_t)i * (size_t)M * (size_t)dh,
            hyp_lw_s + (size_t)i * (size_t)M
        );
    }

    int32_t tok_ad = (c->flags & X17_FLAG_TOKEN_ADAPTIVE) != 0u;
    int32_t tee    = (c->flags & X17_FLAG_TRUE_EARLY_EXIT) != 0u;
    for (int32_t step = 0; step < K_max; ++step) {
        if (tok_ad && step > 0) {
            int32_t any_active = 0;
            for (int32_t i = 0; i < seq_len; ++i) {
                if (!halt_s[i]) { any_active = 1; break; }
            }
            if (!any_active) break;
        }
        for (int32_t i = 0; i < seq_len; ++i) {
            int32_t pos = t_base + i;
            if (halt_s[i]) {
                if (tok_ad) {
                    x17_reasoner_halted_ctx_step(
                        m, st, pos, step, ablation_mode,
                        h_cur + (size_t)i * (size_t)D, &w
                    );
                } else if (c->flags & X17_FLAG_REASONER_ATTN) {
                    st->reas_valid[(size_t)step * (size_t)st->max_seq_cap + (size_t)pos] = 0u;
                }
                continue;
            }
            x17_reasoner_pos_step(
                m, st, pos, step, K_max, ablation_mode, 1,
                h_cur   + (size_t)i * (size_t)D,
                h_glob  + (size_t)i * (size_t)D,
                hyp_H_s + (size_t)i * (size_t)M * (size_t)dh,
                hyp_lw_s + (size_t)i * (size_t)M,
                h_mix   + (size_t)i * (size_t)D,
                &rem_s[i], &exps_s[i], &pk_s[i], &halt_s[i], &w
            );
        }
        if (tee && !tok_ad) {
            float min_halted = 1.0f - rem_s[0];
            for (int32_t i = 1; i < seq_len; ++i) {
                float hv = 1.0f - rem_s[i];
                if (hv < min_halted) min_halted = hv;
            }
            if (min_halted >= c->halt_threshold) {
                for (int32_t i = 0; i < seq_len; ++i) {
                    float pk_tot = pk_s[i] + rem_s[i];
                    exps_s[i] += pk_tot * (float)(step + 1);
                    float* hmi = h_mix + (size_t)i * (size_t)D;
                    const float* hci = h_cur + (size_t)i * (size_t)D;
                    for (int32_t j = 0; j < D; ++j) hmi[j] += rem_s[i] * hci[j];
                }
                break;
            } else {
                for (int32_t i = 0; i < seq_len; ++i) {
                    exps_s[i] += pk_s[i] * (float)(step + 1);
                }
            }
        }
    }

    /* Persist final token's Multi-Hypothesis Belief Bank into streaming state */
    memcpy(st->hyp_H, hyp_H_s + (T - 1u) * (size_t)M * (size_t)dh, (size_t)M * (size_t)dh * sizeof(float));
    memcpy(st->hyp_log_w, hyp_lw_s + (T - 1u) * (size_t)M, (size_t)M * sizeof(float));

    /* Stage 5: Final Heads */
    if (last_token_only) {
        int32_t last = seq_len - 1;
        x17_final_heads_pos(
            m, h_mix + (size_t)last * (size_t)D, exps_s[last], fsc,
            w.n1, w.n2,
            out_logits, out_conf, out_exp_steps, out_voi_logits, out_obs_pred
        );
    } else {
        for (int32_t i = 0; i < seq_len; ++i) {
            x17_final_heads_pos(
                m, h_mix + (size_t)i * (size_t)D, exps_s[i], fsc,
                w.n1, w.n2,
                out_logits + (size_t)i * (size_t)V,
                out_conf       ? (out_conf + i) : NULL,
                out_exp_steps  ? (out_exp_steps + i) : NULL,
                out_voi_logits ? (out_voi_logits + (size_t)i * (size_t)X17_VOI_DIM) : NULL,
                out_obs_pred   ? (out_obs_pred + (size_t)i * (size_t)D) : NULL
            );
        }
    }

    st->pos = t_base + seq_len;
    x17_arena_restore(&st->scratch, mark);
    return X17_OK;
}

X17_API x17_status_t x17_forward_seq(
    const X17Model* m,
    x17_state_t* state,
    const int32_t* tokens,
    int32_t seq_len,
    int32_t max_k,
    int32_t ablation_mode,
    float* out_logits,
    float* out_conf,
    float* out_exp_steps,
    float* out_voi_logits,
    float* out_obs_pred
) {
    return x17_forward_seq_internal(
        m, state, tokens, seq_len, max_k, ablation_mode, 0,
        out_logits, out_conf, out_exp_steps, out_voi_logits, out_obs_pred
    );
}

/* ============================================================================
 * Deterministic Greedy Generation (Prefill + O(1) Streaming Decode, Zero malloc)
 * ============================================================================ */

static int32_t x17_argmax_f32(const float* x, int32_t n) {
    int32_t best = 0;
    float bv = x[0];
    for (int32_t i = 1; i < n; ++i) {
        if (x[i] > bv) {
            bv = x[i];
            best = i;
        }
    }
    return best;
}

X17_API x17_status_t x17_generate_greedy(
    const X17Model* m,
    x17_state_t* state,
    const int32_t* prompt_tokens,
    int32_t prompt_len,
    int32_t max_new_tokens,
    int32_t eos_token,
    int32_t max_k,
    int32_t ablation_mode,
    int32_t* out_tokens,
    int32_t* out_n_gen,
    float* out_mean_steps
) {
    if (!m || !state || !prompt_tokens || prompt_len <= 0 || max_new_tokens <= 0 || !out_tokens) {
        return X17_ERR_ARG;
    }
    if (state->model != m) return X17_ERR_ARG;
    if (prompt_len + max_new_tokens - 1 > state->max_seq_cap) return X17_ERR_DIM;

    x17_state_reset(state);

    size_t mark = x17_arena_mark(&state->scratch);
    float* logits_buf = (float*)x17_arena_alloc(&state->scratch, (size_t)m->cfg.vocab_size * sizeof(float));
    if (!logits_buf) {
        x17_arena_restore(&state->scratch, mark);
        return X17_ERR_OOM;
    }

    float step_sum = 0.0f;
    float cur_steps = 0.0f;

    /* Prefill prompt and obtain logits for the final prompt position */
    x17_status_t rc = x17_forward_seq_internal(
        m, state, prompt_tokens, prompt_len, max_k, ablation_mode, 1,
        logits_buf, NULL, &cur_steps, NULL, NULL
    );
    if (rc != X17_OK) {
        x17_arena_restore(&state->scratch, mark);
        return rc;
    }

    int32_t n_gen = 0;
    int32_t next_tok = x17_argmax_f32(logits_buf, m->cfg.vocab_size);
    out_tokens[n_gen++] = next_tok;
    step_sum += cur_steps;

    if (eos_token >= 0 && next_tok == eos_token) {
        if (out_n_gen) *out_n_gen = n_gen;
        if (out_mean_steps) *out_mean_steps = step_sum / (float)n_gen;
        x17_arena_restore(&state->scratch, mark);
        return X17_OK;
    }

    /* O(1) Delta-State autoregressive streaming decode */
    for (int32_t g = 1; g < max_new_tokens; ++g) {
        rc = x17_step_token(
            m, state, next_tok, max_k, ablation_mode,
            logits_buf, NULL, &cur_steps, NULL, NULL
        );
        if (rc != X17_OK) {
            x17_arena_restore(&state->scratch, mark);
            return rc;
        }
        next_tok = x17_argmax_f32(logits_buf, m->cfg.vocab_size);
        out_tokens[n_gen++] = next_tok;
        step_sum += cur_steps;
        if (eos_token >= 0 && next_tok == eos_token) {
            break;
        }
    }

    if (out_n_gen) *out_n_gen = n_gen;
    if (out_mean_steps) *out_mean_steps = step_sum / (float)n_gen;
    x17_arena_restore(&state->scratch, mark);
    return X17_OK;
}

/* ============================================================================
 * GEMV Scalar vs AVX2 Parity & Throughput Benchmark
 * ============================================================================ */

static uint32_t x17_lcg_next(uint32_t* s) {
    *s = (*s) * 1664525u + 1013904223u;
    return *s;
}

static float x17_rand_sym(uint32_t* s, float scale) {
    uint32_t r = x17_lcg_next(s);
    float u = ((float)(r >> 8) * (1.0f / 16777216.0f)) * 2.0f - 1.0f;
    return u * scale;
}

X17_API x17_status_t x17_benchmark_gemv(
    int32_t out_dim,
    int32_t in_dim,
    int32_t iters,
    x17_gemv_bench_t* out_result
) {
    if (out_dim <= 0 || in_dim <= 0 || iters <= 0 || !out_result) return X17_ERR_ARG;

    size_t w_n = (size_t)out_dim * (size_t)in_dim;
    float* W   = (float*)malloc(w_n * sizeof(float));
    float* x   = (float*)malloc((size_t)in_dim * sizeof(float));
    float* b   = (float*)malloc((size_t)out_dim * sizeof(float));
    float* y_s = (float*)malloc((size_t)out_dim * sizeof(float));
    float* y_a = (float*)malloc((size_t)out_dim * sizeof(float));
    if (!W || !x || !b || !y_s || !y_a) {
        free(W); free(x); free(b); free(y_s); free(y_a);
        return X17_ERR_OOM;
    }

    uint32_t seed = 0x17A17B17u;
    float inv_sqrt = 1.0f / sqrtf((float)in_dim);
    for (size_t i = 0u; i < w_n; ++i) W[i] = x17_rand_sym(&seed, inv_sqrt);
    for (int32_t i = 0; i < in_dim; ++i) x[i] = x17_rand_sym(&seed, 1.0f);
    for (int32_t o = 0; o < out_dim; ++o) b[o] = x17_rand_sym(&seed, 0.25f);

    /* Parity check */
    x17_matvec_scalar(y_s, W, x, b, out_dim, in_dim);
    x17_matvec_avx2(y_a, W, x, b, out_dim, in_dim);
    float max_diff = 0.0f;
    for (int32_t o = 0; o < out_dim; ++o) {
        float d = fabsf(y_s[o] - y_a[o]);
        if (d > max_diff) max_diff = d;
    }

    /* Warmup */
    for (int32_t i = 0; i < 8; ++i) {
        x17_matvec_scalar(y_s, W, x, b, out_dim, in_dim);
        x17_matvec_avx2(y_a, W, x, b, out_dim, in_dim);
    }

    /* Benchmark scalar (fold tiny sink to prevent dead-code elimination) */
    volatile float sink = 0.0f;
    double t0 = x17_now_ms();
    for (int32_t it = 0; it < iters; ++it) {
        x17_matvec_scalar(y_s, W, x, b, out_dim, in_dim);
        sink += y_s[it % out_dim];
    }
    double t1 = x17_now_ms();

    /* Benchmark AVX2 */
    double t2 = x17_now_ms();
    for (int32_t it = 0; it < iters; ++it) {
        x17_matvec_avx2(y_a, W, x, b, out_dim, in_dim);
        sink += y_a[it % out_dim];
    }
    double t3 = x17_now_ms();
    (void)sink;

    double s_ms = (t1 - t0 > 1e-9) ? (t1 - t0) : 1e-9;
    double a_ms = (t3 - t2 > 1e-9) ? (t3 - t2) : 1e-9;
    double total_flops = 2.0 * (double)out_dim * (double)in_dim * (double)iters;

    out_result->has_avx2      = x17_has_avx2();
    out_result->out_dim       = out_dim;
    out_result->in_dim        = in_dim;
    out_result->iters         = iters;
    out_result->scalar_ms     = s_ms;
    out_result->avx2_ms       = a_ms;
    out_result->speedup       = s_ms / a_ms;
    out_result->scalar_gflops = total_flops / (s_ms * 1e6);
    out_result->avx2_gflops   = total_flops / (a_ms * 1e6);
    out_result->max_abs_diff  = max_diff;

    free(W); free(x); free(b); free(y_s); free(y_a);
    return X17_OK;
}

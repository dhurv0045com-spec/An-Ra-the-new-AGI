/* Xavier Musk — Exact float64 continual primitives & zero-alloc ConceptNet (C17). */
#include "musk_continual.h"
#include "musk_ops.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

MuskStatus musk_orth_init(MuskOrthLinear* l, size_t in_dim, size_t out_dim, uint64_t seed) {
    if (!l || in_dim == 0 || out_dim == 0) return MUSK_ERR_SHAPE;
    memset(l, 0, sizeof(*l));
    l->in_dim = in_dim;
    l->out_dim = out_dim;
    l->w = (double*)calloc(out_dim * in_dim, sizeof(double));
    l->b = (double*)calloc(out_dim, sizeof(double));
    l->frozen = (uint8_t*)calloc(out_dim * in_dim, sizeof(uint8_t));
    if (!l->w || !l->b || !l->frozen) {
        musk_orth_free(l);
        return MUSK_ERR_OOM;
    }
    MuskRng rng;
    musk_rng_seed(&rng, seed);
    double s = 1.0 / sqrt((double)in_dim);
    for (size_t i = 0; i < out_dim * in_dim; ++i) l->w[i] = musk_rng_normal01(&rng) * s;
    return MUSK_OK;
}

void musk_orth_free(MuskOrthLinear* l) {
    if (!l) return;
    free(l->w);
    free(l->b);
    free(l->u_old);
    free(l->frozen);
    memset(l, 0, sizeof(*l));
}

void musk_orth_forward(const MuskOrthLinear* l, const double* x, size_t n, double* y) {
    for (size_t i = 0; i < n; ++i) {
        const double* xi = x + i * l->in_dim;
        double* yi = y + i * l->out_dim;
        for (size_t o = 0; o < l->out_dim; ++o) {
            const double* wo = l->w + o * l->in_dim;
            double s = l->b[o];
            for (size_t j = 0; j < l->in_dim; ++j) s += xi[j] * wo[j];
            yi[o] = s;
        }
    }
}

/* Consolidate row-space of X [n, in_dim] into orthonormal u_old via double-pass MGS */
MuskStatus musk_orth_consolidate(MuskOrthLinear* l, const double* x, size_t n, double energy_thresh) {
    (void)energy_thresh;
    if (!l || !x || n == 0) return MUSK_ERR_NULL;
    size_t d = l->in_dim;
    size_t max_cols = l->u_rank + n;
    if (max_cols > d) max_cols = d;
    double* U = (double*)calloc(d * max_cols, sizeof(double));
    double* col = (double*)calloc(d, sizeof(double));
    if (!U || !col) { free(U); free(col); return MUSK_ERR_OOM; }

    size_t cur_r = l->u_rank;
    for (size_t r = 0; r < d; ++r) {
        for (size_t c = 0; c < cur_r; ++c) U[r * max_cols + c] = l->u_old[r * cur_r + c];
    }
    for (size_t s = 0; s < n && cur_r < max_cols; ++s) {
        for (size_t j = 0; j < d; ++j) col[j] = x[s * d + j];
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t c = 0; c < cur_r; ++c) {
                double dot = 0.0;
                for (size_t j = 0; j < d; ++j) dot += col[j] * U[j * max_cols + c];
                for (size_t j = 0; j < d; ++j) col[j] -= dot * U[j * max_cols + c];
            }
        }
        double n2 = 0.0;
        for (size_t j = 0; j < d; ++j) n2 += col[j] * col[j];
        double nrm = sqrt(n2);
        if (nrm > 1e-10) {
            double inv = 1.0 / nrm;
            for (size_t j = 0; j < d; ++j) U[j * max_cols + cur_r] = col[j] * inv;
            cur_r++;
        }
    }
    double* packed = (double*)calloc(d * cur_r, sizeof(double));
    if (!packed) { free(U); free(col); return MUSK_ERR_OOM; }
    for (size_t j = 0; j < d; ++j) {
        for (size_t c = 0; c < cur_r; ++c) packed[j * cur_r + c] = U[j * max_cols + c];
    }
    free(l->u_old);
    l->u_old = packed;
    l->u_rank = cur_r;
    free(U);
    free(col);
    return MUSK_OK;
}

MuskStatus musk_orth_project_grad(const MuskOrthLinear* l, double* gw) {
    if (!l || !gw) return MUSK_ERR_NULL;
    size_t d = l->in_dim, r = l->u_rank;
    if (r > 0 && l->u_old) {
        double* coeff = (double*)calloc(r, sizeof(double));
        if (!coeff) return MUSK_ERR_OOM;
        for (size_t o = 0; o < l->out_dim; ++o) {
            double* gwo = gw + o * d;
            for (size_t c = 0; c < r; ++c) {
                double s = 0.0;
                for (size_t j = 0; j < d; ++j) s += gwo[j] * l->u_old[j * r + c];
                coeff[c] = s;
            }
            for (size_t j = 0; j < d; ++j) {
                double proj = 0.0;
                for (size_t c = 0; c < r; ++c) proj += coeff[c] * l->u_old[j * r + c];
                gwo[j] -= proj;
            }
        }
        free(coeff);
    }
    for (size_t i = 0; i < l->out_dim * d; ++i) {
        if (l->frozen[i]) gw[i] = 0.0;
    }
    return MUSK_OK;
}

MuskStatus musk_orth_expand_sfpe(MuskOrthLinear* l, size_t add_out, size_t add_in, uint64_t seed) {
    if (!l) return MUSK_ERR_NULL;
    if (add_out == 0 && add_in == 0) return MUSK_OK;
    size_t oo = l->out_dim, oi = l->in_dim;
    size_t no = oo + add_out, ni = oi + add_in;
    double* wn = (double*)calloc(no * ni, sizeof(double));
    double* bn = (double*)calloc(no, sizeof(double));
    uint8_t* fn = (uint8_t*)calloc(no * ni, sizeof(uint8_t));
    if (!wn || !bn || !fn) { free(wn); free(bn); free(fn); return MUSK_ERR_OOM; }

    for (size_t o = 0; o < oo; ++o) {
        memcpy(wn + o * ni, l->w + o * oi, oi * sizeof(double));
        bn[o] = l->b[o];
        memcpy(fn + o * ni, l->frozen + o * oi, oi * sizeof(uint8_t));
        for (size_t j = oi; j < ni; ++j) fn[o * ni + j] = 1u; /* Top-right stays 0 forever */
    }
    MuskRng rng;
    musk_rng_seed(&rng, seed);
    double s = 0.25 / sqrt((double)ni);
    for (size_t o = oo; o < no; ++o) {
        for (size_t j = 0; j < ni; ++j) wn[o * ni + j] = musk_rng_normal01(&rng) * s;
    }
    if (add_in > 0 && l->u_rank > 0) {
        double* un = (double*)calloc(ni * l->u_rank, sizeof(double));
        if (!un) { free(wn); free(bn); free(fn); return MUSK_ERR_OOM; }
        memcpy(un, l->u_old, oi * l->u_rank * sizeof(double));
        free(l->u_old);
        l->u_old = un;
    }
    free(l->w); free(l->b); free(l->frozen);
    l->w = wn; l->b = bn; l->frozen = fn;
    l->in_dim = ni; l->out_dim = no;
    return MUSK_OK;
}

/* ---------------------------------------------------------------------------
 * Exact float64 Fast Delta-KV associative bank
 * ------------------------------------------------------------------------- */
MuskStatus musk_kv_init(MuskDeltaKVBank* kv, size_t d_key, size_t d_val) {
    if (!kv || d_key == 0 || d_val == 0) return MUSK_ERR_SHAPE;
    kv->d_key = d_key;
    kv->d_val = d_val;
    kv->S = (double*)calloc(d_val * d_key, sizeof(double));
    return kv->S ? MUSK_OK : MUSK_ERR_OOM;
}

void musk_kv_free(MuskDeltaKVBank* kv) {
    if (!kv) return;
    free(kv->S);
    memset(kv, 0, sizeof(*kv));
}

void musk_kv_query(const MuskDeltaKVBank* kv, const double* k, double* out) {
    for (size_t i = 0; i < kv->d_val; ++i) {
        double s = 0.0;
        const double* row = kv->S + i * kv->d_key;
        for (size_t j = 0; j < kv->d_key; ++j) s += row[j] * k[j];
        out[i] = s;
    }
}

void musk_kv_write(MuskDeltaKVBank* kv, const double* k, const double* v, double beta) {
    for (size_t i = 0; i < kv->d_val; ++i) {
        double* row = kv->S + i * kv->d_key;
        double pred = 0.0;
        for (size_t j = 0; j < kv->d_key; ++j) pred += row[j] * k[j];
        double err = beta * (v[i] - pred);
        for (size_t j = 0; j < kv->d_key; ++j) row[j] += err * k[j];
    }
}

double musk_kv_erase(MuskDeltaKVBank* kv, const double* k) {
    double k2 = 0.0;
    for (size_t j = 0; j < kv->d_key; ++j) k2 += k[j] * k[j];
    double inv_k2 = (k2 > 1e-30) ? (1.0 / k2) : 0.0;
    double res2 = 0.0;
    for (size_t i = 0; i < kv->d_val; ++i) {
        double* row = kv->S + i * kv->d_key;
        double sk = 0.0;
        for (size_t j = 0; j < kv->d_key; ++j) sk += row[j] * k[j];
        double c = sk * inv_k2;
        for (size_t j = 0; j < kv->d_key; ++j) row[j] -= c * k[j];
        double after = 0.0;
        for (size_t j = 0; j < kv->d_key; ++j) after += row[j] * k[j];
        res2 += after * after;
    }
    return sqrt(res2);
}

/* ---------------------------------------------------------------------------
 * ConceptSkillNet (16 -> 96 -> 48 -> 2 + skip)
 * ------------------------------------------------------------------------- */
MuskStatus musk_cnet_init(MuskConceptNet* net, size_t in_dim, size_t h1, size_t h2,
                          size_t out_dim, int use_skip, uint64_t seed) {
    if (!net || in_dim == 0 || h1 == 0 || h2 == 0 || out_dim == 0) return MUSK_ERR_SHAPE;
    memset(net, 0, sizeof(*net));
    net->in_dim = in_dim; net->h1 = h1; net->h2 = h2; net->out_dim = out_dim;
    net->use_skip = use_skip ? 1 : 0;
    size_t n = h1 * in_dim + h1 + h2 * h1 + h2 + out_dim * h2 + out_dim;
    if (net->use_skip) n += out_dim * in_dim + out_dim;
    net->total_params = n;
    net->params = (float*)musk_aligned_alloc(n * sizeof(float), MUSK_ALIGN);
    net->grads = (float*)musk_aligned_alloc(n * sizeof(float), MUSK_ALIGN);
    net->m = (float*)musk_aligned_alloc(n * sizeof(float), MUSK_ALIGN);
    net->v = (float*)musk_aligned_alloc(n * sizeof(float), MUSK_ALIGN);
    if (!net->params || !net->grads || !net->m || !net->v) {
        musk_cnet_free(net);
        return MUSK_ERR_OOM;
    }
    memset(net->grads, 0, n * sizeof(float));
    memset(net->m, 0, n * sizeof(float));
    memset(net->v, 0, n * sizeof(float));
    MuskRng rng;
    musk_rng_seed(&rng, seed);
    size_t off = 0;
    float b1 = 1.0f / sqrtf((float)in_dim);
    for (size_t i = 0; i < h1 * in_dim + h1; ++i) net->params[off++] = musk_rng_uniform_f32(&rng, -b1, b1);
    float b2 = 1.0f / sqrtf((float)h1);
    for (size_t i = 0; i < h2 * h1 + h2; ++i) net->params[off++] = musk_rng_uniform_f32(&rng, -b2, b2);
    float b3 = 1.0f / sqrtf((float)h2);
    for (size_t i = 0; i < out_dim * h2 + out_dim; ++i) net->params[off++] = musk_rng_uniform_f32(&rng, -b3, b3);
    if (net->use_skip) {
        for (size_t i = 0; i < out_dim * in_dim + out_dim; ++i) net->params[off++] = musk_rng_uniform_f32(&rng, -b1, b1);
    }
    return MUSK_OK;
}

void musk_cnet_free(MuskConceptNet* net) {
    if (!net) return;
    musk_aligned_free(net->params);
    musk_aligned_free(net->grads);
    musk_aligned_free(net->m);
    musk_aligned_free(net->v);
    memset(net, 0, sizeof(*net));
}

static void cnet_ptrs(const MuskConceptNet* net, float* base,
                      float** w1, float** b1, float** w2, float** b2,
                      float** w3, float** b3, float** ws, float** bs) {
    size_t off = 0;
    *w1 = base + off; off += net->h1 * net->in_dim;
    *b1 = base + off; off += net->h1;
    *w2 = base + off; off += net->h2 * net->h1;
    *b2 = base + off; off += net->h2;
    *w3 = base + off; off += net->out_dim * net->h2;
    *b3 = base + off; off += net->out_dim;
    if (net->use_skip) {
        *ws = base + off; off += net->out_dim * net->in_dim;
        *bs = base + off;
    } else {
        *ws = NULL; *bs = NULL;
    }
}

MuskStatus musk_cnet_forward(const MuskConceptNet* net, const float* x, size_t n,
                             float* out, MuskBackend bk, MuskArena* scratch) {
    if (!net || !x || !out || !scratch) return MUSK_ERR_NULL;
    const MuskOps* ops = musk_ops_select(bk);
    float *w1, *b1, *w2, *b2, *w3, *b3, *ws, *bs;
    cnet_ptrs(net, net->params, &w1, &b1, &w2, &b2, &w3, &b3, &ws, &bs);
    const size_t tile = 256;
    size_t mark = musk_arena_mark(scratch);
    float* z1 = musk_arena_alloc_f32(scratch, tile * net->h1);
    float* z2 = musk_arena_alloc_f32(scratch, tile * net->h2);
    if (!z1 || !z2) { musk_arena_rewind(scratch, mark); return MUSK_ERR_OOM; }
    for (size_t i = 0; i < n; i += tile) {
        size_t cnt = (i + tile < n) ? tile : (n - i);
        const float* xi = x + i * net->in_dim;
        float* oi = out + i * net->out_dim;
        ops->gemm_nt(xi, w1, b1, z1, cnt, net->in_dim, net->h1, 0);
        ops->silu_fwd(z1, z1, cnt * net->h1);
        ops->gemm_nt(z1, w2, b2, z2, cnt, net->h1, net->h2, 0);
        ops->silu_fwd(z2, z2, cnt * net->h2);
        ops->gemm_nt(z2, w3, b3, oi, cnt, net->h2, net->out_dim, 0);
        if (net->use_skip) ops->gemm_nt(xi, ws, bs, oi, cnt, net->in_dim, net->out_dim, 1);
    }
    musk_arena_rewind(scratch, mark);
    return MUSK_OK;
}

MuskStatus musk_cnet_train_cls(MuskConceptNet* net, const float* x, const int64_t* y,
                               size_t n, int steps, float lr, float wd,
                               MuskBackend bk, MuskArena* scratch) {
    if (!net || !x || !y || !scratch || n == 0) return MUSK_ERR_NULL;
    const MuskOps* ops = musk_ops_select(bk);
    float *w1, *b1, *w2, *b2, *w3, *b3, *ws, *bs;
    float *gw1, *gb1, *gw2, *gb2, *gw3, *gb3, *gws, *gbs;
    cnet_ptrs(net, net->params, &w1, &b1, &w2, &b2, &w3, &b3, &ws, &bs);
    cnet_ptrs(net, net->grads, &gw1, &gb1, &gw2, &gb2, &gw3, &gb3, &gws, &gbs);

    size_t mark = musk_arena_mark(scratch);
    float* z1 = musk_arena_alloc_f32(scratch, n * net->h1);
    float* a1 = musk_arena_alloc_f32(scratch, n * net->h1);
    float* z2 = musk_arena_alloc_f32(scratch, n * net->h2);
    float* a2 = musk_arena_alloc_f32(scratch, n * net->h2);
    float* out = musk_arena_alloc_f32(scratch, n * net->out_dim);
    float* dout = musk_arena_alloc_f32(scratch, n * net->out_dim);
    float* da2 = musk_arena_alloc_f32(scratch, n * net->h2);
    float* dz2 = musk_arena_alloc_f32(scratch, n * net->h2);
    float* da1 = musk_arena_alloc_f32(scratch, n * net->h1);
    float* dz1 = musk_arena_alloc_f32(scratch, n * net->h1);
    if (!z1 || !a1 || !z2 || !a2 || !out || !dout || !da2 || !dz2 || !da1 || !dz1) {
        musk_arena_rewind(scratch, mark);
        return MUSK_ERR_OOM;
    }

    float inv_n = 1.0f / (float)n;
    for (int st = 0; st < steps; ++st) {
        memset(net->grads, 0, net->total_params * sizeof(float));
        ops->gemm_nt(x, w1, b1, z1, n, net->in_dim, net->h1, 0);
        ops->silu_fwd(z1, a1, n * net->h1);
        ops->gemm_nt(a1, w2, b2, z2, n, net->h1, net->h2, 0);
        ops->silu_fwd(z2, a2, n * net->h2);
        ops->gemm_nt(a2, w3, b3, out, n, net->h2, net->out_dim, 0);
        if (net->use_skip) ops->gemm_nt(x, ws, bs, out, n, net->in_dim, net->out_dim, 1);

        memset(dout, 0, n * net->out_dim * sizeof(float));
        for (size_t i = 0; i < n; ++i) {
            musk_cross_entropy_grad(out + i * net->out_dim, net->out_dim, (int)y[i],
                                    dout + i * net->out_dim, inv_n);
        }
        ops->gemm_tn(dout, a2, gw3, n, net->out_dim, net->h2, 0);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < net->out_dim; ++j) gb3[j] += dout[i * net->out_dim + j];
        }
        if (net->use_skip) {
            ops->gemm_tn(dout, x, gws, n, net->out_dim, net->in_dim, 0);
            for (size_t i = 0; i < n; ++i) {
                for (size_t j = 0; j < net->out_dim; ++j) gbs[j] += dout[i * net->out_dim + j];
            }
        }
        ops->gemm_nn(dout, w3, da2, n, net->out_dim, net->h2, 0);
        for (size_t i = 0; i < n * net->h2; ++i) {
            float g = z2[i];
            float s = 1.0f / (1.0f + expf(-g));
            dz2[i] = da2[i] * s * (1.0f + g * (1.0f - s));
        }
        ops->gemm_tn(dz2, a1, gw2, n, net->h2, net->h1, 0);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < net->h2; ++j) gb2[j] += dz2[i * net->h2 + j];
        }
        ops->gemm_nn(dz2, w2, da1, n, net->h2, net->h1, 0);
        for (size_t i = 0; i < n * net->h1; ++i) {
            float g = z1[i];
            float s = 1.0f / (1.0f + expf(-g));
            dz1[i] = da1[i] * s * (1.0f + g * (1.0f - s));
        }
        ops->gemm_tn(dz1, x, gw1, n, net->h1, net->in_dim, 0);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < net->h1; ++j) gb1[j] += dz1[i * net->h1 + j];
        }
        double gn = sqrt(ops->grad_sq_norm(net->grads, net->total_params));
        if (!isfinite(gn)) { musk_arena_rewind(scratch, mark); return MUSK_ERR_NAN; }
        if (gn > 1.0) ops->vec_scale(net->grads, (float)(1.0 / gn), net->total_params);
        net->opt_step++;
        float bc1 = 1.0f - powf(0.9f, (float)net->opt_step);
        float bc2 = 1.0f - powf(0.999f, (float)net->opt_step);
        ops->adamw_step(net->params, net->grads, net->m, net->v, net->total_params,
                        lr, wd, 0.9f, 0.999f, 1e-8f, bc1, bc2);
    }
    musk_arena_rewind(scratch, mark);
    return MUSK_OK;
}

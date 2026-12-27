/* Xavier 15 — Exact float64 NullspaceGNP, dynamic SFPE (12+ tasks), and Delta-KV tombstone. */
#include "x15_continual.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

X15Status x15_orth_init(X15OrthLinear* l, size_t in_dim, size_t out_dim, uint64_t seed) {
    if (!l || in_dim == 0 || out_dim == 0) return X15_ERR_SHAPE;
    memset(l, 0, sizeof(*l));
    l->in_dim = in_dim;
    l->out_dim = out_dim;
    l->w = (double*)calloc(out_dim * in_dim, sizeof(double));
    l->b = (double*)calloc(out_dim, sizeof(double));
    l->frozen = (uint8_t*)calloc(out_dim * in_dim, sizeof(uint8_t));
    if (!l->w || !l->b || !l->frozen) { x15_orth_free(l); return X15_ERR_OOM; }
    X15Rng rng; x15_rng_seed(&rng, seed);
    double s = 1.0 / sqrt((double)in_dim);
    for (size_t i = 0; i < out_dim * in_dim; ++i) l->w[i] = x15_rng_normal01(&rng) * s;
    return X15_OK;
}

void x15_orth_free(X15OrthLinear* l) {
    if (!l) return;
    free(l->w); free(l->b); free(l->u_old); free(l->frozen);
    memset(l, 0, sizeof(*l));
}

void x15_orth_forward(const X15OrthLinear* l, const double* x, size_t n, double* y) {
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

/* Double-pass Modified Gram-Schmidt row-space consolidation in exact float64 */
X15Status x15_orth_consolidate(X15OrthLinear* l, const double* x, size_t n, size_t max_new_dirs) {
    if (!l || !x || n == 0) return X15_ERR_NULL;
    size_t d = l->in_dim;
    size_t cap = l->u_rank + (max_new_dirs > 0 ? max_new_dirs : n);
    if (cap > d) cap = d;
    if (cap <= l->u_rank) return X15_OK;

    double* U = (double*)calloc(d * cap, sizeof(double));
    double* col = (double*)calloc(d, sizeof(double));
    if (!U || !col) { free(U); free(col); return X15_ERR_OOM; }

    size_t cur_r = l->u_rank;
    for (size_t r = 0; r < d; ++r) {
        for (size_t c = 0; c < cur_r; ++c) U[r * cap + c] = l->u_old[r * cur_r + c];
    }
    for (size_t s = 0; s < n && cur_r < cap; ++s) {
        for (size_t j = 0; j < d; ++j) col[j] = x[s * d + j];
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t c = 0; c < cur_r; ++c) {
                double dot = 0.0;
                for (size_t j = 0; j < d; ++j) dot += col[j] * U[j * cap + c];
                for (size_t j = 0; j < d; ++j) col[j] -= dot * U[j * cap + c];
            }
        }
        double n2 = 0.0;
        for (size_t j = 0; j < d; ++j) n2 += col[j] * col[j];
        double nrm = sqrt(n2);
        if (nrm > 1e-10) {
            double inv = 1.0 / nrm;
            for (size_t j = 0; j < d; ++j) U[j * cap + cur_r] = col[j] * inv;
            cur_r++;
        }
    }
    double* packed = (double*)calloc(d * cur_r, sizeof(double));
    if (!packed) { free(U); free(col); return X15_ERR_OOM; }
    for (size_t j = 0; j < d; ++j) {
        for (size_t c = 0; c < cur_r; ++c) packed[j * cur_r + c] = U[j * cap + c];
    }
    free(l->u_old);
    l->u_old = packed;
    l->u_rank = cur_r;
    free(U); free(col);
    return X15_OK;
}

double x15_orth_error(const X15OrthLinear* l) {
    if (!l || l->u_rank == 0 || !l->u_old) return 0.0;
    size_t d = l->in_dim, r = l->u_rank;
    double mx = 0.0;
    for (size_t a = 0; a < r; ++a) {
        for (size_t b = 0; b < r; ++b) {
            double dot = 0.0;
            for (size_t j = 0; j < d; ++j) dot += l->u_old[j * r + a] * l->u_old[j * r + b];
            double err = fabs(dot - (a == b ? 1.0 : 0.0));
            if (err > mx) mx = err;
        }
    }
    return mx;
}

X15Status x15_orth_project_grad(const X15OrthLinear* l, double* gw) {
    if (!l || !gw) return X15_ERR_NULL;
    size_t d = l->in_dim, r = l->u_rank;
    if (r > 0 && l->u_old) {
        double* coeff = (double*)calloc(r, sizeof(double));
        if (!coeff) return X15_ERR_OOM;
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
    return X15_OK;
}

/* Exact function-preserving SFPE growth: new inputs on old outputs frozen to 0.0 */
X15Status x15_orth_expand_sfpe(X15OrthLinear* l, size_t add_out, size_t add_in, uint64_t seed) {
    if (!l) return X15_ERR_NULL;
    size_t old_o = l->out_dim, old_i = l->in_dim;
    size_t new_o = old_o + add_out, new_i = old_i + add_in;
    double* nw = (double*)calloc(new_o * new_i, sizeof(double));
    double* nb = (double*)calloc(new_o, sizeof(double));
    uint8_t* nf = (uint8_t*)calloc(new_o * new_i, sizeof(uint8_t));
    if (!nw || !nb || !nf) { free(nw); free(nb); free(nf); return X15_ERR_OOM; }

    X15Rng rng; x15_rng_seed(&rng, seed);
    double s = 1.0 / sqrt((double)new_i);
    for (size_t o = 0; o < old_o; ++o) {
        memcpy(nw + o * new_i, l->w + o * old_i, old_i * sizeof(double));
        memcpy(nf + o * new_i, l->frozen + o * old_i, old_i * sizeof(uint8_t));
        for (size_t j = old_i; j < new_i; ++j) {
            nw[o * new_i + j] = 0.0;
            nf[o * new_i + j] = 1u; /* freeze cross-block so old outputs never drift */
        }
        nb[o] = l->b[o];
    }
    for (size_t o = old_o; o < new_o; ++o) {
        for (size_t j = 0; j < new_i; ++j) nw[o * new_i + j] = x15_rng_normal01(&rng) * s;
        nb[o] = 0.0;
    }
    if (l->u_rank > 0 && l->u_old) {
        double* nu = (double*)calloc(new_i * l->u_rank, sizeof(double));
        if (!nu) { free(nw); free(nb); free(nf); return X15_ERR_OOM; }
        for (size_t r = 0; r < old_i; ++r) {
            memcpy(nu + r * l->u_rank, l->u_old + r * l->u_rank, l->u_rank * sizeof(double));
        }
        free(l->u_old);
        l->u_old = nu;
    }
    free(l->w); free(l->b); free(l->frozen);
    l->w = nw; l->b = nb; l->frozen = nf;
    l->in_dim = new_i; l->out_dim = new_o;
    return X15_OK;
}

/* Exact float64 algebraic Fast Delta-KV associative bank */
X15Status x15_kv_init(X15DeltaKVBank* kv, size_t d_key, size_t d_val) {
    if (!kv || d_key == 0 || d_val == 0) return X15_ERR_SHAPE;
    kv->d_key = d_key; kv->d_val = d_val;
    kv->S = (double*)calloc(d_val * d_key, sizeof(double));
    return kv->S ? X15_OK : X15_ERR_OOM;
}

void x15_kv_free(X15DeltaKVBank* kv) {
    if (!kv) return;
    free(kv->S);
    memset(kv, 0, sizeof(*kv));
}

void x15_kv_write(X15DeltaKVBank* kv, const double* k, const double* v, double beta) {
    double k2 = 0.0;
    for (size_t j = 0; j < kv->d_key; ++j) k2 += k[j] * k[j];
    if (k2 < 1e-18) return;
    double inv_k2 = 1.0 / k2;
    for (size_t i = 0; i < kv->d_val; ++i) {
        double* row = kv->S + i * kv->d_key;
        double pred = 0.0;
        for (size_t j = 0; j < kv->d_key; ++j) pred += row[j] * k[j];
        double c = beta * (v[i] - pred) * inv_k2;
        for (size_t j = 0; j < kv->d_key; ++j) row[j] += c * k[j];
    }
}

void x15_kv_query(const X15DeltaKVBank* kv, const double* k, double* out) {
    for (size_t i = 0; i < kv->d_val; ++i) {
        const double* row = kv->S + i * kv->d_key;
        double s = 0.0;
        for (size_t j = 0; j < kv->d_key; ++j) s += row[j] * k[j];
        out[i] = s;
    }
}

double x15_kv_erase(X15DeltaKVBank* kv, const double* k) {
    double k2 = 0.0;
    for (size_t j = 0; j < kv->d_key; ++j) k2 += k[j] * k[j];
    if (k2 < 1e-18) return 0.0;
    double inv_k2 = 1.0 / k2;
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

void x15_qr_mgs_f64(double* mat, size_t rows, size_t cols) {
    for (size_t c = 0; c < cols; ++c) {
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t p = 0; p < c; ++p) {
                double dot = 0.0;
                for (size_t r = 0; r < rows; ++r) dot += mat[r * cols + c] * mat[r * cols + p];
                for (size_t r = 0; r < rows; ++r) mat[r * cols + c] -= dot * mat[r * cols + p];
            }
        }
        double n2 = 0.0;
        for (size_t r = 0; r < rows; ++r) n2 += mat[r * cols + c] * mat[r * cols + c];
        double nrm = sqrt(n2);
        if (nrm > 1e-12) {
            double inv = 1.0 / nrm;
            for (size_t r = 0; r < rows; ++r) mat[r * cols + c] *= inv;
        }
    }
}

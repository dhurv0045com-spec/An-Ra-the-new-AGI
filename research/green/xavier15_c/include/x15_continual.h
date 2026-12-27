/* Xavier 15 — Exact float64 continual primitives (NullspaceGNP, dynamic SFPE, Delta-KV tombstone). */
#ifndef X15_CONTINUAL_H
#define X15_CONTINUAL_H

#include "x15_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Exact float64 Orthogonal Subspace Linear with dynamic SFPE growth (12+ tasks) */
typedef struct X15OrthLinear {
    size_t in_dim;
    size_t out_dim;
    size_t u_rank;
    double* w;          /* [out_dim, in_dim] */
    double* b;          /* [out_dim] */
    double* u_old;      /* [in_dim, u_rank] orthonormal columns */
    uint8_t* frozen;    /* [out_dim, in_dim] */
} X15OrthLinear;

X15Status x15_orth_init(X15OrthLinear* l, size_t in_dim, size_t out_dim, uint64_t seed);
void x15_orth_free(X15OrthLinear* l);
void x15_orth_forward(const X15OrthLinear* l, const double* x, size_t n, double* y);
X15Status x15_orth_consolidate(X15OrthLinear* l, const double* x, size_t n, size_t max_new_dirs);
X15Status x15_orth_project_grad(const X15OrthLinear* l, double* gw);
double x15_orth_error(const X15OrthLinear* l);
X15Status x15_orth_expand_sfpe(X15OrthLinear* l, size_t add_out, size_t add_in, uint64_t seed);

/* Exact float64 algebraic Fast Delta-KV associative bank with single-pass tombstone erasure */
typedef struct X15DeltaKVBank {
    size_t d_key;
    size_t d_val;
    double* S;          /* [d_val, d_key] */
} X15DeltaKVBank;

X15Status x15_kv_init(X15DeltaKVBank* kv, size_t d_key, size_t d_val);
void x15_kv_free(X15DeltaKVBank* kv);
void x15_kv_write(X15DeltaKVBank* kv, const double* k, const double* v, double beta);
void x15_kv_query(const X15DeltaKVBank* kv, const double* k, double* out);
double x15_kv_erase(X15DeltaKVBank* kv, const double* k);

/* Modified Gram-Schmidt orthonormalization helper for tests */
void x15_qr_mgs_f64(double* mat, size_t rows, size_t cols);

#ifdef __cplusplus
}
#endif

#endif /* X15_CONTINUAL_H */

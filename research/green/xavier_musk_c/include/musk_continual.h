/* Xavier Musk — Exact float64 continual primitives (NullspaceGNP/SFPE, DeltaKV, ConceptNet). */
#ifndef MUSK_CONTINUAL_H
#define MUSK_CONTINUAL_H

#include "musk_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Exact float64 Orthogonal Subspace Linear (NullspaceGNP + SFPE + frozen_mask) */
typedef struct MuskOrthLinear {
    size_t in_dim;
    size_t out_dim;
    size_t u_rank;
    double* w;          /* [out_dim, in_dim] */
    double* b;          /* [out_dim] */
    double* u_old;      /* [in_dim, u_rank] orthonormal columns */
    uint8_t* frozen;    /* [out_dim, in_dim] */
} MuskOrthLinear;

MuskStatus musk_orth_init(MuskOrthLinear* l, size_t in_dim, size_t out_dim, uint64_t seed);
void musk_orth_free(MuskOrthLinear* l);
void musk_orth_forward(const MuskOrthLinear* l, const double* x, size_t n, double* y);
MuskStatus musk_orth_consolidate(MuskOrthLinear* l, const double* x, size_t n, double energy_thresh);
MuskStatus musk_orth_project_grad(const MuskOrthLinear* l, double* gw);
MuskStatus musk_orth_expand_sfpe(MuskOrthLinear* l, size_t add_out, size_t add_in, uint64_t seed);

/* Exact float64 algebraic Fast Delta-KV associative bank with single-pass tombstone erasure */
typedef struct MuskDeltaKVBank {
    size_t d_key;
    size_t d_val;
    double* S;          /* [d_val, d_key] */
} MuskDeltaKVBank;

MuskStatus musk_kv_init(MuskDeltaKVBank* kv, size_t d_key, size_t d_val);
void musk_kv_free(MuskDeltaKVBank* kv);
void musk_kv_write(MuskDeltaKVBank* kv, const double* k, const double* v, double beta);
void musk_kv_query(const MuskDeltaKVBank* kv, const double* k, double* out);
double musk_kv_erase(MuskDeltaKVBank* kv, const double* k);

/* Numeric ConceptSkillNet (matches Xavier 12 16->96->48->2 + linear skip) */
typedef struct MuskConceptNet {
    size_t in_dim, h1, h2, out_dim;
    int use_skip;
    float* params;  /* flat contiguous: w1,b1,w2,b2,w3,b3,(ws,bs) */
    float* grads;
    float* m;
    float* v;
    size_t total_params;
    int64_t opt_step;
} MuskConceptNet;

MuskStatus musk_cnet_init(MuskConceptNet* net, size_t in_dim, size_t h1, size_t h2,
                          size_t out_dim, int use_skip, uint64_t seed);
void musk_cnet_free(MuskConceptNet* net);
MuskStatus musk_cnet_forward(const MuskConceptNet* net, const float* x, size_t n,
                             float* out, MuskBackend bk, MuskArena* scratch);
MuskStatus musk_cnet_train_cls(MuskConceptNet* net, const float* x, const int64_t* y,
                               size_t n, int steps, float lr, float wd,
                               MuskBackend bk, MuskArena* scratch);

#ifdef __cplusplus
}
#endif

#endif /* MUSK_CONTINUAL_H */

/* Xavier Musk — Full C17 CLI: selftest, parity, train, resume, eval, GEMM & CUDA bench. */
#include "musk_continual.h"
#include "musk_cuda.h"
#include "musk_ops.h"
#include "musk_seq.h"
#include "musk_trainer.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float max_abs_diff(const float* a, const float* b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static int run_selftest(void) {
    int ok = 1;
    MuskRng rng;
    musk_rng_seed(&rng, 20261227ULL);
    const MuskOps* ref = musk_ops_scalar_ref();
    const MuskOps* avx = musk_ops_avx2();

    /* 1. Scalar vs AVX2+FMA parity across all kernels */
    size_t M = 37, K = 73, N = 51;
    float* A = (float*)calloc(M * K, sizeof(float));
    float* B = (float*)calloc(N * K, sizeof(float));
    float* BN = (float*)calloc(K * N, sizeof(float));
    float* C1 = (float*)calloc(M * N, sizeof(float));
    float* C2 = (float*)calloc(M * N, sizeof(float));
    float* bias = (float*)calloc(N, sizeof(float));
    for (size_t i = 0; i < M * K; ++i) A[i] = (float)musk_rng_normal01(&rng);
    for (size_t i = 0; i < N * K; ++i) B[i] = (float)musk_rng_normal01(&rng);
    for (size_t i = 0; i < K * N; ++i) BN[i] = (float)musk_rng_normal01(&rng);
    for (size_t i = 0; i < N; ++i) bias[i] = (float)musk_rng_normal01(&rng) * 0.1f;

    ref->gemm_nt(A, B, bias, C1, M, K, N, 0);
    avx->gemm_nt(A, B, bias, C2, M, K, N, 0);
    float e_nt = max_abs_diff(C1, C2, M * N);

    ref->gemm_nn(A, BN, C1, M, K, N, 0);
    avx->gemm_nn(A, BN, C2, M, K, N, 0);
    float e_nn = max_abs_diff(C1, C2, M * N);

    float* AT = (float*)calloc(K * M, sizeof(float));
    for (size_t i = 0; i < K * M; ++i) AT[i] = (float)musk_rng_normal01(&rng);
    ref->gemm_tn(AT, BN, C1, K, M, N, 0);
    avx->gemm_tn(AT, BN, C2, K, M, N, 0);
    float e_tn = max_abs_diff(C1, C2, M * N);

    float* g_v = (float*)calloc(K, sizeof(float));
    float* y1 = (float*)calloc(M * K, sizeof(float));
    float* y2 = (float*)calloc(M * K, sizeof(float));
    float* ir1 = (float*)calloc(M, sizeof(float));
    float* ir2 = (float*)calloc(M, sizeof(float));
    for (size_t i = 0; i < K; ++i) g_v[i] = 1.0f + 0.1f * (float)musk_rng_normal01(&rng);
    ref->rmsnorm_fwd(A, g_v, y1, ir1, M, K, 1e-5f);
    avx->rmsnorm_fwd(A, g_v, y2, ir2, M, K, 1e-5f);
    float e_rms = max_abs_diff(y1, y2, M * K);

    ref->swiglu_fwd(A, y1, y2, M * K);
    float* sg_r = (float*)calloc(M * K, sizeof(float));
    avx->swiglu_fwd(A, y1, sg_r, M * K);
    float e_swg = max_abs_diff(y2, sg_r, M * K);

    if (e_nt > 1e-4f || e_nn > 1e-4f || e_tn > 1e-4f || e_rms > 1e-5f || e_swg > 1e-5f) ok = 0;
    free(A); free(B); free(BN); free(C1); free(C2); free(bias); free(AT); free(g_v); free(y1); free(y2); free(ir1); free(ir2); free(sg_r);

    /* 2. Exact float64 NullspaceGNP / SFPE + FastDeltaKV tombstone */
    MuskOrthLinear ol;
    musk_orth_init(&ol, 16, 16, 1234ULL);
    double x0[64 * 16], y0_pre[64 * 16], y0_post[64 * 20];
    for (size_t i = 0; i < 64; ++i) {
        for (size_t j = 0; j < 16; ++j) x0[i * 16 + j] = (j < 8) ? musk_rng_normal01(&rng) : 0.0;
    }
    musk_orth_forward(&ol, x0, 64, y0_pre);
    musk_orth_consolidate(&ol, x0, 64, 1.0);
    musk_orth_expand_sfpe(&ol, 4, 4, 5678ULL);
    double x0_exp[64 * 20];
    memset(x0_exp, 0, sizeof(x0_exp));
    for (size_t i = 0; i < 64; ++i) memcpy(x0_exp + i * 20, x0 + i * 16, 16 * sizeof(double));
    double y0_exp[64 * 20];
    musk_orth_forward(&ol, x0_exp, 64, y0_exp);
    double sfpe_drift = 0.0;
    for (size_t i = 0; i < 64; ++i) {
        for (size_t o = 0; o < 16; ++o) {
            double d = fabs(y0_exp[i * 20 + o] - y0_pre[i * 16 + o]);
            if (d > sfpe_drift) sfpe_drift = d;
        }
    }
    double gw[20 * 20];
    for (size_t i = 0; i < 20 * 20; ++i) gw[i] = musk_rng_normal01(&rng);
    musk_orth_project_grad(&ol, gw);
    for (size_t i = 0; i < 20 * 20; ++i) ol.w[i] -= 0.01 * gw[i];
    musk_orth_forward(&ol, x0_exp, 64, y0_post);
    double gnp_drift = 0.0;
    for (size_t i = 0; i < 64; ++i) {
        for (size_t o = 0; o < 16; ++o) {
            double d = fabs(y0_post[i * 20 + o] - y0_pre[i * 16 + o]);
            if (d > gnp_drift) gnp_drift = d;
        }
    }
    musk_orth_free(&ol);
    if (sfpe_drift > 1e-13 || gnp_drift > 1e-12) ok = 0;
    (void)y0_post;

    MuskDeltaKVBank kv;
    musk_kv_init(&kv, 16, 16);
    double qmat[16 * 16];
    for (size_t i = 0; i < 16 * 16; ++i) qmat[i] = musk_rng_normal01(&rng);
    musk_qr_mgs_f64(qmat, 16, 16);
    double k0[16], k1[16], v0[16], v1[16], out_v[16];
    for (size_t i = 0; i < 16; ++i) {
        k0[i] = qmat[i * 16 + 0]; k1[i] = qmat[i * 16 + 1];
        v0[i] = musk_rng_normal01(&rng); v1[i] = musk_rng_normal01(&rng);
    }
    musk_kv_write(&kv, k0, v0, 1.0);
    musk_kv_write(&kv, k1, v1, 1.0);
    double kv_erase = musk_kv_erase(&kv, k0);
    musk_kv_query(&kv, k1, out_v);
    double kv_unrel2 = 0.0;
    for (size_t i = 0; i < 16; ++i) { double d = out_v[i] - v1[i]; kv_unrel2 += d * d; }
    double kv_unrel = sqrt(kv_unrel2);
    musk_kv_free(&kv);
    if (kv_erase > 1e-14 || kv_unrel > 1e-14) ok = 0;

    /* 3. Exact analytic BPTT central finite-difference verification on MuskSeqModel */
    MuskSeqConfig cfg = musk_seq_default_cfg();
    cfg.d_model = 16; cfg.n_heads = 2; cfg.d_kv = 4; cfg.d_ff = 24;
    cfg.max_thought_steps = 3; cfg.max_seq = 32;
    MuskSeqModel sm;
    musk_seq_model_init(&sm, &cfg, 7777ULL);
    MuskArena ar;
    musk_arena_init(&ar, musk_seq_train_arena_bytes(&cfg, 16));
    float* grad = (float*)calloc(sm.w.layout.total_params, sizeof(float));
    int32_t seq[10] = { 'a', '=', '3', ';', 'b', '=', '5', ';', 'a', '3' };
    float loss0 = 0.0f, ek0 = 0.0f;
    musk_seq_lm_loss_and_grad(&sm.w, seq, 10, 8, 3, 0.0f, 0, 0.001f, 1.0f,
                              MUSK_BACKEND_CPU_AVX2, &ar, grad, &loss0, &ek0, NULL);

    MuskSpan check_spans[] = {
        sm.w.layout.byte_emb, sm.w.layout.stem.wq, sm.w.layout.stem.mk_q,
        sm.w.layout.stem.mk_g, sm.w.layout.stem.mk_o, sm.w.layout.stem.w_gate,
        sm.w.layout.thought.wq, sm.w.layout.thought.mk_v, sm.w.layout.step_emb,
        sm.w.layout.halt_w, sm.w.layout.final_norm, sm.w.layout.lm_head_w
    };
    const float eps_fd = 5e-3f;
    double min_cos = 1.0;
    float* g_dummy = (float*)calloc(sm.w.layout.total_params, sizeof(float));
    for (size_t si = 0; si < sizeof(check_spans) / sizeof(check_spans[0]); ++si) {
        MuskSpan sp = check_spans[si];
        size_t cnt = (sp.size < 8) ? sp.size : 8;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t j = 0; j < cnt; ++j) {
            size_t idx = sp.offset + ((j * (sp.size / cnt)) % sp.size);
            float orig = sm.w.params[idx];
            float lp = 0.0f, lm = 0.0f;
            sm.w.params[idx] = orig + eps_fd;
            memset(g_dummy, 0, sm.w.layout.total_params * sizeof(float));
            musk_seq_lm_loss_and_grad(&sm.w, seq, 10, 8, 3, 0.0f, 0, 0.001f, 1.0f,
                                      MUSK_BACKEND_SCALAR_REF, &ar, g_dummy, &lp, NULL, NULL);
            sm.w.params[idx] = orig - eps_fd;
            memset(g_dummy, 0, sm.w.layout.total_params * sizeof(float));
            musk_seq_lm_loss_and_grad(&sm.w, seq, 10, 8, 3, 0.0f, 0, 0.001f, 1.0f,
                                      MUSK_BACKEND_SCALAR_REF, &ar, g_dummy, &lm, NULL, NULL);
            sm.w.params[idx] = orig;
            double fd = ((double)lp - (double)lm) / (2.0 * eps_fd);
            double an = (double)grad[idx];
            dot += fd * an; na += fd * fd; nb += an * an;
        }
        double c = (na > 1e-20 && nb > 1e-20) ? (dot / sqrt(na * nb)) : 1.0;
        if (c < min_cos) min_cos = c;
    }
    free(g_dummy);
    free(grad);
    if (min_cos < 0.999) ok = 0;

    /* 4. Ablation & halting coupling + XMSK roundtrip & corruption check */
    float s_c = 0.0f, s_m = 0.0f, s_k1 = 0.0f, s_k3 = 0.0f;
    int32_t p_ids[9] = { 'a', '=', '3', ';', 'b', '=', '5', ';', 'a' };
    int32_t c_ids[1] = { '3' };
    musk_arena_reset(&ar);
    musk_seq_score_candidate(&sm.w, p_ids, 9, c_ids, 1, 3, 0.0f, 0, MUSK_BACKEND_CPU_AVX2, &ar, &s_c, NULL, NULL);
    musk_seq_score_candidate(&sm.w, p_ids, 9, c_ids, 1, 3, 0.0f, 1, MUSK_BACKEND_CPU_AVX2, &ar, &s_m, NULL, NULL);
    musk_seq_score_candidate(&sm.w, p_ids, 9, c_ids, 1, 1, 0.0f, 0, MUSK_BACKEND_CPU_AVX2, &ar, &s_k1, NULL, NULL);
    musk_seq_score_candidate(&sm.w, p_ids, 9, c_ids, 1, 3, 0.0f, 0, MUSK_BACKEND_CPU_AVX2, &ar, &s_k3, NULL, NULL);
    float a03_d = fabsf(s_c - s_m), a04_d = fabsf(s_k3 - s_k1);

    const char* tmp_xmsk = "musk_selftest_tmp.xmsk";
    uint64_t h0 = musk_seq_weights_hash(&sm.w);
    sm.opt_step = 17; sm.data_cursor = 136;
    MuskStatus st_sv = musk_seq_save_xmsk(&sm, tmp_xmsk);
    MuskSeqModel sm2;
    MuskStatus st_ld = musk_seq_load_xmsk(&sm2, tmp_xmsk);
    int hash_eq = (st_sv == MUSK_OK && st_ld == MUSK_OK &&
                   musk_seq_weights_hash(&sm2.w) == h0 &&
                   sm2.opt_step == 17 && sm2.data_cursor == 136 &&
                   sm2.rng.s[0] == sm.rng.s[0]);
    if (st_ld == MUSK_OK) musk_seq_model_free(&sm2);
    /* Corrupt 1 byte -> must reject with MUSK_ERR_CORRUPT */
    FILE* cf = fopen(tmp_xmsk, "r+b");
    int corrupt_caught = 0;
    if (cf) {
        fseek(cf, 90, SEEK_SET);
        int ch = fgetc(cf);
        fseek(cf, 90, SEEK_SET);
        fputc(ch ^ 0xFF, cf);
        fclose(cf);
        MuskSeqModel sm_bad;
        corrupt_caught = (musk_seq_load_xmsk(&sm_bad, tmp_xmsk) == MUSK_ERR_CORRUPT);
    }
    remove(tmp_xmsk);
    musk_arena_free(&ar);
    musk_seq_model_free(&sm);
    if (!hash_eq || !corrupt_caught) ok = 0;

    /* 5. Optional live CUDA backend check */
    MuskCudaCaps caps;
    memset(&caps, 0, sizeof(caps));
    char cuda_err[256] = {0};
    float cuda_err_max = -1.0f;
    double cuda_cmp_ms = 0.0, cuda_exec_ms = 0.0;
    MuskCudaCtx* cctx = musk_cuda_create(0, &caps, cuda_err, sizeof(cuda_err));
    if (cctx) {
        MuskStatus cst = musk_cuda_selftest_kernels(cctx, &cuda_err_max, &cuda_cmp_ms, &cuda_exec_ms, cuda_err, sizeof(cuda_err));
        if (cst != MUSK_OK) ok = 0;
        musk_cuda_destroy(cctx);
    }

    printf("status=%s backend=%s gemm_nt=%.2e gemm_nn=%.2e gemm_tn=%.2e rms_err=%.2e swg_err=%.2e "
           "sfpe_drift=%.2e gnp_drift=%.2e kv_erase=%.2e kv_unrelated=%.2e min_cos=%.6f "
           "a03_delta=%.6f a04_delta=%.6f hash_eq=%d corrupt_caught=%d "
           "cuda_avail=%d cuda_sm=%d%d cuda_err=%.2e cuda_compile_ms=%.2f cuda_exec_ms=%.3f\n",
           ok ? "PASS" : "FAIL", musk_backend_name(MUSK_BACKEND_CPU_AVX2),
           e_nt, e_nn, e_tn, e_rms, e_swg,
           sfpe_drift, gnp_drift, kv_erase, kv_unrel, min_cos,
           a03_d, a04_d, hash_eq, corrupt_caught,
           caps.available, caps.sm_major, caps.sm_minor, cuda_err_max, cuda_cmp_ms, cuda_exec_ms);
    return ok ? 0 : 1;
}

static int run_bench_gemm(size_t M, size_t K, size_t N, int reps) {
    MuskRng rng; musk_rng_seed(&rng, 555ULL);
    float* A = (float*)musk_aligned_alloc(M * K * sizeof(float), MUSK_ALIGN);
    float* B = (float*)musk_aligned_alloc(N * K * sizeof(float), MUSK_ALIGN);
    float* C_ref = (float*)musk_aligned_alloc(M * N * sizeof(float), MUSK_ALIGN);
    float* C_avx = (float*)musk_aligned_alloc(M * N * sizeof(float), MUSK_ALIGN);
    for (size_t i = 0; i < M * K; ++i) A[i] = (float)musk_rng_normal01(&rng);
    for (size_t i = 0; i < N * K; ++i) B[i] = (float)musk_rng_normal01(&rng);

    const MuskOps* ref = musk_ops_scalar_ref();
    const MuskOps* avx = musk_ops_avx2();
    ref->gemm_nt(A, B, NULL, C_ref, M, K, N, 0);
    double t0 = musk_now_ms();
    for (int r = 0; r < reps; ++r) ref->gemm_nt(A, B, NULL, C_ref, M, K, N, 0);
    double ref_ms = (musk_now_ms() - t0) / reps;

    avx->gemm_nt(A, B, NULL, C_avx, M, K, N, 0);
    double t1 = musk_now_ms();
    for (int r = 0; r < reps; ++r) avx->gemm_nt(A, B, NULL, C_avx, M, K, N, 0);
    double avx_ms = (musk_now_ms() - t1) / reps;
    float avx_err = max_abs_diff(C_ref, C_avx, M * N);

    double cuda_h2d = -1.0, cuda_ms = -1.0, cuda_d2h = -1.0;
    float cuda_err_v = -1.0f;
    MuskCudaCaps caps; memset(&caps, 0, sizeof(caps));
    char eb[128] = {0};
    MuskCudaCtx* cctx = musk_cuda_create(0, &caps, eb, sizeof(eb));
    if (cctx) {
        float* C_gpu = (float*)musk_aligned_alloc(M * N * sizeof(float), MUSK_ALIGN);
        musk_cuda_bench_gemm_nt(cctx, A, B, C_gpu, M, K, N, reps, &cuda_h2d, &cuda_ms, &cuda_d2h);
        cuda_err_v = max_abs_diff(C_ref, C_gpu, M * N);
        musk_aligned_free(C_gpu);
        musk_cuda_destroy(cctx);
    }
    double gflops = 2.0 * (double)M * (double)K * (double)N * 1e-9;
    printf("{\"M\":%llu,\"K\":%llu,\"N\":%llu,\"reps\":%d,"
           "\"scalar_ms\":%.4f,\"scalar_gflops\":%.2f,"
           "\"avx2_ms\":%.4f,\"avx2_gflops\":%.2f,\"avx2_speedup\":%.2f,\"avx2_err\":%.2e,"
           "\"cuda_avail\":%d,\"cuda_sm\":\"%d%d\",\"cuda_fp16_tc\":%d,\"cuda_bf16\":%d,\"cuda_fp4\":%d,"
           "\"cuda_h2d_ms\":%.3f,\"cuda_exec_ms\":%.4f,\"cuda_d2h_ms\":%.3f,\"cuda_gflops\":%.2f,\"cuda_err\":%.2e}\n",
           (unsigned long long)M, (unsigned long long)K, (unsigned long long)N, reps,
           ref_ms, gflops / (ref_ms * 1e-3),
           avx_ms, gflops / (avx_ms * 1e-3), ref_ms / avx_ms, avx_err,
           caps.available, caps.sm_major, caps.sm_minor, caps.supports_fp16_tc, caps.supports_bf16, caps.supports_fp4,
           cuda_h2d, cuda_ms, cuda_d2h, (cuda_ms > 0) ? (gflops / (cuda_ms * 1e-3)) : 0.0, cuda_err_v);
    musk_aligned_free(A); musk_aligned_free(B); musk_aligned_free(C_ref); musk_aligned_free(C_avx);
    return 0;
}

static int run_bench_cuda_cnet(size_t N, int steps) {
    size_t I = 16, H1 = 96, H2 = 48, O = 2;
    MuskRng rng; musk_rng_seed(&rng, 12901ULL);
    float* x = (float*)malloc(N * I * sizeof(float));
    int64_t* y = (int64_t*)malloc(N * sizeof(int64_t));
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < I; ++j) x[i * I + j] = (float)musk_rng_normal01(&rng);
        y[i] = (x[i * I + 0] + 0.65f * x[i * I + 1] * x[i * I + 2] > 0.0f) ? 1 : 0;
    }
    MuskConceptNet nc, ng;
    musk_cnet_init(&nc, I, H1, H2, O, 1, 12001ULL);
    musk_cnet_init(&ng, I, H1, H2, O, 1, 12001ULL);
    MuskArena ar; musk_arena_init(&ar, N * (H1 * 4 + H2 * 4 + O * 4 + 64) * sizeof(float) + 65536u);
    double t0 = musk_now_ms();
    musk_cnet_train_cls(&nc, x, y, N, steps, 5e-3f, 0.015f, MUSK_BACKEND_CPU_AVX2, &ar);
    double cpu_ms = musk_now_ms() - t0;

    MuskCudaCaps caps; memset(&caps, 0, sizeof(caps));
    char eb[256] = {0};
    double h2d = -1, gtr = -1, d2h = -1;
    int cuda_ok = 0;
    MuskCudaCtx* cctx = musk_cuda_create(0, &caps, eb, sizeof(eb));
    if (cctx) {
        MuskStatus st = musk_cuda_cnet_train_cls(cctx, &ng, x, y, N, steps, 5e-3f, 0.015f, &h2d, &gtr, &d2h, eb, sizeof(eb));
        cuda_ok = (st == MUSK_OK);
        musk_cuda_destroy(cctx);
    }
    float* oc = (float*)malloc(N * O * sizeof(float));
    float* og = (float*)malloc(N * O * sizeof(float));
    musk_cnet_forward(&nc, x, N, oc, MUSK_BACKEND_CPU_AVX2, &ar);
    musk_cnet_forward(&ng, x, N, og, MUSK_BACKEND_CPU_AVX2, &ar);
    size_t hc = 0, hg = 0;
    for (size_t i = 0; i < N; ++i) {
        if ((oc[i * O + 1] > oc[i * O] ? 1 : 0) == y[i]) hc++;
        if ((og[i * O + 1] > og[i * O] ? 1 : 0) == y[i]) hg++;
    }
    float md = max_abs_diff(oc, og, N * O);
    printf("{\"N\":%llu,\"steps\":%d,\"params\":%llu,\"cpu_avx2_ms\":%.3f,\"cpu_acc\":%.4f,"
           "\"cuda_ok\":%d,\"cuda_sm\":\"%d%d\",\"cuda_h2d_ms\":%.3f,\"cuda_train_ms\":%.3f,"
           "\"cuda_d2h_ms\":%.3f,\"cuda_acc\":%.4f,\"max_logit_diff\":%.2e}\n",
           (unsigned long long)N, steps, (unsigned long long)nc.total_params,
           cpu_ms, (double)hc / (double)N,
           cuda_ok, caps.sm_major, caps.sm_minor, h2d, gtr, d2h, (double)hg / (double)N, md);
    free(oc); free(og); free(x); free(y);
    musk_arena_free(&ar); musk_cnet_free(&nc); musk_cnet_free(&ng);
    return cuda_ok ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("Usage: xavier_musk [--selftest | --bench-gemm M K N reps | --bench-cuda-cnet N steps | --train-seq ...]\n");
        return 2;
    }
    if (strcmp(argv[1], "--selftest") == 0) return run_selftest();
    if (strcmp(argv[1], "--bench-cuda-cnet") == 0) {
        size_t N = (argc > 2) ? (size_t)atoi(argv[2]) : 256;
        int steps = (argc > 3) ? atoi(argv[3]) : 80;
        return run_bench_cuda_cnet(N, steps);
    }
    if (strcmp(argv[1], "--bench-gemm") == 0) {
        size_t M = (argc > 2) ? (size_t)atoi(argv[2]) : 128;
        size_t K = (argc > 3) ? (size_t)atoi(argv[3]) : 256;
        size_t N = (argc > 4) ? (size_t)atoi(argv[4]) : 256;
        int reps = (argc > 5) ? atoi(argv[5]) : 10;
        return run_bench_gemm(M, K, N, reps);
    }
    if (strcmp(argv[1], "--train-seq") == 0) {
        const char* corpus_path = NULL;
        const char* init_x12s = NULL;
        const char* resume_xmsk = NULL;
        const char* out_xmsk = NULL;
        const char* out_x12s = NULL;
        MuskSeqConfig cfg = musk_seq_default_cfg();
        MuskTrainCfg tc;
        memset(&tc, 0, sizeof(tc));
        tc.steps = 50; tc.batch_size = 8; tc.num_threads = 0;
        tc.lr = 3e-3f; tc.min_lr = 3e-4f; tc.wd = 0.01f; tc.grad_clip = 1.0f;
        tc.kl_weight = 0.001f; tc.log_every = 10; tc.backend = MUSK_BACKEND_CPU_AVX2;
        uint64_t seed = 12801ULL;

        for (int i = 2; i < argc; ++i) {
            if (strcmp(argv[i], "--corpus") == 0 && i + 1 < argc) corpus_path = argv[++i];
            else if (strcmp(argv[i], "--init-x12s") == 0 && i + 1 < argc) init_x12s = argv[++i];
            else if (strcmp(argv[i], "--resume") == 0 && i + 1 < argc) resume_xmsk = argv[++i];
            else if (strcmp(argv[i], "--out-xmsk") == 0 && i + 1 < argc) { out_xmsk = argv[++i]; tc.ckpt_out = out_xmsk; }
            else if (strcmp(argv[i], "--out-x12s") == 0 && i + 1 < argc) out_x12s = argv[++i];
            else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) tc.steps = atoi(argv[++i]);
            else if (strcmp(argv[i], "--total-steps") == 0 && i + 1 < argc) tc.total_steps = atoi(argv[++i]);
            else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) tc.batch_size = atoi(argv[++i]);
            else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) tc.num_threads = atoi(argv[++i]);
            else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) tc.lr = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--d-model") == 0 && i + 1 < argc) cfg.d_model = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--d-ff") == 0 && i + 1 < argc) cfg.d_ff = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--max-k") == 0 && i + 1 < argc) cfg.max_thought_steps = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) cfg.max_seq = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
            else if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
                const char* b = argv[++i];
                tc.backend = (strcmp(b, "scalar") == 0) ? MUSK_BACKEND_SCALAR_REF : MUSK_BACKEND_CPU_AVX2;
            }
        }
        if (!corpus_path) { fprintf(stderr, "Missing --corpus\n"); return 2; }
        MuskCorpus corp;
        MuskStatus st = musk_corpus_load_x12q(&corp, corpus_path);
        if (st != MUSK_OK) { fprintf(stderr, "corpus load failed: %s\n", musk_status_str(st)); return 1; }

        MuskSeqModel m;
        if (resume_xmsk) {
            st = musk_seq_load_xmsk(&m, resume_xmsk);
        } else {
            st = musk_seq_model_init(&m, &cfg, seed);
            if (st == MUSK_OK && init_x12s) {
                MuskSeqWeights iw;
                int64_t step0 = 0;
                st = musk_seq_load_x12s(&iw, &step0, init_x12s);
                if (st == MUSK_OK) {
                    musk_seq_model_free(&m);
                    st = musk_seq_model_init(&m, &iw.cfg, 0);
                    if (st == MUSK_OK) memcpy(m.w.params, iw.params, iw.layout.total_params * sizeof(float));
                    musk_seq_weights_free(&iw);
                }
            }
        }
        if (st != MUSK_OK) { fprintf(stderr, "model init/load failed: %s\n", musk_status_str(st)); musk_corpus_free(&corp); return 1; }

        MuskTrainReport rep;
        st = musk_train_seq_corpus(&m, &corp, &tc, &rep);
        if (st == MUSK_OK && out_x12s) st = musk_seq_save_x12s(&m.w, m.opt_step, out_x12s);
        if (st == MUSK_OK) {
            printf("{\"status\":\"OK\",\"backend\":\"%s\",\"params\":%llu,\"start_step\":%d,\"end_step\":%d,"
                   "\"first_loss\":%.6f,\"last_loss\":%.6f,\"best_loss\":%.6f,"
                   "\"elapsed_ms\":%.2f,\"steps_per_sec\":%.3f,\"weight_hash\":%llu,"
                   "\"arena_peak_bytes\":%llu,"
                   "\"prof\":{\"norm_ms\":%.2f,\"gemm_ms\":%.2f,\"attn_ms\":%.2f,\"deltakv_ms\":%.2f,\"swiglu_ms\":%.2f,\"loss_ms\":%.2f,\"opt_ms\":%.2f}}\n",
                   musk_backend_name(tc.backend), (unsigned long long)m.w.layout.total_params,
                   rep.start_step, rep.end_step, rep.first_loss, rep.last_loss, rep.best_loss,
                   rep.elapsed_ms, rep.steps_per_sec, (unsigned long long)rep.weight_hash,
                   (unsigned long long)rep.arena_peak_bytes,
                   rep.profile.norm_ms, rep.profile.gemm_ms, rep.profile.attn_ms,
                   rep.profile.deltakv_ms, rep.profile.swiglu_ms, rep.profile.loss_ms, rep.profile.opt_ms);
        } else {
            fprintf(stderr, "train failed: %s\n", musk_status_str(st));
        }
        musk_seq_model_free(&m);
        musk_corpus_free(&corp);
        return (st == MUSK_OK) ? 0 : 1;
    }
    fprintf(stderr, "Unknown command: %s\n", argv[1]);
    return 2;
}

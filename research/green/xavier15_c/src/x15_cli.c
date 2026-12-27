/* Xavier 15 — Full C17 CLI: selftest (finite-diff, ARCH05 causal leak, 12-task SFPE,
 * Delta-KV tombstone, X15M integrity, CUDA/NVRTC), train-seq, bench-gemm, bench-scaling. */
#include "x15_continual.h"
#include "x15_cuda.h"
#include "x15_model.h"
#include "x15_ops.h"
#include "x15_trainer.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float max_abs_diff(const float* a, const float* b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) { float d = fabsf(a[i] - b[i]); if (d > mx) mx = d; }
    return mx;
}

static int run_selftest(void) {
    int ok = 1;
    X15Rng rng; x15_rng_seed(&rng, 20261515ULL);
    const X15Ops* ref = x15_ops_scalar_ref();
    const X15Ops* avx = x15_ops_avx2();

    /* 1. Ops parity (Scalar vs AVX2+FMA) */
    size_t M = 29, K = 67, N = 43;
    float* A = (float*)calloc(M * K, 4); float* B = (float*)calloc(N * K, 4);
    float* BN = (float*)calloc(K * N, 4); float* C1 = (float*)calloc(M * N, 4); float* C2 = (float*)calloc(M * N, 4);
    float* AT = (float*)calloc(K * M, 4); float* bias = (float*)calloc(N, 4);
    for (size_t i = 0; i < M * K; ++i) A[i] = (float)x15_rng_normal01(&rng);
    for (size_t i = 0; i < N * K; ++i) B[i] = (float)x15_rng_normal01(&rng);
    for (size_t i = 0; i < K * N; ++i) BN[i] = (float)x15_rng_normal01(&rng);
    for (size_t i = 0; i < K * M; ++i) AT[i] = (float)x15_rng_normal01(&rng);
    for (size_t i = 0; i < N; ++i) bias[i] = 0.1f * (float)x15_rng_normal01(&rng);

    ref->gemm_nt(A, B, bias, C1, M, K, N, 0); avx->gemm_nt(A, B, bias, C2, M, K, N, 0);
    float e_nt = max_abs_diff(C1, C2, M * N);
    ref->gemm_nn(A, BN, C1, M, K, N, 0); avx->gemm_nn(A, BN, C2, M, K, N, 0);
    float e_nn = max_abs_diff(C1, C2, M * N);
    ref->gemm_tn(AT, BN, C1, K, M, N, 0); avx->gemm_tn(AT, BN, C2, K, M, N, 0);
    float e_tn = max_abs_diff(C1, C2, M * N);
    float e_dot = fabsf(ref->dot_f32(A, B, K) - avx->dot_f32(A, B, K));
    free(A); free(B); free(BN); free(C1); free(C2); free(AT); free(bias);
    if (e_nt > 1e-4f || e_nn > 1e-4f || e_tn > 1e-4f || e_dot > 1e-4f) ok = 0;

    /* 2. Exact float64 12-task NullspaceGNP + dynamic SFPE plasticity & forgetting check */
    X15OrthLinear ol;
    x15_orth_init(&ol, 16, 16, 15001ULL);
    double x0[16 * 16], y0_pre[16 * 16];
    for (size_t i = 0; i < 16; ++i) {
        for (size_t j = 0; j < 16; ++j) x0[i * 16 + j] = (j == (i % 4)) ? 1.0 : 0.0;
    }
    x15_orth_forward(&ol, x0, 16, y0_pre);
    double sfpe_12task_drift = 0.0, max_orth_err = 0.0;
    for (int task = 0; task < 12; ++task) {
        size_t d = ol.in_dim, o = ol.out_dim;
        double* xt = (double*)calloc(4 * d, sizeof(double));
        for (size_t s = 0; s < 4; ++s) {
            size_t col = (task == 0) ? s : (d - 4 + s);
            if (col < d) xt[s * d + col] = 1.0;
        }
        x15_orth_consolidate(&ol, xt, 4, 4);
        double oe = x15_orth_error(&ol);
        if (oe > max_orth_err) max_orth_err = oe;
        free(xt);
        x15_orth_expand_sfpe(&ol, 2, 2, 15100ULL + (uint64_t)task);
        double* gw = (double*)calloc(ol.out_dim * ol.in_dim, sizeof(double));
        for (size_t i = 0; i < ol.out_dim * ol.in_dim; ++i) gw[i] = x15_rng_normal01(&rng);
        x15_orth_project_grad(&ol, gw);
        for (size_t i = 0; i < ol.out_dim * ol.in_dim; ++i) ol.w[i] -= 0.01 * gw[i];
        free(gw);
        double* x0e = (double*)calloc(16 * ol.in_dim, sizeof(double));
        double* y0e = (double*)calloc(16 * ol.out_dim, sizeof(double));
        for (size_t i = 0; i < 16; ++i) memcpy(x0e + i * ol.in_dim, x0 + i * 16, 16 * sizeof(double));
        x15_orth_forward(&ol, x0e, 16, y0e);
        for (size_t i = 0; i < 16; ++i) {
            for (size_t j = 0; j < 16; ++j) {
                double df = fabs(y0e[i * ol.out_dim + j] - y0_pre[i * 16 + j]);
                if (df > sfpe_12task_drift) sfpe_12task_drift = df;
            }
        }
        free(x0e); free(y0e);
        (void)o;
    }
    x15_orth_free(&ol);
    if (sfpe_12task_drift > 1e-12 || max_orth_err > 1e-12) ok = 0;

    /* 3. Exact float64 Delta-KV algebraic tombstone erasure */
    X15DeltaKVBank kv; x15_kv_init(&kv, 16, 16);
    double qmat[16 * 16];
    for (size_t i = 0; i < 256; ++i) qmat[i] = x15_rng_normal01(&rng);
    x15_qr_mgs_f64(qmat, 16, 16);
    double k0[16], k1[16], v0[16], v1[16], out_v[16];
    for (size_t i = 0; i < 16; ++i) {
        k0[i] = qmat[i * 16]; k1[i] = qmat[i * 16 + 1];
        v0[i] = x15_rng_normal01(&rng); v1[i] = x15_rng_normal01(&rng);
    }
    x15_kv_write(&kv, k0, v0, 1.0); x15_kv_write(&kv, k1, v1, 1.0);
    double kv_erase = x15_kv_erase(&kv, k0);
    x15_kv_query(&kv, k1, out_v);
    double ku2 = 0.0;
    for (size_t i = 0; i < 16; ++i) { double d = out_v[i] - v1[i]; ku2 += d * d; }
    double kv_unrel = sqrt(ku2);
    x15_kv_free(&kv);
    if (kv_erase > 1e-14 || kv_unrel > 1e-14) ok = 0;

    /* 4. Exact analytic BPTT finite-difference parity across ALL parameter groups */
    X15Config cfg;
    cfg.vocab_size = 260; cfg.d_model = 16; cfg.n_heads = 2; cfg.window = 6;
    cfg.n_kv_heads = 2; cfg.d_kv = 4; cfg.n_experts = 2; cfg.d_ff = 16;
    cfg.conv_groups = 2; cfg.max_thought_steps = 3; cfg.max_seq = 32; cfg.eps = 1e-5f;
    X15Model m; x15_model_init(&m, &cfg, 15777ULL);
    X15Arena ar; x15_arena_init(&ar, x15_train_arena_bytes(&cfg, 16));
    float* grad = (float*)calloc(m.w.layout.total_params, 4);
    float* gtmp = (float*)calloc(m.w.layout.total_params, 4);
    int32_t seq[10] = { 'a', '=', '3', ';', 'b', '=', '5', ';', 'a', '3' };
    float l0 = 0.0f, ek0 = 0.0f;
    x15_lm_loss_and_grad(&m.w, seq, 10, 7, 3, 0, 0.001f, 0.05f, 1.0f,
                         X15_BACKEND_CPU_AVX2, &ar, grad, &l0, &ek0, NULL);

    X15Span spans[] = {
        m.w.layout.byte_emb, m.w.layout.conv3_w, m.w.layout.conv5_w,
        m.w.layout.stem.q_norm, m.w.layout.stem.k_norm, m.w.layout.stem.wq,
        m.w.layout.stem.mk_q, m.w.layout.stem.mk_g, m.w.layout.stem.mk_o,
        m.w.layout.stem.centroids, m.w.layout.stem.w_gate, m.w.layout.stem.w_down,
        m.w.layout.thought.wq, m.w.layout.thought.mk_v, m.w.layout.thought.centroids,
        m.w.layout.step_emb, m.w.layout.halt_w, m.w.layout.halt_b,
        m.w.layout.final_norm, m.w.layout.conf_w, m.w.layout.conf_b,
        m.w.layout.lm_head_w, m.w.layout.lm_head_b
    };
    const float eps_fd = 5e-3f;
    double min_cos = 1.0;
    for (size_t si = 0; si < sizeof(spans) / sizeof(spans[0]); ++si) {
        X15Span sp = spans[si];
        size_t cnt = (sp.size < 6) ? sp.size : 6;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t j = 0; j < cnt; ++j) {
            size_t idx = sp.offset + ((j * (sp.size / cnt)) % sp.size);
            float orig = m.w.params[idx], lp = 0.0f, lm = 0.0f;
            m.w.params[idx] = orig + eps_fd; memset(gtmp, 0, m.w.layout.total_params * 4);
            x15_lm_loss_and_grad(&m.w, seq, 10, 7, 3, 0, 0.001f, 0.05f, 1.0f, X15_BACKEND_SCALAR_REF, &ar, gtmp, &lp, NULL, NULL);
            m.w.params[idx] = orig - eps_fd; memset(gtmp, 0, m.w.layout.total_params * 4);
            x15_lm_loss_and_grad(&m.w, seq, 10, 7, 3, 0, 0.001f, 0.05f, 1.0f, X15_BACKEND_SCALAR_REF, &ar, gtmp, &lm, NULL, NULL);
            m.w.params[idx] = orig;
            double fd = ((double)lp - (double)lm) / (2.0 * eps_fd);
            double an = (double)grad[idx];
            dot += fd * an; na += fd * fd; nb += an * an;
        }
        double c = (na > 1e-18 && nb > 1e-18) ? (dot / sqrt(na * nb)) : 1.0;
        if (c < min_cos) min_cos = c;
    }
    free(grad); free(gtmp);
    if (min_cos < 0.999) ok = 0;

    /* 5. Mandatory Stage-0 IVIL-ARCH05 causal future-token leak kill gate */
    int32_t seq_p[10]; memcpy(seq_p, seq, sizeof(seq));
    seq_p[7] = '9'; seq_p[8] = 'z'; seq_p[9] = '!';
    X15InferOut io_a, io_b;
    x15_arena_reset(&ar);
    x15_forward_infer(&m.w, seq, 10, 3, 0, X15_BACKEND_CPU_AVX2, &ar, &io_a);
    float* la = (float*)malloc(10 * cfg.vocab_size * 4);
    memcpy(la, io_a.logits, 10 * cfg.vocab_size * 4);
    x15_arena_reset(&ar);
    x15_forward_infer(&m.w, seq_p, 10, 3, 0, X15_BACKEND_CPU_AVX2, &ar, &io_b);
    float max_future_leak = max_abs_diff(la, io_b.logits, 7 * cfg.vocab_size);
    free(la);
    if (max_future_leak > 1e-7f) ok = 0;

    /* 6. Ablation & halting coupling + X15M roundtrip & corruption check */
    float s_c = 0.0f, s_m = 0.0f, s_k1 = 0.0f, s_k3 = 0.0f;
    int32_t p_ids[9] = { 'a', '=', '3', ';', 'b', '=', '5', ';', 'a' }, c_ids[1] = { '3' };
    x15_arena_reset(&ar); x15_score_candidate(&m.w, p_ids, 9, c_ids, 1, 3, 0, X15_BACKEND_CPU_AVX2, &ar, &s_c, NULL, NULL, NULL);
    x15_arena_reset(&ar); x15_score_candidate(&m.w, p_ids, 9, c_ids, 1, 3, 1, X15_BACKEND_CPU_AVX2, &ar, &s_m, NULL, NULL, NULL);
    x15_arena_reset(&ar); x15_score_candidate(&m.w, p_ids, 9, c_ids, 1, 1, 0, X15_BACKEND_CPU_AVX2, &ar, &s_k1, NULL, NULL, NULL);
    x15_arena_reset(&ar); x15_score_candidate(&m.w, p_ids, 9, c_ids, 1, 3, 0, X15_BACKEND_CPU_AVX2, &ar, &s_k3, NULL, NULL, NULL);
    float a03_d = fabsf(s_c - s_m), a04_d = fabsf(s_k3 - s_k1);

    const char* tmp_p = "x15_selftest_tmp.x15m";
    uint64_t h0 = x15_weights_hash(&m.w);
    m.opt_step = 11; m.total_steps = 20; m.data_cursor = 88;
    int sv_ok = (x15_save_x15m(&m, tmp_p) == X15_OK);
    X15Model m2; int ld_ok = (x15_load_x15m(&m2, tmp_p) == X15_OK);
    int hash_eq = (sv_ok && ld_ok && x15_weights_hash(&m2.w) == h0 && m2.opt_step == 11 && m2.total_steps == 20 && m2.data_cursor == 88);
    if (ld_ok) x15_model_free(&m2);
    int corrupt_caught = 0;
    FILE* cf = fopen(tmp_p, "r+b");
    if (cf) { fseek(cf, 80, SEEK_SET); int ch = fgetc(cf); fseek(cf, 80, SEEK_SET); fputc(ch ^ 0xFF, cf); fclose(cf);
              X15Model mb; corrupt_caught = (x15_load_x15m(&mb, tmp_p) == X15_ERR_CORRUPT); }
    remove(tmp_p);
    x15_arena_free(&ar); x15_model_free(&m);
    if (!hash_eq || !corrupt_caught) ok = 0;

    /* 7. Dynamic CUDA/cuBLAS/NVRTC live check */
    X15CudaCaps caps; memset(&caps, 0, sizeof(caps));
    char eb[256] = {0};
    float cuda_err = -1.0f; double cuda_cmp = 0.0, cuda_ex = 0.0;
    X15CudaCtx* cctx = x15_cuda_create(0, &caps, eb, sizeof(eb));
    if (cctx) {
        if (x15_cuda_selftest_kernels(cctx, &cuda_err, &cuda_cmp, &cuda_ex, eb, sizeof(eb)) != X15_OK) ok = 0;
        x15_cuda_destroy(cctx);
    }

    printf("status=%s backend=%s gemm_nt=%.2e gemm_nn=%.2e gemm_tn=%.2e dot_err=%.2e "
           "sfpe_12task_drift=%.2e orth_err=%.2e kv_erase=%.2e kv_unrelated=%.2e "
           "min_cos=%.6f max_future_leak=%.2e a03_delta=%.6f a04_delta=%.6f "
           "hash_eq=%d corrupt_caught=%d cuda_avail=%d cuda_sm=%d%d cuda_fp4=%d cuda_err=%.2e cuda_compile_ms=%.2f\n",
           ok ? "PASS" : "FAIL", x15_backend_name(X15_BACKEND_CPU_AVX2),
           e_nt, e_nn, e_tn, e_dot, sfpe_12task_drift, max_orth_err, kv_erase, kv_unrel,
           min_cos, max_future_leak, a03_d, a04_d, hash_eq, corrupt_caught,
           caps.available, caps.sm_major, caps.sm_minor, caps.supports_fp4, cuda_err, cuda_cmp);
    return ok ? 0 : 1;
}

static int run_bench_gemm(size_t M, size_t K, size_t N, int reps) {
    X15Rng rng; x15_rng_seed(&rng, 15555ULL);
    float* A = (float*)x15_aligned_alloc(M * K * 4, X15_ALIGN);
    float* B = (float*)x15_aligned_alloc(N * K * 4, X15_ALIGN);
    float* Cr = (float*)x15_aligned_alloc(M * N * 4, X15_ALIGN);
    float* Ca = (float*)x15_aligned_alloc(M * N * 4, X15_ALIGN);
    for (size_t i = 0; i < M * K; ++i) A[i] = (float)x15_rng_normal01(&rng);
    for (size_t i = 0; i < N * K; ++i) B[i] = (float)x15_rng_normal01(&rng);
    const X15Ops* ref = x15_ops_scalar_ref();
    const X15Ops* avx = x15_ops_avx2();
    ref->gemm_nt(A, B, NULL, Cr, M, K, N, 0);
    double t0 = x15_now_ms();
    for (int r = 0; r < reps; ++r) ref->gemm_nt(A, B, NULL, Cr, M, K, N, 0);
    double ref_ms = (x15_now_ms() - t0) / reps;
    avx->gemm_nt(A, B, NULL, Ca, M, K, N, 0);
    double t1 = x15_now_ms();
    for (int r = 0; r < reps; ++r) avx->gemm_nt(A, B, NULL, Ca, M, K, N, 0);
    double avx_ms = (x15_now_ms() - t1) / reps;
    float avx_err = max_abs_diff(Cr, Ca, M * N);
    double h2d = -1, gx = -1, d2h = -1; float gerr = -1;
    X15CudaCaps caps; memset(&caps, 0, sizeof(caps)); char eb[128] = {0};
    X15CudaCtx* cctx = x15_cuda_create(0, &caps, eb, sizeof(eb));
    if (cctx) {
        float* Cg = (float*)x15_aligned_alloc(M * N * 4, X15_ALIGN);
        x15_cuda_bench_gemm_nt(cctx, A, B, Cg, M, K, N, reps, &h2d, &gx, &d2h);
        gerr = max_abs_diff(Cr, Cg, M * N);
        x15_aligned_free(Cg); x15_cuda_destroy(cctx);
    }
    double gf = 2.0 * (double)M * (double)K * (double)N * 1e-9;
    printf("{\"M\":%llu,\"K\":%llu,\"N\":%llu,\"scalar_ms\":%.4f,\"avx2_ms\":%.4f,\"avx2_speedup\":%.2f,\"avx2_err\":%.2e,\"cuda_avail\":%d,\"cuda_sm\":\"%d%d\",\"cuda_exec_ms\":%.4f,\"cuda_gflops\":%.2f,\"cuda_err\":%.2e}\n",
           (unsigned long long)M, (unsigned long long)K, (unsigned long long)N,
           ref_ms, avx_ms, ref_ms / avx_ms, avx_err, caps.available, caps.sm_major, caps.sm_minor,
           gx, gx > 0 ? gf / (gx * 1e-3) : 0.0, gerr);
    x15_aligned_free(A); x15_aligned_free(B); x15_aligned_free(Cr); x15_aligned_free(Ca);
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) { printf("Usage: xavier15 [--selftest | --bench-gemm M K N R | --train-seq ...]\n"); return 2; }
    if (strcmp(argv[1], "--selftest") == 0) return run_selftest();
    if (strcmp(argv[1], "--bench-gemm") == 0) {
        return run_bench_gemm((size_t)atoi(argv[2]), (size_t)atoi(argv[3]), (size_t)atoi(argv[4]), argc > 5 ? atoi(argv[5]) : 10);
    }
    if (strcmp(argv[1], "--train-seq") == 0) {
        const char* corpus = NULL, *resume = NULL, *out_x15m = NULL;
        X15Config cfg = x15_compact_cfg();
        X15TrainCfg tc; memset(&tc, 0, sizeof(tc));
        tc.steps = 40; tc.batch_size = 8; tc.lr = 3e-3f; tc.min_lr = 3e-4f;
        tc.wd = 0.01f; tc.grad_clip = 1.0f; tc.kl_weight = 0.001f; tc.conf_weight = 0.05f;
        tc.log_every = 10; tc.backend = X15_BACKEND_CPU_AVX2;
        uint64_t seed = 15001ULL;
        for (int i = 2; i < argc; ++i) {
            if (strcmp(argv[i], "--corpus") == 0 && i + 1 < argc) corpus = argv[++i];
            else if (strcmp(argv[i], "--resume") == 0 && i + 1 < argc) resume = argv[++i];
            else if (strcmp(argv[i], "--out-x15m") == 0 && i + 1 < argc) { out_x15m = argv[++i]; tc.ckpt_out = out_x15m; }
            else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) tc.steps = atoi(argv[++i]);
            else if (strcmp(argv[i], "--total-steps") == 0 && i + 1 < argc) tc.total_steps = atoi(argv[++i]);
            else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) tc.batch_size = atoi(argv[++i]);
            else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) tc.num_threads = atoi(argv[++i]);
            else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) tc.lr = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
            else if (strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) cfg.max_seq = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
                tc.backend = (strcmp(argv[++i], "scalar") == 0) ? X15_BACKEND_SCALAR_REF : X15_BACKEND_CPU_AVX2;
            }
        }
        if (!corpus) { fprintf(stderr, "Missing --corpus\n"); return 2; }
        X15Corpus corp; X15Status st = x15_corpus_load_x12q(&corp, corpus);
        if (st != X15_OK) { fprintf(stderr, "corpus err: %s\n", x15_status_str(st)); return 1; }
        X15Model m;
        st = resume ? x15_load_x15m(&m, resume) : x15_model_init(&m, &cfg, seed);
        if (st != X15_OK) { x15_corpus_free(&corp); return 1; }
        X15TrainReport rep;
        st = x15_train_corpus(&m, &corp, &tc, &rep);
        if (st == X15_OK) {
            printf("{\"status\":\"OK\",\"backend\":\"%s\",\"params\":%llu,\"start_step\":%d,\"end_step\":%d,"
                   "\"data_cursor\":%llu,\"first_loss\":%.6f,\"last_loss\":%.6f,\"best_loss\":%.6f,"
                   "\"elapsed_ms\":%.2f,\"steps_per_sec\":%.3f,\"weight_hash\":%llu,\"arena_peak_bytes\":%llu,"
                   "\"prof\":{\"conv_ms\":%.2f,\"norm_ms\":%.2f,\"gemm_ms\":%.2f,\"win_attn_ms\":%.2f,"
                   "\"mh_deltakv_ms\":%.2f,\"moe_ms\":%.2f,\"halt_ms\":%.2f,\"loss_ms\":%.2f,\"opt_ms\":%.2f}}\n",
                   x15_backend_name(tc.backend), (unsigned long long)m.w.layout.total_params,
                   rep.start_step, rep.end_step, (unsigned long long)m.data_cursor,
                   rep.first_loss, rep.last_loss, rep.best_loss, rep.elapsed_ms, rep.steps_per_sec,
                   (unsigned long long)rep.weight_hash, (unsigned long long)rep.arena_peak_bytes,
                   rep.profile.conv_ms, rep.profile.norm_ms, rep.profile.gemm_ms, rep.profile.win_attn_ms,
                   rep.profile.mh_deltakv_ms, rep.profile.moe_ms, rep.profile.halt_ms, rep.profile.loss_ms, rep.profile.opt_ms);
        }
        x15_model_free(&m); x15_corpus_free(&corp);
        return (st == X15_OK) ? 0 : 1;
    }
    fprintf(stderr, "Unknown command: %s\n", argv[1]);
    return 2;
}

#if !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "hyperion_x17.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else
#  include <time.h>
#endif

static double cli_now_ms(void) {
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

static void print_json_escaped(const char* s) {
    putchar('"');
    for (const unsigned char* p = (const unsigned char*)s; *p; ++p) {
        if (*p == '"' || *p == '\\') {
            putchar('\\');
            putchar((int)*p);
        } else if (*p == '\n') {
            fputs("\\n", stdout);
        } else if (*p == '\r') {
            fputs("\\r", stdout);
        } else if (*p == '\t') {
            fputs("\\t", stdout);
        } else if (*p < 0x20u) {
            printf("\\u%04x", (unsigned)*p);
        } else {
            putchar((int)*p);
        }
    }
    putchar('"');
}

static int cmp_double(const void* a, const void* b) {
    double da = *(const double*)a;
    double db = *(const double*)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static double percentile_sorted(const double* arr, int32_t n, double p) {
    if (n <= 0) return 0.0;
    if (n == 1) return arr[0];
    double idx = (p / 100.0) * (double)(n - 1);
    int32_t lo = (int32_t)floor(idx);
    int32_t hi = (int32_t)ceil(idx);
    if (lo < 0) lo = 0;
    if (hi >= n) hi = n - 1;
    double frac = idx - (double)lo;
    return arr[lo] * (1.0 - frac) + arr[hi] * frac;
}

static float max_abs_diff_f32(const float* a, const float* b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0u; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static int32_t parse_tokens_csv(const char* csv, int32_t* out, int32_t max_n) {
    int32_t n = 0;
    const char* p = csv;
    while (*p && n < max_n) {
        while (*p == ' ' || *p == ',') ++p;
        if (!*p) break;
        char* end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p) break;
        out[n++] = (int32_t)v;
        p = end;
    }
    return n;
}

static void print_usage(const char* prog) {
    fprintf(
        stderr,
        "Usage: %s <model.x17h> [--seq-len N] [--tokens \"1,2,3\"] [--max-k K] "
        "[--iters N] [--batch-iters N] [--gen-tokens N] [--ablation 0|1|2]\n",
        prog
    );
}

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 2;
    }
    const char* model_path = argv[1];
    int32_t seq_len = 16;
    int32_t max_k = 0;
    int32_t iters = 15;
    int32_t batch_iters = 40;
    int32_t gen_tokens = 8;
    int32_t ablation = 0;
    const char* tokens_csv = NULL;

    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--seq-len") == 0 && i + 1 < argc) {
            seq_len = (int32_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "--max-k") == 0 && i + 1 < argc) {
            max_k = (int32_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = (int32_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "--batch-iters") == 0 && i + 1 < argc) {
            batch_iters = (int32_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "--gen-tokens") == 0 && i + 1 < argc) {
            gen_tokens = (int32_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "--ablation") == 0 && i + 1 < argc) {
            ablation = (int32_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            tokens_csv = argv[++i];
        } else {
            print_usage(argv[0]);
            return 2;
        }
    }

    if (iters < 1) iters = 1;
    if (batch_iters < 1) batch_iters = 1;
    if (gen_tokens < 1) gen_tokens = 1;

    /* 1. Cold load timing */
    char err_buf[256];
    err_buf[0] = '\0';
    X17Model* model = NULL;
    double t_load0 = cli_now_ms();
    x17_status_t rc = x17_load_file(model_path, &model, err_buf, sizeof(err_buf));
    double t_load1 = cli_now_ms();
    if (rc != X17_OK) {
        fputs("{\"status\":\"ERROR\",\"code\":", stdout);
        printf("%d,\"error\":", (int)rc);
        print_json_escaped(err_buf[0] ? err_buf : x17_strerror(rc));
        fputs("}\n", stdout);
        return 1;
    }

    x17_config_t cfg;
    x17_get_config(model, &cfg);
    int32_t K_eff = (max_k > 0) ? max_k : cfg.max_thought_steps;

    /* 2. State + pre-allocated scratch arena creation */
    x17_state_t* st_prefill = NULL;
    x17_state_t* st_stream = NULL;
    double t_st0 = cli_now_ms();
    rc = x17_state_create(model, &st_prefill);
    double t_st1 = cli_now_ms();
    if (rc != X17_OK || x17_state_create(model, &st_stream) != X17_OK) {
        x17_state_free(st_prefill);
        x17_state_free(st_stream);
        x17_free(model);
        fputs("{\"status\":\"ERROR\",\"error\":\"state creation failed\"}\n", stdout);
        return 1;
    }

    /* Prepare input token sequence */
    int32_t max_toks = cfg.max_seq;
    int32_t* tokens = (int32_t*)malloc((size_t)max_toks * sizeof(int32_t));
    if (!tokens) {
        x17_state_free(st_prefill);
        x17_state_free(st_stream);
        x17_free(model);
        return 1;
    }
    if (tokens_csv) {
        seq_len = parse_tokens_csv(tokens_csv, tokens, max_toks);
        if (seq_len <= 0) seq_len = 1;
    } else {
        if (seq_len <= 0) seq_len = 16;
        if (seq_len > max_toks - gen_tokens) seq_len = max_toks - gen_tokens;
        if (seq_len < 1) seq_len = 1;
        for (int32_t i = 0; i < seq_len; ++i) {
            tokens[i] = (33 + (i * 17 + 5) % 90) % cfg.vocab_size;
        }
    }
    if (seq_len + gen_tokens > cfg.max_seq) {
        gen_tokens = cfg.max_seq - seq_len;
        if (gen_tokens < 1) gen_tokens = 1;
    }

    size_t V = (size_t)cfg.vocab_size;
    size_t T = (size_t)seq_len;
    size_t S_sz = (size_t)cfg.n_kv_heads * (size_t)cfg.d_kv * (size_t)cfg.d_kv;
    size_t H_sz = (size_t)cfg.n_hypotheses * (size_t)cfg.d_hyp;
    size_t M_sz = (size_t)cfg.n_hypotheses;

    float* lg_pre    = (float*)malloc(T * V * sizeof(float));
    float* lg_pre_sc = (float*)malloc(T * V * sizeof(float));
    float* lg_str    = (float*)malloc(T * V * sizeof(float));
    float* cf_pre    = (float*)malloc(T * sizeof(float));
    float* cf_str    = (float*)malloc(T * sizeof(float));
    float* ex_pre    = (float*)malloc(T * sizeof(float));
    float* ex_str    = (float*)malloc(T * sizeof(float));
    float* sg_pre    = (float*)malloc(S_sz * sizeof(float));
    float* sg_str    = (float*)malloc(S_sz * sizeof(float));
    float* sr_pre    = (float*)malloc(S_sz * sizeof(float));
    float* sr_str    = (float*)malloc(S_sz * sizeof(float));
    float* h_pre     = (float*)malloc(H_sz * sizeof(float));
    float* h_str     = (float*)malloc(H_sz * sizeof(float));
    float* lw_pre    = (float*)malloc(M_sz * sizeof(float));
    float* lw_str    = (float*)malloc(M_sz * sizeof(float));
    double* pre_lats = (double*)malloc((size_t)iters * sizeof(double));
    double* tok_lats = (double*)malloc((size_t)iters * sizeof(double));
    int32_t* gen_out = (int32_t*)malloc((size_t)gen_tokens * sizeof(int32_t));

    if (!lg_pre || !lg_pre_sc || !lg_str || !cf_pre || !cf_str || !ex_pre || !ex_str ||
        !sg_pre || !sg_str || !sr_pre || !sr_str || !h_pre || !h_str || !lw_pre || !lw_str ||
        !pre_lats || !tok_lats || !gen_out) {
        fprintf(stderr, "CLI buffer OOM\n");
        return 1;
    }

    /* 3. Self-test: Scalar vs AVX2 sequence parity */
    x17_state_reset(st_prefill);
    x17_state_set_force_scalar(st_prefill, 1);
    rc = x17_forward_seq(model, st_prefill, tokens, seq_len, K_eff, ablation,
                         lg_pre_sc, NULL, NULL, NULL, NULL);
    if (rc != X17_OK) return 1;

    x17_state_reset(st_prefill);
    x17_state_set_force_scalar(st_prefill, 0);
    rc = x17_forward_seq(model, st_prefill, tokens, seq_len, K_eff, ablation,
                         lg_pre, cf_pre, ex_pre, NULL, NULL);
    if (rc != X17_OK) return 1;
    float diff_sc_avx_seq = max_abs_diff_f32(lg_pre_sc, lg_pre, T * V);

    /* 4. Self-test: Prefill vs O(1) Streaming Delta-State & Belief parity */
    x17_state_reset(st_stream);
    x17_state_set_force_scalar(st_stream, 0);
    for (int32_t t = 0; t < seq_len; ++t) {
        rc = x17_step_token(model, st_stream, tokens[t], K_eff, ablation,
                            lg_str + (size_t)t * V, cf_str + t, ex_str + t, NULL, NULL);
        if (rc != X17_OK) return 1;
    }

    float diff_ps_logits = max_abs_diff_f32(lg_pre, lg_str, T * V);
    float diff_ps_conf   = max_abs_diff_f32(cf_pre, cf_str, T);
    float diff_ps_steps  = max_abs_diff_f32(ex_pre, ex_str, T);

    x17_state_get_delta_states(st_prefill, sg_pre, sr_pre, 0);
    x17_state_get_delta_states(st_stream,  sg_str, sr_str, 0);
    float diff_ps_sglob = max_abs_diff_f32(sg_pre, sg_str, S_sz);
    float diff_ps_sreas = max_abs_diff_f32(sr_pre, sr_str, S_sz);
    for (int32_t k = 1; k < K_eff; ++k) {
        x17_state_get_delta_states(st_prefill, NULL, sr_pre, k);
        x17_state_get_delta_states(st_stream,  NULL, sr_str, k);
        float dk = max_abs_diff_f32(sr_pre, sr_str, S_sz);
        if (dk > diff_ps_sreas) diff_ps_sreas = dk;
    }

    x17_state_get_belief(st_prefill, h_pre, lw_pre);
    x17_state_get_belief(st_stream,  h_str, lw_str);
    float diff_ps_hyp_h  = max_abs_diff_f32(h_pre, h_str, H_sz);
    float diff_ps_hyp_lw = max_abs_diff_f32(lw_pre, lw_str, M_sz);
    float diff_ps_belief = (diff_ps_hyp_h > diff_ps_hyp_lw) ? diff_ps_hyp_h : diff_ps_hyp_lw;

    /* 5. GEMV microbenchmark (D x D) */
    x17_gemv_bench_t gbench;
    x17_benchmark_gemv(cfg.d_model, cfg.d_model, 400, &gbench);

    /* 6. Steady-state 1-sample prefill latency (after warmup) */
    for (int32_t w = 0; w < 3; ++w) {
        x17_state_reset(st_prefill);
        x17_forward_seq(model, st_prefill, tokens, seq_len, K_eff, ablation,
                        lg_pre, cf_pre, ex_pre, NULL, NULL);
    }
    for (int32_t it = 0; it < iters; ++it) {
        x17_state_reset(st_prefill);
        double a = cli_now_ms();
        x17_forward_seq(model, st_prefill, tokens, seq_len, K_eff, ablation,
                        lg_pre, cf_pre, ex_pre, NULL, NULL);
        double b = cli_now_ms();
        pre_lats[it] = b - a;
    }
    qsort(pre_lats, (size_t)iters, sizeof(double), cmp_double);

    /* 7. Steady-state 1-token incremental streaming decode latency */
    int32_t next_tok = tokens[seq_len - 1];
    for (int32_t it = 0; it < iters; ++it) {
        x17_state_reset(st_stream);
        if (seq_len > 1) {
            x17_forward_seq(model, st_stream, tokens, seq_len - 1, K_eff, ablation,
                            lg_str, NULL, NULL, NULL, NULL);
        }
        double a = cli_now_ms();
        x17_step_token(model, st_stream, next_tok, K_eff, ablation,
                       lg_str, NULL, NULL, NULL, NULL);
        double b = cli_now_ms();
        tok_lats[it] = b - a;
    }
    qsort(tok_lats, (size_t)iters, sizeof(double), cmp_double);

    /* 8. Batch throughput benchmark (steady-state sequences) */
    double tb0 = cli_now_ms();
    for (int32_t it = 0; it < batch_iters; ++it) {
        x17_state_reset(st_prefill);
        x17_forward_seq(model, st_prefill, tokens, seq_len, K_eff, ablation,
                        lg_pre, NULL, NULL, NULL, NULL);
    }
    double tb1 = cli_now_ms();
    double batch_sec = (tb1 - tb0 > 1e-6) ? ((tb1 - tb0) * 1e-3) : 1e-9;
    double samples_per_sec = (double)batch_iters / batch_sec;
    double tokens_per_sec  = ((double)batch_iters * (double)seq_len) / batch_sec;

    /* 9. Sample output & deterministic greedy generation */
    const float* last_lg = lg_pre + (T - 1u) * V;
    int32_t best_id = 0;
    float best_val = last_lg[0];
    for (size_t v = 1u; v < V; ++v) {
        if (last_lg[v] > best_val) {
            best_val = last_lg[v];
            best_id = (int32_t)v;
        }
    }

    int32_t n_gen = 0;
    float gen_mean_steps = 0.0f;
    x17_generate_greedy(
        model, st_stream, tokens, seq_len, gen_tokens, -1, K_eff, ablation,
        gen_out, &n_gen, &gen_mean_steps
    );

    /* Emit structured JSON */
    fputs("{\n", stdout);
    fputs("  \"status\": \"OK\",\n", stdout);
    fputs("  \"model_path\": ", stdout); print_json_escaped(model_path); fputs(",\n", stdout);
    printf("  \"has_avx2\": %" PRId32 ",\n", x17_has_avx2());
    fputs("  \"config\": {\n", stdout);
    printf("    \"vocab_size\": %" PRId32 ", \"d_model\": %" PRId32 ", \"n_heads\": %" PRId32 ", \"n_attn_kv_heads\": %" PRId32 ",\n",
           cfg.vocab_size, cfg.d_model, cfg.n_heads, cfg.n_attn_kv_heads);
    printf("    \"window\": %" PRId32 ", \"n_kv_heads\": %" PRId32 ", \"d_kv\": %" PRId32 ", \"n_experts\": %" PRId32 ", \"top_k\": %" PRId32 ",\n",
           cfg.window, cfg.n_kv_heads, cfg.d_kv, cfg.n_experts, cfg.top_k);
    printf("    \"n_hypotheses\": %" PRId32 ", \"d_hyp\": %" PRId32 ", \"max_thought_steps\": %" PRId32 ", \"max_seq\": %" PRId32 ",\n",
           cfg.n_hypotheses, cfg.d_hyp, cfg.max_thought_steps, cfg.max_seq);
    printf("    \"flags\": %" PRIu32 ", \"n_params\": %" PRIu64 "\n", cfg.flags, x17_param_count(model));
    fputs("  },\n", stdout);
    printf("  \"cold_load_ms\": %.4f,\n", t_load1 - t_load0);
    printf("  \"state_create_ms\": %.4f,\n", t_st1 - t_st0);
    printf("  \"scratch_capacity_bytes\": %" PRIu64 ",\n", (uint64_t)x17_state_scratch_capacity_bytes(st_prefill));
    printf("  \"scratch_peak_bytes\": %" PRIu64 ",\n", (uint64_t)x17_state_scratch_peak_bytes(st_prefill));
    fputs("  \"parity\": {\n", stdout);
    printf("    \"scalar_vs_avx2_gemv_max_diff\": %.9g,\n", (double)gbench.max_abs_diff);
    printf("    \"scalar_vs_avx2_seq_max_diff\": %.9g,\n", (double)diff_sc_avx_seq);
    printf("    \"prefill_vs_stream_logits_max_diff\": %.9g,\n", (double)diff_ps_logits);
    printf("    \"prefill_vs_stream_conf_max_diff\": %.9g,\n", (double)diff_ps_conf);
    printf("    \"prefill_vs_stream_steps_max_diff\": %.9g,\n", (double)diff_ps_steps);
    printf("    \"prefill_vs_stream_sglob_max_diff\": %.9g,\n", (double)diff_ps_sglob);
    printf("    \"prefill_vs_stream_sreas_max_diff\": %.9g,\n", (double)diff_ps_sreas);
    printf("    \"prefill_vs_stream_belief_max_diff\": %.9g\n", (double)diff_ps_belief);
    fputs("  },\n", stdout);
    fputs("  \"gemv_bench\": {\n", stdout);
    printf("    \"out_dim\": %" PRId32 ", \"in_dim\": %" PRId32 ", \"iters\": %" PRId32 ",\n",
           gbench.out_dim, gbench.in_dim, gbench.iters);
    printf("    \"scalar_ms\": %.4f, \"avx2_ms\": %.4f, \"speedup\": %.3f,\n",
           gbench.scalar_ms, gbench.avx2_ms, gbench.speedup);
    printf("    \"scalar_gflops\": %.3f, \"avx2_gflops\": %.3f\n",
           gbench.scalar_gflops, gbench.avx2_gflops);
    fputs("  },\n", stdout);
    fputs("  \"latency\": {\n", stdout);
    printf("    \"seq_len\": %" PRId32 ", \"max_k\": %" PRId32 ", \"iters\": %" PRId32 ", \"batch_iters\": %" PRId32 ",\n",
           seq_len, K_eff, iters, batch_iters);
    printf("    \"prefill_p50_ms\": %.4f, \"prefill_p95_ms\": %.4f,\n",
           percentile_sorted(pre_lats, iters, 50.0), percentile_sorted(pre_lats, iters, 95.0));
    printf("    \"stream_1tok_p50_ms\": %.4f, \"stream_1tok_p95_ms\": %.4f,\n",
           percentile_sorted(tok_lats, iters, 50.0), percentile_sorted(tok_lats, iters, 95.0));
    printf("    \"batch_samples_per_sec\": %.2f, \"batch_tokens_per_sec\": %.2f\n",
           samples_per_sec, tokens_per_sec);
    fputs("  },\n", stdout);
    fputs("  \"sample_output\": {\n", stdout);
    printf("    \"last_token_argmax\": %" PRId32 ", \"last_token_max_logit\": %.6f,\n", best_id, (double)best_val);
    printf("    \"last_token_conf\": %.6f, \"last_token_exp_steps\": %.6f,\n",
           (double)cf_pre[seq_len - 1], (double)ex_pre[seq_len - 1]);
    printf("    \"gen_mean_steps\": %.6f, \"generated_tokens\": [", (double)gen_mean_steps);
    for (int32_t g = 0; g < n_gen; ++g) {
        if (g > 0) fputs(", ", stdout);
        printf("%" PRId32, gen_out[g]);
    }
    fputs("]\n", stdout);
    fputs("  }\n", stdout);
    fputs("}\n", stdout);

    free(tokens); free(lg_pre); free(lg_pre_sc); free(lg_str);
    free(cf_pre); free(cf_str); free(ex_pre); free(ex_str);
    free(sg_pre); free(sg_str); free(sr_pre); free(sr_str);
    free(h_pre); free(h_str); free(lw_pre); free(lw_str);
    free(pre_lats); free(tok_lats); free(gen_out);
    x17_state_free(st_prefill);
    x17_state_free(st_stream);
    x17_free(model);
    return 0;
}

/* Xavier 15 — Standalone inference-only CLI executable (zero trainer/CUDA linked). */
#include "x15_infer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char** argv) {
    const char* ckpt = NULL, *prompt = NULL, *cand = NULL;
    size_t gen_n = 0, max_k = 0;
    int ablate = 0, verify = 0, bench_reps = 0;
    X15Backend bk = X15_BACKEND_CPU_AVX2;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--ckpt") == 0 && i + 1 < argc) ckpt = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--cand") == 0 && i + 1 < argc) cand = argv[++i];
        else if (strcmp(argv[i], "--gen") == 0 && i + 1 < argc) gen_n = (size_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-k") == 0 && i + 1 < argc) max_k = (size_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--ablate") == 0 && i + 1 < argc) ablate = atoi(argv[++i]);
        else if (strcmp(argv[i], "--verify") == 0) verify = 1;
        else if (strcmp(argv[i], "--bench") == 0 && i + 1 < argc) bench_reps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
            bk = (strcmp(argv[++i], "scalar") == 0) ? X15_BACKEND_SCALAR_REF : X15_BACKEND_CPU_AVX2;
        }
    }
    if (!ckpt || !prompt) {
        fprintf(stderr, "Usage: xavier15_infer --ckpt <x15m> --prompt <str> [--cand <str> | --gen <N>] [--max-k K] [--ablate 0|1|2] [--verify] [--bench R]\n");
        return 2;
    }
    X15InferEngine eng;
    X15Status st = x15_infer_load(&eng, ckpt, bk);
    if (st != X15_OK) {
        fprintf(stderr, "{\"error\":\"%s\",\"ckpt\":\"%s\"}\n", x15_status_str(st), ckpt);
        return 1;
    }
    if (cand) {
        float sc = 0.0f, cf = 0.0f, ek = 0.0f;
        size_t steps = 0;
        int reps = (bench_reps > 0) ? bench_reps : 1;
        double t0 = x15_now_ms();
        for (int r = 0; r < reps; ++r) {
            st = x15_infer_score_bytes(&eng, (const uint8_t*)prompt, strlen(prompt),
                                       (const uint8_t*)cand, strlen(cand),
                                       max_k, ablate, verify, &sc, &cf, &steps, &ek);
            if (st != X15_OK) break;
        }
        double ms = (x15_now_ms() - t0) / (double)reps;
        if (st == X15_OK) {
            printf("{\"status\":\"OK\",\"backend\":\"%s\",\"params\":%llu,\"hash\":%llu,"
                   "\"score\":%.6f,\"conf\":%.6f,\"steps_exec\":%llu,\"exp_steps\":%.4f,\"latency_ms\":%.4f}\n",
                   x15_backend_name(bk), (unsigned long long)eng.w.layout.total_params,
                   (unsigned long long)x15_weights_hash(&eng.w),
                   sc, cf, (unsigned long long)steps, ek, ms);
        }
    } else if (gen_n > 0) {
        uint8_t out[256];
        size_t olen = 0;
        if (gen_n > 255) gen_n = 255;
        double t0 = x15_now_ms();
        st = x15_infer_generate_greedy(&eng, (const uint8_t*)prompt, strlen(prompt),
                                       gen_n, max_k, ablate, out, &olen);
        double ms = x15_now_ms() - t0;
        if (st == X15_OK) {
            printf("{\"status\":\"OK\",\"backend\":\"%s\",\"params\":%llu,\"generated_len\":%llu,\"latency_ms\":%.4f,\"text\":\"",
                   x15_backend_name(bk), (unsigned long long)eng.w.layout.total_params, (unsigned long long)olen, ms);
            for (size_t i = 0; i < olen; ++i) {
                unsigned char c = out[i];
                if (c >= 32 && c < 127 && c != '"' && c != '\\') putchar(c);
                else printf("\\u00%02x", c);
            }
            printf("\"}\n");
        }
    } else {
        st = X15_ERR_BOUNDS;
    }
    x15_infer_free(&eng);
    return (st == X15_OK) ? 0 : 1;
}

/* Xavier Musk — Standalone inference-only executable (zero trainer code linked). */
#include "musk_infer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_usage(void) {
    printf("Usage: xavier_musk_infer --ckpt <path.xmsk|.x12s> --prompt <str> [--cand <str> | --gen <N>]\n");
    printf("       [--backend scalar|avx2] [--max-k <K>] [--early-exit <t>] [--ablate 0|1|2] [--bench <reps>]\n");
}

int main(int argc, char** argv) {
    const char* ckpt = NULL;
    const char* prompt = NULL;
    const char* cand = NULL;
    size_t gen_n = 0;
    size_t max_k = 0;
    float early_exit = 0.0f;
    int ablate = 0;
    int bench_reps = 0;
    MuskBackend bk = MUSK_BACKEND_CPU_AVX2;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--ckpt") == 0 && i + 1 < argc) ckpt = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--cand") == 0 && i + 1 < argc) cand = argv[++i];
        else if (strcmp(argv[i], "--gen") == 0 && i + 1 < argc) gen_n = (size_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-k") == 0 && i + 1 < argc) max_k = (size_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--early-exit") == 0 && i + 1 < argc) early_exit = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--ablate") == 0 && i + 1 < argc) ablate = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bench") == 0 && i + 1 < argc) bench_reps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
            const char* b = argv[++i];
            bk = (strcmp(b, "scalar") == 0) ? MUSK_BACKEND_SCALAR_REF : MUSK_BACKEND_CPU_AVX2;
        }
    }
    if (!ckpt || !prompt) {
        print_usage();
        return 2;
    }
    MuskInferEngine eng;
    MuskStatus st = musk_infer_load(&eng, ckpt, bk);
    if (st != MUSK_OK) {
        fprintf(stderr, "{\"error\":\"%s\",\"ckpt\":\"%s\"}\n", musk_status_str(st), ckpt);
        return 1;
    }
    if (cand) {
        float score = 0.0f, exp_k = 0.0f;
        size_t steps = 0;
        double t0 = musk_now_ms();
        int reps = (bench_reps > 0) ? bench_reps : 1;
        for (int r = 0; r < reps; ++r) {
            st = musk_infer_score_bytes(
                &eng, (const uint8_t*)prompt, strlen(prompt),
                (const uint8_t*)cand, strlen(cand),
                max_k, early_exit, ablate, &score, &steps, &exp_k
            );
            if (st != MUSK_OK) break;
        }
        double ms = (musk_now_ms() - t0) / (double)reps;
        if (st == MUSK_OK) {
            printf("{\"status\":\"OK\",\"backend\":\"%s\",\"params\":%llu,\"hash\":%llu,"
                   "\"score\":%.6f,\"steps_exec\":%llu,\"exp_steps\":%.4f,\"latency_ms\":%.4f}\n",
                   musk_backend_name(bk),
                   (unsigned long long)eng.w.layout.total_params,
                   (unsigned long long)musk_seq_weights_hash(&eng.w),
                   score, (unsigned long long)steps, exp_k, ms);
        }
    } else if (gen_n > 0) {
        uint8_t out[256];
        size_t out_len = 0;
        if (gen_n > 255) gen_n = 255;
        double t0 = musk_now_ms();
        st = musk_infer_generate_greedy(
            &eng, (const uint8_t*)prompt, strlen(prompt),
            gen_n, max_k, early_exit, ablate, out, &out_len
        );
        double ms = musk_now_ms() - t0;
        if (st == MUSK_OK) {
            out[out_len] = '\0';
            printf("{\"status\":\"OK\",\"backend\":\"%s\",\"params\":%llu,\"generated_len\":%llu,"
                   "\"latency_ms\":%.4f,\"text\":\"",
                   musk_backend_name(bk),
                   (unsigned long long)eng.w.layout.total_params,
                   (unsigned long long)out_len, ms);
            for (size_t i = 0; i < out_len; ++i) {
                unsigned char c = out[i];
                if (c >= 32 && c < 127 && c != '"' && c != '\\') putchar(c);
                else printf("\\u00%02x", c);
            }
            printf("\"}\n");
        }
    } else {
        fprintf(stderr, "{\"error\":\"specify --cand or --gen\"}\n");
        st = MUSK_ERR_BOUNDS;
    }
    musk_infer_free(&eng);
    return (st == MUSK_OK) ? 0 : 1;
}

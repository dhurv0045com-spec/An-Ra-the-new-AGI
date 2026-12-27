/* Xavier 15 — Standalone C17 trainer (X12Q corpus, deterministic static chunking, L10-RESUME). */
#ifndef X15_TRAINER_H
#define X15_TRAINER_H

#include "x15_model.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct X15SeqExample {
    int32_t* prompt;
    size_t prompt_len;
    int32_t* gold;
    size_t gold_len;
    int32_t** distractors;
    size_t* dist_lens;
    size_t n_dist;
} X15SeqExample;

typedef struct X15Corpus {
    X15SeqExample* items;
    size_t count;
} X15Corpus;

X15Status x15_corpus_load_x12q(X15Corpus* corp, const char* path);
void x15_corpus_free(X15Corpus* corp);

typedef struct X15TrainCfg {
    int steps;
    int total_steps;
    int batch_size;
    int num_threads;
    float lr;
    float min_lr;
    float wd;
    float grad_clip;
    float kl_weight;
    float conf_weight;
    int log_every;
    int ckpt_every;
    const char* ckpt_out;
    X15Backend backend;
} X15TrainCfg;

typedef struct X15TrainReport {
    int start_step;
    int end_step;
    float first_loss;
    float last_loss;
    float best_loss;
    double elapsed_ms;
    double steps_per_sec;
    uint64_t weight_hash;
    size_t arena_peak_bytes;
    X15Profile profile;
} X15TrainReport;

X15Status x15_train_corpus(
    X15Model* model,
    const X15Corpus* corp,
    const X15TrainCfg* cfg,
    X15TrainReport* out_rep
);

#ifdef __cplusplus
}
#endif

#endif /* X15_TRAINER_H */

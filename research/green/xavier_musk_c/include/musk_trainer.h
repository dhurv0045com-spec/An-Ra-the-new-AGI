/* Xavier Musk — Standalone C17 trainer (X12Q loader, thread-pool batches, XMSK resume). */
#ifndef MUSK_TRAINER_H
#define MUSK_TRAINER_H

#include "musk_seq.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MuskSeqExample {
    int32_t* prompt;
    size_t prompt_len;
    int32_t* gold;
    size_t gold_len;
    int32_t** distractors;
    size_t* dist_lens;
    size_t n_dist;
} MuskSeqExample;

typedef struct MuskCorpus {
    MuskSeqExample* items;
    size_t count;
} MuskCorpus;

MuskStatus musk_corpus_load_x12q(MuskCorpus* corp, const char* path);
void musk_corpus_free(MuskCorpus* corp);

typedef struct MuskTrainCfg {
    int steps;
    int total_steps; /* optional global schedule horizon for exact resume */
    int batch_size;
    int num_threads;
    float lr;
    float min_lr;
    float wd;
    float grad_clip;
    float kl_weight;
    float rank_weight;
    float early_exit_thresh;
    int log_every;
    int ckpt_every;
    const char* ckpt_out;
    MuskBackend backend;
} MuskTrainCfg;

typedef struct MuskTrainReport {
    int start_step;
    int end_step;
    float first_loss;
    float last_loss;
    float best_loss;
    float eval_acc;
    double elapsed_ms;
    double steps_per_sec;
    uint64_t weight_hash;
    size_t arena_peak_bytes;
    MuskProfile profile;
} MuskTrainReport;

MuskStatus musk_train_seq_corpus(
    MuskSeqModel* model,
    const MuskCorpus* corp,
    const MuskTrainCfg* cfg,
    MuskTrainReport* out_rep
);

MuskStatus musk_eval_seq_choice_acc(
    const MuskSeqWeights* w,
    const MuskCorpus* corp,
    size_t max_items,
    MuskBackend bk,
    MuskThreadPool* pool,
    float* out_acc
);

#ifdef __cplusplus
}
#endif

#endif /* MUSK_TRAINER_H */

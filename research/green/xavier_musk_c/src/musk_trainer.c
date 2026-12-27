/* Xavier Musk — Standalone C17 trainer using persistent thread pool & zero-alloc arenas. */
#include "musk_trainer.h"
#include "musk_ops.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef MUSK_PI
#define MUSK_PI 3.14159265358979323846
#endif

static int read_bytes_to_i32(FILE* f, int32_t** out_ptr, size_t* out_len) {
    uint32_t len = 0;
    if (fread(&len, 4, 1, f) != 1) return 0;
    uint8_t* raw = (uint8_t*)malloc(len > 0 ? len : 1);
    int32_t* ids = (int32_t*)malloc((len > 0 ? len : 1) * sizeof(int32_t));
    if (!raw || !ids) { free(raw); free(ids); return 0; }
    if (len > 0 && fread(raw, 1, len, f) != len) { free(raw); free(ids); return 0; }
    for (uint32_t i = 0; i < len; ++i) ids[i] = (int32_t)raw[i];
    free(raw);
    *out_ptr = ids;
    *out_len = (size_t)len;
    return 1;
}

MuskStatus musk_corpus_load_x12q(MuskCorpus* corp, const char* path) {
    if (!corp || !path) return MUSK_ERR_NULL;
    memset(corp, 0, sizeof(*corp));
    FILE* f = fopen(path, "rb");
    if (!f) return MUSK_ERR_IO;
    char magic[4] = {0};
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "X12Q", 4) != 0) {
        fclose(f); return MUSK_ERR_MAGIC;
    }
    uint32_t ver = 0, count = 0;
    if (fread(&ver, 4, 1, f) != 1 || ver != 1 || fread(&count, 4, 1, f) != 1) {
        fclose(f); return MUSK_ERR_CORRUPT;
    }
    corp->items = (MuskSeqExample*)calloc(count > 0 ? count : 1, sizeof(MuskSeqExample));
    if (!corp->items) { fclose(f); return MUSK_ERR_OOM; }
    corp->count = count;
    for (uint32_t i = 0; i < count; ++i) {
        MuskSeqExample* ex = &corp->items[i];
        if (!read_bytes_to_i32(f, &ex->prompt, &ex->prompt_len) ||
            !read_bytes_to_i32(f, &ex->gold, &ex->gold_len)) {
            musk_corpus_free(corp); fclose(f); return MUSK_ERR_CORRUPT;
        }
        uint32_t nd = 0;
        if (fread(&nd, 4, 1, f) != 1) { musk_corpus_free(corp); fclose(f); return MUSK_ERR_CORRUPT; }
        ex->n_dist = nd;
        if (nd > 0) {
            ex->distractors = (int32_t**)calloc(nd, sizeof(int32_t*));
            ex->dist_lens = (size_t*)calloc(nd, sizeof(size_t));
            if (!ex->distractors || !ex->dist_lens) { musk_corpus_free(corp); fclose(f); return MUSK_ERR_OOM; }
            for (uint32_t j = 0; j < nd; ++j) {
                if (!read_bytes_to_i32(f, &ex->distractors[j], &ex->dist_lens[j])) {
                    musk_corpus_free(corp); fclose(f); return MUSK_ERR_CORRUPT;
                }
            }
        }
    }
    fclose(f);
    return MUSK_OK;
}

void musk_corpus_free(MuskCorpus* corp) {
    if (!corp) return;
    if (corp->items) {
        for (size_t i = 0; i < corp->count; ++i) {
            MuskSeqExample* ex = &corp->items[i];
            free(ex->prompt);
            free(ex->gold);
            if (ex->distractors) {
                for (size_t j = 0; j < ex->n_dist; ++j) free(ex->distractors[j]);
                free(ex->distractors);
            }
            free(ex->dist_lens);
        }
        free(corp->items);
    }
    memset(corp, 0, sizeof(*corp));
}

typedef struct WorkerBatchCtx {
    const MuskSeqWeights* w;
    const MuskCorpus* corp;
    const size_t* sample_idx;
    size_t batch_size;
    size_t n_chunks;
    float kl_weight;
    float early_exit;
    MuskBackend bk;
    MuskArena* arenas;
    float** worker_grads;
    float* worker_losses;
    int* worker_errors;
    MuskProfile* worker_profs;
} WorkerBatchCtx;

/* Deterministic static chunking: chunk c always processes b = c, c+n_chunks, ...
 * into worker_grads[c], so parallel reduction order is bit-identical across runs/resumes. */
static void batch_worker_fn(void* raw_ctx, size_t start, size_t end, size_t wid) {
    WorkerBatchCtx* ctx = (WorkerBatchCtx*)raw_ctx;
    MuskArena* ar = &ctx->arenas[wid];
    float inv_bs = 1.0f / (float)ctx->batch_size;
    size_t max_seq = ctx->w->cfg.max_seq;

    for (size_t c = start; c < end; ++c) {
        float* gbuf = ctx->worker_grads[c];
        for (size_t b = c; b < ctx->batch_size; b += ctx->n_chunks) {
            const MuskSeqExample* ex = &ctx->corp->items[ctx->sample_idx[b]];
            if (ex->prompt_len == 0 || ex->gold_len == 0) continue;
            size_t max_p = (max_seq > ex->gold_len) ? (max_seq - ex->gold_len) : 1;
            size_t p_start = (ex->prompt_len > max_p) ? (ex->prompt_len - max_p) : 0;
            size_t p_eff = ex->prompt_len - p_start;
            size_t T = p_eff + ex->gold_len;
            if (T > max_seq || T < 2) continue;

            musk_arena_reset(ar);
            int32_t* seq = musk_arena_alloc_i32(ar, T);
            if (!seq) { ctx->worker_errors[c] = (int)MUSK_ERR_OOM; return; }
            memcpy(seq, ex->prompt + p_start, p_eff * sizeof(int32_t));
            memcpy(seq + p_eff, ex->gold, ex->gold_len * sizeof(int32_t));
            float ex_loss = 0.0f, exp_k = 0.0f;
            MuskStatus st = musk_seq_lm_loss_and_grad(
                ctx->w, seq, T, p_eff, ctx->w->cfg.max_thought_steps,
                ctx->early_exit, 0, ctx->kl_weight, inv_bs, ctx->bk, ar,
                gbuf, &ex_loss, &exp_k, &ctx->worker_profs[c]
            );
            if (st != MUSK_OK) { ctx->worker_errors[c] = (int)st; return; }
            ctx->worker_losses[c] += ex_loss;
        }
    }
}

typedef struct EvalCtx {
    const MuskSeqWeights* w;
    const MuskCorpus* corp;
    MuskBackend bk;
    MuskArena* arenas;
    size_t* hits;
    size_t* total;
} EvalCtx;

static void eval_worker_fn(void* raw_ctx, size_t start, size_t end, size_t wid) {
    EvalCtx* ctx = (EvalCtx*)raw_ctx;
    MuskArena* ar = &ctx->arenas[wid];
    for (size_t i = start; i < end; ++i) {
        const MuskSeqExample* ex = &ctx->corp->items[i];
        if (ex->n_dist == 0 || ex->prompt_len == 0 || ex->gold_len == 0) continue;
        musk_arena_reset(ar);
        float s_gold = -1e30f;
        if (musk_seq_score_candidate(ctx->w, ex->prompt, ex->prompt_len, ex->gold, ex->gold_len,
                                     ctx->w->cfg.max_thought_steps, 0.0f, 0, ctx->bk, ar,
                                     &s_gold, NULL, NULL) != MUSK_OK) continue;
        int ok = 1;
        for (size_t d = 0; d < ex->n_dist; ++d) {
            float sd = -1e30f;
            if (musk_seq_score_candidate(ctx->w, ex->prompt, ex->prompt_len,
                                         ex->distractors[d], ex->dist_lens[d],
                                         ctx->w->cfg.max_thought_steps, 0.0f, 0, ctx->bk, ar,
                                         &sd, NULL, NULL) == MUSK_OK) {
                if (sd >= s_gold) { ok = 0; break; }
            }
        }
        ctx->total[wid]++;
        if (ok) ctx->hits[wid]++;
    }
}

MuskStatus musk_eval_seq_choice_acc(
    const MuskSeqWeights* w,
    const MuskCorpus* corp,
    size_t max_items,
    MuskBackend bk,
    MuskThreadPool* pool,
    float* out_acc
) {
    if (!w || !corp || !out_acc) return MUSK_ERR_NULL;
    size_t n = (max_items > 0 && max_items < corp->count) ? max_items : corp->count;
    if (n == 0) { *out_acc = 0.0f; return MUSK_OK; }
    size_t nw = pool ? musk_pool_size(pool) : 1u;
    MuskArena* arenas = (MuskArena*)calloc(nw, sizeof(MuskArena));
    size_t* hits = (size_t*)calloc(nw, sizeof(size_t));
    size_t* total = (size_t*)calloc(nw, sizeof(size_t));
    if (!arenas || !hits || !total) { free(arenas); free(hits); free(total); return MUSK_ERR_OOM; }
    size_t ab = musk_seq_infer_arena_bytes(&w->cfg, w->cfg.max_seq);
    for (size_t i = 0; i < nw; ++i) {
        if (musk_arena_init(&arenas[i], ab) != MUSK_OK) {
            for (size_t j = 0; j < i; ++j) musk_arena_free(&arenas[j]);
            free(arenas); free(hits); free(total); return MUSK_ERR_OOM;
        }
    }
    EvalCtx ctx = { w, corp, bk, arenas, hits, total };
    musk_pool_parallel_for(pool, n, 1, eval_worker_fn, &ctx);
    size_t h_sum = 0, t_sum = 0;
    for (size_t i = 0; i < nw; ++i) {
        h_sum += hits[i]; t_sum += total[i];
        musk_arena_free(&arenas[i]);
    }
    free(arenas); free(hits); free(total);
    *out_acc = (t_sum > 0) ? ((float)h_sum / (float)t_sum) : 0.0f;
    return MUSK_OK;
}

MuskStatus musk_train_seq_corpus(
    MuskSeqModel* model,
    const MuskCorpus* corp,
    const MuskTrainCfg* cfg,
    MuskTrainReport* out_rep
) {
    if (!model || !corp || !cfg || !out_rep) return MUSK_ERR_NULL;
    if (corp->count == 0 || cfg->steps <= 0 || cfg->batch_size <= 0) return MUSK_ERR_BOUNDS;
    memset(out_rep, 0, sizeof(*out_rep));

    const MuskOps* ops = musk_ops_select(cfg->backend);
    size_t np = model->w.layout.total_params;
    size_t nt = (cfg->num_threads > 0) ? (size_t)cfg->num_threads : 0;
    MuskThreadPool* pool = musk_pool_create(nt);
    if (!pool) return MUSK_ERR_OOM;
    size_t nw = musk_pool_size(pool);

    MuskArena* arenas = (MuskArena*)calloc(nw, sizeof(MuskArena));
    float** wgrads = (float**)calloc(nw, sizeof(float*));
    float* wlosses = (float*)calloc(nw, sizeof(float));
    int* werrs = (int*)calloc(nw, sizeof(int));
    MuskProfile* wprofs = (MuskProfile*)calloc(nw, sizeof(MuskProfile));
    size_t* sample_idx = (size_t*)malloc((size_t)cfg->batch_size * sizeof(size_t));
    if (!arenas || !wgrads || !wlosses || !werrs || !wprofs || !sample_idx) {
        musk_pool_destroy(pool);
        free(arenas); free(wgrads); free(wlosses); free(werrs); free(wprofs); free(sample_idx);
        return MUSK_ERR_OOM;
    }

    size_t ar_bytes = musk_seq_train_arena_bytes(&model->w.cfg, model->w.cfg.max_seq);
    MuskStatus st = MUSK_OK;
    for (size_t i = 0; i < nw; ++i) {
        st = musk_arena_init(&arenas[i], ar_bytes);
        wgrads[i] = (float*)musk_aligned_alloc(np * sizeof(float), MUSK_ALIGN);
        if (st != MUSK_OK || !wgrads[i]) { st = MUSK_ERR_OOM; break; }
    }
    if (st != MUSK_OK) {
        for (size_t i = 0; i < nw; ++i) { musk_arena_free(&arenas[i]); musk_aligned_free(wgrads[i]); }
        free(arenas); free(wgrads); free(wlosses); free(werrs); free(wprofs); free(sample_idx);
        musk_pool_destroy(pool);
        return st;
    }

    double t_start = musk_now_ms();
    int start_step = (int)model->opt_step;
    out_rep->start_step = start_step;
    out_rep->best_loss = 1e30f;

    for (int step = 0; step < cfg->steps; ++step) {
        for (int b = 0; b < cfg->batch_size; ++b) {
            sample_idx[b] = musk_rng_index(&model->rng, corp->count);
            model->data_cursor++;
        }
        for (size_t i = 0; i < nw; ++i) {
            memset(wgrads[i], 0, np * sizeof(float));
            wlosses[i] = 0.0f;
            werrs[i] = 0;
        }
        WorkerBatchCtx wctx = {
            &model->w, corp, sample_idx, (size_t)cfg->batch_size, nw,
            cfg->kl_weight, cfg->early_exit_thresh, cfg->backend,
            arenas, wgrads, wlosses, werrs, wprofs
        };
        musk_pool_parallel_for(pool, nw, 1, batch_worker_fn, &wctx);

        float loss = 0.0f;
        for (size_t i = 0; i < nw; ++i) {
            if (werrs[i] != 0) { st = (MuskStatus)werrs[i]; break; }
            loss += wlosses[i];
            if (i > 0) ops->vec_axpy(wgrads[0], wgrads[i], 1.0f, np);
        }
        if (st != MUSK_OK) break;

        double t_opt = musk_now_ms();
        double gn2 = ops->grad_sq_norm(wgrads[0], np);
        if (!isfinite(gn2)) { st = MUSK_ERR_NAN; break; }
        double gn = sqrt(gn2);
        if (cfg->grad_clip > 0.0f && gn > (double)cfg->grad_clip) {
            ops->vec_scale(wgrads[0], (float)((double)cfg->grad_clip / gn), np);
        }

        /* Cosine LR schedule with 5% linear warmup using global step for exact resume */
        int tot_steps = (cfg->total_steps > 0) ? cfg->total_steps : (start_step + cfg->steps);
        int cur_s = (int)model->opt_step + 1;
        int warmup = tot_steps / 20;
        if (warmup < 1) warmup = 1;
        float lr;
        if (cur_s <= warmup) lr = cfg->lr * ((float)cur_s / (float)warmup);
        else {
            float prog = (float)(cur_s - warmup) / (float)(tot_steps > warmup ? (tot_steps - warmup) : 1);
            if (prog > 1.0f) prog = 1.0f;
            lr = cfg->min_lr + (cfg->lr - cfg->min_lr) * 0.5f * (1.0f + cosf((float)MUSK_PI * prog));
        }

        model->opt_step++;
        float bc1 = 1.0f - powf(0.9f, (float)model->opt_step);
        float bc2 = 1.0f - powf(0.999f, (float)model->opt_step);
        ops->adamw_step(model->w.params, wgrads[0], model->m_opt, model->v_opt,
                        np, lr, cfg->wd, 0.9f, 0.999f, 1e-8f, bc1, bc2);
        wprofs[0].opt_ms += musk_now_ms() - t_opt;

        if (step == 0) out_rep->first_loss = loss;
        out_rep->last_loss = loss;
        if (loss < out_rep->best_loss) out_rep->best_loss = loss;
        if (cfg->log_every > 0 && (step == 0 || (step + 1) % cfg->log_every == 0 || step + 1 == cfg->steps)) {
            printf("[musk:%s] step=%lld/%d loss=%.4f lr=%.2e t=%.1fs\n",
                   musk_backend_name(cfg->backend), (long long)model->opt_step,
                   tot_steps, loss, lr, (musk_now_ms() - t_start) * 0.001);
            fflush(stdout);
        }
        if (cfg->ckpt_out && cfg->ckpt_every > 0 && ((step + 1) % cfg->ckpt_every == 0)) {
            musk_seq_save_xmsk(model, cfg->ckpt_out);
        }
    }

    if (st == MUSK_OK && cfg->ckpt_out) {
        st = musk_seq_save_xmsk(model, cfg->ckpt_out);
    }
    double elapsed = musk_now_ms() - t_start;
    out_rep->end_step = (int)model->opt_step;
    out_rep->elapsed_ms = elapsed;
    out_rep->steps_per_sec = (elapsed > 0.0) ? ((double)cfg->steps / (elapsed * 0.001)) : 0.0;
    out_rep->weight_hash = musk_seq_weights_hash(&model->w);

    size_t peak = 0;
    for (size_t i = 0; i < nw; ++i) {
        if (arenas[i].peak > peak) peak = arenas[i].peak;
        out_rep->profile.norm_ms += wprofs[i].norm_ms;
        out_rep->profile.gemm_ms += wprofs[i].gemm_ms;
        out_rep->profile.attn_ms += wprofs[i].attn_ms;
        out_rep->profile.deltakv_ms += wprofs[i].deltakv_ms;
        out_rep->profile.swiglu_ms += wprofs[i].swiglu_ms;
        out_rep->profile.loss_ms += wprofs[i].loss_ms;
        out_rep->profile.opt_ms += wprofs[i].opt_ms;
        out_rep->profile.steps += wprofs[i].steps;
        musk_arena_free(&arenas[i]);
        musk_aligned_free(wgrads[i]);
    }
    out_rep->arena_peak_bytes = peak;
    free(arenas); free(wgrads); free(wlosses); free(werrs); free(wprofs); free(sample_idx);
    musk_pool_destroy(pool);
    return st;
}

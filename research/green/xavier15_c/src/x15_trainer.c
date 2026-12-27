/* Xavier 15 — Standalone C17 trainer (X12Q corpus, deterministic static chunking, L10-RESUME). */
#include "x15_trainer.h"
#include "x15_ops.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef X15_PI
#define X15_PI 3.14159265358979323846
#endif

static int read_bytes_i32(FILE* f, int32_t** out_ptr, size_t* out_len) {
    uint32_t len = 0;
    if (fread(&len, 4, 1, f) != 1) return 0;
    uint8_t* raw = (uint8_t*)malloc(len > 0 ? len : 1);
    int32_t* ids = (int32_t*)malloc((len > 0 ? len : 1) * sizeof(int32_t));
    if (!raw || !ids) { free(raw); free(ids); return 0; }
    if (len > 0 && fread(raw, 1, len, f) != len) { free(raw); free(ids); return 0; }
    for (uint32_t i = 0; i < len; ++i) ids[i] = (int32_t)raw[i];
    free(raw);
    *out_ptr = ids; *out_len = (size_t)len;
    return 1;
}

X15Status x15_corpus_load_x12q(X15Corpus* corp, const char* path) {
    if (!corp || !path) return X15_ERR_NULL;
    memset(corp, 0, sizeof(*corp));
    FILE* f = fopen(path, "rb");
    if (!f) return X15_ERR_IO;
    char magic[4] = {0};
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "X12Q", 4) != 0) { fclose(f); return X15_ERR_MAGIC; }
    uint32_t ver = 0, count = 0;
    if (fread(&ver, 4, 1, f) != 1 || ver != 1 || fread(&count, 4, 1, f) != 1) { fclose(f); return X15_ERR_CORRUPT; }
    corp->items = (X15SeqExample*)calloc(count > 0 ? count : 1, sizeof(X15SeqExample));
    if (!corp->items) { fclose(f); return X15_ERR_OOM; }
    corp->count = count;
    for (uint32_t i = 0; i < count; ++i) {
        X15SeqExample* ex = &corp->items[i];
        if (!read_bytes_i32(f, &ex->prompt, &ex->prompt_len) ||
            !read_bytes_i32(f, &ex->gold, &ex->gold_len)) {
            x15_corpus_free(corp); fclose(f); return X15_ERR_CORRUPT;
        }
        uint32_t nd = 0;
        if (fread(&nd, 4, 1, f) != 1) { x15_corpus_free(corp); fclose(f); return X15_ERR_CORRUPT; }
        ex->n_dist = nd;
        if (nd > 0) {
            ex->distractors = (int32_t**)calloc(nd, sizeof(int32_t*));
            ex->dist_lens = (size_t*)calloc(nd, sizeof(size_t));
            if (!ex->distractors || !ex->dist_lens) { x15_corpus_free(corp); fclose(f); return X15_ERR_OOM; }
            for (uint32_t j = 0; j < nd; ++j) {
                if (!read_bytes_i32(f, &ex->distractors[j], &ex->dist_lens[j])) {
                    x15_corpus_free(corp); fclose(f); return X15_ERR_CORRUPT;
                }
            }
        }
    }
    fclose(f);
    return X15_OK;
}

void x15_corpus_free(X15Corpus* corp) {
    if (!corp) return;
    if (corp->items) {
        for (size_t i = 0; i < corp->count; ++i) {
            X15SeqExample* ex = &corp->items[i];
            free(ex->prompt); free(ex->gold);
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

typedef struct X15WorkerCtx {
    const X15Weights* w;
    const X15Corpus* corp;
    const size_t* sample_idx;
    size_t batch_size;
    size_t n_chunks;
    float kl_weight;
    float conf_weight;
    X15Backend bk;
    X15Arena* arenas;
    float** wgrads;
    float* wlosses;
    int* werrs;
    X15Profile* wprofs;
} X15WorkerCtx;

/* Deterministic static chunking for bit-exact L10-RESUME across thread counts/schedules */
static void worker_fn(void* raw, size_t start, size_t end, size_t wid) {
    X15WorkerCtx* ctx = (X15WorkerCtx*)raw;
    X15Arena* ar = &ctx->arenas[wid];
    float inv_bs = 1.0f / (float)ctx->batch_size;
    size_t max_seq = ctx->w->cfg.max_seq;

    for (size_t c = start; c < end; ++c) {
        float* gbuf = ctx->wgrads[c];
        for (size_t b = c; b < ctx->batch_size; b += ctx->n_chunks) {
            const X15SeqExample* ex = &ctx->corp->items[ctx->sample_idx[b]];
            if (ex->prompt_len == 0 || ex->gold_len == 0) continue;
            size_t max_p = (max_seq > ex->gold_len) ? (max_seq - ex->gold_len) : 1;
            size_t p_start = (ex->prompt_len > max_p) ? (ex->prompt_len - max_p) : 0;
            size_t p_eff = ex->prompt_len - p_start;
            size_t T = p_eff + ex->gold_len;
            if (T > max_seq || T < 2) continue;

            x15_arena_reset(ar);
            int32_t* seq = x15_arena_alloc_i32(ar, T);
            if (!seq) { ctx->werrs[c] = (int)X15_ERR_OOM; return; }
            memcpy(seq, ex->prompt + p_start, p_eff * sizeof(int32_t));
            memcpy(seq + p_eff, ex->gold, ex->gold_len * sizeof(int32_t));
            float ex_loss = 0.0f, exp_k = 0.0f;
            X15Status st = x15_lm_loss_and_grad(
                ctx->w, seq, T, p_eff, ctx->w->cfg.max_thought_steps, 0,
                ctx->kl_weight, ctx->conf_weight, inv_bs, ctx->bk, ar,
                gbuf, &ex_loss, &exp_k, &ctx->wprofs[c]
            );
            if (st != X15_OK) { ctx->werrs[c] = (int)st; return; }
            ctx->wlosses[c] += ex_loss;
        }
    }
}

X15Status x15_train_corpus(
    X15Model* model, const X15Corpus* corp, const X15TrainCfg* cfg, X15TrainReport* out_rep
) {
    if (!model || !corp || !cfg || !out_rep) return X15_ERR_NULL;
    if (corp->count == 0 || cfg->steps <= 0 || cfg->batch_size <= 0) return X15_ERR_BOUNDS;
    memset(out_rep, 0, sizeof(*out_rep));

    const X15Ops* ops = x15_ops_select(cfg->backend);
    size_t np = model->w.layout.total_params;
    size_t nt = (cfg->num_threads > 0) ? (size_t)cfg->num_threads : 0;
    X15ThreadPool* pool = x15_pool_create(nt);
    if (!pool) return X15_ERR_OOM;
    size_t nw = x15_pool_size(pool);

    X15Arena* arenas = (X15Arena*)calloc(nw, sizeof(X15Arena));
    float** wgrads = (float**)calloc(nw, sizeof(float*));
    float* wlosses = (float*)calloc(nw, sizeof(float));
    int* werrs = (int*)calloc(nw, sizeof(int));
    X15Profile* wprofs = (X15Profile*)calloc(nw, sizeof(X15Profile));
    size_t* sample_idx = (size_t*)malloc((size_t)cfg->batch_size * sizeof(size_t));
    size_t ar_bytes = x15_train_arena_bytes(&model->w.cfg, model->w.cfg.max_seq);
    X15Status st = X15_OK;
    if (!arenas || !wgrads || !wlosses || !werrs || !wprofs || !sample_idx) st = X15_ERR_OOM;
    if (st == X15_OK) {
        for (size_t i = 0; i < nw; ++i) {
            st = x15_arena_init(&arenas[i], ar_bytes);
            wgrads[i] = (float*)x15_aligned_alloc(np * sizeof(float), X15_ALIGN);
            if (st != X15_OK || !wgrads[i]) { st = X15_ERR_OOM; break; }
        }
    }
    if (st != X15_OK) {
        if (arenas && wgrads) for (size_t i = 0; i < nw; ++i) { x15_arena_free(&arenas[i]); x15_aligned_free(wgrads[i]); }
        free(arenas); free(wgrads); free(wlosses); free(werrs); free(wprofs); free(sample_idx);
        x15_pool_destroy(pool);
        return st;
    }

    double t_start = x15_now_ms();
    int start_step = (int)model->opt_step;
    int tot_steps = (cfg->total_steps > 0) ? cfg->total_steps : (model->total_steps > 0 ? (int)model->total_steps : (start_step + cfg->steps));
    model->total_steps = tot_steps;
    out_rep->start_step = start_step;
    out_rep->best_loss = 1e30f;

    for (int step = 0; step < cfg->steps; ++step) {
        for (int b = 0; b < cfg->batch_size; ++b) {
            sample_idx[b] = x15_rng_index(&model->rng, corp->count);
            model->data_cursor++;
        }
        for (size_t i = 0; i < nw; ++i) {
            memset(wgrads[i], 0, np * sizeof(float));
            wlosses[i] = 0.0f;
            werrs[i] = 0;
        }
        X15WorkerCtx wctx = {
            &model->w, corp, sample_idx, (size_t)cfg->batch_size, nw,
            cfg->kl_weight, cfg->conf_weight, cfg->backend,
            arenas, wgrads, wlosses, werrs, wprofs
        };
        x15_pool_parallel_for(pool, nw, 1, worker_fn, &wctx);

        float loss = 0.0f;
        for (size_t i = 0; i < nw; ++i) {
            if (werrs[i] != 0) { st = (X15Status)werrs[i]; break; }
            loss += wlosses[i];
            if (i > 0) ops->axpy_f32(wgrads[0], wgrads[i], 1.0f, np);
        }
        if (st != X15_OK) break;

        double t_opt = x15_now_ms();
        double gn2 = ops->grad_sq_norm(wgrads[0], np);
        if (!isfinite(gn2)) { st = X15_ERR_NAN; break; }
        double gn = sqrt(gn2);
        if (cfg->grad_clip > 0.0f && gn > (double)cfg->grad_clip) {
            ops->vec_scale(wgrads[0], (float)((double)cfg->grad_clip / gn), np);
        }
        int cur_s = (int)model->opt_step + 1;
        int warmup = tot_steps / 20;
        if (warmup < 1) warmup = 1;
        float lr;
        if (cur_s <= warmup) lr = cfg->lr * ((float)cur_s / (float)warmup);
        else {
            float prog = (float)(cur_s - warmup) / (float)(tot_steps > warmup ? (tot_steps - warmup) : 1);
            if (prog > 1.0f) prog = 1.0f;
            lr = cfg->min_lr + (cfg->lr - cfg->min_lr) * 0.5f * (1.0f + cosf((float)X15_PI * prog));
        }
        model->opt_step++;
        float bc1 = 1.0f - powf(0.9f, (float)model->opt_step);
        float bc2 = 1.0f - powf(0.999f, (float)model->opt_step);
        ops->adamw_step(model->w.params, wgrads[0], model->m_opt, model->v_opt,
                        np, lr, cfg->wd, 0.9f, 0.999f, 1e-8f, bc1, bc2);
        wprofs[0].opt_ms += x15_now_ms() - t_opt;

        if (step == 0) out_rep->first_loss = loss;
        out_rep->last_loss = loss;
        if (loss < out_rep->best_loss) out_rep->best_loss = loss;
        if (cfg->log_every > 0 && (step == 0 || (step + 1) % cfg->log_every == 0 || step + 1 == cfg->steps)) {
            printf("[x15:%s] step=%lld/%d loss=%.4f lr=%.2e t=%.1fs\n",
                   x15_backend_name(cfg->backend), (long long)model->opt_step,
                   tot_steps, loss, lr, (x15_now_ms() - t_start) * 0.001);
            fflush(stdout);
        }
        if (cfg->ckpt_out && cfg->ckpt_every > 0 && ((step + 1) % cfg->ckpt_every == 0)) {
            x15_save_x15m(model, cfg->ckpt_out);
        }
    }

    if (st == X15_OK && cfg->ckpt_out) st = x15_save_x15m(model, cfg->ckpt_out);
    double elapsed = x15_now_ms() - t_start;
    out_rep->end_step = (int)model->opt_step;
    out_rep->elapsed_ms = elapsed;
    out_rep->steps_per_sec = (elapsed > 0.0) ? ((double)cfg->steps / (elapsed * 0.001)) : 0.0;
    out_rep->weight_hash = x15_weights_hash(&model->w);

    size_t peak = 0;
    for (size_t i = 0; i < nw; ++i) {
        if (arenas[i].peak > peak) peak = arenas[i].peak;
        out_rep->profile.conv_ms += wprofs[i].conv_ms;
        out_rep->profile.norm_ms += wprofs[i].norm_ms;
        out_rep->profile.gemm_ms += wprofs[i].gemm_ms;
        out_rep->profile.win_attn_ms += wprofs[i].win_attn_ms;
        out_rep->profile.mh_deltakv_ms += wprofs[i].mh_deltakv_ms;
        out_rep->profile.moe_ms += wprofs[i].moe_ms;
        out_rep->profile.halt_ms += wprofs[i].halt_ms;
        out_rep->profile.loss_ms += wprofs[i].loss_ms;
        out_rep->profile.opt_ms += wprofs[i].opt_ms;
        out_rep->profile.steps += wprofs[i].steps;
        x15_arena_free(&arenas[i]);
        x15_aligned_free(wgrads[i]);
    }
    out_rep->arena_peak_bytes = peak;
    free(arenas); free(wgrads); free(wlosses); free(werrs); free(wprofs); free(sample_idx);
    x15_pool_destroy(pool);
    return st;
}

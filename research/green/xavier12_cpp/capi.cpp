#include "core.hpp"
#include "seq_model.hpp"

#include <cstring>
#include <fstream>
#include <vector>

#if defined(_WIN32)
#define X12_API extern "C" __declspec(dllexport)
#else
#define X12_API extern "C" __attribute__((visibility("default")))
#endif

X12_API const char* x12_simd_name() {
#if defined(__AVX2__) && defined(__FMA__)
    return "AVX2+FMA";
#elif defined(__AVX2__)
    return "AVX2";
#else
    return "Scalar";
#endif
}

X12_API void* x12_net_create(int in_dim, int h1, int h2, int out_dim, int use_skip, unsigned long long seed) {
    return new x12::ConceptSkillNet(
        static_cast<size_t>(in_dim),
        static_cast<size_t>(h1),
        static_cast<size_t>(h2),
        static_cast<size_t>(out_dim),
        0.0f,
        use_skip != 0,
        static_cast<uint64_t>(seed)
    );
}

X12_API void x12_net_destroy(void* handle) {
    delete reinterpret_cast<x12::ConceptSkillNet*>(handle);
}

X12_API int x12_net_param_count(void* handle) {
    return static_cast<int>(reinterpret_cast<x12::ConceptSkillNet*>(handle)->param_count());
}

X12_API void x12_net_forward(void* handle, const float* x_ptr, int n, float* out_ptr) {
    auto* net = reinterpret_cast<x12::ConceptSkillNet*>(handle);
    x12::MatF x(static_cast<size_t>(n), net->in_dim);
    std::memcpy(x.data.data(), x_ptr, x.data.size() * sizeof(float));
    x12::MatF y = net->forward_infer(x);
    std::memcpy(out_ptr, y.data.data(), y.data.size() * sizeof(float));
}

X12_API void x12_net_train_cls(
    void* handle,
    const float* x_ptr,
    const long long* y_ptr,
    int n,
    int steps,
    float lr,
    float wd,
    float label_smoothing,
    unsigned long long seed
) {
    auto* net = reinterpret_cast<x12::ConceptSkillNet*>(handle);
    x12::MatF x(static_cast<size_t>(n), net->in_dim);
    std::memcpy(x.data.data(), x_ptr, x.data.size() * sizeof(float));
    std::vector<int64_t> y(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) y[static_cast<size_t>(i)] = static_cast<int64_t>(y_ptr[i]);
    x12::fit_clean_net(*net, x, &y, nullptr, false, steps, lr, wd, label_smoothing, static_cast<uint64_t>(seed));
}

X12_API void x12_net_import_weights(
    void* handle,
    const float* fc1_w, const float* fc1_b,
    const float* fc2_w, const float* fc2_b,
    const float* fc3_w, const float* fc3_b,
    const float* sk_w, const float* sk_b
) {
    auto* net = reinterpret_cast<x12::ConceptSkillNet*>(handle);
    std::memcpy(net->fc1.w.data.data(), fc1_w, net->fc1.w.data.size() * sizeof(float));
    std::memcpy(net->fc1.b.data(), fc1_b, net->fc1.b.size() * sizeof(float));
    std::memcpy(net->fc2.w.data.data(), fc2_w, net->fc2.w.data.size() * sizeof(float));
    std::memcpy(net->fc2.b.data(), fc2_b, net->fc2.b.size() * sizeof(float));
    std::memcpy(net->fc3.w.data.data(), fc3_w, net->fc3.w.data.size() * sizeof(float));
    std::memcpy(net->fc3.b.data(), fc3_b, net->fc3.b.size() * sizeof(float));
    if (net->use_linear_skip && sk_w && sk_b) {
        std::memcpy(net->skip.w.data.data(), sk_w, net->skip.w.data.size() * sizeof(float));
        std::memcpy(net->skip.b.data(), sk_b, net->skip.b.size() * sizeof(float));
    }
}

X12_API void x12_net_export_weights(
    void* handle,
    float* fc1_w, float* fc1_b,
    float* fc2_w, float* fc2_b,
    float* fc3_w, float* fc3_b,
    float* sk_w, float* sk_b
) {
    auto* net = reinterpret_cast<x12::ConceptSkillNet*>(handle);
    std::memcpy(fc1_w, net->fc1.w.data.data(), net->fc1.w.data.size() * sizeof(float));
    std::memcpy(fc1_b, net->fc1.b.data(), net->fc1.b.size() * sizeof(float));
    std::memcpy(fc2_w, net->fc2.w.data.data(), net->fc2.w.data.size() * sizeof(float));
    std::memcpy(fc2_b, net->fc2.b.data(), net->fc2.b.size() * sizeof(float));
    std::memcpy(fc3_w, net->fc3.w.data.data(), net->fc3.w.data.size() * sizeof(float));
    std::memcpy(fc3_b, net->fc3.b.data(), net->fc3.b.size() * sizeof(float));
    if (net->use_linear_skip && sk_w && sk_b) {
        std::memcpy(sk_w, net->skip.w.data.data(), net->skip.w.data.size() * sizeof(float));
        std::memcpy(sk_b, net->skip.b.data(), net->skip.b.size() * sizeof(float));
    }
}

X12_API int x12_net_save(void* handle, const char* path) {
    try {
        std::ofstream out(path, std::ios::binary);
        if (!out) return 1;
        reinterpret_cast<x12::ConceptSkillNet*>(handle)->serialize(out);
        return out.good() ? 0 : 2;
    } catch (...) {
        return 3;
    }
}

X12_API void* x12_net_load(const char* path) {
    try {
        std::ifstream in(path, std::ios::binary);
        if (!in) return nullptr;
        auto* net = new x12::ConceptSkillNet(x12::ConceptSkillNet::deserialize(in));
        return net;
    } catch (...) {
        return nullptr;
    }
}

// ---------------------------------------------------------------------------
// Xavier12SeqModel C-ABI (byte-level sequence reasoning transformer)
// ---------------------------------------------------------------------------
X12_API void* x12_seq_create(int d_model, int d_ff, int max_k, int max_seq, unsigned long long seed) {
    x12seq::SeqConfig c;
    c.vocab_size = 260;
    c.d_model = static_cast<size_t>(d_model);
    c.n_heads = 4;
    c.d_kv = 16;
    c.d_ff = static_cast<size_t>(d_ff);
    c.max_thought_steps = static_cast<size_t>(max_k);
    c.max_seq = static_cast<size_t>(max_seq);
    return new x12seq::Xavier12SeqModel(c, static_cast<uint64_t>(seed));
}

X12_API void* x12_seq_load(const char* path) {
    try {
        return new x12seq::Xavier12SeqModel(x12seq::Xavier12SeqModel::load_bin(path));
    } catch (...) {
        return nullptr;
    }
}

X12_API int x12_seq_save(void* handle, const char* path) {
    try {
        reinterpret_cast<x12seq::Xavier12SeqModel*>(handle)->save_bin(path);
        return 0;
    } catch (...) {
        return 1;
    }
}

X12_API void x12_seq_destroy(void* handle) {
    delete reinterpret_cast<x12seq::Xavier12SeqModel*>(handle);
}

X12_API int x12_seq_param_count(void* handle) {
    return static_cast<int>(reinterpret_cast<x12seq::Xavier12SeqModel*>(handle)->layout.total_params);
}

X12_API unsigned long long x12_seq_weight_hash(void* handle) {
    return static_cast<unsigned long long>(reinterpret_cast<x12seq::Xavier12SeqModel*>(handle)->weight_hash());
}

X12_API int x12_seq_max_k(void* handle) {
    return static_cast<int>(reinterpret_cast<x12seq::Xavier12SeqModel*>(handle)->cfg.max_thought_steps);
}

X12_API float x12_seq_score_candidate(
    void* handle,
    const unsigned char* prompt_bytes,
    int prompt_len,
    const unsigned char* cand_bytes,
    int cand_len,
    int max_k,
    float early_exit_thresh,
    int ablation_mode,
    int* out_steps_exec,
    float* out_exp_steps
) {
    auto* m = reinterpret_cast<x12seq::Xavier12SeqModel*>(handle);
    std::vector<int> p(static_cast<size_t>(prompt_len)), c(static_cast<size_t>(cand_len));
    for (int i = 0; i < prompt_len; ++i) p[static_cast<size_t>(i)] = static_cast<int>(prompt_bytes[i]);
    for (int i = 0; i < cand_len; ++i) c[static_cast<size_t>(i)] = static_cast<int>(cand_bytes[i]);
    return m->score_candidate(
        p, c,
        static_cast<size_t>(max_k),
        early_exit_thresh,
        ablation_mode,
        out_steps_exec,
        out_exp_steps
    );
}

X12_API void x12_seq_forward_last_logits(
    void* handle,
    const unsigned char* tokens,
    int seq_len,
    int max_k,
    int ablation_mode,
    float* out_logits
) {
    auto* m = reinterpret_cast<x12seq::Xavier12SeqModel*>(handle);
    std::vector<int> ids(static_cast<size_t>(seq_len));
    for (int i = 0; i < seq_len; ++i) ids[static_cast<size_t>(i)] = static_cast<int>(tokens[i]);
    x12seq::ForwardCache fc;
    m->forward(ids, static_cast<size_t>(max_k), 0.0f, ablation_mode, fc);
    const size_t V = m->cfg.vocab_size;
    std::memcpy(out_logits, fc.logits.data() + (fc.T - 1) * V, V * sizeof(float));
}

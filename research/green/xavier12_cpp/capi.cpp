#include "core.hpp"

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

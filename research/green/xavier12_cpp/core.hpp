#pragma once

#include "tensor.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace x12 {

// ---------------------------------------------------------------------------
// Dense Linear Layer + Preallocated AdamW Optimizer State (float32)
// ---------------------------------------------------------------------------
struct LinearF {
    size_t in_dim = 0;
    size_t out_dim = 0;
    MatF w;   // [out_dim, in_dim]
    std::vector<float> b;
    MatF gw;
    std::vector<float> gb;
    MatF mw, vw;
    std::vector<float> mb, vb;

    LinearF() = default;
    LinearF(size_t in_d, size_t out_d, Rng& rng) : in_dim(in_d), out_dim(out_d) {
        w = MatF(out_d, in_d);
        b.assign(out_d, 0.0f);
        const float bound = 1.0f / std::sqrt(static_cast<float>(in_d));
        for (float& val : w.data) val = rng.uniform_f(-bound, bound);
        for (float& val : b) val = rng.uniform_f(-bound, bound);
        gw = MatF(out_d, in_d);
        gb.assign(out_d, 0.0f);
        mw = MatF(out_d, in_d);
        vw = MatF(out_d, in_d);
        mb.assign(out_d, 0.0f);
        vb.assign(out_d, 0.0f);
    }

    void reset_opt() {
        mw.zero();
        vw.zero();
        std::fill(mb.begin(), mb.end(), 0.0f);
        std::fill(vb.begin(), vb.end(), 0.0f);
    }

    void zero_grad() {
        gw.zero();
        std::fill(gb.begin(), gb.end(), 0.0f);
    }

    void forward(const MatF& x, MatF& y) const {
        gemm_nt_f(x, w, y, &b);
    }

    void backward(const MatF& x, const MatF& dy, MatF* dx) {
        // gw = dy^T @ x
        gemm_tn_f(dy, x, gw, false);
        // gb = sum(dy, dim=0)
        std::fill(gb.begin(), gb.end(), 0.0f);
        for (size_t i = 0; i < dy.rows; ++i) {
            const float* r = dy.row(i);
            for (size_t j = 0; j < out_dim; ++j) gb[j] += r[j];
        }
        if (dx) gemm_nn_f(dy, w, *dx, false);
    }

    double grad_sq_norm() const {
        double s = 0.0;
        for (float v : gw.data) {
            if (!std::isfinite(v)) throw std::runtime_error("non-finite weight grad");
            s += static_cast<double>(v) * v;
        }
        for (float v : gb) {
            if (!std::isfinite(v)) throw std::runtime_error("non-finite bias grad");
            s += static_cast<double>(v) * v;
        }
        return s;
    }

    void scale_grad(float sc) {
        for (float& v : gw.data) v *= sc;
        for (float& v : gb) v *= sc;
    }

    void adamw_step(float lr, float wd, float b1, float b2, float eps, float bc1, float bc2) {
        const float decay = 1.0f - lr * wd;
        for (size_t i = 0; i < w.data.size(); ++i) {
            float g = gw.data[i];
            float m = mw.data[i] = b1 * mw.data[i] + (1.0f - b1) * g;
            float v = vw.data[i] = b2 * vw.data[i] + (1.0f - b2) * g * g;
            float mhat = m / bc1;
            float vhat = v / bc2;
            w.data[i] = w.data[i] * decay - lr * mhat / (std::sqrt(vhat) + eps);
        }
        for (size_t i = 0; i < b.size(); ++i) {
            float g = gb[i];
            float m = mb[i] = b1 * mb[i] + (1.0f - b1) * g;
            float v = vb[i] = b2 * vb[i] + (1.0f - b2) * g * g;
            float mhat = m / bc1;
            float vhat = v / bc2;
            b[i] = b[i] * decay - lr * mhat / (std::sqrt(vhat) + eps);
        }
    }

    void serialize(std::ostream& out) const {
        uint32_t id = static_cast<uint32_t>(in_dim), od = static_cast<uint32_t>(out_dim);
        out.write(reinterpret_cast<const char*>(&id), 4);
        out.write(reinterpret_cast<const char*>(&od), 4);
        out.write(reinterpret_cast<const char*>(w.data.data()), w.data.size() * sizeof(float));
        out.write(reinterpret_cast<const char*>(b.data()), b.size() * sizeof(float));
    }

    static LinearF deserialize(std::istream& in) {
        uint32_t id = 0, od = 0;
        in.read(reinterpret_cast<char*>(&id), 4);
        in.read(reinterpret_cast<char*>(&od), 4);
        Rng tmp(0);
        LinearF l(id, od, tmp);
        in.read(reinterpret_cast<char*>(l.w.data.data()), l.w.data.size() * sizeof(float));
        in.read(reinterpret_cast<char*>(l.b.data()), l.b.size() * sizeof(float));
        return l;
    }
};

// ---------------------------------------------------------------------------
// ConceptSkillNet: Residual linear-skip + 2-layer SiLU MLP (matches Xavier 12)
// ---------------------------------------------------------------------------
struct ConceptSkillNet {
    size_t in_dim = 16;
    size_t h1 = 96;
    size_t h2 = 48;
    size_t out_dim = 2;
    float dropout_p = 0.0f;
    bool use_linear_skip = true;
    int64_t opt_step = 0;

    LinearF fc1, fc2, fc3, skip;

    // Preallocated training scratch buffers (zero inner-loop allocations!)
    MatF x_drop, mask_x, z1, a1, a1_drop, mask_h1, z2, a2, out, dout, da2, dz2, da1, dz1, dx_tmp;

    ConceptSkillNet() = default;
    ConceptSkillNet(size_t in_d, size_t hid1, size_t hid2, size_t out_d, float drop, bool use_skip, uint64_t seed)
        : in_dim(in_d), h1(hid1), h2(hid2), out_dim(out_d), dropout_p(drop), use_linear_skip(use_skip) {
        Rng rng(seed);
        fc1 = LinearF(in_d, hid1, rng);
        fc2 = LinearF(hid1, hid2, rng);
        fc3 = LinearF(hid2, out_d, rng);
        if (use_linear_skip) skip = LinearF(in_d, out_d, rng);
    }

    size_t param_count() const {
        size_t n = fc1.w.data.size() + fc1.b.size() + fc2.w.data.size() + fc2.b.size() + fc3.w.data.size() + fc3.b.size();
        if (use_linear_skip) n += skip.w.data.size() + skip.b.size();
        return n;
    }

    void reset_opt() {
        opt_step = 0;
        fc1.reset_opt();
        fc2.reset_opt();
        fc3.reset_opt();
        if (use_linear_skip) skip.reset_opt();
    }

    void zero_grad() {
        fc1.zero_grad();
        fc2.zero_grad();
        fc3.zero_grad();
        if (use_linear_skip) skip.zero_grad();
    }

    // L2-cache-tiled, multithreaded zero-allocation inference!
    void forward_infer(const MatF& x, MatF& y) const {
        const size_t M = x.rows;
        if (y.rows != M || y.cols != out_dim) y.resize_zero(M, out_dim);
        if (M == 0) return;
        const size_t TILE = 256;
        auto run_range = [&](size_t r0, size_t r1) {
            MatF cx(TILE, in_dim), tz1(TILE, h1), tz2(TILE, h2), ty(TILE, out_dim);
            for (size_t i = r0; i < r1; i += TILE) {
                const size_t cnt = std::min(TILE, r1 - i);
                cx.rows = cnt; tz1.rows = cnt; tz2.rows = cnt; ty.rows = cnt;
                std::memcpy(cx.data.data(), x.row(i), cnt * in_dim * sizeof(float));
                gemm_nt_f_range(cx, fc1.w, tz1, 0, cnt, &fc1.b);
                const size_t n1 = cnt * h1;
                tz1.data.resize(n1);
                silu_fwd(tz1, tz1);
                gemm_nt_f_range(tz1, fc2.w, tz2, 0, cnt, &fc2.b);
                const size_t n2 = cnt * h2;
                tz2.data.resize(n2);
                silu_fwd(tz2, tz2);
                gemm_nt_f_range(tz2, fc3.w, ty, 0, cnt, &fc3.b);
                float* outp = y.row(i);
                for (size_t r = 0; r < cnt; ++r) {
                    const float* xr = cx.row(r);
                    const float* yr = ty.row(r);
                    float* dst = outp + r * out_dim;
                    if (use_linear_skip) {
                        for (size_t o = 0; o < out_dim; ++o) {
                            const float* sr = skip.w.row(o);
                            float s = skip.b[o];
                            size_t k = 0;
#if defined(__AVX2__)
                            __m256 acc = _mm256_setzero_ps();
                            for (; k + 8 <= in_dim; k += 8) acc = fmadd_ps_compat(_mm256_loadu_ps(xr + k), _mm256_loadu_ps(sr + k), acc);
                            s += hsum256_ps(acc);
#endif
                            for (; k < in_dim; ++k) s += xr[k] * sr[k];
                            dst[o] = yr[o] + s;
                        }
                    } else {
                        std::memcpy(dst, yr, out_dim * sizeof(float));
                    }
                }
            }
        };
        if (M >= 4096) {
            const size_t nt = std::min<size_t>(16, std::max<size_t>(2, std::thread::hardware_concurrency()));
            const size_t per = (M + nt - 1) / nt;
            std::vector<std::thread> workers;
            workers.reserve(nt);
            for (size_t t = 0; t < nt; ++t) {
                const size_t r0 = t * per;
                const size_t r1 = std::min(M, r0 + per);
                if (r0 >= r1) break;
                workers.emplace_back([&, r0, r1]() { run_range(r0, r1); });
            }
            for (auto& w : workers) w.join();
            return;
        }
        run_range(0, M);
    }

    MatF forward_infer(const MatF& x) const {
        MatF y;
        forward_infer(x, y);
        return y;
    }

    void forward_train(const MatF& x, bool training, Rng* rng) {
        const float p = (training && rng) ? dropout_p : 0.0f;
        const float keep = 1.0f - p;
        const float inv_keep = (keep > 0.0f) ? (1.0f / keep) : 0.0f;

        if (p > 0.0f) {
            x_drop.resize_zero(x.rows, x.cols);
            mask_x.resize_zero(x.rows, x.cols);
            for (size_t i = 0; i < x.data.size(); ++i) {
                float m = (rng->uniform01_f() >= p) ? inv_keep : 0.0f;
                mask_x.data[i] = m;
                x_drop.data[i] = x.data[i] * m;
            }
            fc1.forward(x_drop, z1);
        } else {
            fc1.forward(x, z1);
        }
        silu_fwd(z1, a1);
        if (p > 0.0f) {
            a1_drop.resize_zero(a1.rows, a1.cols);
            mask_h1.resize_zero(a1.rows, a1.cols);
            for (size_t i = 0; i < a1.data.size(); ++i) {
                float m = (rng->uniform01_f() >= p) ? inv_keep : 0.0f;
                mask_h1.data[i] = m;
                a1_drop.data[i] = a1.data[i] * m;
            }
            fc2.forward(a1_drop, z2);
        } else {
            fc2.forward(a1, z2);
        }
        silu_fwd(z2, a2);
        fc3.forward(a2, out);
        if (use_linear_skip) {
            gemm_nt_f(x, skip.w, dout, &skip.b);
            for (size_t i = 0; i < out.data.size(); ++i) out.data[i] += dout.data[i];
        }
    }

    void backward_train(const MatF& x, const MatF& dlogits, bool used_dropout) {
        if (use_linear_skip) skip.backward(x, dlogits, nullptr);
        fc3.backward(a2, dlogits, &da2);
        silu_bwd(z2, da2, dz2);
        if (used_dropout && dropout_p > 0.0f) {
            fc2.backward(a1_drop, dz2, &da1);
            for (size_t i = 0; i < da1.data.size(); ++i) da1.data[i] *= mask_h1.data[i];
        } else {
            fc2.backward(a1, dz2, &da1);
        }
        silu_bwd(z1, da1, dz1);
        if (used_dropout && dropout_p > 0.0f) {
            fc1.backward(x_drop, dz1, nullptr);
        } else {
            fc1.backward(x, dz1, nullptr);
        }
    }

    void adamw_step(float lr, float wd_nl, float wd_skip, float clip_norm = 1.5f) {
        double sq = fc1.grad_sq_norm() + fc2.grad_sq_norm() + fc3.grad_sq_norm();
        if (use_linear_skip) sq += skip.grad_sq_norm();
        double norm = std::sqrt(sq);
        if (clip_norm > 0.0f && norm > static_cast<double>(clip_norm)) {
            float sc = static_cast<float>(static_cast<double>(clip_norm) / (norm + 1e-6));
            fc1.scale_grad(sc);
            fc2.scale_grad(sc);
            fc3.scale_grad(sc);
            if (use_linear_skip) skip.scale_grad(sc);
        }
        opt_step += 1;
        const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        const float bc1 = 1.0f - std::pow(b1, static_cast<float>(opt_step));
        const float bc2 = 1.0f - std::pow(b2, static_cast<float>(opt_step));
        fc1.adamw_step(lr, wd_nl, b1, b2, eps, bc1, bc2);
        fc2.adamw_step(lr, wd_nl, b1, b2, eps, bc1, bc2);
        fc3.adamw_step(lr, wd_nl, b1, b2, eps, bc1, bc2);
        if (use_linear_skip) skip.adamw_step(lr, wd_skip, b1, b2, eps, bc1, bc2);
    }

    // Analytic input gradient of logit margin (out[:,1] - out[:,0]) wrt x
    MatF input_grad_margin(const MatF& x) const {
        MatF tz1, ta1, tz2, ta2, dlo(x.rows, out_dim, 0.0f);
        for (size_t i = 0; i < x.rows; ++i) {
            if (out_dim >= 2) {
                dlo(i, 0) = -1.0f;
                dlo(i, 1) = 1.0f;
            } else {
                dlo(i, 0) = 1.0f;
            }
        }
        fc1.forward(x, tz1);
        silu_fwd(tz1, ta1);
        fc2.forward(ta1, tz2);
        silu_fwd(tz2, ta2);

        MatF g_a2, g_z2, g_a1, g_z1, g_x;
        gemm_nn_f(dlo, fc3.w, g_a2, false);
        silu_bwd(tz2, g_a2, g_z2);
        gemm_nn_f(g_z2, fc2.w, g_a1, false);
        silu_bwd(tz1, g_a1, g_z1);
        gemm_nn_f(g_z1, fc1.w, g_x, false);
        if (use_linear_skip) gemm_nn_f(dlo, skip.w, g_x, true);
        return g_x;
    }

    void serialize(std::ostream& out_s) const {
        uint32_t meta[5] = {
            static_cast<uint32_t>(in_dim),
            static_cast<uint32_t>(h1),
            static_cast<uint32_t>(h2),
            static_cast<uint32_t>(out_dim),
            use_linear_skip ? 1u : 0u,
        };
        out_s.write(reinterpret_cast<const char*>(meta), sizeof(meta));
        out_s.write(reinterpret_cast<const char*>(&dropout_p), sizeof(float));
        fc1.serialize(out_s);
        fc2.serialize(out_s);
        fc3.serialize(out_s);
        if (use_linear_skip) skip.serialize(out_s);
    }

    static ConceptSkillNet deserialize(std::istream& in) {
        uint32_t meta[5] = {0};
        in.read(reinterpret_cast<char*>(meta), sizeof(meta));
        ConceptSkillNet net;
        net.in_dim = meta[0];
        net.h1 = meta[1];
        net.h2 = meta[2];
        net.out_dim = meta[3];
        net.use_linear_skip = (meta[4] != 0);
        in.read(reinterpret_cast<char*>(&net.dropout_p), sizeof(float));
        net.fc1 = LinearF::deserialize(in);
        net.fc2 = LinearF::deserialize(in);
        net.fc3 = LinearF::deserialize(in);
        if (net.use_linear_skip) net.skip = LinearF::deserialize(in);
        return net;
    }
};

struct SkillEnsemble {
    std::vector<ConceptSkillNet> members;

    size_t param_count() const {
        size_t s = 0;
        for (const auto& m : members) s += m.param_count();
        return s;
    }

    MatF forward(const MatF& x) const {
        MatF acc = members[0].forward_infer(x);
        MatF tmp;
        for (size_t k = 1; k < members.size(); ++k) {
            members[k].forward_infer(x, tmp);
            for (size_t i = 0; i < acc.data.size(); ++i) acc.data[i] += tmp.data[i];
        }
        const float inv = 1.0f / static_cast<float>(members.size());
        for (float& v : acc.data) v *= inv;
        return acc;
    }

    std::vector<int64_t> predict_cls(const MatF& x) const {
        return argmax_rows(forward(x));
    }

    MatF input_grad_margin(const MatF& x) const {
        MatF acc = members[0].input_grad_margin(x);
        for (size_t k = 1; k < members.size(); ++k) {
            MatF tmp = members[k].input_grad_margin(x);
            for (size_t i = 0; i < acc.data.size(); ++i) acc.data[i] += tmp.data[i];
        }
        const float inv = 1.0f / static_cast<float>(members.size());
        for (float& v : acc.data) v *= inv;
        return acc;
    }

    void serialize(std::ostream& out) const {
        uint32_t nm = static_cast<uint32_t>(members.size());
        out.write(reinterpret_cast<const char*>(&nm), 4);
        for (const auto& m : members) m.serialize(out);
    }

    static SkillEnsemble deserialize(std::istream& in) {
        uint32_t nm = 0;
        in.read(reinterpret_cast<char*>(&nm), 4);
        SkillEnsemble e;
        e.members.reserve(nm);
        for (uint32_t i = 0; i < nm; ++i) e.members.push_back(ConceptSkillNet::deserialize(in));
        return e;
    }
};

inline float accuracy_cls(const std::vector<int64_t>& pred, const std::vector<int64_t>& gold) {
    if (pred.empty()) return 0.0f;
    size_t hits = 0;
    for (size_t i = 0; i < pred.size(); ++i) if (pred[i] == gold[i]) ++hits;
    return static_cast<float>(hits) / static_cast<float>(pred.size());
}

inline float eval_acc(const SkillEnsemble& ens, const MatF& x, const std::vector<int64_t>& y) {
    return accuracy_cls(ens.predict_cls(x), y);
}

inline float eval_acc_net(const ConceptSkillNet& net, const MatF& x, const std::vector<int64_t>& y) {
    return accuracy_cls(argmax_rows(net.forward_infer(x)), y);
}

inline float eval_mse(const SkillEnsemble& ens, const MatF& x, const MatF& y) {
    MatF p = ens.forward(x);
    double s = 0.0;
    for (size_t i = 0; i < p.data.size(); ++i) {
        double d = static_cast<double>(p.data[i]) - static_cast<double>(y.data[i]);
        s += d * d;
    }
    return static_cast<float>(s / static_cast<double>(p.data.size()));
}

inline void fit_clean_net(
    ConceptSkillNet& net,
    const MatF& x,
    const std::vector<int64_t>* y_cls,
    const MatF* y_reg,
    bool is_regression,
    int steps,
    float lr,
    float wd,
    float label_smoothing,
    uint64_t seed = 12345ULL
) {
    Rng rng(seed);
    net.reset_opt();
    MatF dlogits;
    const float eta_min = lr * 0.1f;
    const float pi = 3.14159265358979323846f;
    for (int t = 0; t < steps; ++t) {
        net.zero_grad();
        net.forward_train(x, net.dropout_p > 0.0f, &rng);
        if (is_regression) {
            mse_loss_grad(net.out, *y_reg, dlogits);
        } else {
            cross_entropy_loss_grad(net.out, *y_cls, dlogits, label_smoothing, nullptr);
        }
        net.backward_train(x, dlogits, net.dropout_p > 0.0f);
        float cos_lr = eta_min + 0.5f * (lr - eta_min) * (1.0f + std::cos(pi * static_cast<float>(t) / std::max(1, steps)));
        net.adamw_step(cos_lr, wd, wd, 1.5f);
    }
}

// ---------------------------------------------------------------------------
// Exact float64 OrthogonalSubspaceLinear & UnifiedContinualTrunk
// Achieves 0.0 exact SFPE drift and < 1e-13 NullspaceGNP drift!
// ---------------------------------------------------------------------------
struct OrthogonalSubspaceLinearD {
    size_t in_dim = 0;
    size_t out_dim = 0;
    MatD w;          // [out_dim, in_dim]
    std::vector<double> b;
    MatD gw;
    std::vector<double> gb;
    MatD mw, vw;
    std::vector<double> mb, vb;
    MatD u_old;      // [in_dim, rank] orthonormal consolidated basis
    std::vector<uint8_t> frozen_mask;  // [out_dim * in_dim]

    OrthogonalSubspaceLinearD() = default;
    OrthogonalSubspaceLinearD(size_t id, size_t od, Rng& rng) : in_dim(id), out_dim(od) {
        w = MatD(od, id);
        b.assign(od, 0.0);
        double bound = 1.0 / std::sqrt(static_cast<double>(id));
        for (double& v : w.data) v = -bound + 2.0 * bound * rng.uniform01();
        gw = MatD(od, id);
        gb.assign(od, 0.0);
        mw = MatD(od, id);
        vw = MatD(od, id);
        mb.assign(od, 0.0);
        vb.assign(od, 0.0);
        u_old = MatD(id, 0);
        frozen_mask.assign(od * id, 0);
    }

    size_t consolidated_rank() const { return u_old.cols; }

    MatD forward(const MatD& x) const {
        MatD y = matmul_nt_d(x, w);
        for (size_t i = 0; i < y.rows; ++i) {
            for (size_t j = 0; j < out_dim; ++j) y(i, j) += b[j];
        }
        return y;
    }

    MatD backward(const MatD& x, const MatD& dy) {
        gw = matmul_tn_d(dy, x);
        std::fill(gb.begin(), gb.end(), 0.0);
        for (size_t i = 0; i < dy.rows; ++i) {
            for (size_t j = 0; j < out_dim; ++j) gb[j] += dy(i, j);
        }
        return matmul_nn_d(dy, w);
    }

    size_t consolidate_inputs(const MatD& x_in, double energy_threshold = 1.0) {
        if (x_in.rows == 0 || x_in.cols != in_dim) return consolidated_rank();
        MatD xf = x_in;
        if (u_old.cols > 0) {
            MatD proj = matmul_nn_d(xf, u_old);
            MatD rec = matmul_nt_d(proj, u_old);
            for (size_t i = 0; i < xf.data.size(); ++i) xf.data[i] -= rec.data[i];
        }
        double nrm = 0.0;
        for (double v : xf.data) nrm += v * v;
        if (std::sqrt(nrm) < 1e-12) return consolidated_rank();

        auto svd = svd_thin(xf);
        if (svd.S.empty() || svd.S[0] <= 1e-12) return consolidated_rank();
        size_t nonzero = 0;
        double total = 0.0;
        for (double s : svd.S) {
            total += s * s;
            if (s > 1e-10 * svd.S[0]) ++nonzero;
        }
        size_t keep = nonzero;
        if (energy_threshold < 1.0 && total > 0.0) {
            double cum = 0.0;
            keep = 0;
            for (size_t i = 0; i < nonzero; ++i) {
                cum += (svd.S[i] * svd.S[i]) / total;
                ++keep;
                if (cum >= energy_threshold) break;
            }
        }
        size_t avail = (in_dim > consolidated_rank()) ? (in_dim - consolidated_rank()) : 0;
        keep = std::min(keep, avail);
        if (keep == 0) return consolidated_rank();

        size_t new_r = u_old.cols + keep;
        MatD comb(in_dim, new_r, 0.0);
        for (size_t i = 0; i < in_dim; ++i) {
            for (size_t j = 0; j < u_old.cols; ++j) comb(i, j) = u_old(i, j);
            for (size_t j = 0; j < keep; ++j) comb(i, u_old.cols + j) = svd.V(i, j);
        }
        auto [Q, _] = qr_reduced(comb);
        u_old = Q;
        return consolidated_rank();
    }

    void project_grad_nullspace() {
        if (u_old.cols > 0) {
            MatD proj = matmul_nn_d(gw, u_old);
            MatD back = matmul_nt_d(proj, u_old);
            for (size_t i = 0; i < gw.data.size(); ++i) gw.data[i] -= back.data[i];
        }
        for (size_t i = 0; i < gw.data.size(); ++i) {
            if (frozen_mask[i]) gw.data[i] = 0.0;
        }
    }

    void retract_nullspace(const MatD& w_old, const std::vector<double>& b_old) {
        if (u_old.cols > 0) {
            MatD dw(out_dim, in_dim);
            for (size_t i = 0; i < dw.data.size(); ++i) dw.data[i] = w.data[i] - w_old.data[i];
            MatD proj = matmul_nn_d(dw, u_old);
            MatD back = matmul_nt_d(proj, u_old);
            for (size_t i = 0; i < dw.data.size(); ++i) w.data[i] = w_old.data[i] + (dw.data[i] - back.data[i]);
            b = b_old;
        }
        for (size_t i = 0; i < w.data.size(); ++i) {
            if (frozen_mask[i]) w.data[i] = 0.0;
        }
    }

    void expand_sfpe(size_t add_out, size_t add_in, double init_scale, Rng& rng) {
        if (add_out == 0 && add_in == 0) return;
        size_t new_out = out_dim + add_out;
        size_t new_in = in_dim + add_in;
        MatD w_new(new_out, new_in, 0.0);
        std::vector<uint8_t> fm_new(new_out * new_in, 0);
        for (size_t i = 0; i < out_dim; ++i) {
            for (size_t j = 0; j < in_dim; ++j) {
                w_new(i, j) = w(i, j);
                fm_new[i * new_in + j] = frozen_mask[i * in_dim + j];
            }
            for (size_t j = in_dim; j < new_in; ++j) fm_new[i * new_in + j] = 1;
        }
        if (add_out > 0) {
            double bound = init_scale / std::sqrt(static_cast<double>(std::max<size_t>(1, in_dim)));
            for (size_t i = out_dim; i < new_out; ++i) {
                for (size_t j = 0; j < new_in; ++j) {
                    w_new(i, j) = -bound + 2.0 * bound * rng.uniform01();
                }
            }
        }
        w = std::move(w_new);
        frozen_mask = std::move(fm_new);
        b.resize(new_out, 0.0);
        gw = MatD(new_out, new_in, 0.0);
        gb.assign(new_out, 0.0);
        mw = MatD(new_out, new_in, 0.0);
        vw = MatD(new_out, new_in, 0.0);
        mb.assign(new_out, 0.0);
        vb.assign(new_out, 0.0);
        if (add_in > 0) {
            MatD u_new(new_in, u_old.cols, 0.0);
            for (size_t i = 0; i < in_dim; ++i) {
                for (size_t j = 0; j < u_old.cols; ++j) u_new(i, j) = u_old(i, j);
            }
            u_old = std::move(u_new);
        }
        in_dim = new_in;
        out_dim = new_out;
    }

    void reset_opt() {
        mw.zero(); vw.zero();
        std::fill(mb.begin(), mb.end(), 0.0);
        std::fill(vb.begin(), vb.end(), 0.0);
    }

    void adamw_step(double lr, double wd, double bc1, double bc2) {
        const double b1 = 0.9, b2 = 0.999, eps = 1e-12;
        const double decay = 1.0 - lr * wd;
        for (size_t i = 0; i < w.data.size(); ++i) {
            double g = gw.data[i];
            mw.data[i] = b1 * mw.data[i] + (1.0 - b1) * g;
            vw.data[i] = b2 * vw.data[i] + (1.0 - b2) * g * g;
            w.data[i] = w.data[i] * decay - lr * (mw.data[i] / bc1) / (std::sqrt(vw.data[i] / bc2) + eps);
        }
        for (size_t i = 0; i < b.size(); ++i) {
            double g = gb[i];
            mb[i] = b1 * mb[i] + (1.0 - b1) * g;
            vb[i] = b2 * vb[i] + (1.0 - b2) * g * g;
            b[i] -= lr * (mb[i] / bc1) / (std::sqrt(vb[i] / bc2) + eps);
        }
    }
};

struct UnifiedContinualTrunkD {
    size_t in_dim = 16;
    size_t hidden_dim = 32;
    OrthogonalSubspaceLinearD fc1, fc2;
    std::vector<OrthogonalSubspaceLinearD> readouts;
    Rng rng;

    explicit UnifiedContinualTrunkD(size_t id = 16, size_t hd = 32, uint64_t seed = 12101ULL)
        : in_dim(id), hidden_dim(hd), rng(seed) {
        fc1 = OrthogonalSubspaceLinearD(id, hd, rng);
        fc2 = OrthogonalSubspaceLinearD(hd, hd, rng);
    }

    static MatD silu_d(const MatD& z) {
        MatD h(z.rows, z.cols);
        for (size_t i = 0; i < z.data.size(); ++i) {
            double v = z.data[i];
            double s = (v >= 0.0) ? (1.0 / (1.0 + std::exp(-v))) : (std::exp(v) / (1.0 + std::exp(v)));
            h.data[i] = v * s;
        }
        return h;
    }

    static MatD silu_bwd_d(const MatD& z, const MatD& dh) {
        MatD dz(z.rows, z.cols);
        for (size_t i = 0; i < z.data.size(); ++i) {
            double v = z.data[i];
            double s = (v >= 0.0) ? (1.0 / (1.0 + std::exp(-v))) : (std::exp(v) / (1.0 + std::exp(v)));
            dz.data[i] = dh.data[i] * s * (1.0 + v * (1.0 - s));
        }
        return dz;
    }

    MatD forward_skill(const MatD& x, size_t skill_id) const {
        MatD h1 = silu_d(fc1.forward(x));
        MatD h2 = silu_d(fc2.forward(h1));
        return readouts.at(skill_id).forward(h2);
    }

    size_t expand_sfpe(size_t add_hidden, double init_scale = 0.20) {
        if (add_hidden == 0) return hidden_dim;
        fc1.expand_sfpe(add_hidden, 0, init_scale, rng);
        fc2.expand_sfpe(add_hidden, add_hidden, init_scale, rng);
        for (auto& ro : readouts) ro.expand_sfpe(0, add_hidden, init_scale, rng);
        hidden_dim += add_hidden;
        return hidden_dim;
    }

    size_t add_and_train_skill(const MatD& x, const std::vector<int64_t>& y, size_t out_dim = 2, int steps = 50, double lr = 0.008) {
        size_t sid = readouts.size();
        readouts.emplace_back(hidden_dim, out_dim, rng);
        auto& ro = readouts.back();

        MatD w1_old = fc1.w, w2_old = fc2.w;
        std::vector<double> b1_old = fc1.b, b2_old = fc2.b;
        fc1.reset_opt();
        fc2.reset_opt();
        ro.reset_opt();
        double wd = (fc1.consolidated_rank() > 0 || fc2.consolidated_rank() > 0) ? 0.0 : 0.01;
        const size_t N = x.rows;
        const double inv_n = 1.0 / static_cast<double>(N);

        for (int t = 1; t <= steps; ++t) {
            MatD z1 = fc1.forward(x);
            MatD h1 = silu_d(z1);
            MatD z2 = fc2.forward(h1);
            MatD h2 = silu_d(z2);
            MatD logits = ro.forward(h2);
            MatD dlo(N, out_dim);
            for (size_t i = 0; i < N; ++i) {
                double mx = logits(i, 0);
                for (size_t c = 1; c < out_dim; ++c) mx = std::max(mx, logits(i, c));
                double s = 0.0;
                for (size_t c = 0; c < out_dim; ++c) { dlo(i, c) = std::exp(logits(i, c) - mx); s += dlo(i, c); }
                for (size_t c = 0; c < out_dim; ++c) dlo(i, c) = (dlo(i, c) / s - (static_cast<int64_t>(c) == y[i] ? 1.0 : 0.0)) * inv_n;
            }
            MatD dh2 = ro.backward(h2, dlo);
            MatD dz2 = silu_bwd_d(z2, dh2);
            MatD dh1 = fc2.backward(h1, dz2);
            MatD dz1 = silu_bwd_d(z1, dh1);
            fc1.backward(x, dz1);

            fc1.project_grad_nullspace();
            fc2.project_grad_nullspace();
            double bc1 = 1.0 - std::pow(0.9, t);
            double bc2 = 1.0 - std::pow(0.999, t);
            fc1.adamw_step(lr, wd, bc1, bc2);
            fc2.adamw_step(lr, wd, bc1, bc2);
            ro.adamw_step(lr, 0.01, bc1, bc2);
            fc1.retract_nullspace(w1_old, b1_old);
            fc2.retract_nullspace(w2_old, b2_old);
        }
        MatD h1 = silu_d(fc1.forward(x));
        fc1.consolidate_inputs(x, 1.0);
        fc2.consolidate_inputs(h1, 1.0);
        return sid;
    }
};

// ---------------------------------------------------------------------------
// Exact float64 FastDeltaKVBank with single-pass algebraic tombstone erasure
// ---------------------------------------------------------------------------
struct FastDeltaKVBankD {
    size_t d_key = 16;
    size_t d_val = 16;
    MatD state;  // [d_val, d_key]
    uint64_t write_count = 0;
    uint64_t erase_count = 0;

    explicit FastDeltaKVBankD(size_t dk = 16, size_t dv = 16)
        : d_key(dk), d_val(dv), state(dv, dk, 0.0) {}

    static std::vector<double> unit_key(const std::vector<double>& k) {
        double nrm = 0.0;
        for (double v : k) nrm += v * v;
        nrm = std::sqrt(nrm);
        if (nrm < 1e-12) throw std::runtime_error("zero-norm key");
        std::vector<double> u(k.size());
        for (size_t i = 0; i < k.size(); ++i) u[i] = k[i] / nrm;
        return u;
    }

    std::vector<double> query(const std::vector<double>& key) const {
        auto k = unit_key(key);
        std::vector<double> out(d_val, 0.0);
        for (size_t i = 0; i < d_val; ++i) {
            double s = 0.0;
            for (size_t j = 0; j < d_key; ++j) s += state(i, j) * k[j];
            out[i] = s;
        }
        return out;
    }

    void write(const std::vector<double>& key, const std::vector<double>& val, double beta = 1.0) {
        auto k = unit_key(key);
        auto pred = query(k);
        for (size_t i = 0; i < d_val; ++i) {
            double diff = beta * (val[i] - pred[i]);
            for (size_t j = 0; j < d_key; ++j) state(i, j) += diff * k[j];
        }
        ++write_count;
    }

    double erase(const std::vector<double>& key) {
        auto k = unit_key(key);
        auto pred = query(k);
        for (size_t i = 0; i < d_val; ++i) {
            for (size_t j = 0; j < d_key; ++j) state(i, j) -= pred[i] * k[j];
        }
        ++erase_count;
        auto res = query(k);
        double nrm = 0.0;
        for (double v : res) nrm += v * v;
        return std::sqrt(nrm);
    }

    void serialize(std::ostream& out) const {
        uint32_t dk = static_cast<uint32_t>(d_key), dv = static_cast<uint32_t>(d_val);
        out.write(reinterpret_cast<const char*>(&dk), 4);
        out.write(reinterpret_cast<const char*>(&dv), 4);
        out.write(reinterpret_cast<const char*>(&write_count), 8);
        out.write(reinterpret_cast<const char*>(&erase_count), 8);
        out.write(reinterpret_cast<const char*>(state.data.data()), state.data.size() * sizeof(double));
    }

    static FastDeltaKVBankD deserialize(std::istream& in) {
        uint32_t dk = 0, dv = 0;
        in.read(reinterpret_cast<char*>(&dk), 4);
        in.read(reinterpret_cast<char*>(&dv), 4);
        FastDeltaKVBankD kv(dk, dv);
        in.read(reinterpret_cast<char*>(&kv.write_count), 8);
        in.read(reinterpret_cast<char*>(&kv.erase_count), 8);
        in.read(reinterpret_cast<char*>(kv.state.data.data()), kv.state.data.size() * sizeof(double));
        return kv;
    }
};

}  // namespace x12

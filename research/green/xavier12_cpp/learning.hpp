#pragma once

#include "core.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace x12 {

// ---------------------------------------------------------------------------
// Regularized Affine / Orthogonal Input Adapter: x' = x @ A + b
// ---------------------------------------------------------------------------
struct AffineAdapter {
    size_t dim = 16;
    MatF A;  // [dim, dim]
    std::vector<float> b;

    explicit AffineAdapter(size_t d = 16) : dim(d), A(MatF::eye(d)), b(d, 0.0f) {}

    MatF apply(const MatF& x) const {
        MatF y;
        gemm_nn_f(x, A, y, false);
        for (size_t i = 0; i < y.rows; ++i) {
            float* r = y.row(i);
            for (size_t j = 0; j < dim; ++j) r[j] += b[j];
        }
        return y;
    }

    void serialize(std::ostream& out) const {
        uint32_t d = static_cast<uint32_t>(dim);
        out.write(reinterpret_cast<const char*>(&d), 4);
        out.write(reinterpret_cast<const char*>(A.data.data()), A.data.size() * sizeof(float));
        out.write(reinterpret_cast<const char*>(b.data()), b.size() * sizeof(float));
    }

    static AffineAdapter deserialize(std::istream& in) {
        uint32_t d = 0;
        in.read(reinterpret_cast<char*>(&d), 4);
        AffineAdapter ad(d);
        in.read(reinterpret_cast<char*>(ad.A.data.data()), ad.A.data.size() * sizeof(float));
        in.read(reinterpret_cast<char*>(ad.b.data()), ad.b.size() * sizeof(float));
        return ad;
    }
};

struct AutoNoisyStats {
    double est_noise_rate = 0.0;
    size_t retained_samples = 0;
    size_t self_relabeled = 0;
};

// ---------------------------------------------------------------------------
// Autonomous Noisy-Label Self-Correction (NO clean labels required!)
// 1. 4-fold OOF heavily regularized linear probe -> non-memorized noise rate
// 2. Dual-Head regularized residual warm-up (anti-memorization)
// 3. Co-Teaching progressive small-loss cross-selection
// ---------------------------------------------------------------------------
inline std::pair<SkillEnsemble, AutoNoisyStats> train_autonomous_noisy(
    const MatF& x,
    const std::vector<int64_t>& y,
    size_t out_dim = 2,
    uint64_t seed = 12301ULL,
    int warmup_steps = 45,
    int coteach_steps = 55,
    double max_forget_rate = 0.32
) {
    const size_t n = x.rows, d = x.cols;
    Rng prng(seed + 11ULL);
    auto perm = prng.randperm(n);

    // 4-fold OOF regularized linear probe
    MatF oof_probs(n, out_dim, 0.0f);
    for (size_t f = 0; f < 4; ++f) {
        std::vector<size_t> tr_i, va_i;
        for (size_t i = 0; i < n; ++i) {
            if (i % 4 == f) va_i.push_back(perm[i]);
            else tr_i.push_back(perm[i]);
        }
        MatF xt = x.select_rows(tr_i), xv = x.select_rows(va_i);
        std::vector<int64_t> yt(tr_i.size());
        for (size_t i = 0; i < tr_i.size(); ++i) yt[i] = y[tr_i[i]];
        Rng lrng(seed + 100 + f);
        LinearF lp(d, out_dim, lrng);
        MatF logits, dlo;
        for (int t = 1; t <= 70; ++t) {
            lp.zero_grad();
            lp.forward(xt, logits);
            cross_entropy_loss_grad(logits, yt, dlo, 0.06f, nullptr);
            lp.backward(xt, dlo, nullptr);
            float bc1 = 1.0f - std::pow(0.9f, static_cast<float>(t));
            float bc2 = 1.0f - std::pow(0.999f, static_cast<float>(t));
            lp.adamw_step(0.04f, 2.0f, 0.9f, 0.999f, 1e-8f, bc1, bc2);
        }
        MatF vlogits;
        lp.forward(xv, vlogits);
        MatF vp = softmax_rows(vlogits);
        for (size_t i = 0; i < va_i.size(); ++i) {
            std::memcpy(oof_probs.row(va_i[i]), vp.row(i), out_dim * sizeof(float));
        }
    }

    size_t raw_disagree = 0;
    for (size_t i = 0; i < n; ++i) {
        size_t pred = 0;
        float conf = oof_probs(i, 0);
        for (size_t c = 1; c < out_dim; ++c) {
            if (oof_probs(i, c) > conf) { conf = oof_probs(i, c); pred = c; }
        }
        if (static_cast<int64_t>(pred) != y[i] && conf >= 0.56f) ++raw_disagree;
    }
    double est_noise = std::min(max_forget_rate, std::max(0.0, (static_cast<double>(raw_disagree) / static_cast<double>(n)) * 1.15));

    // Dual-head regularized residual warm-up
    ConceptSkillNet ma(d, 64, 32, out_dim, 0.35f, true, seed);
    ConceptSkillNet mb(d, 64, 32, out_dim, 0.35f, true, seed + 7919ULL);
    Rng ra(seed + 17ULL), rb(seed + 37ULL);
    MatF dlo;
    for (int t = 0; t < warmup_steps; ++t) {
        ma.zero_grad();
        ma.forward_train(x, true, &ra);
        cross_entropy_loss_grad(ma.out, y, dlo, 0.08f, nullptr);
        ma.backward_train(x, dlo, true);
        ma.adamw_step(0.022f, 1.8f, 1.6f, 2.0f);

        mb.zero_grad();
        mb.forward_train(x, true, &rb);
        cross_entropy_loss_grad(mb.out, y, dlo, 0.08f, nullptr);
        mb.backward_train(x, dlo, true);
        mb.adamw_step(0.022f, 1.8f, 1.6f, 2.0f);
    }

    // Co-Teaching small-loss cross-selection
    const double keep_base = std::max(0.65, 1.0 - est_noise * 0.75);
    size_t keep_k = n;
    std::vector<float> la, lb;
    std::vector<size_t> order_a(n), order_b(n);
    for (int step = 0; step < coteach_steps; ++step) {
        double frac = static_cast<double>(step + 1) / static_cast<double>(coteach_steps);
        double keep_frac = 1.0 - (1.0 - keep_base) * std::min(1.0, frac * 1.2);
        keep_k = std::max<size_t>(32, static_cast<size_t>(std::llround(static_cast<double>(n) * keep_frac)));

        ma.forward_train(x, true, &ra);
        cross_entropy_loss_grad(ma.out, y, dlo, 0.0f, &la);
        mb.forward_train(x, true, &rb);
        cross_entropy_loss_grad(mb.out, y, dlo, 0.0f, &lb);

        std::iota(order_a.begin(), order_a.end(), 0);
        std::iota(order_b.begin(), order_b.end(), 0);
        std::nth_element(order_a.begin(), order_a.begin() + keep_k, order_a.end(), [&](size_t a, size_t b) { return lb[a] < lb[b]; });
        std::nth_element(order_b.begin(), order_b.begin() + keep_k, order_b.end(), [&](size_t a, size_t b) { return la[a] < la[b]; });

        std::vector<size_t> ia(order_a.begin(), order_a.begin() + keep_k);
        std::vector<size_t> ib(order_b.begin(), order_b.begin() + keep_k);
        std::vector<int64_t> ya(keep_k), yb(keep_k);
        for (size_t i = 0; i < keep_k; ++i) { ya[i] = y[ia[i]]; yb[i] = y[ib[i]]; }
        MatF xa = x.select_rows(ia), xb = x.select_rows(ib);

        ma.zero_grad();
        ma.forward_train(xa, true, &ra);
        cross_entropy_loss_grad(ma.out, ya, dlo, 0.08f, nullptr);
        ma.backward_train(xa, dlo, true);
        ma.adamw_step(0.022f, 1.8f, 1.6f, 2.0f);

        mb.zero_grad();
        mb.forward_train(xb, true, &rb);
        cross_entropy_loss_grad(mb.out, yb, dlo, 0.08f, nullptr);
        mb.backward_train(xb, dlo, true);
        mb.adamw_step(0.022f, 1.8f, 1.6f, 2.0f);
    }

    ma.dropout_p = 0.0f;
    mb.dropout_p = 0.0f;
    SkillEnsemble ens;
    ens.members.push_back(std::move(ma));
    ens.members.push_back(std::move(mb));

    MatF pa = softmax_rows(ens.members[0].forward_infer(x));
    MatF pb = softmax_rows(ens.members[1].forward_infer(x));
    size_t n_flip = 0;
    for (size_t i = 0; i < n; ++i) {
        size_t pred = 0;
        float conf = 0.5f * (pa(i, 0) + pb(i, 0));
        for (size_t c = 1; c < out_dim; ++c) {
            float p = 0.5f * (pa(i, c) + pb(i, c));
            if (p > conf) { conf = p; pred = c; }
        }
        if (static_cast<int64_t>(pred) != y[i] && conf >= 0.70f) ++n_flip;
    }
    return {std::move(ens), {est_noise, keep_k, n_flip}};
}

// ---------------------------------------------------------------------------
// Active 3D Subspace Estimation & Exact Orthogonal Procrustes Alignment
// ---------------------------------------------------------------------------
inline MatD estimate_active_subspace(const SkillEnsemble& model, const MatF& x, const std::vector<int64_t>& y, size_t rank = 3) {
    const size_t n = x.rows, d = x.cols;
    MatF grads = model.input_grad_margin(x);

    std::vector<double> lin_dir(d, 0.0), g_mean(d, 0.0);
    MatD c_pos(d, d, 0.0), c_neg(d, d, 0.0);
    size_t n_pos = 0, n_neg = 0;

    for (size_t i = 0; i < n; ++i) {
        double ys = (y[i] == 1) ? 1.0 : -1.0;
        const float* xr = x.row(i);
        const float* gr = grads.row(i);
        for (size_t j = 0; j < d; ++j) {
            lin_dir[j] += static_cast<double>(xr[j]) * ys;
            g_mean[j] += static_cast<double>(gr[j]);
        }
        if (y[i] == 1) {
            ++n_pos;
            for (size_t a = 0; a < d; ++a) for (size_t b = 0; b < d; ++b) c_pos(a, b) += static_cast<double>(xr[a]) * xr[b];
        } else {
            ++n_neg;
            for (size_t a = 0; a < d; ++a) for (size_t b = 0; b < d; ++b) c_neg(a, b) += static_cast<double>(xr[a]) * xr[b];
        }
    }
    double inv_n = 1.0 / std::max<size_t>(1, n);
    for (double& v : g_mean) v *= inv_n;

    MatD diff_c(d, d, 0.0);
    MatD top_q(d, rank, 0.0);
    if (n_pos > 8 && n_neg > 8) {
        for (size_t a = 0; a < d; ++a) {
            for (size_t b = 0; b < d; ++b) {
                diff_c(a, b) = c_pos(a, b) / static_cast<double>(n_pos) - c_neg(a, b) / static_cast<double>(n_neg);
            }
        }
        auto [evals, evecs] = eigh_sym(diff_c);
        std::vector<size_t> order(d);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return std::abs(evals[a]) > std::abs(evals[b]); });
        for (size_t r = 0; r < rank; ++r) {
            for (size_t i = 0; i < d; ++i) top_q(i, r) = evecs(i, order[r]);
        }
    } else {
        for (size_t r = 0; r < rank; ++r) top_q(r, r) = 1.0;
    }

    MatD mat(d, 2 + rank, 0.0);
    for (size_t i = 0; i < d; ++i) {
        mat(i, 0) = lin_dir[i];
        mat(i, 1) = g_mean[i];
        for (size_t r = 0; r < rank; ++r) mat(i, 2 + r) = top_q(i, r);
    }
    auto svd = svd_thin(mat);
    MatD basis(d, rank, 0.0);
    for (size_t i = 0; i < d; ++i) {
        for (size_t r = 0; r < rank; ++r) basis(i, r) = svd.U(i, r);
    }
    return basis;
}

// Compute d(CE(old_model(z), w))/dz analytically
inline MatF ensemble_input_grad_ce(const SkillEnsemble& ens, const MatF& z, const std::vector<int64_t>& w) {
    MatF lo = ens.forward(z);
    MatF dlo;
    cross_entropy_loss_grad(lo, w, dlo, 0.0f, nullptr);
    const float inv_m = 1.0f / static_cast<float>(ens.members.size());
    for (float& v : dlo.data) v *= inv_m;

    MatF dz_total(z.rows, z.cols, 0.0f);
    for (const auto& m : ens.members) {
        MatF tz1, ta1, tz2, ta2, g_a2, g_z2, g_a1, g_z1, g_z;
        m.fc1.forward(z, tz1);
        silu_fwd(tz1, ta1);
        m.fc2.forward(ta1, tz2);
        silu_fwd(tz2, ta2);
        gemm_nn_f(dlo, m.fc3.w, g_a2, false);
        silu_bwd(tz2, g_a2, g_z2);
        gemm_nn_f(g_z2, m.fc2.w, g_a1, false);
        silu_bwd(tz1, g_a1, g_z1);
        gemm_nn_f(g_z1, m.fc1.w, g_z, false);
        if (m.use_linear_skip) gemm_nn_f(dlo, m.skip.w, g_z, true);
        for (size_t i = 0; i < dz_total.data.size(); ++i) dz_total.data[i] += g_z.data[i];
    }
    return dz_total;
}

inline std::pair<AffineAdapter, float> fit_procrustes_adapter(
    const SkillEnsemble& old_model,
    const MatF& v,
    const std::vector<int64_t>& w,
    int steps = 75,
    float lr = 0.035f,
    float orth_weight = 0.08f,
    float shift_weight = 0.04f
) {
    const size_t d = v.cols;
    AffineAdapter ad(d);

    // Probe fast local net to extract active subspace
    ConceptSkillNet probe(d, 48, 24, 2, 0.0f, true, 12345ULL);
    fit_clean_net(probe, v, &w, nullptr, false, 32, 0.01f, 0.03f, 0.0f, 12345ULL);
    SkillEnsemble p_ens;
    p_ens.members.push_back(std::move(probe));
    MatD b_new = estimate_active_subspace(p_ens, v, w, 3);

    // Reference Gaussian batch to probe old_model's canonical subspace
    Rng grng(12345ULL);
    MatF x_ref(512, d);
    for (float& val : x_ref.data) val = static_cast<float>(grng.normal01());
    auto y_old = old_model.predict_cls(x_ref);
    MatD b_old = estimate_active_subspace(old_model, x_ref, y_old, 3);

    // Precompute projections P_comp = (I - P_new)(I - P_old)
    MatD p_new = matmul_nt_d(b_new, b_new);
    MatD p_old = matmul_nt_d(b_old, b_old);
    MatD I_new(d, d), I_old(d, d);
    for (size_t i = 0; i < d; ++i) {
        for (size_t j = 0; j < d; ++j) {
            I_new(i, j) = (i == j ? 1.0 : 0.0) - p_new(i, j);
            I_old(i, j) = (i == j ? 1.0 : 0.0) - p_old(i, j);
        }
    }
    MatD p_comp = matmul_nn_d(I_new, I_old);

    MatF best_A = MatF::eye(d);
    float best_sc = eval_acc(old_model, v, w);
    for (int mask = 0; mask < 8; ++mask) {
        MatD b_ns(d, 3);
        for (size_t r = 0; r < 3; ++r) {
            double sgn = ((mask >> r) & 1) ? -1.0 : 1.0;
            for (size_t i = 0; i < d; ++i) b_ns(i, r) = b_new(i, r) * sgn;
        }
        MatD m_core = matmul_nt_d(b_ns, b_old);
        for (size_t i = 0; i < d * d; ++i) m_core.data[i] += p_comp.data[i];
        auto svd = svd_thin(m_core);
        MatD Q = matmul_nt_d(svd.U, svd.V);
        MatF Qf = to_float(Q);
        MatF vx;
        gemm_nn_f(v, Qf, vx, false);
        float sc = eval_acc(old_model, vx, w);
        if (sc > best_sc) {
            best_sc = sc;
            best_A = std::move(Qf);
        }
    }
    ad.A = std::move(best_A);

    // Orthogonally regularized Adam refinement of (A, b)
    MatF mA(d, d, 0.0f), vA(d, d, 0.0f);
    std::vector<float> mb(d, 0.0f), vb(d, 0.0f);
    for (int t = 1; t <= steps; ++t) {
        MatF z = ad.apply(v);
        MatF dz = ensemble_input_grad_ce(old_model, z, w);
        MatF gA;
        gemm_tn_f(v, dz, gA, false);
        std::vector<float> gb(d, 0.0f);
        for (size_t i = 0; i < dz.rows; ++i) for (size_t j = 0; j < d; ++j) gb[j] += dz(i, j);

        // Orthogonality penalty grad: d/dA [orth_weight * ||A^T A - I||_F^2] = 4 * orth_weight * A (A^T A - I)
        MatF AtA;
        gemm_tn_f(ad.A, ad.A, AtA, false);
        for (size_t i = 0; i < d; ++i) AtA(i, i) -= 1.0f;
        MatF g_orth;
        gemm_nn_f(ad.A, AtA, g_orth, false);
        for (size_t i = 0; i < d * d; ++i) gA.data[i] += 4.0f * orth_weight * g_orth.data[i];
        for (size_t i = 0; i < d; ++i) gb[i] += 2.0f * shift_weight * ad.b[i];

        float bc1 = 1.0f - std::pow(0.9f, static_cast<float>(t));
        float bc2 = 1.0f - std::pow(0.999f, static_cast<float>(t));
        for (size_t i = 0; i < d * d; ++i) {
            float g = gA.data[i];
            mA.data[i] = 0.9f * mA.data[i] + 0.1f * g;
            vA.data[i] = 0.999f * vA.data[i] + 0.001f * g * g;
            ad.A.data[i] -= lr * (mA.data[i] / bc1) / (std::sqrt(vA.data[i] / bc2) + 1e-8f);
        }
        for (size_t i = 0; i < d; ++i) {
            float g = gb[i];
            mb[i] = 0.9f * mb[i] + 0.1f * g;
            vb[i] = 0.999f * vb[i] + 0.001f * g * g;
            ad.b[i] -= lr * (mb[i] / bc1) / (std::sqrt(vb[i] / bc2) + 1e-8f);
        }
    }
    float val_acc = eval_acc(old_model, ad.apply(v), w);
    return {std::move(ad), val_acc};
}

struct TransferResult {
    bool matched = false;
    int64_t head_idx = -1;
    AffineAdapter adapter;
    double shared_audit = 0.0;
    double agreement = 0.0;
    std::string mode = "none";
};

inline TransferResult find_transferable_skill(
    const std::vector<SkillEnsemble>& heads,
    const std::vector<std::string>& head_task_types,
    const MatF& v,
    const std::vector<int64_t>& w,
    const MatF& a,
    const std::vector<int64_t>& b,
    const SkillEnsemble& local_model,
    double local_audit,
    const std::string& task_type = "binary",
    double min_shared_audit = 0.88,
    double min_agreement = 0.88,
    double max_gap = 0.025
) {
    TransferResult res;
    if (task_type != "binary" || heads.empty()) return res;
    std::vector<size_t> bin_idx;
    for (size_t i = 0; i < head_task_types.size(); ++i) if (head_task_types[i] == "binary") bin_idx.push_back(i);
    if (bin_idx.empty()) return res;

    std::vector<std::pair<size_t, float>> raw_scores;
    for (size_t idx : bin_idx) raw_scores.push_back({idx, eval_acc(heads[idx], v, w)});
    auto best_it = std::max_element(raw_scores.begin(), raw_scores.end(), [](const auto& x, const auto& y) { return x.second < y.second; });
    size_t best_i = best_it->first;
    float best_raw = best_it->second;

    AffineAdapter best_ad(v.cols);
    float best_val = 0.0f;
    int64_t best_idx = -1;
    std::string best_mode = "none";

    if (best_raw >= 0.78f) {
        std::vector<float> shift(v.cols, 0.0f), ms(v.cols, 0.0f), vs(v.cols, 0.0f);
        for (int t = 1; t <= 28; ++t) {
            MatF vs_mat = v;
            for (size_t i = 0; i < v.rows; ++i) for (size_t j = 0; j < v.cols; ++j) vs_mat(i, j) += shift[j];
            MatF dz = ensemble_input_grad_ce(heads[best_i], vs_mat, w);
            std::vector<float> gs(v.cols, 0.0f);
            for (size_t i = 0; i < dz.rows; ++i) for (size_t j = 0; j < v.cols; ++j) gs[j] += dz(i, j);
            for (size_t j = 0; j < v.cols; ++j) gs[j] += 0.1f * shift[j];
            float bc1 = 1.0f - std::pow(0.9f, static_cast<float>(t));
            float bc2 = 1.0f - std::pow(0.999f, static_cast<float>(t));
            for (size_t j = 0; j < v.cols; ++j) {
                ms[j] = 0.9f * ms[j] + 0.1f * gs[j];
                vs[j] = 0.999f * vs[j] + 0.001f * gs[j] * gs[j];
                shift[j] -= 0.035f * (ms[j] / bc1) / (std::sqrt(vs[j] / bc2) + 1e-8f);
            }
        }
        AffineAdapter ad(v.cols);
        ad.b = shift;
        float sc = eval_acc(heads[best_i], ad.apply(v), w);
        if (sc < best_raw) { std::fill(ad.b.begin(), ad.b.end(), 0.0f); sc = best_raw; }
        best_ad = std::move(ad);
        best_idx = static_cast<int64_t>(best_i);
        best_val = sc;
        best_mode = "translation";
    }

    if (best_val < 0.91f) {
        std::vector<size_t> cands = bin_idx;
        if (cands.size() > 8) {
            std::sort(raw_scores.begin(), raw_scores.end(), [](const auto& x, const auto& y) { return x.second > y.second; });
            cands.clear();
            for (size_t k = 0; k < 4; ++k) cands.push_back(raw_scores[k].first);
        }
        for (size_t ci : cands) {
            auto [ad_r, val_sc] = fit_procrustes_adapter(heads[ci], v, w, 75, 0.035f, 0.08f, 0.04f);
            if (val_sc > best_val) {
                best_val = val_sc;
                best_ad = std::move(ad_r);
                best_idx = static_cast<int64_t>(ci);
                best_mode = "procrustes_rotation";
            }
        }
    }

    if (best_idx < 0) return res;
    MatF za = best_ad.apply(a);
    auto old_p = heads[static_cast<size_t>(best_idx)].predict_cls(za);
    auto loc_p = local_model.predict_cls(a);
    double sh_aud = accuracy_cls(old_p, b);
    double agree = accuracy_cls(old_p, loc_p);
    bool matched = (sh_aud >= min_shared_audit && agree >= min_agreement && (local_audit - sh_aud) <= max_gap);
    res.matched = matched;
    res.head_idx = best_idx;
    if (matched) res.adapter = std::move(best_ad);
    res.shared_audit = sh_aud;
    res.agreement = agree;
    res.mode = best_mode;
    return res;
}

struct LearnPipelineResult {
    SkillEnsemble draft;
    SkillEnsemble selected;
    double draft_audit = 0.0;
    double corrected_audit = 0.0;
    bool accepted = false;
    bool trigger = false;
    AutoNoisyStats auto_stats;
};

inline LearnPipelineResult learn_verified_and_correct(
    const MatF& x_noisy,
    const std::vector<int64_t>* y_noisy_cls,
    const MatF* y_noisy_reg,
    const MatF* v,
    const std::vector<int64_t>* w_cls,
    const MatF* w_reg,
    const MatF* a,
    const std::vector<int64_t>* b_cls,
    const MatF* b_reg,
    const std::string& task_type,
    size_t out_dim,
    uint64_t seed
) {
    LearnPipelineResult out;
    if (task_type == "regression") {
        ConceptSkillNet net(x_noisy.cols, 96, 48, out_dim, 0.0f, true, seed);
        fit_clean_net(net, x_noisy, nullptr, y_noisy_reg, true, 140, 0.008f, 0.01f, 0.0f, seed);
        if (v && w_reg) fit_clean_net(net, *v, nullptr, w_reg, true, 100, 0.005f, 0.01f, 0.0f, seed + 19);
        SkillEnsemble ens;
        ens.members.push_back(std::move(net));
        double mse = (a && b_reg) ? eval_mse(ens, *a, *b_reg) : 0.0;
        out.draft = ens;
        out.selected = std::move(ens);
        out.draft_audit = -mse;
        out.corrected_audit = -mse;
        out.accepted = true;
        return out;
    }

    if (task_type == "multiclass") {
        ConceptSkillNet net(x_noisy.cols, 112, 56, out_dim, 0.0f, true, seed);
        fit_clean_net(net, x_noisy, y_noisy_cls, nullptr, false, 200, 0.006f, 0.015f, 0.0f, seed);
        SkillEnsemble draft;
        draft.members.push_back(std::move(net));
        double da = (a && b_cls) ? eval_acc(draft, *a, *b_cls) : 0.0;
        SkillEnsemble best = draft;
        double ca = da;
        if (v && w_cls && a && b_cls && eval_acc(draft, *v, *w_cls) < 0.96f) {
            SkillEnsemble cand = draft;
            fit_clean_net(cand.members[0], *v, w_cls, nullptr, false, 140, 0.005f, 0.015f, 0.0f, seed + 29);
            ca = eval_acc(cand, *a, *b_cls);
            if (ca > da + 0.005) {
                best = std::move(cand);
                out.accepted = true;
            }
        }
        out.draft = std::move(draft);
        out.selected = std::move(best);
        out.draft_audit = da;
        out.corrected_audit = ca;
        out.trigger = (v != nullptr);
        return out;
    }

    auto [draft_ens, ast] = train_autonomous_noisy(x_noisy, *y_noisy_cls, 2, seed);
    out.auto_stats = ast;
    if (!v || !w_cls || !a || !b_cls) {
        out.draft = draft_ens;
        out.selected = std::move(draft_ens);
        return out;
    }
    double da = eval_acc(draft_ens, *a, *b_cls);
    bool trig = eval_acc(draft_ens, *v, *w_cls) < 0.98f;
    out.draft_audit = da;
    out.corrected_audit = da;
    out.trigger = trig;
    SkillEnsemble best = draft_ens;

    if (trig) {
        SkillEnsemble cand_ft = draft_ens;
        for (size_t k = 0; k < cand_ft.members.size(); ++k) {
            fit_clean_net(cand_ft.members[k], *v, w_cls, nullptr, false, 80, 0.0045f, 0.015f, 0.0f, seed + 50 + k);
        }
        double ft_a = eval_acc(cand_ft, *a, *b_cls);

        ConceptSkillNet f1(v->cols, 96, 48, 2, 0.0f, true, seed + 101);
        ConceptSkillNet f2(v->cols, 96, 48, 2, 0.0f, true, seed + 202);
        fit_clean_net(f1, *v, w_cls, nullptr, false, 96, 0.0055f, 0.015f, 0.0f, seed + 101);
        fit_clean_net(f2, *v, w_cls, nullptr, false, 96, 0.0055f, 0.015f, 0.0f, seed + 202);
        SkillEnsemble cand_fr;
        cand_fr.members.push_back(std::move(f1));
        cand_fr.members.push_back(std::move(f2));
        double fr_a = eval_acc(cand_fr, *a, *b_cls);

        SkillEnsemble cand_combo;
        for (const auto& m : cand_ft.members) cand_combo.members.push_back(m);
        for (const auto& m : cand_fr.members) cand_combo.members.push_back(m);
        double co_a = eval_acc(cand_combo, *a, *b_cls);

        double top_a = ft_a;
        SkillEnsemble* top_p = &cand_ft;
        if (fr_a > top_a) { top_a = fr_a; top_p = &cand_fr; }
        if (co_a > top_a) { top_a = co_a; top_p = &cand_combo; }
        if (top_a > da + 0.005) {
            best = std::move(*top_p);
            out.corrected_audit = top_a;
            out.accepted = true;
        }
    }
    out.draft = std::move(draft_ens);
    out.selected = std::move(best);
    return out;
}

}  // namespace x12

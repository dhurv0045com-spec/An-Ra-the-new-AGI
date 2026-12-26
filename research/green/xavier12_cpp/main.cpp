#include "agent.hpp"
#include "seq_model.hpp"

#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static const char* simd_name() {
#if defined(__AVX2__) && defined(__FMA__)
    return "AVX2+FMA";
#elif defined(__AVX2__)
    return "AVX2";
#else
    return "Scalar";
#endif
}

static int run_selftest() {
    using namespace x12;
    Rng rng(42ULL);

    // 1. AVX2 GEMM vs naive scalar
    MatF A(37, 29), B(29, 43);
    for (float& v : A.data) v = static_cast<float>(rng.normal01());
    for (float& v : B.data) v = static_cast<float>(rng.normal01());
    MatF C_simd;
    gemm_nn_f(A, B, C_simd, false);
    double gemm_err = 0.0;
    for (size_t i = 0; i < A.rows; ++i) {
        for (size_t j = 0; j < B.cols; ++j) {
            double s = 0.0;
            for (size_t k = 0; k < A.cols; ++k) s += static_cast<double>(A(i, k)) * B(k, j);
            gemm_err = std::max(gemm_err, std::abs(s - static_cast<double>(C_simd(i, j))));
        }
    }

    // 2. QR orthonormality
    MatD M(24, 16);
    for (double& v : M.data) v = rng.normal01();
    auto [Q, R] = qr_reduced(M);
    MatD QtQ = matmul_tn_d(Q, Q);
    double qr_err = 0.0;
    for (size_t i = 0; i < QtQ.rows; ++i) {
        for (size_t j = 0; j < QtQ.cols; ++j) qr_err = std::max(qr_err, std::abs(QtQ(i, j) - (i == j ? 1.0 : 0.0)));
    }

    // 3. Symmetric eigh
    MatD S = matmul_tn_d(M, M);
    auto [evals, evecs] = eigh_sym(S);
    MatD SV = matmul_nn_d(S, evecs);
    double eigh_err = 0.0;
    for (size_t i = 0; i < SV.rows; ++i) {
        for (size_t j = 0; j < SV.cols; ++j) eigh_err = std::max(eigh_err, std::abs(SV(i, j) - evals[j] * evecs(i, j)));
    }
    double eigh_rel = eigh_err / std::max(1.0, std::abs(evals.back()));

    // 4. Thin SVD
    auto svd = svd_thin(M);
    double svd_err = 0.0;
    for (size_t i = 0; i < M.rows; ++i) {
        for (size_t j = 0; j < M.cols; ++j) {
            double rec = 0.0;
            for (size_t k = 0; k < svd.S.size(); ++k) rec += svd.U(i, k) * svd.S[k] * svd.V(j, k);
            svd_err = std::max(svd_err, std::abs(rec - M(i, j)));
        }
    }

    // 5. Cholesky inverse
    auto ch = cholesky_inv_logdet(S);
    MatD prod = matmul_nn_d(S, ch.inv);
    double chol_err = 0.0;
    for (size_t i = 0; i < prod.rows; ++i) {
        for (size_t j = 0; j < prod.cols; ++j) chol_err = std::max(chol_err, std::abs(prod(i, j) - (i == j ? 1.0 : 0.0)));
    }

    // 6. SFPE + NullspaceGNP exact float64 zero-forgetting
    UnifiedContinualTrunkD trunk(16, 32, 12101ULL);
    MatD B_mat(16, 16);
    for (double& v : B_mat.data) v = rng.normal01();
    auto [Q16, _r16] = qr_reduced(B_mat);
    MatD x0(128, 16, 0.0), x1(128, 16, 0.0);
    std::vector<int64_t> y0(128), y1(128);
    for (size_t i = 0; i < 128; ++i) {
        double c0[8], c1[8];
        for (size_t k = 0; k < 8; ++k) { c0[k] = rng.normal01(); c1[k] = rng.normal01(); }
        for (size_t j = 0; j < 16; ++j) {
            double s0 = 0.0, s1 = 0.0;
            for (size_t k = 0; k < 8; ++k) { s0 += c0[k] * Q16(j, k); s1 += c1[k] * Q16(j, 8 + k); }
            x0(i, j) = s0;
            x1(i, j) = s1;
        }
        y0[i] = (c0[0] > 0.0) ? 1 : 0;
        y1[i] = (c1[0] > 0.0) ? 1 : 0;
    }
    trunk.add_and_train_skill(x0, y0, 2, 40, 0.008);
    MatD out_b = trunk.forward_skill(x0, 0);
    trunk.expand_sfpe(16);
    MatD out_sfpe = trunk.forward_skill(x0, 0);
    double sfpe_drift = 0.0;
    for (size_t i = 0; i < out_b.data.size(); ++i) sfpe_drift = std::max(sfpe_drift, std::abs(out_sfpe.data[i] - out_b.data[i]));
    trunk.add_and_train_skill(x1, y1, 2, 40, 0.008);
    MatD out_gnp = trunk.forward_skill(x0, 0);
    double gnp_drift = 0.0;
    for (size_t i = 0; i < out_b.data.size(); ++i) gnp_drift = std::max(gnp_drift, std::abs(out_gnp.data[i] - out_b.data[i]));

    // 7. FastDeltaKV exact tombstone erasure
    FastDeltaKVBankD kv(16, 16);
    std::vector<double> k0(16), k1(16), v0(16), v1(16);
    for (size_t i = 0; i < 16; ++i) { k0[i] = Q16(i, 0); k1[i] = Q16(i, 1); v0[i] = rng.normal01(); v1[i] = rng.normal01(); }
    kv.write(k0, v0);
    kv.write(k1, v1);
    double er_res = kv.erase(k0);
    auto q1_after = kv.query(k1);
    double un_err = 0.0;
    for (size_t i = 0; i < 16; ++i) un_err += std::pow(q1_after[i] - v1[i], 2);
    un_err = std::sqrt(un_err);

    bool ok = (gemm_err < 1e-4) && (qr_err < 1e-12) && (eigh_rel < 1e-12) && (svd_err < 1e-11)
        && ch.ok && (chol_err < 1e-10) && (sfpe_drift == 0.0) && (gnp_drift < 1e-12)
        && (er_res < 1e-13) && (un_err < 1e-13);

    std::cout << std::scientific << std::setprecision(3)
              << "Xavier12 C++20 Selftest [" << simd_name() << "]\n"
              << "  gemm_err=" << gemm_err
              << " qr_err=" << qr_err
              << " eigh_rel=" << eigh_rel
              << " svd_err=" << svd_err
              << " chol_err=" << chol_err << "\n"
              << "  sfpe_drift=" << sfpe_drift
              << " gnp_drift=" << gnp_drift
              << " kv_erase=" << er_res
              << " kv_unrelated=" << un_err << "\n"
              << "  status=" << (ok ? "PASS" : "FAIL") << "\n";
    return ok ? 0 : 1;
}

static int run_bench(const std::string& ds_path, const std::string& out_path) {
    using namespace x12;
    auto ds = load_x12bin(ds_path);
    auto t_total = Clock::now();

    // q1: Zero-forgetting trunk (exact float64 SFPE + NullspaceGNP)
    auto t0 = Clock::now();
    UnifiedContinualTrunkD trunk(16, 32, 12101ULL);
    const MatD& q1_x0 = ds.get_d("q1_x0");
    const auto& q1_y0 = ds.get_i("q1_y0");
    const MatD& q1_x1 = ds.get_d("q1_x1");
    const auto& q1_y1 = ds.get_i("q1_y1");
    trunk.add_and_train_skill(q1_x0, q1_y0, 2, 50, 0.008);
    MatD q1_b = trunk.forward_skill(q1_x0, 0);
    size_t q1_w = trunk.expand_sfpe(16);
    MatD q1_sfpe = trunk.forward_skill(q1_x0, 0);
    double q1_sfpe_drift = 0.0;
    for (size_t i = 0; i < q1_b.data.size(); ++i) q1_sfpe_drift = std::max(q1_sfpe_drift, std::abs(q1_sfpe.data[i] - q1_b.data[i]));
    trunk.add_and_train_skill(q1_x1, q1_y1, 2, 50, 0.008);
    MatD q1_gnp = trunk.forward_skill(q1_x0, 0);
    double q1_gnp_drift = 0.0;
    for (size_t i = 0; i < q1_b.data.size(); ++i) q1_gnp_drift = std::max(q1_gnp_drift, std::abs(q1_gnp.data[i] - q1_b.data[i]));
    double q1_ms = ms_since(t0);

    // q2: Autonomous 30% label-noise + O(16) rotated Procrustes skill transfer
    t0 = Clock::now();
    const MatF& q2_ctr0 = ds.get_f("q2_center0");
    auto center_sub = [&](const MatF& x, const MatF& c) {
        MatF o = x;
        for (size_t i = 0; i < o.rows; ++i) for (size_t j = 0; j < o.cols; ++j) o(i, j) -= c(0, j);
        return o;
    };
    auto [auto_ens, auto_st] = train_autonomous_noisy(center_sub(ds.get_f("q2_auto_xtr"), q2_ctr0), ds.get_i("q2_auto_ytr"), 2, 12202ULL);
    double q2_auto_acc = eval_acc(auto_ens, center_sub(ds.get_f("q2_auto_xte"), q2_ctr0), ds.get_i("q2_auto_yte"));

    Xavier12Cpp a2(16);
    auto c0s = a2.discover(ds.get_f("q2_c0_raw"));
    a2.learn_concept(c0s[0], ds.get_f("q2_c0_tr_x"), &ds.get_i("q2_c0_tr_y"), nullptr,
                     &ds.get_f("q2_c0_v_x"), &ds.get_i("q2_c0_v_y"), nullptr,
                     &ds.get_f("q2_c0_a_x"), &ds.get_i("q2_c0_a_y"), nullptr, "binary", 2, 12201ULL, true);
    auto c1s = a2.discover(ds.get_f("q2_c1_raw"));
    auto r2_rep = a2.learn_concept(c1s[0], ds.get_f("q2_c1_tr_x"), &ds.get_i("q2_c1_tr_y"), nullptr,
                                   &ds.get_f("q2_c1_v_x"), &ds.get_i("q2_c1_v_y"), nullptr,
                                   &ds.get_f("q2_c1_a_x"), &ds.get_i("q2_c1_a_y"), nullptr, "binary", 2, 12201ULL, true);
    double q2_rot_acc = accuracy_cls(a2.predict(ds.get_f("q2_c1_te_x")), ds.get_i("q2_c1_te_y"));
    double q2_ms = ms_since(t0);

    // q3: 12-skill unbounded continual learning + exact retention + OOD
    t0 = Clock::now();
    Xavier12Cpp a3(16);
    std::vector<std::pair<MatF, std::vector<int64_t>>> ret;
    size_t ret_ok = 0, ret_tot = 0, q3_hits = 0, q3_n = 0;
    for (int cid = 0; cid < 12; ++cid) {
        std::string p = "q3_c" + std::to_string(cid) + "_";
        auto f = a3.discover(ds.get_f(p + "raw"));
        a3.learn_concept(f[0], ds.get_f(p + "tr_x"), &ds.get_i(p + "tr_y"), nullptr,
                         &ds.get_f(p + "v_x"), &ds.get_i(p + "v_y"), nullptr,
                         &ds.get_f(p + "a_x"), &ds.get_i(p + "a_y"), nullptr,
                         "binary", 2, 12301ULL + static_cast<uint64_t>(cid) * 7ULL, false);
        const MatF& xte = ds.get_f(p + "te_x");
        const auto& yte = ds.get_i(p + "te_y");
        auto pred = a3.predict(xte);
        for (size_t i = 0; i < pred.size(); ++i) if (pred[i] == yte[i]) ++q3_hits;
        q3_n += pred.size();
        for (const auto& [ox, oy] : ret) {
            auto now = a3.predict(ox);
            for (size_t i = 0; i < oy.size(); ++i) if (now[i] == oy[i]) ++ret_ok;
            ret_tot += oy.size();
        }
        ret.push_back({xte, std::move(pred)});
    }
    auto ood_p = a3.predict(ds.get_f("q3_ood"));
    size_t q3_ood_fp = 0;
    for (int64_t v : ood_p) if (v >= 0) ++q3_ood_fp;
    double q3_ms = ms_since(t0);

    // q4: Nested sub-concept discovery + non-stationary rule revision
    t0 = Clock::now();
    Xavier12Cpp a4(16);
    auto q4_c0 = a4.discover(ds.get_f("q4_c0_raw"))[0];
    auto q4_c1 = a4.discover(ds.get_f("q4_c1_raw"))[0];
    a4.learn_concept(q4_c0, ds.get_f("q4_c0_tr_x"), &ds.get_i("q4_c0_tr_y"), nullptr,
                     &ds.get_f("q4_c0_v_x"), &ds.get_i("q4_c0_v_y"), nullptr,
                     &ds.get_f("q4_c0_a_x"), &ds.get_i("q4_c0_a_y"), nullptr, "binary", 2, 12401ULL, true);
    a4.learn_concept(q4_c1, ds.get_f("q4_c1_tr_x"), &ds.get_i("q4_c1_tr_y"), nullptr,
                     &ds.get_f("q4_c1_v_x"), &ds.get_i("q4_c1_v_y"), nullptr,
                     &ds.get_f("q4_c1_a_x"), &ds.get_i("q4_c1_a_y"), nullptr, "binary", 2, 12401ULL, true);
    auto p0_before = a4.predict(ds.get_f("q4_ext_x"));
    const MatF& x_sub_raw = ds.get_f("q4_sub_raw");
    std::vector<uint8_t> smask(x_sub_raw.rows, 1);
    int64_t child_id = a4.discover_nested(q4_c0, x_sub_raw, &smask);
    a4.learn_concept(child_id, ds.get_f("q4_sub_tr_x"), &ds.get_i("q4_sub_tr_y"), nullptr,
                     &ds.get_f("q4_sub_v_x"), &ds.get_i("q4_sub_v_y"), nullptr,
                     &ds.get_f("q4_sub_a_x"), &ds.get_i("q4_sub_a_y"), nullptr, "binary", 2, 12401ULL, false);
    double q4_sub_acc = accuracy_cls(a4.predict(ds.get_f("q4_sub_te_x")), ds.get_i("q4_sub_te_y"));
    bool q4_parent_ret = (a4.predict(ds.get_f("q4_ext_x")) == p0_before);
    auto rev = a4.revise_concept(q4_c1, ds.get_f("q4_rev_v_x"), ds.get_i("q4_rev_v_y"),
                                 ds.get_f("q4_rev_a_x"), ds.get_i("q4_rev_a_y"));
    double q4_rev_acc = accuracy_cls(a4.predict(ds.get_f("q4_rev_te_x")), ds.get_i("q4_rev_te_y"));
    bool q4_sib_ret = (a4.predict(ds.get_f("q4_ext_x")) == p0_before);
    double q4_ms = ms_since(t0);

    // q5: 4-class nonlinear + regression + FastDeltaKV + sleep SFPE
    t0 = Clock::now();
    Xavier12Cpp a5(16);
    auto c_mc = a5.discover(ds.get_f("q5_mc_raw"))[0];
    a5.learn_concept(c_mc, ds.get_f("q5_mc_tr_x"), &ds.get_i("q5_mc_tr_y"), nullptr,
                     &ds.get_f("q5_mc_v_x"), &ds.get_i("q5_mc_v_y"), nullptr,
                     &ds.get_f("q5_mc_a_x"), &ds.get_i("q5_mc_a_y"), nullptr, "multiclass", 4, 12501ULL, false);
    double q5_mc_acc = accuracy_cls(argmax_rows(a5.predict_concept_logits(c_mc, ds.get_f("q5_mc_te_x"))), ds.get_i("q5_mc_te_y"));

    auto c_rg = a5.discover(ds.get_f("q5_rg_raw"))[0];
    a5.learn_concept(c_rg, ds.get_f("q5_rg_tr_x"), nullptr, &ds.get_f("q5_rg_tr_y"),
                     &ds.get_f("q5_rg_v_x"), nullptr, &ds.get_f("q5_rg_v_y"),
                     &ds.get_f("q5_rg_a_x"), nullptr, &ds.get_f("q5_rg_a_y"), "regression", 1, 12501ULL, false);
    MatF rg_pred = a5.predict_concept_logits(c_rg, ds.get_f("q5_rg_te_x"));
    const MatF& rg_y = ds.get_f("q5_rg_te_y");
    double rg_mse = 0.0;
    for (size_t i = 0; i < rg_pred.data.size(); ++i) rg_mse += std::pow(static_cast<double>(rg_pred.data[i]) - rg_y.data[i], 2);
    rg_mse /= static_cast<double>(rg_pred.data.size());

    const MatD& q5_k0 = ds.get_d("q5_k0");
    const MatD& q5_k1 = ds.get_d("q5_k1");
    const MatD& q5_v0 = ds.get_d("q5_v0");
    const MatD& q5_v1 = ds.get_d("q5_v1");
    std::vector<double> k0(q5_k0.data), k1(q5_k1.data), v0(q5_v0.data), v1(q5_v1.data);
    a5.fast_kv.write(k0, v0);
    a5.fast_kv.write(k1, v1);
    auto q0 = a5.fast_kv.query(k0);
    double w_err = 0.0;
    for (size_t i = 0; i < 16; ++i) w_err += std::pow(q0[i] - v0[i], 2);
    w_err = std::sqrt(w_err);
    double er_res = a5.fast_kv.erase(k0);
    auto q1_v = a5.fast_kv.query(k1);
    double un_err = 0.0;
    for (size_t i = 0; i < 16; ++i) un_err += std::pow(q1_v[i] - v1[i], 2);
    un_err = std::sqrt(un_err);
    auto sl = a5.sleep_consolidate(16);
    double q5_ms = ms_since(t0);

    // q6: 100k-sample inference throughput & bit-exact binary save/load roundtrip
    const MatF& x_tp = ds.get_f("q6_throughput_x");
    const auto& net_tp = a3.heads[0].members[0];
    MatF y_tp;
    net_tp.forward_infer(x_tp, y_tp);  // warmup
    auto t_inf = Clock::now();
    const int reps = 5;
    for (int r = 0; r < reps; ++r) net_tp.forward_infer(x_tp, y_tp);
    double inf_ms = ms_since(t_inf) / static_cast<double>(reps);
    double samples_per_sec = static_cast<double>(x_tp.rows) / (inf_ms / 1000.0);

    std::string ckpt_path = out_path + ".x12c";
    a3.save_bin(ckpt_path);
    auto a3_loaded = Xavier12Cpp::load_bin(ckpt_path);
    bool reload_exact = (a3.predict(ds.get_f("q3_c0_te_x")) == a3_loaded.predict(ds.get_f("q3_c0_te_x")))
        && (a3.predict(ds.get_f("q3_c11_te_x")) == a3_loaded.predict(ds.get_f("q3_c11_te_x")));
    std::remove(ckpt_path.c_str());

    double total_ms = ms_since(t_total);

    std::ofstream f(out_path);
    f << std::fixed << std::setprecision(6);
    f << "{\n";
    f << "  \"backend\": \"cpp20_native\",\n";
    f << "  \"simd\": \"" << simd_name() << "\",\n";
    f << "  \"total_wall_ms\": " << total_ms << ",\n";
    f << "  \"q1_zero_forgetting_trunk\": {\n";
    f << "    \"wall_ms\": " << q1_ms << ",\n";
    f << "    \"hidden_dim_after_sfpe\": " << q1_w << ",\n";
    f << std::scientific << std::setprecision(6);
    f << "    \"sfpe_max_drift\": " << q1_sfpe_drift << ",\n";
    f << "    \"nullspace_gnp_max_drift\": " << q1_gnp_drift << ",\n";
    f << std::fixed << std::setprecision(6);
    f << "    \"passed\": " << ((q1_sfpe_drift == 0.0 && q1_gnp_drift < 1e-12) ? "true" : "false") << "\n";
    f << "  },\n";
    f << "  \"q2_autonomous_noisy_and_procrustes\": {\n";
    f << "    \"wall_ms\": " << q2_ms << ",\n";
    f << "    \"autonomous_noisy_30pct_acc\": " << q2_auto_acc << ",\n";
    f << "    \"est_noise_rate\": " << auto_st.est_noise_rate << ",\n";
    f << "    \"rotated_transfer_event\": \"" << r2_rep.event << "\",\n";
    f << "    \"rotated_transfer_mode\": \"" << r2_rep.transfer_mode << "\",\n";
    f << "    \"distinct_heads_for_2_contexts\": " << a2.heads.size() << ",\n";
    f << "    \"rotated_heldout_acc\": " << q2_rot_acc << ",\n";
    f << "    \"passed\": " << ((q2_auto_acc >= 0.74 && r2_rep.event == "shared" && a2.heads.size() == 1 && q2_rot_acc >= 0.85) ? "true" : "false") << "\n";
    f << "  },\n";
    f << "  \"q3_unbounded_continual_retention\": {\n";
    f << "    \"wall_ms\": " << q3_ms << ",\n";
    f << "    \"distinct_heads_learned\": " << a3.heads.size() << ",\n";
    f << "    \"contexts_stored\": " << a3.discoverer.manifolds.size() << ",\n";
    f << "    \"mean_heldout_acc\": " << (static_cast<double>(q3_hits) / static_cast<double>(q3_n)) << ",\n";
    f << "    \"retention_exact_matches\": " << ret_ok << ",\n";
    f << "    \"retention_total_checks\": " << ret_tot << ",\n";
    f << "    \"retention_rate\": " << (static_cast<double>(ret_ok) / static_cast<double>(ret_tot)) << ",\n";
    f << "    \"ood_false_answers\": " << q3_ood_fp << ",\n";
    f << "    \"passed\": " << ((a3.heads.size() == 12 && ret_ok == ret_tot && q3_ood_fp == 0 && (double(q3_hits)/q3_n) >= 0.90) ? "true" : "false") << "\n";
    f << "  },\n";
    f << "  \"q4_nested_and_rule_revision\": {\n";
    f << "    \"wall_ms\": " << q4_ms << ",\n";
    f << "    \"nested_child_id\": " << child_id << ",\n";
    f << "    \"nested_subconcept_acc\": " << q4_sub_acc << ",\n";
    f << "    \"parent_exterior_retained_exact\": " << (q4_parent_ret ? "true" : "false") << ",\n";
    f << "    \"revision_old_acc_on_new_rule\": " << rev.old_acc_on_new_rule << ",\n";
    f << "    \"revision_new_acc_on_new_rule\": " << q4_rev_acc << ",\n";
    f << "    \"sibling_retained_exact\": " << (q4_sib_ret ? "true" : "false") << ",\n";
    f << "    \"passed\": " << ((q4_sub_acc >= 0.85 && q4_parent_ret && q4_rev_acc >= 0.90 && q4_sib_ret) ? "true" : "false") << "\n";
    f << "  },\n";
    f << "  \"q5_beyond_binary_and_fast_kv\": {\n";
    f << "    \"wall_ms\": " << q5_ms << ",\n";
    f << "    \"multiclass_4_acc\": " << q5_mc_acc << ",\n";
    f << "    \"regression_mse\": " << rg_mse << ",\n";
    f << std::scientific << std::setprecision(6);
    f << "    \"fast_kv_write_err\": " << w_err << ",\n";
    f << "    \"fast_kv_tombstone_residual\": " << er_res << ",\n";
    f << "    \"fast_kv_unrelated_err\": " << un_err << ",\n";
    f << "    \"sleep_sfpe_max_drift\": " << sl.sfpe_max_drift << ",\n";
    f << std::fixed << std::setprecision(6);
    f << "    \"anchor_retention_rate\": " << sl.anchor_retention_rate << ",\n";
    f << "    \"passed\": " << ((q5_mc_acc >= 0.88 && rg_mse < 0.25 && er_res < 1e-12 && sl.sfpe_max_drift == 0.0 && sl.anchor_retention_rate == 1.0) ? "true" : "false") << "\n";
    f << "  },\n";
    f << "  \"q6_throughput_and_roundtrip\": {\n";
    f << "    \"batch_size\": " << x_tp.rows << ",\n";
    f << "    \"mean_forward_ms\": " << inf_ms << ",\n";
    f << "    \"samples_per_sec\": " << samples_per_sec << ",\n";
    f << "    \"binary_reload_exact\": " << (reload_exact ? "true" : "false") << "\n";
    f << "  }\n";
    f << "}\n";

    std::cout << "[Xavier12 C++20 Bench DONE] simd=" << simd_name()
              << " total_ms=" << total_ms
              << " q3_acc=" << (double(q3_hits)/q3_n)
              << " ret=" << ret_ok << "/" << ret_tot
              << " tp=" << samples_per_sec << " samples/s\n";
    return 0;
}

static int run_selftest_seq() {
    using namespace x12seq;
    SeqConfig cfg;
    cfg.vocab_size = 32;
    cfg.d_model = 16;
    cfg.n_heads = 2;
    cfg.d_kv = 4;
    cfg.d_ff = 24;
    cfg.max_thought_steps = 3;
    cfg.max_seq = 32;
    Xavier12SeqModel model(cfg, 12801ULL);

    std::vector<int> prompt = {1, 5, 12, 7, 3, 9, 14, 2};
    std::vector<int> ans = {11, 20, 4};

    // Analytic gradient
    std::vector<float> grad(model.layout.total_params, 0.0f);
    float loss0 = model.train_example_lm(prompt, ans, grad.data(), 0.05f, 1.0f);

    // Central finite-difference check across ALL parameter groups!
    x12::Rng rng(99ULL);
    auto check_span = [&](const char* name, SpanRef sp) -> double {
        double dot = 0.0, ng = 0.0, nfd = 0.0;
        const size_t samples = std::min<size_t>(12, sp.size);
        const float eps = 1e-3f;
        for (size_t s = 0; s < samples; ++s) {
            size_t idx = sp.offset + ((samples == sp.size) ? s : rng.uniform_idx(sp.size));
            float orig = model.params[idx];
            auto eval_loss = [&](float val) {
                model.params[idx] = val;
                std::vector<float> tmp_g(model.layout.total_params, 0.0f);
                // Recompute forward loss including KL term matching train_example_lm
                std::vector<int> seq = prompt;
                seq.insert(seq.end(), ans.begin(), ans.end());
                ForwardCache fc;
                model.forward(seq, cfg.max_thought_steps, 0.0f, 0, fc);
                double ce = 0.0;
                const size_t V = cfg.vocab_size, pl = prompt.size();
                for (size_t j = 0; j < ans.size(); ++j) {
                    const float* lr = fc.logits.data() + (pl - 1 + j) * V;
                    float mx = lr[0];
                    for (size_t c = 1; c < V; ++c) if (lr[c] > mx) mx = lr[c];
                    double sum = 0.0;
                    for (size_t c = 0; c < V; ++c) sum += std::exp(static_cast<double>(lr[c] - mx));
                    ce -= (static_cast<double>(lr[ans[j]] - mx) - std::log(sum));
                }
                double kl = 0.0;
                float pr = 1.0f;
                for (size_t k = 0; k < fc.K_run; ++k) {
                    float prior_k = std::max(1e-6f, (k == fc.K_run - 1) ? pr : pr * 0.5f);
                    pr -= prior_k;
                    float pk = std::max(1e-6f, fc.thoughts[k].p_halt);
                    kl += static_cast<double>(pk) * std::log(static_cast<double>(pk) / prior_k);
                }
                return ce / static_cast<double>(ans.size()) + 0.05 * kl;
            };
            double lp = eval_loss(orig + eps);
            double lm = eval_loss(orig - eps);
            model.params[idx] = orig;
            double fd = (lp - lm) / (2.0 * eps);
            double ag = grad[idx];
            dot += ag * fd;
            ng += ag * ag;
            nfd += fd * fd;
        }
        double cos = (ng > 1e-18 && nfd > 1e-18) ? (dot / std::sqrt(ng * nfd)) : 1.0;
        std::cout << "  fd[" << name << "] cos=" << std::fixed << std::setprecision(6) << cos << "\n";
        return cos;
    };

    double c_emb = check_span("byte_emb", model.layout.byte_emb);
    double c_wq = check_span("stem.wq", model.layout.stem.wq);
    double c_mkq = check_span("stem.mk_q", model.layout.stem.mk_q);
    double c_mkg = check_span("stem.mk_g", model.layout.stem.mk_g);
    double c_mko = check_span("stem.mk_o", model.layout.stem.mk_o);
    double c_ff = check_span("stem.w_gate", model.layout.stem.w_gate);
    double c_twq = check_span("thought.wq", model.layout.thought.wq);
    double c_tmk = check_span("thought.mk_v", model.layout.thought.mk_v);
    double c_se = check_span("step_emb", model.layout.step_emb);
    double c_hw = check_span("halt_w", model.layout.halt_w);
    double c_fn = check_span("final_norm", model.layout.final_norm);
    double c_lm = check_span("lm_head_w", model.layout.lm_head_w);

    // Check A03 ablation & A04 thought-depth divergence
    float sc_clean = model.score_candidate(prompt, ans, cfg.max_thought_steps, 0.0f, 0);
    float sc_mute = model.score_candidate(prompt, ans, cfg.max_thought_steps, 0.0f, 1);
    float sc_k1 = model.score_candidate(prompt, ans, 1, 0.0f, 0);
    float a03_delta = std::abs(sc_clean - sc_mute);
    float a04_delta = std::abs(sc_clean - sc_k1);

    // Bit-exact save/load roundtrip
    std::string tmp = "x12seq_selftest.x12s";
    model.save_bin(tmp);
    auto loaded = Xavier12SeqModel::load_bin(tmp);
    std::remove(tmp.c_str());
    bool hash_eq = (model.weight_hash() == loaded.weight_hash());

    double min_cos = std::min({c_emb, c_wq, c_mkq, c_mkg, c_mko, c_ff, c_twq, c_tmk, c_se, c_hw, c_fn, c_lm});
    bool ok = (min_cos > 0.999) && (a03_delta > 1e-6f) && (a04_delta > 1e-4f) && hash_eq;
    std::cout << "Xavier12Seq C++20 Selftest [" << simd_name() << "]"
              << " params=" << model.layout.total_params
              << " loss0=" << loss0
              << " min_cos=" << min_cos
              << " a03_delta=" << a03_delta
              << " a04_delta=" << a04_delta
              << " hash_eq=" << (hash_eq ? 1 : 0)
              << " status=" << (ok ? "PASS" : "FAIL") << "\n";
    return ok ? 0 : 1;
}

static int run_train_seq(
    const std::string& corpus_path,
    int steps,
    int batch_size,
    float lr,
    const std::string& save_path,
    size_t d_model,
    size_t d_ff,
    size_t max_k,
    size_t max_seq,
    int n_threads
) {
    using namespace x12seq;
    auto corpus = load_seq_corpus(corpus_path);
    if (corpus.empty()) { std::cerr << "empty corpus\n"; return 1; }

    SeqConfig cfg;
    cfg.vocab_size = 260;
    cfg.d_model = d_model;
    cfg.n_heads = 4;
    cfg.d_kv = 16;
    cfg.d_ff = d_ff;
    cfg.max_thought_steps = max_k;
    cfg.max_seq = max_seq;
    Xavier12SeqModel model(cfg, 12801ULL);

    const size_t nt = (n_threads > 0) ? static_cast<size_t>(n_threads)
                                      : std::min<size_t>(12, std::max<size_t>(1, std::thread::hardware_concurrency()));
    std::cout << "[train-seq] corpus=" << corpus.size()
              << " params=" << model.layout.total_params
              << " d=" << cfg.d_model << " ff=" << cfg.d_ff << " K=" << cfg.max_thought_steps
              << " steps=" << steps << " batch=" << batch_size << " threads=" << nt
              << " simd=" << simd_name() << "\n" << std::flush;

    x12::Rng rng(12809ULL);
    auto t_start = Clock::now();
    const float eta_min = lr * 0.1f;
    const float pi = 3.14159265358979323846f;
    std::vector<float> g_total(model.layout.total_params);
    std::vector<std::vector<float>> g_locals(nt, std::vector<float>(model.layout.total_params));
    std::vector<double> l_locals(nt, 0.0);

    for (int step = 0; step < steps; ++step) {
        std::vector<size_t> batch(static_cast<size_t>(batch_size));
        for (int b = 0; b < batch_size; ++b) batch[static_cast<size_t>(b)] = rng.uniform_idx(corpus.size());

        const size_t use_t = std::min(nt, batch.size());
        const size_t chunk = (batch.size() + use_t - 1) / use_t;
        const float inv_b = 1.0f / static_cast<float>(batch.size());
        std::vector<std::thread> workers;
        workers.reserve(use_t);

        for (size_t ti = 0; ti < use_t; ++ti) {
            size_t b0 = ti * chunk, b1 = std::min(batch.size(), b0 + chunk);
            if (b0 >= b1) break;
            workers.emplace_back([&, ti, b0, b1]() {
                std::fill(g_locals[ti].begin(), g_locals[ti].end(), 0.0f);
                double lsum = 0.0;
                for (size_t bi = b0; bi < b1; ++bi) {
                    const auto& ex = corpus[batch[bi]];
                    // Find common prefix length across distractors to focus LM gradient on deciding bytes!
                    size_t pref = 0;
                    if (!ex.distractors.empty()) {
                        pref = ex.gold.size();
                        for (const auto& d : ex.distractors) {
                            size_t m = std::min(pref, d.size());
                            size_t k = 0;
                            while (k < m && ex.gold[k] == d[k]) ++k;
                            pref = k;
                        }
                        if (pref >= ex.gold.size()) pref = 0;
                    }
                    double l_lm = model.train_example_lm(ex.prompt, ex.gold, g_locals[ti].data(), 0.001f, inv_b * 0.5f, pref, 8.0f);
                    double l_pw = 0.0;
                    if (!ex.distractors.empty()) {
                        size_t d_idx = (static_cast<size_t>(step) * 7 + bi) % ex.distractors.size();
                        l_pw = model.train_example_pairwise(ex.prompt, ex.gold, ex.distractors[d_idx], g_locals[ti].data(), 0.001f, inv_b * 1.5f, 3.0f);
                    }
                    lsum += 0.5 * l_lm + 0.5 * l_pw;
                }
                l_locals[ti] = lsum;
            });
        }
        for (auto& w : workers) w.join();

        std::fill(g_total.begin(), g_total.end(), 0.0f);
        double loss_step = 0.0;
        for (size_t ti = 0; ti < use_t; ++ti) {
            loss_step += l_locals[ti];
            const auto& gl = g_locals[ti];
            for (size_t i = 0; i < g_total.size(); ++i) g_total[i] += gl[i];
        }
        loss_step *= inv_b;
        float cos_lr = eta_min + 0.5f * (lr - eta_min) * (1.0f + std::cos(pi * static_cast<float>(step) / std::max(1, steps)));
        model.adamw_step(g_total, cos_lr, 0.01f, 1.0f);

        if (step == 0 || (step + 1) % 100 == 0 || step == steps - 1) {
            // Quick 32-example choice accuracy check
            size_t hits = 0, chk = std::min<size_t>(32, corpus.size());
            for (size_t i = 0; i < chk; ++i) {
                const auto& ex = corpus[(static_cast<size_t>(step) * 31 + i) % corpus.size()];
                float s_gold = model.score_candidate(ex.prompt, ex.gold, cfg.max_thought_steps, 0.0f, 0);
                bool ok = true;
                for (const auto& d : ex.distractors) {
                    if (model.score_candidate(ex.prompt, d, cfg.max_thought_steps, 0.0f, 0) >= s_gold) { ok = false; break; }
                }
                if (ok) ++hits;
            }
            double elapsed_s = ms_since(t_start) / 1000.0;
            std::cout << "  step=" << (step + 1) << "/" << steps
                      << " loss=" << std::fixed << std::setprecision(4) << loss_step
                      << " choice_acc=" << (static_cast<double>(hits) / chk)
                      << " lr=" << std::scientific << std::setprecision(2) << cos_lr
                      << " t=" << std::fixed << std::setprecision(1) << elapsed_s << "s"
                      << " (" << ((step + 1) / std::max(0.01, elapsed_s)) << " step/s)\n" << std::flush;
        }
    }
    model.save_bin(save_path);
    std::cout << "[train-seq] SAVED " << save_path << " hash=" << model.weight_hash() << "\n" << std::flush;
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--selftest") {
        return run_selftest();
    }
    if (argc >= 2 && std::string(argv[1]) == "--selftest-seq") {
        return run_selftest_seq();
    }
    if (argc >= 5 && std::string(argv[1]) == "--bench" && std::string(argv[3]) == "--out") {
        return run_bench(argv[2], argv[4]);
    }
    if (argc >= 3 && std::string(argv[1]) == "--train-seq") {
        std::string corpus = argv[2], save_path = "model.x12s";
        int steps = 400, batch = 16, threads = 0;
        float lr = 3e-3f;
        size_t d_model = 48, d_ff = 96, max_k = 3, max_seq = 224;
        for (int i = 3; i + 1 < argc; i += 2) {
            std::string k = argv[i], v = argv[i + 1];
            if (k == "--steps") steps = std::stoi(v);
            else if (k == "--batch") batch = std::stoi(v);
            else if (k == "--lr") lr = std::stof(v);
            else if (k == "--save") save_path = v;
            else if (k == "--d-model") d_model = std::stoul(v);
            else if (k == "--d-ff") d_ff = std::stoul(v);
            else if (k == "--max-k") max_k = std::stoul(v);
            else if (k == "--max-seq") max_seq = std::stoul(v);
            else if (k == "--threads") threads = std::stoi(v);
        }
        return run_train_seq(corpus, steps, batch, lr, save_path, d_model, d_ff, max_k, max_seq, threads);
    }
    std::cerr << "Usage:\n"
              << "  xavier12_cpp --selftest\n"
              << "  xavier12_cpp --selftest-seq\n"
              << "  xavier12_cpp --bench <data.x12bin> --out <results.json>\n"
              << "  xavier12_cpp --train-seq <corpus.x12seq> --steps N --batch B --lr LR --save <out.x12s>\n";
    return 2;
}

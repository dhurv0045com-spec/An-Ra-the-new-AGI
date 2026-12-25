#include "agent.hpp"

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

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--selftest") {
        return run_selftest();
    }
    if (argc >= 5 && std::string(argv[1]) == "--bench" && std::string(argv[3]) == "--out") {
        return run_bench(argv[2], argv[4]);
    }
    std::cerr << "Usage:\n  xavier12_cpp --selftest\n  xavier12_cpp --bench <data.x12bin> --out <results.json>\n";
    return 2;
}

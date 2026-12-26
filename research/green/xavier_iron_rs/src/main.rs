//! CLI entrypoint for `xavier_iron` (`--selftest`, `--selftest-seq`, `--benchmark`, `--train-seq`).

use std::env;
use std::fs::File;
use std::io::Write;
use std::thread;
use std::time::Instant;

use xavier_iron::agent::XavierIronAgent;
use xavier_iron::core::{
    accuracy_cls, argmax_rows, eval_acc, FastDeltaKVBankD, UnifiedContinualTrunkD,
};
use xavier_iron::learning::train_autonomous_noisy;
use xavier_iron::seq_model::{load_x12seq, train_seq_corpus, ForwardCache, SeqConfig, SpanRef, XavierIronSeq};
use xavier_iron::tensor::{
    cholesky_inv_logdet, eigh_sym, gemm_nn_f, load_x12bin, matmul_nn_d, matmul_tn_d, qr_reduced,
    simd_name, svd_thin, MatD, MatF, Rng,
};

fn run_selftest() -> i32 {
    let mut rng = Rng::new(42);

    // 1. AVX2+FMA GEMM vs scalar
    let mut a = MatF::zeros(37, 29);
    let mut b = MatF::zeros(29, 43);
    for v in &mut a.data {
        *v = rng.normal01() as f32;
    }
    for v in &mut b.data {
        *v = rng.normal01() as f32;
    }
    let mut c_simd = MatF::zeros(37, 43);
    gemm_nn_f(&a, &b, &mut c_simd, false);
    let mut gemm_err = 0.0f64;
    for i in 0..a.rows {
        for j in 0..b.cols {
            let mut s = 0.0f64;
            for k in 0..a.cols {
                s += (a.get(i, k) as f64) * (b.get(k, j) as f64);
            }
            gemm_err = gemm_err.max((s - c_simd.get(i, j) as f64).abs());
        }
    }

    // 2. QR orthonormality
    let mut m = MatD::zeros(24, 16);
    for v in &mut m.data {
        *v = rng.normal01();
    }
    let (q, _r) = qr_reduced(&m);
    let qtq = matmul_tn_d(&q, &q);
    let mut qr_err = 0.0f64;
    for i in 0..qtq.rows {
        for j in 0..qtq.cols {
            let tgt = if i == j { 1.0 } else { 0.0 };
            qr_err = qr_err.max((qtq.get(i, j) - tgt).abs());
        }
    }

    // 3. Symmetric eigh
    let s = matmul_tn_d(&m, &m);
    let (evals, evecs) = eigh_sym(&s);
    let sv = matmul_nn_d(&s, &evecs);
    let mut eigh_err = 0.0f64;
    for i in 0..sv.rows {
        for j in 0..sv.cols {
            eigh_err = eigh_err.max((sv.get(i, j) - evals[j] * evecs.get(i, j)).abs());
        }
    }
    let eigh_rel = eigh_err / evals.last().copied().unwrap_or(1.0).abs().max(1.0);

    // 4. Thin SVD
    let svd = svd_thin(&m);
    let mut svd_err = 0.0f64;
    for i in 0..m.rows {
        for j in 0..m.cols {
            let mut rec = 0.0;
            for k in 0..svd.s.len() {
                rec += svd.u.get(i, k) * svd.s[k] * svd.v.get(j, k);
            }
            svd_err = svd_err.max((rec - m.get(i, j)).abs());
        }
    }

    // 5. Cholesky inverse
    let ch = cholesky_inv_logdet(&s);
    let prod = matmul_nn_d(&s, &ch.inv);
    let mut chol_err = 0.0f64;
    for i in 0..prod.rows {
        for j in 0..prod.cols {
            let tgt = if i == j { 1.0 } else { 0.0 };
            chol_err = chol_err.max((prod.get(i, j) - tgt).abs());
        }
    }

    // 6. SFPE + NullspaceGNP exact float64 zero-forgetting
    let mut trunk = UnifiedContinualTrunkD::new(16, 32, 12101);
    let mut bmat = MatD::zeros(16, 16);
    for v in &mut bmat.data {
        *v = rng.normal01();
    }
    let (q16, _r16) = qr_reduced(&bmat);
    let mut x0 = MatD::zeros(128, 16);
    let mut x1 = MatD::zeros(128, 16);
    let mut y0 = vec![0i64; 128];
    let mut y1 = vec![0i64; 128];
    for i in 0..128 {
        let mut c0 = [0.0f64; 8];
        let mut c1 = [0.0f64; 8];
        for k in 0..8 {
            c0[k] = rng.normal01();
            c1[k] = rng.normal01();
        }
        for j in 0..16 {
            let (mut s0, mut s1) = (0.0, 0.0);
            for k in 0..8 {
                s0 += c0[k] * q16.get(j, k);
                s1 += c1[k] * q16.get(j, 8 + k);
            }
            x0.set(i, j, s0);
            x1.set(i, j, s1);
        }
        y0[i] = if c0[0] > 0.0 { 1 } else { 0 };
        y1[i] = if c1[0] > 0.0 { 1 } else { 0 };
    }
    trunk.add_and_train_skill(&x0, &y0, 2, 40, 0.008);
    let out_b = trunk.forward_skill(&x0, 0);
    trunk.expand_sfpe(16);
    let out_sfpe = trunk.forward_skill(&x0, 0);
    let mut sfpe_drift = 0.0f64;
    for i in 0..out_b.data.len() {
        sfpe_drift = sfpe_drift.max((out_sfpe.data[i] - out_b.data[i]).abs());
    }
    trunk.add_and_train_skill(&x1, &y1, 2, 40, 0.008);
    let out_gnp = trunk.forward_skill(&x0, 0);
    let mut gnp_drift = 0.0f64;
    for i in 0..out_b.data.len() {
        gnp_drift = gnp_drift.max((out_gnp.data[i] - out_b.data[i]).abs());
    }

    // 7. FastDeltaKV exact tombstone erasure
    let mut kv = FastDeltaKVBankD::new(16, 16);
    let (mut k0, mut k1, mut v0, mut v1) = (vec![0.0; 16], vec![0.0; 16], vec![0.0; 16], vec![0.0; 16]);
    for i in 0..16 {
        k0[i] = q16.get(i, 0);
        k1[i] = q16.get(i, 1);
        v0[i] = rng.normal01();
        v1[i] = rng.normal01();
    }
    kv.write(&k0, &v0);
    kv.write(&k1, &v1);
    let er_res = kv.erase(&k0);
    let q1_after = kv.query(&k1);
    let mut un_err = 0.0f64;
    for i in 0..16 {
        un_err += (q1_after[i] - v1[i]).powi(2);
    }
    un_err = un_err.sqrt();

    let ok = gemm_err < 1e-4
        && qr_err < 1e-12
        && eigh_rel < 1e-12
        && svd_err < 1e-11
        && ch.ok
        && chol_err < 1e-10
        && sfpe_drift == 0.0
        && gnp_drift < 1e-12
        && er_res < 1e-13
        && un_err < 1e-13;

    println!("Xavier Iron Rust Selftest [{}]", simd_name());
    println!(
        "  gemm_err={:.3e} qr_err={:.3e} eigh_rel={:.3e} svd_err={:.3e} chol_err={:.3e}",
        gemm_err, qr_err, eigh_rel, svd_err, chol_err
    );
    println!(
        "  sfpe_drift={:.3e} gnp_drift={:.3e} kv_erase={:.3e} kv_unrelated={:.3e}",
        sfpe_drift, gnp_drift, er_res, un_err
    );
    println!("  status={}", if ok { "PASS" } else { "FAIL" });
    if ok { 0 } else { 1 }
}

fn run_selftest_seq() -> i32 {
    let cfg = SeqConfig {
        vocab_size: 32,
        d_model: 16,
        n_heads: 2,
        d_kv: 4,
        d_ff: 24,
        max_thought_steps: 3,
        max_seq: 32,
        eps: 1e-5,
    };
    let mut model = XavierIronSeq::new(cfg.clone(), 12801);
    let prompt = vec![1usize, 5, 12, 7, 3, 9, 14, 2];
    let ans = vec![11usize, 20, 4];

    let mut grad = vec![0.0f32; model.layout.total_params];
    let kl_w = 0.05f32;
    let loss0 = model.train_example_lm(&prompt, &ans, &mut grad, kl_w, 1.0);

    let mut seq = prompt.clone();
    seq.extend_from_slice(&ans);
    let eval_loss = |m: &XavierIronSeq| -> f64 {
        let mut fc = ForwardCache::default();
        m.forward(&seq, cfg.max_thought_steps, 0.0, 0, &mut fc);
        let v = cfg.vocab_size;
        let pl = prompt.len();
        let mut ce = 0.0f64;
        for (j, &tgt) in ans.iter().enumerate() {
            let pos = pl + j - 1;
            let row = &fc.logits[pos * v..(pos + 1) * v];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let s: f64 = row.iter().map(|&rv| ((rv - mx) as f64).exp()).sum();
            ce -= ((row[tgt] - mx) as f64) - s.ln();
        }
        ce /= ans.len() as f64;
        let prior = 1.0 / (fc.steps_exec as f64);
        let mut kl = 0.0f64;
        for k in 0..fc.steps_exec {
            let pk = (fc.halt_p[k] as f64).max(1e-7);
            kl += pk * (pk / prior).ln();
        }
        ce + (kl_w as f64) * kl
    };

    let mut rng = Rng::new(99);
    let mut min_cos = 1.0f64;
    let eps = 1e-3f32;
    let spans: Vec<(&str, SpanRef)> = vec![
        ("byte_emb", model.layout.byte_emb),
        ("stem.wq", model.layout.stem.wq),
        ("stem.mk_q", model.layout.stem.mk_q),
        ("stem.mk_g", model.layout.stem.mk_g),
        ("stem.mk_o", model.layout.stem.mk_o),
        ("stem.res_gates", model.layout.stem.res_gates),
        ("stem.w_gate", model.layout.stem.w_gate),
        ("thought.wq", model.layout.thought.wq),
        ("thought.mk_v", model.layout.thought.mk_v),
        ("thought.res_gates", model.layout.thought.res_gates),
        ("step_emb", model.layout.step_emb),
        ("halt_w", model.layout.halt_w),
        ("final_norm", model.layout.final_norm),
        ("lm_head_w", model.layout.lm_head_w),
    ];

    for (name, sp) in spans {
        let samples = sp.size.min(12);
        let mut dot = 0.0f64;
        let mut ng = 0.0f64;
        let mut nfd = 0.0f64;
        for s in 0..samples {
            let idx = sp.offset + if samples == sp.size { s } else { rng.uniform_idx(sp.size) };
            let orig = model.params[idx];
            model.params[idx] = orig + eps;
            let lp = eval_loss(&model);
            model.params[idx] = orig - eps;
            let lm = eval_loss(&model);
            model.params[idx] = orig;
            let fd = (lp - lm) / (2.0 * eps as f64);
            let ag = grad[idx] as f64;
            dot += ag * fd;
            ng += ag * ag;
            nfd += fd * fd;
        }
        let cos = dot / ((ng.sqrt() * nfd.sqrt()).max(1e-12));
        println!("  fd[{}] cos={:.6}", name, cos);
        min_cos = min_cos.min(cos);
    }

    // Causal ablation A03 sensitivity (clean vs mute & sham)
    let (sc_clean, _, exp_full) = model.score_candidate(&prompt, &ans, cfg.max_thought_steps, 0.0, 0);
    let (sc_mute, _, _) = model.score_candidate(&prompt, &ans, cfg.max_thought_steps, 0.0, 1);
    let (sc_sham, _, _) = model.score_candidate(&prompt, &ans, cfg.max_thought_steps, 0.0, 2);
    let a03_delta = (sc_clean - sc_mute).abs().max((sc_clean - sc_sham).abs());

    // Adaptive thought A04 sensitivity (K=1 vs K=3)
    let (sc_k1, _, _) = model.score_candidate(&prompt, &ans, 1, 0.0, 0);
    let a04_delta = (sc_clean - sc_k1).abs();

    // Binary XIRS roundtrip hash parity
    let tmp = env::temp_dir().join("xavier_iron_selftest.xirs");
    let h0 = model.weight_hash();
    model.save_bin(&tmp).expect("save XIRS");
    let loaded = XavierIronSeq::load_bin(&tmp).expect("load XIRS");
    let h1 = loaded.weight_hash();
    let _ = std::fs::remove_file(&tmp);
    let hash_eq = if h0 == h1 { 1 } else { 0 };

    let ok = min_cos >= 0.9999 && a03_delta > 0.01 && a04_delta > 0.01 && hash_eq == 1;
    println!(
        "XavierIronSeq Rust Selftest [{}] params={} loss0={:.6} min_cos={:.6} a03_delta={:.6} a04_delta={:.6} exp_steps={:.3} hash_eq={} status={}",
        simd_name(),
        model.layout.total_params,
        loss0,
        min_cos,
        a03_delta,
        a04_delta,
        exp_full,
        hash_eq,
        if ok { "PASS" } else { "FAIL" }
    );
    if ok { 0 } else { 1 }
}

fn run_bench(ds_path: &str, out_path: &str) -> i32 {
    let ds = load_x12bin(ds_path).expect("load X12B");
    let t_total = Instant::now();

    // q1: Zero-forgetting trunk (exact float64 SFPE + NullspaceGNP)
    let t0 = Instant::now();
    let mut trunk = UnifiedContinualTrunkD::new(16, 32, 12101);
    let q1_x0 = ds.get_d("q1_x0");
    let q1_y0 = ds.get_i("q1_y0");
    let q1_x1 = ds.get_d("q1_x1");
    let q1_y1 = ds.get_i("q1_y1");
    trunk.add_and_train_skill(q1_x0, q1_y0, 2, 50, 0.008);
    let q1_b = trunk.forward_skill(q1_x0, 0);
    let q1_w = trunk.expand_sfpe(16);
    let q1_sfpe = trunk.forward_skill(q1_x0, 0);
    let mut q1_sfpe_drift = 0.0f64;
    for i in 0..q1_b.data.len() {
        q1_sfpe_drift = q1_sfpe_drift.max((q1_sfpe.data[i] - q1_b.data[i]).abs());
    }
    trunk.add_and_train_skill(q1_x1, q1_y1, 2, 50, 0.008);
    let q1_gnp = trunk.forward_skill(q1_x0, 0);
    let mut q1_gnp_drift = 0.0f64;
    for i in 0..q1_b.data.len() {
        q1_gnp_drift = q1_gnp_drift.max((q1_gnp.data[i] - q1_b.data[i]).abs());
    }
    let q1_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // q2: Autonomous 30% label-noise + O(16) rotated Procrustes skill transfer
    let t0 = Instant::now();
    let q2_ctr0 = ds.get_f("q2_center0");
    let center_sub = |x: &MatF, c: &MatF| -> MatF {
        let mut o = x.clone();
        for i in 0..o.rows {
            for j in 0..o.cols {
                o.set(i, j, o.get(i, j) - c.get(0, j));
            }
        }
        o
    };
    let (auto_ens, auto_st) = train_autonomous_noisy(
        &center_sub(ds.get_f("q2_auto_xtr"), q2_ctr0),
        ds.get_i("q2_auto_ytr"),
        2,
        12202,
        45,
        55,
        0.32,
    );
    let q2_auto_acc = eval_acc(
        &auto_ens,
        &center_sub(ds.get_f("q2_auto_xte"), q2_ctr0),
        ds.get_i("q2_auto_yte"),
    );

    let mut a2 = XavierIronAgent::new(16, 64);
    let c0s = a2.discover(ds.get_f("q2_c0_raw"), 32);
    a2.learn_concept(
        c0s[0],
        ds.get_f("q2_c0_tr_x"),
        Some(ds.get_i("q2_c0_tr_y")),
        None,
        Some(ds.get_f("q2_c0_v_x")),
        Some(ds.get_i("q2_c0_v_y")),
        None,
        Some(ds.get_f("q2_c0_a_x")),
        Some(ds.get_i("q2_c0_a_y")),
        None,
        "binary",
        2,
        12201,
        true,
    );
    let c1s = a2.discover(ds.get_f("q2_c1_raw"), 32);
    let r2_rep = a2.learn_concept(
        c1s[0],
        ds.get_f("q2_c1_tr_x"),
        Some(ds.get_i("q2_c1_tr_y")),
        None,
        Some(ds.get_f("q2_c1_v_x")),
        Some(ds.get_i("q2_c1_v_y")),
        None,
        Some(ds.get_f("q2_c1_a_x")),
        Some(ds.get_i("q2_c1_a_y")),
        None,
        "binary",
        2,
        12201,
        true,
    );
    let q2_rot_acc = accuracy_cls(&a2.predict(ds.get_f("q2_c1_te_x")), ds.get_i("q2_c1_te_y"));
    let q2_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // q3: 12-skill unbounded continual learning + exact retention + OOD
    let t0 = Instant::now();
    let mut a3 = XavierIronAgent::new(16, 64);
    let mut ret: Vec<(MatF, Vec<i64>)> = Vec::new();
    let (mut ret_ok, mut ret_tot, mut q3_hits, mut q3_n) = (0usize, 0usize, 0usize, 0usize);
    for cid in 0..12usize {
        let p = format!("q3_c{cid}_");
        let f = a3.discover(ds.get_f(&format!("{p}raw")), 32);
        a3.learn_concept(
            f[0],
            ds.get_f(&format!("{p}tr_x")),
            Some(ds.get_i(&format!("{p}tr_y"))),
            None,
            Some(ds.get_f(&format!("{p}v_x"))),
            Some(ds.get_i(&format!("{p}v_y"))),
            None,
            Some(ds.get_f(&format!("{p}a_x"))),
            Some(ds.get_i(&format!("{p}a_y"))),
            None,
            "binary",
            2,
            12301 + (cid as u64) * 7,
            false,
        );
        let xte = ds.get_f(&format!("{p}te_x"));
        let yte = ds.get_i(&format!("{p}te_y"));
        let pred = a3.predict(xte);
        for (&pr, &tr) in pred.iter().zip(yte.iter()) {
            if pr == tr {
                q3_hits += 1;
            }
        }
        q3_n += pred.len();
        for (ox, oy) in &ret {
            let now = a3.predict(ox);
            for (&nv, &ov) in now.iter().zip(oy.iter()) {
                if nv == ov {
                    ret_ok += 1;
                }
            }
            ret_tot += oy.len();
        }
        ret.push((xte.clone(), pred));
    }
    let ood_p = a3.predict(ds.get_f("q3_ood"));
    let q3_ood_fp = ood_p.iter().filter(|&&v| v >= 0).count();
    let q3_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // q4: Nested sub-concept discovery + non-stationary rule revision
    let t0 = Instant::now();
    let mut a4 = XavierIronAgent::new(16, 64);
    let q4_c0 = a4.discover(ds.get_f("q4_c0_raw"), 32)[0];
    let q4_c1 = a4.discover(ds.get_f("q4_c1_raw"), 32)[0];
    a4.learn_concept(
        q4_c0,
        ds.get_f("q4_c0_tr_x"),
        Some(ds.get_i("q4_c0_tr_y")),
        None,
        Some(ds.get_f("q4_c0_v_x")),
        Some(ds.get_i("q4_c0_v_y")),
        None,
        Some(ds.get_f("q4_c0_a_x")),
        Some(ds.get_i("q4_c0_a_y")),
        None,
        "binary",
        2,
        12401,
        true,
    );
    a4.learn_concept(
        q4_c1,
        ds.get_f("q4_c1_tr_x"),
        Some(ds.get_i("q4_c1_tr_y")),
        None,
        Some(ds.get_f("q4_c1_v_x")),
        Some(ds.get_i("q4_c1_v_y")),
        None,
        Some(ds.get_f("q4_c1_a_x")),
        Some(ds.get_i("q4_c1_a_y")),
        None,
        "binary",
        2,
        12401,
        true,
    );
    let p0_before = a4.predict(ds.get_f("q4_ext_x"));
    let x_sub_raw = ds.get_f("q4_sub_raw");
    let smask = vec![1u8; x_sub_raw.rows];
    let child_id = a4.discover_nested(q4_c0, x_sub_raw, Some(&smask), 24);
    a4.learn_concept(
        child_id,
        ds.get_f("q4_sub_tr_x"),
        Some(ds.get_i("q4_sub_tr_y")),
        None,
        Some(ds.get_f("q4_sub_v_x")),
        Some(ds.get_i("q4_sub_v_y")),
        None,
        Some(ds.get_f("q4_sub_a_x")),
        Some(ds.get_i("q4_sub_a_y")),
        None,
        "binary",
        2,
        12401,
        false,
    );
    let q4_sub_acc = accuracy_cls(&a4.predict(ds.get_f("q4_sub_te_x")), ds.get_i("q4_sub_te_y"));
    let q4_parent_ret = a4.predict(ds.get_f("q4_ext_x")) == p0_before;
    let rev = a4.revise_concept(
        q4_c1,
        ds.get_f("q4_rev_v_x"),
        ds.get_i("q4_rev_v_y"),
        ds.get_f("q4_rev_a_x"),
        ds.get_i("q4_rev_a_y"),
        12901,
    );
    let q4_rev_acc = accuracy_cls(&a4.predict(ds.get_f("q4_rev_te_x")), ds.get_i("q4_rev_te_y"));
    let q4_sib_ret = a4.predict(ds.get_f("q4_ext_x")) == p0_before;
    let q4_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // q5: 4-class nonlinear + regression + FastDeltaKV + sleep SFPE
    let t0 = Instant::now();
    let mut a5 = XavierIronAgent::new(16, 64);
    let c_mc = a5.discover(ds.get_f("q5_mc_raw"), 32)[0];
    a5.learn_concept(
        c_mc,
        ds.get_f("q5_mc_tr_x"),
        Some(ds.get_i("q5_mc_tr_y")),
        None,
        Some(ds.get_f("q5_mc_v_x")),
        Some(ds.get_i("q5_mc_v_y")),
        None,
        Some(ds.get_f("q5_mc_a_x")),
        Some(ds.get_i("q5_mc_a_y")),
        None,
        "multiclass",
        4,
        12501,
        false,
    );
    let q5_mc_acc = accuracy_cls(
        &argmax_rows(&a5.predict_concept_logits(c_mc, ds.get_f("q5_mc_te_x"))),
        ds.get_i("q5_mc_te_y"),
    );

    let c_rg = a5.discover(ds.get_f("q5_rg_raw"), 32)[0];
    a5.learn_concept(
        c_rg,
        ds.get_f("q5_rg_tr_x"),
        None,
        Some(ds.get_f("q5_rg_tr_y")),
        Some(ds.get_f("q5_rg_v_x")),
        None,
        Some(ds.get_f("q5_rg_v_y")),
        Some(ds.get_f("q5_rg_a_x")),
        None,
        Some(ds.get_f("q5_rg_a_y")),
        "regression",
        1,
        12501,
        false,
    );
    let rg_pred = a5.predict_concept_logits(c_rg, ds.get_f("q5_rg_te_x"));
    let rg_y = ds.get_f("q5_rg_te_y");
    let mut rg_mse = 0.0f64;
    for i in 0..rg_pred.data.len() {
        rg_mse += (rg_pred.data[i] as f64 - rg_y.data[i] as f64).powi(2);
    }
    rg_mse /= rg_pred.data.len() as f64;

    let k0 = ds.get_d("q5_k0").data.clone();
    let k1 = ds.get_d("q5_k1").data.clone();
    let v0 = ds.get_d("q5_v0").data.clone();
    let v1 = ds.get_d("q5_v1").data.clone();
    a5.fast_kv.write(&k0, &v0);
    a5.fast_kv.write(&k1, &v1);
    let q0 = a5.fast_kv.query(&k0);
    let w_err: f64 = q0.iter().zip(v0.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt();
    let er_res = a5.fast_kv.erase(&k0);
    let q1_v = a5.fast_kv.query(&k1);
    let un_err: f64 = q1_v.iter().zip(v1.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt();
    let sl = a5.sleep_consolidate(16);
    let q5_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // q6: 100k-sample inference throughput & bit-exact binary roundtrip
    let x_tp = ds.get_f("q6_throughput_x");
    let net_tp = &a3.heads[0].members[0];
    let _ = net_tp.forward_infer(x_tp); // warmup
    let t_inf = Instant::now();
    let reps = 5usize;
    for _ in 0..reps {
        let _ = net_tp.forward_infer(x_tp);
    }
    let inf_ms = (t_inf.elapsed().as_secs_f64() * 1000.0) / (reps as f64);
    let samples_per_sec = (x_tp.rows as f64) / (inf_ms / 1000.0);

    let ckpt_path = format!("{out_path}.xira");
    a3.save_bin(&ckpt_path).expect("save XIRA");
    let a3_loaded = XavierIronAgent::load_bin(&ckpt_path).expect("load XIRA");
    let reload_exact = a3.predict(ds.get_f("q3_c0_te_x")) == a3_loaded.predict(ds.get_f("q3_c0_te_x"))
        && a3.predict(ds.get_f("q3_c11_te_x")) == a3_loaded.predict(ds.get_f("q3_c11_te_x"));
    let _ = std::fs::remove_file(&ckpt_path);

    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    let q3_acc = (q3_hits as f64) / (q3_n.max(1) as f64);
    let ret_rate = (ret_ok as f64) / (ret_tot.max(1) as f64);

    let mut f = File::create(out_path).expect("create json");
    let _ = writeln!(
        f,
        r#"{{
  "backend": "rust_native",
  "model": "xavier_iron",
  "simd": "{}",
  "total_wall_ms": {:.6},
  "q1_zero_forgetting_trunk": {{
    "wall_ms": {:.6},
    "hidden_dim_after_sfpe": {},
    "sfpe_max_drift": {:.6e},
    "nullspace_gnp_max_drift": {:.6e},
    "passed": {}
  }},
  "q2_autonomous_noisy_and_procrustes": {{
    "wall_ms": {:.6},
    "autonomous_noisy_30pct_acc": {:.6},
    "est_noise_rate": {:.6},
    "rotated_transfer_event": "{}",
    "rotated_transfer_mode": "{}",
    "distinct_heads_for_2_contexts": {},
    "rotated_heldout_acc": {:.6},
    "passed": {}
  }},
  "q3_unbounded_continual_retention": {{
    "wall_ms": {:.6},
    "distinct_heads_learned": {},
    "contexts_stored": {},
    "mean_heldout_acc": {:.6},
    "retention_exact_matches": {},
    "retention_total_checks": {},
    "retention_rate": {:.6},
    "ood_false_answers": {},
    "passed": {}
  }},
  "q4_nested_and_rule_revision": {{
    "wall_ms": {:.6},
    "nested_child_id": {},
    "nested_subconcept_acc": {:.6},
    "parent_exterior_retained_exact": {},
    "revision_old_acc_on_new_rule": {:.6},
    "revision_new_acc_on_new_rule": {:.6},
    "sibling_retained_exact": {},
    "passed": {}
  }},
  "q5_beyond_binary_and_fast_kv": {{
    "wall_ms": {:.6},
    "multiclass_4_acc": {:.6},
    "regression_mse": {:.6},
    "fast_kv_write_err": {:.6e},
    "fast_kv_tombstone_residual": {:.6e},
    "fast_kv_unrelated_err": {:.6e},
    "sleep_sfpe_max_drift": {:.6e},
    "anchor_retention_rate": {:.6},
    "passed": {}
  }},
  "q6_throughput_and_roundtrip": {{
    "batch_size": {},
    "mean_forward_ms": {:.6},
    "samples_per_sec": {:.6},
    "binary_reload_exact": {}
  }}
}}"#,
        simd_name(),
        total_ms,
        q1_ms,
        q1_w,
        q1_sfpe_drift,
        q1_gnp_drift,
        q1_sfpe_drift == 0.0 && q1_gnp_drift < 1e-12,
        q2_ms,
        q2_auto_acc,
        auto_st.est_noise_rate,
        r2_rep.event,
        r2_rep.transfer_mode,
        a2.heads.len(),
        q2_rot_acc,
        q2_auto_acc >= 0.74 && r2_rep.event == "shared" && a2.heads.len() == 1 && q2_rot_acc >= 0.85,
        q3_ms,
        a3.heads.len(),
        a3.discoverer.manifolds.len(),
        q3_acc,
        ret_ok,
        ret_tot,
        ret_rate,
        q3_ood_fp,
        a3.heads.len() == 12 && ret_ok == ret_tot && q3_ood_fp == 0 && q3_acc >= 0.90,
        q4_ms,
        child_id,
        q4_sub_acc,
        q4_parent_ret,
        rev.old_acc_on_new_rule,
        q4_rev_acc,
        q4_sib_ret,
        q4_sub_acc >= 0.85 && q4_parent_ret && q4_rev_acc >= 0.90 && q4_sib_ret,
        q5_ms,
        q5_mc_acc,
        rg_mse,
        w_err,
        er_res,
        un_err,
        sl.sfpe_max_drift,
        sl.anchor_retention_rate,
        q5_mc_acc >= 0.88 && rg_mse < 0.25 && er_res < 1e-12 && sl.sfpe_max_drift == 0.0 && sl.anchor_retention_rate == 1.0,
        x_tp.rows,
        inf_ms,
        samples_per_sec,
        reload_exact
    );

    println!(
        "[Xavier Iron Rust Bench DONE] simd={} total_ms={:.2} q3_acc={:.4} ret={}/{} tp={:.1} samples/s",
        simd_name(),
        total_ms,
        q3_acc,
        ret_ok,
        ret_tot,
        samples_per_sec
    );
    0
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: xavier_iron --selftest | --selftest-seq | --benchmark <x12bin> <out.json> | --train-seq <x12seq> ...");
        std::process::exit(2);
    }
    match args[1].as_str() {
        "--selftest" => std::process::exit(run_selftest()),
        "--selftest-seq" => std::process::exit(run_selftest_seq()),
        "--benchmark" => {
            if args.len() < 4 {
                eprintln!("--benchmark requires <x12bin> <out.json>");
                std::process::exit(2);
            }
            std::process::exit(run_bench(&args[2], &args[3]));
        }
        "--train-seq" => {
            if args.len() < 3 {
                eprintln!("--train-seq requires <x12seq>");
                std::process::exit(2);
            }
            let corpus_path = &args[2];
            let mut steps = 450usize;
            let mut batch = 16usize;
            let mut lr = 0.004f32;
            let mut d_model = 64usize;
            let mut d_ff = 128usize;
            let mut max_k = 3usize;
            let mut max_seq = 320usize;
            let mut kl_w = 0.001f32;
            let mut pair_w = 1.0f32;
            let mut mem_margin = 0.15f32;
            let mut n_threads = thread::available_parallelism()
                .map(|p| p.get().clamp(1, 12))
                .unwrap_or(8);
            let mut save_path = String::new();
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--steps" => { i += 1; steps = args[i].parse().unwrap(); }
                    "--batch" => { i += 1; batch = args[i].parse().unwrap(); }
                    "--lr" => { i += 1; lr = args[i].parse().unwrap(); }
                    "--d-model" => { i += 1; d_model = args[i].parse().unwrap(); }
                    "--d-ff" => { i += 1; d_ff = args[i].parse().unwrap(); }
                    "--max-k" => { i += 1; max_k = args[i].parse().unwrap(); }
                    "--max-seq" => { i += 1; max_seq = args[i].parse().unwrap(); }
                    "--kl-weight" => { i += 1; kl_w = args[i].parse().unwrap(); }
                    "--pair-weight" => { i += 1; pair_w = args[i].parse().unwrap(); }
                    "--mem-margin" => { i += 1; mem_margin = args[i].parse().unwrap(); }
                    "--threads" => { i += 1; n_threads = args[i].parse().unwrap(); }
                    "--save" => { i += 1; save_path = args[i].clone(); }
                    _ => {}
                }
                i += 1;
            }
            let examples = load_x12seq(corpus_path).expect("load X12Q");
            let cfg = SeqConfig {
                vocab_size: 260,
                d_model,
                n_heads: 4,
                d_kv: 16,
                d_ff,
                max_thought_steps: max_k,
                max_seq,
                eps: 1e-5,
            };
            let mut model = XavierIronSeq::new(cfg, 12801);
            train_seq_corpus(
                &mut model,
                &examples,
                steps,
                batch,
                lr,
                kl_w,
                pair_w,
                mem_margin,
                n_threads,
                12801,
            );
            if !save_path.is_empty() {
                model.save_bin(&save_path).expect("save XIRS");
                println!(
                    "[train-iron-seq] SAVED {} hash={}",
                    save_path,
                    model.weight_hash()
                );
            }
        }
        other => {
            eprintln!("Unknown command: {other}");
            std::process::exit(2);
        }
    }
}

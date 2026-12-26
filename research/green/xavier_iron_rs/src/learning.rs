//! Autonomous noisy-label self-correction (4-fold OOF probe + Dual-Head Co-Teaching),
//! Orthogonal Procrustes rotation transfer, and verified learning pipeline for Xavier Iron.

#![allow(dead_code)]

use std::io::{self, Read, Write};

use crate::core::{
    accuracy_cls, cross_entropy_loss_grad, eval_acc, eval_mse, fit_clean_net, softmax_rows,
    ConceptSkillNet, LinearF, SkillEnsemble,
};
use crate::tensor::{
    eigh_sym, gemm_nn_f, gemm_tn_f, matmul_nn_d, matmul_nt_d, svd_thin, MatD, MatF, Rng,
};

#[derive(Clone, Debug)]
pub struct AffineAdapter {
    pub dim: usize,
    pub a: MatF,
    pub b: Vec<f32>,
}

impl AffineAdapter {
    pub fn new(dim: usize) -> Self {
        let mut a = MatF::zeros(dim, dim);
        for i in 0..dim {
            a.set(i, i, 1.0);
        }
        Self {
            dim,
            a,
            b: vec![0.0f32; dim],
        }
    }

    pub fn apply(&self, x: &MatF) -> MatF {
        let mut y = MatF::zeros(x.rows, self.dim);
        gemm_nn_f(x, &self.a, &mut y, false);
        for i in 0..y.rows {
            let r = y.row_mut(i);
            for j in 0..self.dim {
                r[j] += self.b[j];
            }
        }
        y
    }

    pub fn serialize<W: Write>(&self, w: &mut W) -> io::Result<()> {
        w.write_all(&(self.dim as u32).to_le_bytes())?;
        self.a.serialize(w)?;
        w.write_all(&(self.b.len() as u32).to_le_bytes())?;
        let bytes = unsafe {
            std::slice::from_raw_parts(self.b.as_ptr() as *const u8, self.b.len() * 4)
        };
        w.write_all(bytes)
    }

    pub fn deserialize<R: Read>(r: &mut R) -> io::Result<Self> {
        let mut b4 = [0u8; 4];
        r.read_exact(&mut b4)?;
        let dim = u32::from_le_bytes(b4) as usize;
        let a = MatF::deserialize(r)?;
        r.read_exact(&mut b4)?;
        let bl = u32::from_le_bytes(b4) as usize;
        let mut b = vec![0.0f32; bl];
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(b.as_mut_ptr() as *mut u8, b.len() * 4)
        };
        r.read_exact(bytes)?;
        Ok(Self { dim, a, b })
    }
}

#[derive(Clone, Debug, Default)]
pub struct AutoNoisyStats {
    pub est_noise_rate: f64,
    pub retained_samples: usize,
    pub self_relabeled: usize,
}

pub fn train_autonomous_noisy(
    x: &MatF,
    y: &[i64],
    out_dim: usize,
    seed: u64,
    warmup_steps: usize,
    coteach_steps: usize,
    max_forget_rate: f64,
) -> (SkillEnsemble, AutoNoisyStats) {
    let (n, d) = (x.rows, x.cols);
    let mut prng = Rng::new(seed + 11);
    let mut perm: Vec<usize> = (0..n).collect();
    prng.shuffle(&mut perm);

    // 1. 4-fold OOF heavily regularized linear probe
    let mut oof_probs = MatF::zeros(n, out_dim);
    for f in 0..4usize {
        let mut tr_i = Vec::new();
        let mut va_i = Vec::new();
        for i in 0..n {
            if i % 4 == f {
                va_i.push(perm[i]);
            } else {
                tr_i.push(perm[i]);
            }
        }
        let xt = x.select_rows(&tr_i);
        let xv = x.select_rows(&va_i);
        let yt: Vec<i64> = tr_i.iter().map(|&idx| y[idx]).collect();
        let mut lrng = Rng::new(seed + 100 + f as u64);
        let mut lp = LinearF::new(d, out_dim, &mut lrng);
        let mut logits = MatF::zeros(xt.rows, out_dim);
        let mut dlo = MatF::zeros(xt.rows, out_dim);
        for t in 1..=70 {
            lp.zero_grad();
            lp.forward(&xt, &mut logits);
            cross_entropy_loss_grad(&logits, &yt, &mut dlo, 0.06, None);
            lp.backward(&xt, &dlo, None);
            let bc1 = 1.0 - 0.9f32.powi(t);
            let bc2 = 1.0 - 0.999f32.powi(t);
            lp.adamw_step(0.04, 2.0, bc1, bc2, 0.9, 0.999, 1e-8);
        }
        let mut vlogits = MatF::zeros(xv.rows, out_dim);
        lp.forward(&xv, &mut vlogits);
        let vp = softmax_rows(&vlogits);
        for (i, &vi) in va_i.iter().enumerate() {
            oof_probs.row_mut(vi).copy_from_slice(vp.row(i));
        }
    }

    let mut raw_disagree = 0usize;
    for i in 0..n {
        let row = oof_probs.row(i);
        let mut pred = 0usize;
        let mut conf = row[0];
        for c in 1..out_dim {
            if row[c] > conf {
                conf = row[c];
                pred = c;
            }
        }
        if pred as i64 != y[i] && conf >= 0.56 {
            raw_disagree += 1;
        }
    }
    let est_noise = ((raw_disagree as f64 / n.max(1) as f64) * 1.15).clamp(0.0, max_forget_rate);

    // 2. Dual-head regularized residual warm-up
    let mut ma = ConceptSkillNet::new(d, 64, 32, out_dim, true, seed);
    let mut mb = ConceptSkillNet::new(d, 64, 32, out_dim, true, seed + 7919);
    ma.dropout_p = 0.35;
    mb.dropout_p = 0.35;
    let mut ra = Rng::new(seed + 17);
    let mut rb = Rng::new(seed + 37);
    let (mut z1, mut a1, mut z2, mut a2, mut da1, mut da2, mut out, mut dlo) = (
        MatF::zeros(n, 64),
        MatF::zeros(n, 64),
        MatF::zeros(n, 32),
        MatF::zeros(n, 32),
        MatF::zeros(n, 64),
        MatF::zeros(n, 32),
        MatF::zeros(n, out_dim),
        MatF::zeros(n, out_dim),
    );
    let (mut m1, mut m2) = (Vec::new(), Vec::new());

    for _t in 0..warmup_steps {
        ma.zero_grad();
        ma.forward_train_drop(x, &mut z1, &mut a1, &mut m1, &mut z2, &mut a2, &mut m2, &mut out, &mut ra);
        cross_entropy_loss_grad(&out, y, &mut dlo, 0.08, None);
        ma.backward_drop_scratch(x, &z1, &a1, &m1, &z2, &a2, &m2, &dlo, &mut da2, &mut da1);
        ma.adamw_step(0.022, 1.8);

        mb.zero_grad();
        mb.forward_train_drop(x, &mut z1, &mut a1, &mut m1, &mut z2, &mut a2, &mut m2, &mut out, &mut rb);
        cross_entropy_loss_grad(&out, y, &mut dlo, 0.08, None);
        mb.backward_drop_scratch(x, &z1, &a1, &m1, &z2, &a2, &m2, &dlo, &mut da2, &mut da1);
        mb.adamw_step(0.022, 1.8);
    }

    // 3. Co-Teaching progressive small-loss cross-selection
    let keep_base = (1.0 - est_noise * 0.75).max(0.65);
    let mut keep_k = n;
    let mut la = Vec::with_capacity(n);
    let mut lb = Vec::with_capacity(n);
    let mut order_a: Vec<usize> = (0..n).collect();
    let mut order_b: Vec<usize> = (0..n).collect();

    for step in 0..coteach_steps {
        let frac = ((step + 1) as f64) / (coteach_steps.max(1) as f64);
        let keep_frac = 1.0 - (1.0 - keep_base) * (frac * 1.2).min(1.0);
        keep_k = ((n as f64) * keep_frac).round().max(32.0).min(n as f64) as usize;

        ma.forward_train_drop(x, &mut z1, &mut a1, &mut m1, &mut z2, &mut a2, &mut m2, &mut out, &mut ra);
        cross_entropy_loss_grad(&out, y, &mut dlo, 0.0, Some(&mut la));
        mb.forward_train_drop(x, &mut z1, &mut a1, &mut m1, &mut z2, &mut a2, &mut m2, &mut out, &mut rb);
        cross_entropy_loss_grad(&out, y, &mut dlo, 0.0, Some(&mut lb));

        for i in 0..n {
            order_a[i] = i;
            order_b[i] = i;
        }
        order_a.sort_by(|&i, &j| lb[i].partial_cmp(&lb[j]).unwrap_or(std::cmp::Ordering::Equal));
        order_b.sort_by(|&i, &j| la[i].partial_cmp(&la[j]).unwrap_or(std::cmp::Ordering::Equal));

        let ia = &order_a[..keep_k];
        let ib = &order_b[..keep_k];
        let xa = x.select_rows(ia);
        let xb = x.select_rows(ib);
        let ya: Vec<i64> = ia.iter().map(|&idx| y[idx]).collect();
        let yb: Vec<i64> = ib.iter().map(|&idx| y[idx]).collect();

        ma.zero_grad();
        ma.forward_train_drop(&xa, &mut z1, &mut a1, &mut m1, &mut z2, &mut a2, &mut m2, &mut out, &mut ra);
        cross_entropy_loss_grad(&out, &ya, &mut dlo, 0.08, None);
        ma.backward_drop_scratch(&xa, &z1, &a1, &m1, &z2, &a2, &m2, &dlo, &mut da2, &mut da1);
        ma.adamw_step(0.022, 1.8);

        mb.zero_grad();
        mb.forward_train_drop(&xb, &mut z1, &mut a1, &mut m1, &mut z2, &mut a2, &mut m2, &mut out, &mut rb);
        cross_entropy_loss_grad(&out, &yb, &mut dlo, 0.08, None);
        mb.backward_drop_scratch(&xb, &z1, &a1, &m1, &z2, &a2, &m2, &dlo, &mut da2, &mut da1);
        mb.adamw_step(0.022, 1.8);
    }

    ma.dropout_p = 0.0;
    mb.dropout_p = 0.0;
    let ens = SkillEnsemble {
        members: vec![ma, mb],
    };
    let pa = softmax_rows(&ens.members[0].forward_infer(x));
    let pb = softmax_rows(&ens.members[1].forward_infer(x));
    let mut n_flip = 0usize;
    for i in 0..n {
        let mut pred = 0usize;
        let mut conf = 0.5 * (pa.get(i, 0) + pb.get(i, 0));
        for c in 1..out_dim {
            let pv = 0.5 * (pa.get(i, c) + pb.get(i, c));
            if pv > conf {
                conf = pv;
                pred = c;
            }
        }
        if pred as i64 != y[i] && conf >= 0.70 {
            n_flip += 1;
        }
    }
    (
        ens,
        AutoNoisyStats {
            est_noise_rate: est_noise,
            retained_samples: keep_k,
            self_relabeled: n_flip,
        },
    )
}

fn estimate_active_subspace(model: &SkillEnsemble, x: &MatF, y: &[i64], rank: usize) -> MatD {
    let (n, d) = (x.rows, x.cols);
    let grads = model.input_grad_margin(x);
    let mut lin_dir = vec![0.0f64; d];
    let mut g_mean = vec![0.0f64; d];
    let mut c_pos = MatD::zeros(d, d);
    let mut c_neg = MatD::zeros(d, d);
    let (mut n_pos, mut n_neg) = (0usize, 0usize);

    for i in 0..n {
        let ys = if y[i] == 1 { 1.0 } else { -1.0 };
        let xr = x.row(i);
        let gr = grads.row(i);
        for j in 0..d {
            lin_dir[j] += (xr[j] as f64) * ys;
            g_mean[j] += gr[j] as f64;
        }
        if y[i] == 1 {
            n_pos += 1;
            for a in 0..d {
                for b in 0..d {
                    c_pos.set(a, b, c_pos.get(a, b) + (xr[a] as f64) * (xr[b] as f64));
                }
            }
        } else {
            n_neg += 1;
            for a in 0..d {
                for b in 0..d {
                    c_neg.set(a, b, c_neg.get(a, b) + (xr[a] as f64) * (xr[b] as f64));
                }
            }
        }
    }
    let inv_n = 1.0 / (n.max(1) as f64);
    for v in &mut g_mean {
        *v *= inv_n;
    }

    let mut top_q = MatD::zeros(d, rank);
    if n_pos > 8 && n_neg > 8 {
        let mut diff_c = MatD::zeros(d, d);
        for a in 0..d {
            for b in 0..d {
                diff_c.set(
                    a,
                    b,
                    c_pos.get(a, b) / (n_pos as f64) - c_neg.get(a, b) / (n_neg as f64),
                );
            }
        }
        let (evals, evecs) = eigh_sym(&diff_c);
        let mut order: Vec<usize> = (0..d).collect();
        order.sort_by(|&a, &b| {
            evals[b]
                .abs()
                .partial_cmp(&evals[a].abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for r in 0..rank {
            for i in 0..d {
                top_q.set(i, r, evecs.get(i, order[r]));
            }
        }
    } else {
        for r in 0..rank.min(d) {
            top_q.set(r, r, 1.0);
        }
    }

    let mut mat = MatD::zeros(d, 2 + rank);
    for i in 0..d {
        mat.set(i, 0, lin_dir[i]);
        mat.set(i, 1, g_mean[i]);
        for r in 0..rank {
            mat.set(i, 2 + r, top_q.get(i, r));
        }
    }
    let svd = svd_thin(&mat);
    let mut basis = MatD::zeros(d, rank);
    for i in 0..d {
        for r in 0..rank {
            basis.set(i, r, svd.u.get(i, r));
        }
    }
    basis
}

fn ensemble_input_grad_ce(ens: &SkillEnsemble, z: &MatF, w: &[i64]) -> MatF {
    let lo = ens.forward(z);
    let mut dlo = MatF::zeros(z.rows, lo.cols);
    cross_entropy_loss_grad(&lo, w, &mut dlo, 0.0, None);
    let inv_m = 1.0 / (ens.members.len() as f32);
    for v in &mut dlo.data {
        *v *= inv_m;
    }
    let mut dz_tot = MatF::zeros(z.rows, z.cols);
    for m in &ens.members {
        let g = m.input_grad_from_dlogits(z, &dlo);
        for i in 0..dz_tot.data.len() {
            dz_tot.data[i] += g.data[i];
        }
    }
    dz_tot
}

fn fit_procrustes_adapter(
    old_model: &SkillEnsemble,
    v: &MatF,
    w: &[i64],
    steps: usize,
    lr: f32,
    orth_weight: f32,
    shift_weight: f32,
) -> (AffineAdapter, f64) {
    let d = v.cols;
    let mut ad = AffineAdapter::new(d);

    let mut probe = ConceptSkillNet::new(d, 48, 24, 2, true, 12345);
    fit_clean_net(&mut probe, v, Some(w), None, false, 32, 0.01, 0.03, 0.0, 12345);
    let p_ens = SkillEnsemble {
        members: vec![probe],
    };
    let b_new = estimate_active_subspace(&p_ens, v, w, 3);

    let mut grng = Rng::new(12345);
    let mut x_ref = MatF::zeros(512, d);
    for val in &mut x_ref.data {
        *val = grng.normal01() as f32;
    }
    let y_old = old_model.predict_cls(&x_ref);
    let b_old = estimate_active_subspace(old_model, &x_ref, &y_old, 3);

    let p_new = matmul_nt_d(&b_new, &b_new);
    let p_old = matmul_nt_d(&b_old, &b_old);
    let mut i_new = MatD::zeros(d, d);
    let mut i_old = MatD::zeros(d, d);
    for i in 0..d {
        for j in 0..d {
            let eye = if i == j { 1.0 } else { 0.0 };
            i_new.set(i, j, eye - p_new.get(i, j));
            i_old.set(i, j, eye - p_old.get(i, j));
        }
    }
    let p_comp = matmul_nn_d(&i_new, &i_old);

    let mut best_a = ad.a.clone();
    let mut best_sc = eval_acc(old_model, v, w);
    for mask in 0..8usize {
        let mut b_ns = MatD::zeros(d, 3);
        for r in 0..3usize {
            let sgn = if ((mask >> r) & 1) != 0 { -1.0 } else { 1.0 };
            for i in 0..d {
                b_ns.set(i, r, b_new.get(i, r) * sgn);
            }
        }
        let mut m_core = matmul_nt_d(&b_ns, &b_old);
        for i in 0..d * d {
            m_core.data[i] += p_comp.data[i];
        }
        let svd = svd_thin(&m_core);
        let q = matmul_nt_d(&svd.u, &svd.v).to_mat_f();
        let mut vx = MatF::zeros(v.rows, d);
        gemm_nn_f(v, &q, &mut vx, false);
        let sc = eval_acc(old_model, &vx, w);
        if sc > best_sc {
            best_sc = sc;
            best_a = q;
        }
    }
    ad.a = best_a;

    // Orthogonally regularized Adam refinement of (A, b)
    let mut ma = MatF::zeros(d, d);
    let mut va = MatF::zeros(d, d);
    let mut mb = vec![0.0f32; d];
    let mut vb = vec![0.0f32; d];
    let mut ga = MatF::zeros(d, d);
    let mut ata = MatF::zeros(d, d);
    let mut g_orth = MatF::zeros(d, d);
    for t in 1..=steps {
        let z = ad.apply(v);
        let dz = ensemble_input_grad_ce(old_model, &z, w);
        gemm_tn_f(v, &dz, &mut ga, false);
        let mut gb = vec![0.0f32; d];
        for i in 0..dz.rows {
            for j in 0..d {
                gb[j] += dz.get(i, j);
            }
        }
        gemm_tn_f(&ad.a, &ad.a, &mut ata, false);
        for i in 0..d {
            ata.set(i, i, ata.get(i, i) - 1.0);
        }
        gemm_nn_f(&ad.a, &ata, &mut g_orth, false);
        for i in 0..d * d {
            ga.data[i] += 4.0 * orth_weight * g_orth.data[i];
        }
        for i in 0..d {
            gb[i] += 2.0 * shift_weight * ad.b[i];
        }
        let bc1 = 1.0 - 0.9f32.powi(t as i32);
        let bc2 = 1.0 - 0.999f32.powi(t as i32);
        for i in 0..d * d {
            let g = ga.data[i];
            ma.data[i] = 0.9 * ma.data[i] + 0.1 * g;
            va.data[i] = 0.999 * va.data[i] + 0.001 * g * g;
            ad.a.data[i] -= lr * (ma.data[i] / bc1) / ((va.data[i] / bc2).sqrt() + 1e-8);
        }
        for i in 0..d {
            let g = gb[i];
            mb[i] = 0.9 * mb[i] + 0.1 * g;
            vb[i] = 0.999 * vb[i] + 0.001 * g * g;
            ad.b[i] -= lr * (mb[i] / bc1) / ((vb[i] / bc2).sqrt() + 1e-8);
        }
    }
    let val_acc = eval_acc(old_model, &ad.apply(v), w);
    (ad, val_acc)
}

#[derive(Clone, Debug)]
pub struct TransferResult {
    pub matched: bool,
    pub head_idx: i64,
    pub adapter: AffineAdapter,
    pub shared_audit: f64,
    pub agreement: f64,
    pub mode: String,
}

impl TransferResult {
    pub fn none(dim: usize) -> Self {
        Self {
            matched: false,
            head_idx: -1,
            adapter: AffineAdapter::new(dim),
            shared_audit: 0.0,
            agreement: 0.0,
            mode: "none".to_string(),
        }
    }
}

pub fn find_transferable_skill(
    heads: &[SkillEnsemble],
    head_task_types: &[String],
    v: &MatF,
    w: &[i64],
    a: &MatF,
    b: &[i64],
    local_model: &SkillEnsemble,
    local_audit: f64,
    task_type: &str,
) -> TransferResult {
    let mut res = TransferResult::none(v.cols);
    if task_type != "binary" || heads.is_empty() {
        return res;
    }
    let bin_idx: Vec<usize> = head_task_types
        .iter()
        .enumerate()
        .filter_map(|(i, t)| if t == "binary" { Some(i) } else { None })
        .collect();
    if bin_idx.is_empty() {
        return res;
    }

    let mut raw_scores: Vec<(usize, f64)> = bin_idx
        .iter()
        .map(|&idx| (idx, eval_acc(&heads[idx], v, w)))
        .collect();
    raw_scores.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap_or(std::cmp::Ordering::Equal));
    let (best_i, best_raw) = raw_scores[0];

    let mut best_ad = AffineAdapter::new(v.cols);
    let mut best_val = 0.0f64;
    let mut best_idx = -1i64;
    let mut best_mode = "none".to_string();

    if best_raw >= 0.78 {
        let mut shift = vec![0.0f32; v.cols];
        let mut ms = vec![0.0f32; v.cols];
        let mut vs = vec![0.0f32; v.cols];
        for t in 1..=28 {
            let mut vs_mat = v.clone();
            for i in 0..v.rows {
                for j in 0..v.cols {
                    vs_mat.set(i, j, vs_mat.get(i, j) + shift[j]);
                }
            }
            let dz = ensemble_input_grad_ce(&heads[best_i], &vs_mat, w);
            let mut gs = vec![0.0f32; v.cols];
            for i in 0..dz.rows {
                for j in 0..v.cols {
                    gs[j] += dz.get(i, j);
                }
            }
            for j in 0..v.cols {
                gs[j] += 0.1 * shift[j];
            }
            let bc1 = 1.0 - 0.9f32.powi(t);
            let bc2 = 1.0 - 0.999f32.powi(t);
            for j in 0..v.cols {
                ms[j] = 0.9 * ms[j] + 0.1 * gs[j];
                vs[j] = 0.999 * vs[j] + 0.001 * gs[j] * gs[j];
                shift[j] -= 0.035 * (ms[j] / bc1) / ((vs[j] / bc2).sqrt() + 1e-8);
            }
        }
        let mut ad = AffineAdapter::new(v.cols);
        ad.b = shift;
        let mut sc = eval_acc(&heads[best_i], &ad.apply(v), w);
        if sc < best_raw {
            ad.b.fill(0.0);
            sc = best_raw;
        }
        best_ad = ad;
        best_idx = best_i as i64;
        best_val = sc;
        best_mode = "translation".to_string();
    }

    if best_val < 0.91 {
        let cands: Vec<usize> = raw_scores.iter().take(4).map(|x| x.0).collect();
        for ci in cands {
            let (ad_r, val_sc) = fit_procrustes_adapter(&heads[ci], v, w, 75, 0.035, 0.08, 0.04);
            if val_sc > best_val {
                best_val = val_sc;
                best_ad = ad_r;
                best_idx = ci as i64;
                best_mode = "procrustes_rotation".to_string();
            }
        }
    }

    if best_idx < 0 {
        return res;
    }
    let za = best_ad.apply(a);
    let old_p = heads[best_idx as usize].predict_cls(&za);
    let loc_p = local_model.predict_cls(a);
    let sh_aud = accuracy_cls(&old_p, b);
    let agree = accuracy_cls(&old_p, &loc_p);
    let matched = sh_aud >= 0.88 && agree >= 0.88 && (local_audit - sh_aud) <= 0.025;
    res.matched = matched;
    res.head_idx = best_idx;
    if matched {
        res.adapter = best_ad;
    }
    res.shared_audit = sh_aud;
    res.agreement = agree;
    res.mode = best_mode;
    res
}

pub struct LearnPipelineResult {
    pub selected: SkillEnsemble,
    pub draft_audit: f64,
    pub corrected_audit: f64,
    pub accepted: bool,
    pub auto_stats: AutoNoisyStats,
}

#[allow(clippy::too_many_arguments)]
pub fn learn_verified_and_correct(
    x_noisy: &MatF,
    y_noisy_cls: Option<&[i64]>,
    y_noisy_reg: Option<&MatF>,
    v: Option<&MatF>,
    w_cls: Option<&[i64]>,
    w_reg: Option<&MatF>,
    a: Option<&MatF>,
    b_cls: Option<&[i64]>,
    b_reg: Option<&MatF>,
    task_type: &str,
    out_dim: usize,
    seed: u64,
) -> LearnPipelineResult {
    if task_type == "regression" {
        let mut net = ConceptSkillNet::new(x_noisy.cols, 96, 48, out_dim, true, seed);
        fit_clean_net(&mut net, x_noisy, None, y_noisy_reg, true, 140, 0.008, 0.01, 0.0, seed);
        if let (Some(xv), Some(wr)) = (v, w_reg) {
            fit_clean_net(&mut net, xv, None, Some(wr), true, 100, 0.005, 0.01, 0.0, seed + 19);
        }
        let ens = SkillEnsemble { members: vec![net] };
        let mse = match (a, b_reg) {
            (Some(xa), Some(br)) => eval_mse(&ens, xa, br),
            _ => 0.0,
        };
        return LearnPipelineResult {
            selected: ens,
            draft_audit: -mse,
            corrected_audit: -mse,
            accepted: true,
            auto_stats: AutoNoisyStats::default(),
        };
    }

    let yn = y_noisy_cls.expect("cls labels");
    let (draft, auto_stats) = train_autonomous_noisy(x_noisy, yn, out_dim, seed, 45, 55, 0.32);
    let draft_audit = match (a, b_cls) {
        (Some(xa), Some(ba)) => eval_acc(&draft, xa, ba),
        _ => 0.0,
    };

    if let (Some(xv), Some(wv)) = (v, w_cls) {
        // Fit two clean/corrected members on verified batch and keep if audit improves
        let mut c1 = ConceptSkillNet::new(x_noisy.cols, 96, 48, out_dim, true, seed + 13);
        let mut c2 = ConceptSkillNet::new(x_noisy.cols, 96, 48, out_dim, true, seed + 91);
        fit_clean_net(&mut c1, xv, Some(wv), None, false, 110, 0.006, 0.02, 0.0, seed + 13);
        fit_clean_net(&mut c2, xv, Some(wv), None, false, 110, 0.006, 0.02, 0.0, seed + 91);
        let corrected = SkillEnsemble {
            members: vec![c1, c2],
        };
        let corr_audit = match (a, b_cls) {
            (Some(xa), Some(ba)) => eval_acc(&corrected, xa, ba),
            _ => eval_acc(&corrected, xv, wv),
        };
        if corr_audit >= draft_audit {
            return LearnPipelineResult {
                selected: corrected,
                draft_audit,
                corrected_audit: corr_audit,
                accepted: true,
                auto_stats,
            };
        }
    }

    LearnPipelineResult {
        selected: draft,
        draft_audit,
        corrected_audit: draft_audit,
        accepted: false,
        auto_stats,
    }
}

//! Zero-forgetting continual neural core for Xavier Iron (pure Rust):
//! - `ConceptSkillNet`: AVX2+FMA SiLU MLP + optional linear skip, AdamW, binary `XIRN` IO
//! - `SkillEnsemble`: multi-member logit-averaged skill head
//! - `UnifiedContinualTrunkD`: exact `f64` SFPE width expansion + NullspaceGNP projection
//! - `FastDeltaKVBankD`: associative delta-rule KV bank with single-pass tombstone erasure

#![allow(dead_code)]

use std::io::{self, Read, Write};
use std::thread;

use crate::tensor::{
    gemm_nn_f, gemm_nt_f_bias, gemm_tn_f, qr_reduced, sigmoid_f,
    silu_bwd_inplace_f, silu_inplace_f, svd_thin, MatD, MatF, Rng,
};

#[derive(Clone, Debug)]
pub struct LinearF {
    pub in_dim: usize,
    pub out_dim: usize,
    pub w: MatF, // [out, in]
    pub b: Vec<f32>,
    pub gw: MatF,
    pub gb: Vec<f32>,
    pub m_w: Vec<f32>,
    pub v_w: Vec<f32>,
    pub m_b: Vec<f32>,
    pub v_b: Vec<f32>,
}

impl LinearF {
    pub fn new(in_dim: usize, out_dim: usize, rng: &mut Rng) -> Self {
        let mut w = MatF::zeros(out_dim, in_dim);
        let bound = (1.0 / (in_dim.max(1) as f64)).sqrt() as f32;
        for v in &mut w.data {
            *v = ((rng.uniform01() * 2.0 - 1.0) as f32) * bound;
        }
        let mut b = vec![0.0f32; out_dim];
        for v in &mut b {
            *v = ((rng.uniform01() * 2.0 - 1.0) as f32) * bound;
        }
        let nw = out_dim * in_dim;
        Self {
            in_dim,
            out_dim,
            w,
            b,
            gw: MatF::zeros(out_dim, in_dim),
            gb: vec![0.0f32; out_dim],
            m_w: vec![0.0f32; nw],
            v_w: vec![0.0f32; nw],
            m_b: vec![0.0f32; out_dim],
            v_b: vec![0.0f32; out_dim],
        }
    }

    pub fn zero_grad(&mut self) {
        self.gw.data.fill(0.0);
        self.gb.fill(0.0);
    }

    pub fn forward(&self, x: &MatF, out: &mut MatF) {
        gemm_nt_f_bias(x, &self.w, out, Some(&self.b), false);
    }

    pub fn backward(&mut self, x: &MatF, dy: &MatF, dx: Option<&mut MatF>) {
        // gw += dy^T @ x
        gemm_tn_f(dy, x, &mut self.gw, true);
        for i in 0..dy.rows {
            let row = dy.row(i);
            for j in 0..self.out_dim {
                self.gb[j] += row[j];
            }
        }
        if let Some(dx_mat) = dx {
            gemm_nn_f(dy, &self.w, dx_mat, false);
        }
    }

    pub fn adamw_step(&mut self, lr: f32, wd: f32, bc1: f32, bc2: f32, b1: f32, b2: f32, eps: f32) {
        let onemb1 = 1.0 - b1;
        let onemb2 = 1.0 - b2;
        let wd_fac = 1.0 - lr * wd;
        for i in 0..self.w.data.len() {
            let g = self.gw.data[i];
            let m = b1 * self.m_w[i] + onemb1 * g;
            let v = b2 * self.v_w[i] + onemb2 * g * g;
            self.m_w[i] = m;
            self.v_w[i] = v;
            let mh = m / bc1;
            let vh = v / bc2;
            self.w.data[i] = self.w.data[i] * wd_fac - lr * mh / (vh.sqrt() + eps);
        }
        for i in 0..self.b.len() {
            let g = self.gb[i];
            let m = b1 * self.m_b[i] + onemb1 * g;
            let v = b2 * self.v_b[i] + onemb2 * g * g;
            self.m_b[i] = m;
            self.v_b[i] = v;
            let mh = m / bc1;
            let vh = v / bc2;
            self.b[i] -= lr * mh / (vh.sqrt() + eps);
        }
    }

    pub fn reset_adam(&mut self) {
        self.m_w.fill(0.0);
        self.v_w.fill(0.0);
        self.m_b.fill(0.0);
        self.v_b.fill(0.0);
    }

    pub fn serialize<W: Write>(&self, w: &mut W) -> io::Result<()> {
        self.w.serialize(w)?;
        w.write_all(&(self.b.len() as u32).to_le_bytes())?;
        let bytes = unsafe {
            std::slice::from_raw_parts(self.b.as_ptr() as *const u8, self.b.len() * 4)
        };
        w.write_all(bytes)
    }

    pub fn deserialize<R: Read>(r: &mut R) -> io::Result<Self> {
        let w = MatF::deserialize(r)?;
        let mut b4 = [0u8; 4];
        r.read_exact(&mut b4)?;
        let blen = u32::from_le_bytes(b4) as usize;
        let mut b = vec![0f32; blen];
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(b.as_mut_ptr() as *mut u8, b.len() * 4)
        };
        r.read_exact(bytes)?;
        let (out_dim, in_dim) = (w.rows, w.cols);
        let nw = out_dim * in_dim;
        Ok(Self {
            in_dim,
            out_dim,
            w,
            b,
            gw: MatF::zeros(out_dim, in_dim),
            gb: vec![0.0f32; out_dim],
            m_w: vec![0.0f32; nw],
            v_w: vec![0.0f32; nw],
            m_b: vec![0.0f32; out_dim],
            v_b: vec![0.0f32; out_dim],
        })
    }
}

#[derive(Clone, Debug)]
pub struct ConceptSkillNet {
    pub in_dim: usize,
    pub h1: usize,
    pub h2: usize,
    pub out_dim: usize,
    pub use_skip: bool,
    pub dropout_p: f32,
    pub fc1: LinearF,
    pub fc2: LinearF,
    pub fc3: LinearF,
    pub skip: LinearF,
    step_t: usize,
}

impl ConceptSkillNet {
    pub fn new(in_dim: usize, h1: usize, h2: usize, out_dim: usize, use_skip: bool, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let fc1 = LinearF::new(in_dim, h1, &mut rng);
        let fc2 = LinearF::new(h1, h2, &mut rng);
        let fc3 = LinearF::new(h2, out_dim, &mut rng);
        let skip = LinearF::new(in_dim, out_dim, &mut rng);
        Self {
            in_dim,
            h1,
            h2,
            out_dim,
            use_skip,
            dropout_p: 0.0,
            fc1,
            fc2,
            fc3,
            skip,
            step_t: 0,
        }
    }

    pub fn param_count(&self) -> usize {
        let mut n = self.fc1.w.data.len()
            + self.fc1.b.len()
            + self.fc2.w.data.len()
            + self.fc2.b.len()
            + self.fc3.w.data.len()
            + self.fc3.b.len();
        if self.use_skip {
            n += self.skip.w.data.len() + self.skip.b.len();
        }
        n
    }

    pub fn forward_infer(&self, x: &MatF) -> MatF {
        let n = x.rows;
        if n >= 4096 {
            // L2-cache-tiled multithreaded AVX2+FMA 4x2 inference directly on row-major weights
            let n_threads = thread::available_parallelism()
                .map(|p| p.get().clamp(1, 16))
                .unwrap_or(8);
            let chunk_rows = 256usize;
            let mut out = MatF::zeros(n, self.out_dim);
            let out_slice = out.data.as_mut_slice();
            let stride = self.out_dim;

            thread::scope(|s| {
                let per_thread = (n + n_threads - 1) / n_threads;
                let mut rem = out_slice;
                for tid in 0..n_threads {
                    let r0 = tid * per_thread;
                    if r0 >= n {
                        break;
                    }
                    let r1 = (r0 + per_thread).min(n);
                    let len = (r1 - r0) * stride;
                    let (mine, rest) = rem.split_at_mut(len);
                    rem = rest;

                    let fc1 = &self.fc1;
                    let fc2 = &self.fc2;
                    let fc3 = &self.fc3;
                    let skip = if self.use_skip { Some(&self.skip) } else { None };
                    let xdata = &x.data;
                    let id = self.in_dim;
                    let h1 = self.h1;
                    let h2 = self.h2;
                    let od = self.out_dim;

                    s.spawn(move || {
                        let mut a1 = MatF::zeros(chunk_rows, h1);
                        let mut a2 = MatF::zeros(chunk_rows, h2);
                        let mut yo = MatF::zeros(chunk_rows, od);
                        let mut xb = MatF::zeros(chunk_rows, id);

                        let mut rs = r0;
                        while rs < r1 {
                            let bs = (r1 - rs).min(chunk_rows);
                            xb.rows = bs;
                            xb.data[..bs * id].copy_from_slice(&xdata[rs * id..(rs + bs) * id]);
                            a1.rows = bs;
                            a2.rows = bs;
                            yo.rows = bs;
                            gemm_nt_f_bias(&xb, &fc1.w, &mut a1, Some(&fc1.b), false);
                            silu_inplace_f(&mut a1.data[..bs * h1]);
                            gemm_nt_f_bias(&a1, &fc2.w, &mut a2, Some(&fc2.b), false);
                            silu_inplace_f(&mut a2.data[..bs * h2]);
                            gemm_nt_f_bias(&a2, &fc3.w, &mut yo, Some(&fc3.b), false);
                            if let Some(sk_l) = skip {
                                gemm_nt_f_bias(&xb, &sk_l.w, &mut yo, Some(&sk_l.b), true);
                            }
                            let dst_off = (rs - r0) * od;
                            mine[dst_off..dst_off + bs * od].copy_from_slice(&yo.data[..bs * od]);
                            rs += bs;
                        }
                    });
                }
            });
            return out;
        }

        let mut z1 = MatF::zeros(n, self.h1);
        let mut z2 = MatF::zeros(n, self.h2);
        let mut out = MatF::zeros(n, self.out_dim);
        self.fc1.forward(x, &mut z1);
        silu_inplace_f(&mut z1.data);
        self.fc2.forward(&z1, &mut z2);
        silu_inplace_f(&mut z2.data);
        self.fc3.forward(&z2, &mut out);
        if self.use_skip {
            gemm_nt_f_bias(x, &self.skip.w, &mut out, Some(&self.skip.b), true);
        }
        out
    }

    pub fn forward_train(
        &self,
        x: &MatF,
        z1: &mut MatF,
        a1: &mut MatF,
        z2: &mut MatF,
        a2: &mut MatF,
        out: &mut MatF,
    ) {
        self.fc1.forward(x, z1);
        a1.rows = z1.rows;
        a1.cols = z1.cols;
        a1.data.resize(z1.data.len(), 0.0);
        a1.data.copy_from_slice(&z1.data);
        silu_inplace_f(&mut a1.data);
        self.fc2.forward(a1, z2);
        a2.rows = z2.rows;
        a2.cols = z2.cols;
        a2.data.resize(z2.data.len(), 0.0);
        a2.data.copy_from_slice(&z2.data);
        silu_inplace_f(&mut a2.data);
        self.fc3.forward(a2, out);
        if self.use_skip {
            gemm_nt_f_bias(x, &self.skip.w, out, Some(&self.skip.b), true);
        }
    }

    pub fn zero_grad(&mut self) {
        self.fc1.zero_grad();
        self.fc2.zero_grad();
        self.fc3.zero_grad();
        if self.use_skip {
            self.skip.zero_grad();
        }
    }

    pub fn backward_scratch(
        &mut self,
        x: &MatF,
        z1: &MatF,
        a1: &MatF,
        z2: &MatF,
        a2: &MatF,
        dout: &MatF,
        da2: &mut MatF,
        da1: &mut MatF,
    ) {
        self.fc3.backward(a2, dout, Some(da2));
        if self.use_skip {
            self.skip.backward(x, dout, None);
        }
        silu_bwd_inplace_f(&z2.data, &mut da2.data);
        self.fc2.backward(a1, da2, Some(da1));
        silu_bwd_inplace_f(&z1.data, &mut da1.data);
        self.fc1.backward(x, da1, None);
    }

    pub fn backward(
        &mut self,
        x: &MatF,
        z1: &MatF,
        a1: &MatF,
        z2: &MatF,
        a2: &MatF,
        dout: &MatF,
    ) {
        let mut da2 = MatF::zeros(a2.rows, a2.cols);
        let mut da1 = MatF::zeros(a1.rows, a1.cols);
        self.backward_scratch(x, z1, a1, z2, a2, dout, &mut da2, &mut da1);
    }

    pub fn adamw_step(&mut self, lr: f32, wd: f32) {
        self.step_t += 1;
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - b1.powi(self.step_t as i32);
        let bc2 = 1.0 - b2.powi(self.step_t as i32);
        self.fc1.adamw_step(lr, wd, bc1, bc2, b1, b2, eps);
        self.fc2.adamw_step(lr, wd, bc1, bc2, b1, b2, eps);
        self.fc3.adamw_step(lr, wd, bc1, bc2, b1, b2, eps);
        if self.use_skip {
            self.skip.adamw_step(lr, wd, bc1, bc2, b1, b2, eps);
        }
    }

    pub fn serialize<W: Write>(&self, w: &mut W) -> io::Result<()> {
        w.write_all(b"XIRN")?;
        w.write_all(&1u32.to_le_bytes())?;
        w.write_all(&(self.in_dim as u32).to_le_bytes())?;
        w.write_all(&(self.h1 as u32).to_le_bytes())?;
        w.write_all(&(self.h2 as u32).to_le_bytes())?;
        w.write_all(&(self.out_dim as u32).to_le_bytes())?;
        w.write_all(&(if self.use_skip { 1u32 } else { 0u32 }).to_le_bytes())?;
        self.fc1.serialize(w)?;
        self.fc2.serialize(w)?;
        self.fc3.serialize(w)?;
        if self.use_skip {
            self.skip.serialize(w)?;
        }
        Ok(())
    }

    pub fn deserialize<R: Read>(r: &mut R) -> io::Result<Self> {
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != b"XIRN" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad XIRN magic"));
        }
        let mut b4 = [0u8; 4];
        let mut ru32 = |rd: &mut R| -> io::Result<usize> {
            rd.read_exact(&mut b4)?;
            Ok(u32::from_le_bytes(b4) as usize)
        };
        let _ver = ru32(r)?;
        let in_dim = ru32(r)?;
        let h1 = ru32(r)?;
        let h2 = ru32(r)?;
        let out_dim = ru32(r)?;
        let use_skip = ru32(r)? != 0;
        let fc1 = LinearF::deserialize(r)?;
        let fc2 = LinearF::deserialize(r)?;
        let fc3 = LinearF::deserialize(r)?;
        let skip = if use_skip {
            LinearF::deserialize(r)?
        } else {
            let mut rng = Rng::new(1);
            LinearF::new(in_dim, out_dim, &mut rng)
        };
        Ok(Self {
            in_dim,
            h1,
            h2,
            out_dim,
            use_skip,
            dropout_p: 0.0,
            fc1,
            fc2,
            fc3,
            skip,
            step_t: 0,
        })
    }
}

pub fn fit_clean_net(
    net: &mut ConceptSkillNet,
    x: &MatF,
    y_cls: Option<&[i64]>,
    y_reg: Option<&MatF>,
    is_reg: bool,
    steps: usize,
    lr: f32,
    wd: f32,
    label_smoothing: f32,
    _seed: u64,
) {
    let n = x.rows;
    if n == 0 || steps == 0 {
        return;
    }
    let od = net.out_dim;
    let mut z1 = MatF::zeros(n, net.h1);
    let mut a1 = MatF::zeros(n, net.h1);
    let mut z2 = MatF::zeros(n, net.h2);
    let mut a2 = MatF::zeros(n, net.h2);
    let mut da1 = MatF::zeros(n, net.h1);
    let mut da2 = MatF::zeros(n, net.h2);
    let mut out = MatF::zeros(n, od);
    let mut dout = MatF::zeros(n, od);
    let inv_n = 1.0 / (n as f32);

    for _st in 0..steps {
        net.forward_train(x, &mut z1, &mut a1, &mut z2, &mut a2, &mut out);
        if is_reg {
            let yr = y_reg.expect("regression target missing");
            let inv_tot = 2.0 / ((n * od) as f32);
            for i in 0..(n * od) {
                dout.data[i] = (out.data[i] - yr.data[i]) * inv_tot;
            }
        } else {
            let yc = y_cls.expect("classification target missing");
            let smooth = label_smoothing / (od as f32);
            let on = 1.0 - label_smoothing + smooth;
            for i in 0..n {
                let row = out.row(i);
                let mut mx = row[0];
                for j in 1..od {
                    mx = mx.max(row[j]);
                }
                let mut sum = 0.0f32;
                let drow = dout.row_mut(i);
                for j in 0..od {
                    let e = (row[j] - mx).exp();
                    drow[j] = e;
                    sum += e;
                }
                let inv_s = 1.0 / sum;
                let tgt = yc[i] as usize;
                for j in 0..od {
                    let p = drow[j] * inv_s;
                    let t = if j == tgt { on } else { smooth };
                    drow[j] = (p - t) * inv_n;
                }
            }
        }
        net.zero_grad();
        net.backward_scratch(x, &z1, &a1, &z2, &a2, &dout, &mut da2, &mut da1);
        net.adamw_step(lr, wd);
    }
}

pub fn cross_entropy_loss_grad(
    logits: &MatF,
    y: &[i64],
    dlogits: &mut MatF,
    label_smoothing: f32,
    per_sample: Option<&mut Vec<f32>>,
) {
    let n = logits.rows;
    let od = logits.cols;
    if dlogits.rows != n || dlogits.cols != od {
        *dlogits = MatF::zeros(n, od);
    }
    let inv_n = 1.0 / (n.max(1) as f32);
    let smooth = label_smoothing / (od as f32);
    let on = 1.0 - label_smoothing + smooth;
    if let Some(ps) = per_sample {
        ps.resize(n, 0.0);
        for i in 0..n {
            let row = logits.row(i);
            let mut mx = row[0];
            for j in 1..od {
                mx = mx.max(row[j]);
            }
            let mut sum = 0.0f32;
            let drow = dlogits.row_mut(i);
            for j in 0..od {
                let e = (row[j] - mx).exp();
                drow[j] = e;
                sum += e;
            }
            let inv_s = 1.0 / sum;
            let tgt = y[i] as usize;
            let mut loss_i = 0.0f32;
            for j in 0..od {
                let p = drow[j] * inv_s;
                let t = if j == tgt { on } else { smooth };
                if t > 0.0 {
                    loss_i -= t * p.max(1e-12).ln();
                }
                drow[j] = (p - t) * inv_n;
            }
            ps[i] = loss_i;
        }
    } else {
        for i in 0..n {
            let row = logits.row(i);
            let mut mx = row[0];
            for j in 1..od {
                mx = mx.max(row[j]);
            }
            let mut sum = 0.0f32;
            let drow = dlogits.row_mut(i);
            for j in 0..od {
                let e = (row[j] - mx).exp();
                drow[j] = e;
                sum += e;
            }
            let inv_s = 1.0 / sum;
            let tgt = y[i] as usize;
            for j in 0..od {
                let p = drow[j] * inv_s;
                let t = if j == tgt { on } else { smooth };
                drow[j] = (p - t) * inv_n;
            }
        }
    }
}

pub fn softmax_rows(logits: &MatF) -> MatF {
    let mut out = MatF::zeros(logits.rows, logits.cols);
    let od = logits.cols;
    for i in 0..logits.rows {
        let row = logits.row(i);
        let mut mx = row[0];
        for j in 1..od {
            mx = mx.max(row[j]);
        }
        let mut sum = 0.0f32;
        let orow = out.row_mut(i);
        for j in 0..od {
            let e = (row[j] - mx).exp();
            orow[j] = e;
            sum += e;
        }
        let inv = 1.0 / sum;
        for j in 0..od {
            orow[j] *= inv;
        }
    }
    out
}

pub fn eval_mse(ens: &SkillEnsemble, x: &MatF, y: &MatF) -> f64 {
    let pred = ens.forward(x);
    let mut s = 0.0f64;
    for i in 0..pred.data.len() {
        let d = (pred.data[i] as f64) - (y.data[i] as f64);
        s += d * d;
    }
    s / (pred.data.len().max(1) as f64)
}

impl ConceptSkillNet {
    pub fn forward_train_drop(
        &self,
        x: &MatF,
        z1: &mut MatF,
        a1: &mut MatF,
        m1: &mut Vec<f32>,
        z2: &mut MatF,
        a2: &mut MatF,
        m2: &mut Vec<f32>,
        out: &mut MatF,
        rng: &mut Rng,
    ) {
        self.fc1.forward(x, z1);
        a1.rows = z1.rows;
        a1.cols = z1.cols;
        a1.data.resize(z1.data.len(), 0.0);
        a1.data.copy_from_slice(&z1.data);
        silu_inplace_f(&mut a1.data);
        let p = self.dropout_p;
        if p > 0.0 {
            let keep = 1.0 - p;
            let scale = 1.0 / keep;
            m1.resize(a1.data.len(), 0.0);
            for i in 0..a1.data.len() {
                let m = if (rng.uniform01() as f32) < keep { scale } else { 0.0 };
                m1[i] = m;
                a1.data[i] *= m;
            }
        } else {
            m1.clear();
        }
        self.fc2.forward(a1, z2);
        a2.rows = z2.rows;
        a2.cols = z2.cols;
        a2.data.resize(z2.data.len(), 0.0);
        a2.data.copy_from_slice(&z2.data);
        silu_inplace_f(&mut a2.data);
        if p > 0.0 {
            let keep = 1.0 - p;
            let scale = 1.0 / keep;
            m2.resize(a2.data.len(), 0.0);
            for i in 0..a2.data.len() {
                let m = if (rng.uniform01() as f32) < keep { scale } else { 0.0 };
                m2[i] = m;
                a2.data[i] *= m;
            }
        } else {
            m2.clear();
        }
        self.fc3.forward(a2, out);
        if self.use_skip {
            gemm_nt_f_bias(x, &self.skip.w, out, Some(&self.skip.b), true);
        }
    }

    pub fn backward_drop_scratch(
        &mut self,
        x: &MatF,
        z1: &MatF,
        a1: &MatF,
        m1: &[f32],
        z2: &MatF,
        a2: &MatF,
        m2: &[f32],
        dout: &MatF,
        da2: &mut MatF,
        da1: &mut MatF,
    ) {
        self.fc3.backward(a2, dout, Some(da2));
        if self.use_skip {
            self.skip.backward(x, dout, None);
        }
        if !m2.is_empty() {
            for i in 0..da2.data.len() {
                da2.data[i] *= m2[i];
            }
        }
        silu_bwd_inplace_f(&z2.data, &mut da2.data);
        self.fc2.backward(a1, da2, Some(da1));
        if !m1.is_empty() {
            for i in 0..da1.data.len() {
                da1.data[i] *= m1[i];
            }
        }
        silu_bwd_inplace_f(&z1.data, &mut da1.data);
        self.fc1.backward(x, da1, None);
    }

    pub fn backward_drop(
        &mut self,
        x: &MatF,
        z1: &MatF,
        a1: &MatF,
        m1: &[f32],
        z2: &MatF,
        a2: &MatF,
        m2: &[f32],
        dout: &MatF,
    ) {
        let mut da2 = MatF::zeros(a2.rows, a2.cols);
        let mut da1 = MatF::zeros(a1.rows, a1.cols);
        self.backward_drop_scratch(x, z1, a1, m1, z2, a2, m2, dout, &mut da2, &mut da1);
    }

    pub fn input_grad_from_dlogits(&self, x: &MatF, dlogits: &MatF) -> MatF {
        let n = x.rows;
        let mut z1 = MatF::zeros(n, self.h1);
        let mut z2 = MatF::zeros(n, self.h2);
        self.fc1.forward(x, &mut z1);
        let mut a1 = z1.clone();
        silu_inplace_f(&mut a1.data);
        self.fc2.forward(&a1, &mut z2);
        let mut da2 = MatF::zeros(n, self.h2);
        gemm_nn_f(dlogits, &self.fc3.w, &mut da2, false);
        silu_bwd_inplace_f(&z2.data, &mut da2.data);
        let mut da1 = MatF::zeros(n, self.h1);
        gemm_nn_f(&da2, &self.fc2.w, &mut da1, false);
        silu_bwd_inplace_f(&z1.data, &mut da1.data);
        let mut dx = MatF::zeros(n, self.in_dim);
        gemm_nn_f(&da1, &self.fc1.w, &mut dx, false);
        if self.use_skip {
            gemm_nn_f(dlogits, &self.skip.w, &mut dx, true);
        }
        dx
    }
}

impl SkillEnsemble {
    pub fn input_grad_margin(&self, x: &MatF) -> MatF {
        let n = x.rows;
        let mut dx = MatF::zeros(n, x.cols);
        let mut dl = MatF::zeros(n, self.members[0].out_dim);
        for i in 0..n {
            if dl.cols >= 2 {
                dl.set(i, 1, 1.0);
                dl.set(i, 0, -1.0);
            } else {
                dl.set(i, 0, 1.0);
            }
        }
        let inv = 1.0 / (self.members.len() as f32);
        for m in &self.members {
            let g = m.input_grad_from_dlogits(x, &dl);
            for i in 0..dx.data.len() {
                dx.data[i] += g.data[i] * inv;
            }
        }
        dx
    }
}

pub fn argmax_rows(logits: &MatF) -> Vec<i64> {
    let mut out = vec![0i64; logits.rows];
    for i in 0..logits.rows {
        let row = logits.row(i);
        let mut bi = 0usize;
        let mut bv = row[0];
        for j in 1..row.len() {
            if row[j] > bv {
                bv = row[j];
                bi = j;
            }
        }
        out[i] = bi as i64;
    }
    out
}

pub fn accuracy_cls(pred: &[i64], truth: &[i64]) -> f64 {
    if truth.is_empty() {
        return 0.0;
    }
    let mut hits = 0usize;
    for (&p, &t) in pred.iter().zip(truth.iter()) {
        if p == t {
            hits += 1;
        }
    }
    hits as f64 / truth.len() as f64
}

#[derive(Clone, Debug, Default)]
pub struct SkillEnsemble {
    pub members: Vec<ConceptSkillNet>,
}

impl SkillEnsemble {
    pub fn forward(&self, x: &MatF) -> MatF {
        let m = self.members.len();
        assert!(m > 0);
        let mut acc = self.members[0].forward_infer(x);
        for k in 1..m {
            let y = self.members[k].forward_infer(x);
            for i in 0..acc.data.len() {
                acc.data[i] += y.data[i];
            }
        }
        if m > 1 {
            let inv = 1.0 / (m as f32);
            for v in &mut acc.data {
                *v *= inv;
            }
        }
        acc
    }

    pub fn predict_cls(&self, x: &MatF) -> Vec<i64> {
        argmax_rows(&self.forward(x))
    }

    pub fn serialize<W: Write>(&self, w: &mut W) -> io::Result<()> {
        w.write_all(&(self.members.len() as u32).to_le_bytes())?;
        for mem in &self.members {
            mem.serialize(w)?;
        }
        Ok(())
    }

    pub fn deserialize<R: Read>(r: &mut R) -> io::Result<Self> {
        let mut b4 = [0u8; 4];
        r.read_exact(&mut b4)?;
        let n = u32::from_le_bytes(b4) as usize;
        let mut members = Vec::with_capacity(n);
        for _ in 0..n {
            members.push(ConceptSkillNet::deserialize(r)?);
        }
        Ok(Self { members })
    }
}

pub fn eval_acc(ens: &SkillEnsemble, x: &MatF, y: &[i64]) -> f64 {
    accuracy_cls(&ens.predict_cls(x), y)
}

// ---------------------------------------------------------------------------
// Exact f64 UnifiedContinualTrunkD (SFPE + NullspaceGNP)
// ---------------------------------------------------------------------------
pub struct UnifiedContinualTrunkD {
    pub in_dim: usize,
    pub hidden_dim: usize,
    pub w: MatD, // [hidden, in]
    pub b: Vec<f64>,
    pub protected_basis: Option<MatD>, // [in, r] orthonormal columns
    pub readouts: Vec<(MatD, Vec<f64>)>, // (W_out [out, hidden], b_out [out])
    rng: Rng,
}

impl UnifiedContinualTrunkD {
    pub fn new(in_dim: usize, hidden_dim: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut w = MatD::zeros(hidden_dim, in_dim);
        let scale = (2.0 / (in_dim as f64)).sqrt();
        for v in &mut w.data {
            *v = rng.normal01() * scale * 0.5;
        }
        Self {
            in_dim,
            hidden_dim,
            w,
            b: vec![0.0f64; hidden_dim],
            protected_basis: None,
            readouts: Vec::new(),
            rng,
        }
    }

    fn forward_hidden(&self, x: &MatD) -> MatD {
        let n = x.rows;
        let h = self.hidden_dim;
        let mut z = MatD::zeros(n, h);
        for i in 0..n {
            let xi = x.row(i);
            for j in 0..h {
                let wj = self.w.row(j);
                let mut s = self.b[j];
                for c in 0..self.in_dim {
                    s += xi[c] * wj[c];
                }
                let sig = 1.0 / (1.0 + (-s).exp());
                z.set(i, j, s * sig);
            }
        }
        z
    }

    pub fn forward_skill(&self, x: &MatD, skill_idx: usize) -> MatD {
        let z = self.forward_hidden(x);
        let (rw, rb) = &self.readouts[skill_idx];
        let od = rw.rows;
        let mut out = MatD::zeros(x.rows, od);
        for i in 0..x.rows {
            let zi = z.row(i);
            for o in 0..od {
                let wo = rw.row(o);
                let mut s = rb[o];
                for j in 0..self.hidden_dim {
                    s += zi[j] * wo[j];
                }
                out.set(i, o, s);
            }
        }
        out
    }

    /// Exact Function-Preserving Orthogonal Subspace Expansion (zero drift = 0.0).
    pub fn expand_sfpe(&mut self, grow: usize) -> usize {
        let old_h = self.hidden_dim;
        let new_h = old_h + grow;
        let mut nw = MatD::zeros(new_h, self.in_dim);
        let mut nb = vec![0.0f64; new_h];
        for r in 0..old_h {
            nw.row_mut(r).copy_from_slice(self.w.row(r));
            nb[r] = self.b[r];
        }
        let scale = (2.0 / (self.in_dim as f64)).sqrt() * 0.5;
        for r in old_h..new_h {
            for c in 0..self.in_dim {
                nw.set(r, c, self.rng.normal01() * scale);
            }
        }
        self.w = nw;
        self.b = nb;
        for (rw, _rb) in &mut self.readouts {
            let od = rw.rows;
            let mut nrw = MatD::zeros(od, new_h);
            for o in 0..od {
                nrw.row_mut(o)[..old_h].copy_from_slice(rw.row(o));
                // New columns strictly 0.0 => EXACT 0.0 drift on every existing skill!
            }
            *rw = nrw;
        }
        self.hidden_dim = new_h;
        new_h
    }

    fn project_nullspace_inplace(&self, dw: &mut MatD) {
        if let Some(ref p) = self.protected_basis {
            // dw <- dw - (dw @ P) @ P^T
            let k = p.cols;
            for r in 0..dw.rows {
                let row = dw.row_mut(r);
                let mut proj = vec![0.0f64; k];
                for j in 0..k {
                    let mut dot = 0.0;
                    for c in 0..self.in_dim {
                        dot += row[c] * p.get(c, j);
                    }
                    proj[j] = dot;
                }
                for c in 0..self.in_dim {
                    let mut sub = 0.0;
                    for j in 0..k {
                        sub += proj[j] * p.get(c, j);
                    }
                    row[c] -= sub;
                }
            }
        }
    }

    pub fn add_and_train_skill(
        &mut self,
        x: &MatD,
        y: &[i64],
        out_dim: usize,
        steps: usize,
        lr: f64,
    ) {
        let mut rw = MatD::zeros(out_dim, self.hidden_dim);
        let scale = (1.0 / (self.hidden_dim as f64)).sqrt();
        for v in &mut rw.data {
            *v = (self.rng.uniform01() * 2.0 - 1.0) * scale;
        }
        let rb = vec![0.0f64; out_dim];
        let sid = self.readouts.len();
        self.readouts.push((rw, rb));

        let n = x.rows;
        let inv_n = 1.0 / (n as f64);
        let h = self.hidden_dim;
        let d = self.in_dim;

        // Snapshot protected component of W for exact post-step retraction
        let w_anchor = self.w.clone();

        for _st in 0..steps {
            let mut s_mat = MatD::zeros(n, h);
            let mut z_mat = MatD::zeros(n, h);
            for i in 0..n {
                let xi = x.row(i);
                for j in 0..h {
                    let wj = self.w.row(j);
                    let mut s = self.b[j];
                    for c in 0..d {
                        s += xi[c] * wj[c];
                    }
                    s_mat.set(i, j, s);
                    let sig = 1.0 / (1.0 + (-s).exp());
                    z_mat.set(i, j, s * sig);
                }
            }
            let (ref rw_ref, ref rb_ref) = self.readouts[sid];
            let mut dout = MatD::zeros(n, out_dim);
            for i in 0..n {
                let zi = z_mat.row(i);
                let mut logits = vec![0.0f64; out_dim];
                let mut mx = f64::NEG_INFINITY;
                for o in 0..out_dim {
                    let wo = rw_ref.row(o);
                    let mut s = rb_ref[o];
                    for j in 0..h {
                        s += zi[j] * wo[j];
                    }
                    logits[o] = s;
                    mx = mx.max(s);
                }
                let mut sum = 0.0;
                for o in 0..out_dim {
                    logits[o] = (logits[o] - mx).exp();
                    sum += logits[o];
                }
                for o in 0..out_dim {
                    let tgt = if o as i64 == y[i] { 1.0 } else { 0.0 };
                    dout.set(i, o, (logits[o] / sum - tgt) * inv_n);
                }
            }

            let mut grw = MatD::zeros(out_dim, h);
            let mut grb = vec![0.0f64; out_dim];
            let mut dz = MatD::zeros(n, h);
            for i in 0..n {
                for o in 0..out_dim {
                    let g = dout.get(i, o);
                    grb[o] += g;
                    let zi = z_mat.row(i);
                    let rw_o = rw_ref.row(o);
                    for j in 0..h {
                        grw.set(o, j, grw.get(o, j) + g * zi[j]);
                        dz.set(i, j, dz.get(i, j) + g * rw_o[j]);
                    }
                }
            }
            let mut ds = MatD::zeros(n, h);
            for i in 0..n {
                for j in 0..h {
                    let s = s_mat.get(i, j);
                    let sig = 1.0 / (1.0 + (-s).exp());
                    ds.set(i, j, dz.get(i, j) * sig * (1.0 + s * (1.0 - sig)));
                }
            }
            let mut gw = MatD::zeros(h, d);
            for i in 0..n {
                let xi = x.row(i);
                for j in 0..h {
                    let g = ds.get(i, j);
                    let gwr = gw.row_mut(j);
                    for c in 0..d {
                        gwr[c] += g * xi[c];
                    }
                }
            }
            // Nullspace gradient projection: protect prior skills' input subspace
            self.project_nullspace_inplace(&mut gw);

            // Only update trunk bias if no prior skill exists (prevents bias drift)
            if self.protected_basis.is_none() {
                for i in 0..n {
                    for j in 0..h {
                        self.b[j] -= lr * ds.get(i, j);
                    }
                }
            }
            for k in 0..self.w.data.len() {
                self.w.data[k] -= lr * gw.data[k];
            }
            // Exact post-step retraction onto protected subspace
            if self.protected_basis.is_some() {
                let mut diff = MatD::zeros(h, d);
                for k in 0..diff.data.len() {
                    diff.data[k] = self.w.data[k] - w_anchor.data[k];
                }
                self.project_nullspace_inplace(&mut diff);
                for k in 0..self.w.data.len() {
                    self.w.data[k] = w_anchor.data[k] + diff.data[k];
                }
            }
            let (ref mut rw_mut, ref mut rb_mut) = self.readouts[sid];
            for k in 0..rw_mut.data.len() {
                rw_mut.data[k] -= lr * 3.0 * grw.data[k];
            }
            for o in 0..out_dim {
                rb_mut[o] -= lr * 3.0 * grb[o];
            }
        }

        // Expand protected subspace with orthonormal basis matching xavier12_cpp/core.hpp (`svd_thin`, s > 1e-10 * s0)
        let svd = svd_thin(x);
        if !svd.s.is_empty() && svd.s[0] > 1e-12 {
            let thresh = 1e-10 * svd.s[0];
            let mut cols = Vec::new();
            for (j, &sv) in svd.s.iter().enumerate() {
                if sv > thresh {
                    let mut col = vec![0.0f64; d];
                    for r in 0..d {
                        col[r] = svd.v.get(r, j);
                    }
                    cols.push(col);
                }
            }
            if !cols.is_empty() {
                let old_cols = self
                    .protected_basis
                    .as_ref()
                    .map(|p| p.cols)
                    .unwrap_or(0);
                let total_cols = old_cols + cols.len();
                let mut combined = MatD::zeros(d, total_cols);
                if let Some(ref p) = self.protected_basis {
                    for r in 0..d {
                        for c in 0..old_cols {
                            combined.set(r, c, p.get(r, c));
                        }
                    }
                }
                for (j, col) in cols.iter().enumerate() {
                    for r in 0..d {
                        combined.set(r, old_cols + j, col[r]);
                    }
                }
                let (q, r_mat) = qr_reduced(&combined);
                let mut keep = Vec::new();
                for j in 0..q.cols {
                    if r_mat.get(j, j).abs() > 1e-10 {
                        keep.push(j);
                    }
                }
                if !keep.is_empty() {
                    let mut pb = MatD::zeros(d, keep.len());
                    for (nj, &oj) in keep.iter().enumerate() {
                        for r in 0..d {
                            pb.set(r, nj, q.get(r, oj));
                        }
                    }
                    self.protected_basis = Some(pb);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// FastDeltaKVBankD (f64 associative memory with exact tombstone erasure)
// ---------------------------------------------------------------------------
#[derive(Clone, Debug)]
pub struct FastDeltaKVBankD {
    pub dk: usize,
    pub dv: usize,
    pub state: MatD, // [dv, dk]
}

impl FastDeltaKVBankD {
    pub fn new(dk: usize, dv: usize) -> Self {
        Self {
            dk,
            dv,
            state: MatD::zeros(dv, dk),
        }
    }

    fn normalize(k: &[f64]) -> Vec<f64> {
        let mut s = 0.0;
        for &v in k {
            s += v * v;
        }
        let inv = if s > 1e-24 { 1.0 / s.sqrt() } else { 0.0 };
        k.iter().map(|&v| v * inv).collect()
    }

    pub fn query(&self, k: &[f64]) -> Vec<f64> {
        let kn = Self::normalize(k);
        let mut out = vec![0.0f64; self.dv];
        for i in 0..self.dv {
            let row = self.state.row(i);
            let mut s = 0.0;
            for j in 0..self.dk {
                s += row[j] * kn[j];
            }
            out[i] = s;
        }
        out
    }

    pub fn write(&mut self, k: &[f64], v: &[f64]) {
        let kn = Self::normalize(k);
        let cur = self.query(&kn);
        for i in 0..self.dv {
            let err = v[i] - cur[i];
            let row = self.state.row_mut(i);
            for j in 0..self.dk {
                row[j] += err * kn[j];
            }
        }
    }

    /// Single-pass tombstone erasure: projects out component along `k` (residual ~1e-16).
    pub fn erase(&mut self, k: &[f64]) -> f64 {
        let kn = Self::normalize(k);
        let cur = self.query(&kn);
        for i in 0..self.dv {
            let row = self.state.row_mut(i);
            for j in 0..self.dk {
                row[j] -= cur[i] * kn[j];
            }
        }
        let after = self.query(&kn);
        let mut res = 0.0;
        for &v in &after {
            res += v * v;
        }
        res.sqrt()
    }

    pub fn serialize<W: Write>(&self, w: &mut W) -> io::Result<()> {
        w.write_all(&(self.dk as u32).to_le_bytes())?;
        w.write_all(&(self.dv as u32).to_le_bytes())?;
        self.state.serialize(w)
    }

    pub fn deserialize<R: Read>(r: &mut R) -> io::Result<Self> {
        let mut b4 = [0u8; 4];
        r.read_exact(&mut b4)?;
        let dk = u32::from_le_bytes(b4) as usize;
        r.read_exact(&mut b4)?;
        let dv = u32::from_le_bytes(b4) as usize;
        let state = MatD::deserialize(r)?;
        Ok(Self { dk, dv, state })
    }
}

#[inline]
pub fn _sigmoid_unused_guard() -> f32 {
    sigmoid_f(0.0)
}

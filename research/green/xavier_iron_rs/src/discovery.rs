//! Unbounded anisotropic EM-GMM + bimodal discovery & nested sub-concept routing for Xavier Iron.

#![allow(dead_code)]

use std::io::{self, Read, Write};

use crate::tensor::{cholesky_inv_logdet, eigh_sym, MatD, MatF, Rng};

#[derive(Clone, Debug)]
pub struct ConceptManifold {
    pub concept_id: i64,
    pub center: Vec<f64>,
    pub cov: MatD,
    pub inv_cov: MatD,
    pub mahal_radius: f64,
    pub euclid_radius: f64,
    pub wave: i64,
    pub parent_id: i64,
    pub version: i64,
    pub task_type: String,
    pub out_dim: usize,
}

impl ConceptManifold {
    pub fn mahal_dist_row(&self, x: &[f32]) -> f64 {
        let d = self.center.len();
        let mut diff = [0.0f64; 64];
        for i in 0..d {
            diff[i] = (x[i] as f64) - self.center[i];
        }
        let mut acc = 0.0f64;
        for i in 0..d {
            let ic = self.inv_cov.row(i);
            let mut s = 0.0;
            for j in 0..d {
                s += ic[j] * diff[j];
            }
            acc += diff[i] * s;
        }
        acc.max(0.0).sqrt()
    }

    pub fn euclid_dist_row(&self, x: &[f32]) -> f64 {
        let d = self.center.len();
        let mut acc = 0.0;
        for i in 0..d {
            let df = (x[i] as f64) - self.center[i];
            acc += df * df;
        }
        acc.sqrt()
    }

    pub fn serialize<W: Write>(&self, w: &mut W) -> io::Result<()> {
        w.write_all(&self.concept_id.to_le_bytes())?;
        w.write_all(&(self.center.len() as u32).to_le_bytes())?;
        for &c in &self.center {
            w.write_all(&c.to_le_bytes())?;
        }
        self.cov.serialize(w)?;
        self.inv_cov.serialize(w)?;
        w.write_all(&self.mahal_radius.to_le_bytes())?;
        w.write_all(&self.euclid_radius.to_le_bytes())?;
        w.write_all(&self.wave.to_le_bytes())?;
        w.write_all(&self.parent_id.to_le_bytes())?;
        w.write_all(&self.version.to_le_bytes())?;
        let tb = self.task_type.as_bytes();
        w.write_all(&(tb.len() as u32).to_le_bytes())?;
        w.write_all(tb)?;
        w.write_all(&(self.out_dim as u32).to_le_bytes())
    }

    pub fn deserialize<R: Read>(r: &mut R) -> io::Result<Self> {
        let mut b8 = [0u8; 8];
        let mut b4 = [0u8; 4];
        r.read_exact(&mut b8)?;
        let concept_id = i64::from_le_bytes(b8);
        r.read_exact(&mut b4)?;
        let d = u32::from_le_bytes(b4) as usize;
        let mut center = vec![0.0f64; d];
        for c in &mut center {
            r.read_exact(&mut b8)?;
            *c = f64::from_le_bytes(b8);
        }
        let cov = MatD::deserialize(r)?;
        let inv_cov = MatD::deserialize(r)?;
        r.read_exact(&mut b8)?;
        let mahal_radius = f64::from_le_bytes(b8);
        r.read_exact(&mut b8)?;
        let euclid_radius = f64::from_le_bytes(b8);
        r.read_exact(&mut b8)?;
        let wave = i64::from_le_bytes(b8);
        r.read_exact(&mut b8)?;
        let parent_id = i64::from_le_bytes(b8);
        r.read_exact(&mut b8)?;
        let version = i64::from_le_bytes(b8);
        r.read_exact(&mut b4)?;
        let tl = u32::from_le_bytes(b4) as usize;
        let mut tb = vec![0u8; tl];
        r.read_exact(&mut tb)?;
        let task_type = String::from_utf8(tb)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad task_type"))?;
        r.read_exact(&mut b4)?;
        let out_dim = u32::from_le_bytes(b4) as usize;
        Ok(Self {
            concept_id,
            center,
            cov,
            inv_cov,
            mahal_radius,
            euclid_radius,
            wave,
            parent_id,
            version,
            task_type,
            out_dim,
        })
    }
}

#[derive(Clone, Debug)]
pub struct AutonomousConceptDiscoverer {
    pub dim: usize,
    pub manifolds: Vec<ConceptManifold>,
    pub next_wave: i64,
}

impl AutonomousConceptDiscoverer {
    pub const BASE_RADIUS: f64 = 7.5;
    pub const SHRINKAGE: f64 = 0.45;
    pub const RIDGE: f64 = 1e-2;

    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            manifolds: Vec::new(),
            next_wave: 0,
        }
    }

    fn col_mean(x: &MatD) -> Vec<f64> {
        let mut m = vec![0.0f64; x.cols];
        if x.rows == 0 {
            return m;
        }
        for i in 0..x.rows {
            let r = x.row(i);
            for j in 0..x.cols {
                m[j] += r[j];
            }
        }
        let inv = 1.0 / (x.rows as f64);
        for v in &mut m {
            *v *= inv;
        }
        m
    }

    fn median_val(mut v: Vec<f64>) -> f64 {
        if v.is_empty() {
            return 0.0;
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = v.len();
        if n % 2 == 1 {
            v[n / 2]
        } else {
            0.5 * (v[n / 2 - 1] + v[n / 2])
        }
    }

    fn fit_regularized_cov(grp: &MatD, shrinkage_override: f64) -> (MatD, MatD, f64) {
        let d = grp.cols;
        if grp.rows < 4 {
            let eye = MatD::eye(d);
            return (eye.clone(), eye, 0.0);
        }
        let mu = Self::col_mean(grp);
        let mut emp = MatD::zeros(d, d);
        let denom = (grp.rows.saturating_sub(1).max(1)) as f64;
        for i in 0..grp.rows {
            let mut z = [0.0f64; 64];
            let r = grp.row(i);
            for j in 0..d {
                z[j] = r[j] - mu[j];
            }
            for a in 0..d {
                for b in 0..d {
                    emp.set(a, b, emp.get(a, b) + z[a] * z[b]);
                }
            }
        }
        let mut tr = 0.0;
        for a in 0..d {
            for b in 0..d {
                emp.set(a, b, emp.get(a, b) / denom);
            }
            tr += emp.get(a, a);
        }
        let iso = tr.max(1e-4) / (d as f64);
        let alpha = if shrinkage_override < 0.0 {
            let (mut evals, _) = eigh_sym(&emp);
            for e in &mut evals {
                *e = e.max(1e-6);
            }
            let med = Self::median_val(evals.clone()).max(1e-5);
            if evals.last().copied().unwrap_or(0.0) / med > 2.2 {
                0.18
            } else {
                Self::SHRINKAGE
            }
        } else {
            shrinkage_override
        };
        let mut cov = MatD::zeros(d, d);
        for a in 0..d {
            for b in 0..d {
                let diag = if a == b {
                    alpha * iso + Self::RIDGE
                } else {
                    0.0
                };
                cov.set(a, b, (1.0 - alpha) * emp.get(a, b) + diag);
            }
        }
        let ch = cholesky_inv_logdet(&cov);
        if !ch.ok {
            let eye = MatD::eye(d);
            return (eye.clone(), eye, 0.0);
        }
        (cov, ch.inv, ch.logdet)
    }

    fn mahal_d_row(x: &[f64], c: &[f64], inv_cov: &MatD) -> f64 {
        let d = c.len();
        let mut diff = [0.0f64; 64];
        for i in 0..d {
            diff[i] = x[i] - c[i];
        }
        let mut acc = 0.0;
        for i in 0..d {
            let r = inv_cov.row(i);
            let mut s = 0.0;
            for j in 0..d {
                s += r[j] * diff[j];
            }
            acc += diff[i] * s;
        }
        acc.max(0.0).sqrt()
    }

    fn select_rows_d(x: &MatD, idx: &[usize]) -> MatD {
        let mut out = MatD::zeros(idx.len(), x.cols);
        for (i, &src) in idx.iter().enumerate() {
            out.row_mut(i).copy_from_slice(x.row(src));
        }
        out
    }

    fn estimate_k(x: &MatD) -> usize {
        let (n, d) = (x.rows, x.cols);
        if n < 64 {
            return 1;
        }
        let mu = Self::col_mean(x);
        let mut cov = MatD::zeros(d, d);
        for i in 0..n {
            let mut z = [0.0f64; 64];
            let r = x.row(i);
            for j in 0..d {
                z[j] = r[j] - mu[j];
            }
            for a in 0..d {
                for b in 0..d {
                    cov.set(a, b, cov.get(a, b) + z[a] * z[b]);
                }
            }
        }
        let inv_n = 1.0 / (n as f64);
        for v in &mut cov.data {
            *v *= inv_n;
        }
        let (evals, _) = eigh_sym(&cov);
        let floor_v = Self::median_val(evals.clone()).max(1e-5);
        let mp_edge = floor_v * (1.0 + ((d as f64) / (n as f64)).sqrt()).powi(2) * 1.22;
        let excess = evals.iter().filter(|&&e| e > mp_edge).count();
        (1 + excess).clamp(1, (n / 32).min(32).max(1))
    }

    fn find_bimodal_axis(grp: &MatD) -> Option<Vec<f64>> {
        if grp.rows < 64 {
            return None;
        }
        let (n, d) = (grp.rows, grp.cols);
        let mu = Self::col_mean(grp);
        let mut cov = MatD::zeros(d, d);
        for i in 0..n {
            let mut z = [0.0f64; 64];
            let r = grp.row(i);
            for j in 0..d {
                z[j] = r[j] - mu[j];
            }
            for a in 0..d {
                for b in 0..d {
                    cov.set(a, b, cov.get(a, b) + z[a] * z[b]);
                }
            }
        }
        let inv_n = 1.0 / (n as f64);
        for v in &mut cov.data {
            *v *= inv_n;
        }
        let (evals, evecs) = eigh_sym(&cov);
        let med = Self::median_val(evals.clone()).max(1e-5);
        let mut best_bc = 0.0;
        let mut best_vec: Option<Vec<f64>> = None;
        let mut proj = vec![0.0f64; n];
        for j in 0..d {
            if evals[j] < 0.2 * med {
                continue;
            }
            let mut m2 = 0.0;
            for i in 0..n {
                let mut p = 0.0;
                for k in 0..d {
                    p += (grp.get(i, k) - mu[k]) * evecs.get(k, j);
                }
                proj[i] = p;
                m2 += p * p;
            }
            let sd = (m2 * inv_n).max(1e-10).sqrt();
            let mut m3 = 0.0;
            let mut m4 = 0.0;
            for &p in &proj {
                let z = p / sd;
                m3 += z * z * z;
                m4 += z * z * z * z;
            }
            let skew = m3 * inv_n;
            let kurt = m4 * inv_n;
            let bc = (skew * skew + 1.0) / kurt.max(1e-4);
            if kurt < 1.85 && bc > 0.62 && bc > best_bc {
                best_bc = bc;
                let mut v = vec![0.0f64; d];
                for k in 0..d {
                    v[k] = evecs.get(k, j);
                }
                best_vec = Some(v);
            }
        }
        best_vec
    }

    fn kmeans_pp_em(x: &MatD, k: usize, seed: u64) -> (Vec<Vec<f64>>, Vec<usize>) {
        let (n, d) = (x.rows, x.cols);
        if k <= 1 || n == 0 {
            return (vec![Self::col_mean(x)], vec![0; n]);
        }
        let mut rng = Rng::new(seed);
        let sq_dist = |a: &[f64], b: &[f64]| -> f64 {
            let mut s = 0.0;
            for j in 0..d {
                let df = a[j] - b[j];
                s += df * df;
            }
            s
        };
        let mut best_centers = vec![Self::col_mean(x)];
        let mut best_err = f64::INFINITY;
        for _restart in 0..4 {
            let mut centers = Vec::with_capacity(k);
            let i0 = rng.uniform_idx(n);
            centers.push(x.row(i0).to_vec());
            while centers.len() < k {
                let mut dists = vec![0.0f64; n];
                let mut sum_d = 0.0;
                for i in 0..n {
                    let mut mn = f64::INFINITY;
                    for c in &centers {
                        mn = mn.min(sq_dist(x.row(i), c));
                    }
                    dists[i] = mn;
                    sum_d += mn;
                }
                if sum_d <= 1e-12 {
                    break;
                }
                let r = rng.uniform01() * sum_d;
                let mut acc = 0.0;
                let mut pick = n - 1;
                for i in 0..n {
                    acc += dists[i];
                    if acc >= r {
                        pick = i;
                        break;
                    }
                }
                centers.push(x.row(pick).to_vec());
            }
            let m = centers.len();
            let mut labels = vec![0usize; n];
            let mut err = 0.0;
            for _it in 0..16 {
                err = 0.0;
                let mut counts = vec![0usize; m];
                let mut sums = vec![vec![0.0f64; d]; m];
                for i in 0..n {
                    let mut bc = 0;
                    let mut bd = f64::INFINITY;
                    for c in 0..m {
                        let ds = sq_dist(x.row(i), &centers[c]);
                        if ds < bd {
                            bd = ds;
                            bc = c;
                        }
                    }
                    labels[i] = bc;
                    err += bd;
                    counts[bc] += 1;
                    for j in 0..d {
                        sums[bc][j] += x.get(i, j);
                    }
                }
                for c in 0..m {
                    if counts[c] > 0 {
                        let inv = 1.0 / (counts[c] as f64);
                        for j in 0..d {
                            centers[c][j] = sums[c][j] * inv;
                        }
                    }
                }
            }
            if err < best_err {
                best_err = err;
                best_centers = centers;
            }
        }
        let m = best_centers.len();
        let mut labels = vec![0usize; n];
        for i in 0..n {
            let mut bc = 0;
            let mut bd = f64::INFINITY;
            for c in 0..m {
                let ds = sq_dist(x.row(i), &best_centers[c]);
                if ds < bd {
                    bd = ds;
                    bc = c;
                }
            }
            labels[i] = bc;
        }
        (best_centers, labels)
    }

    fn partition(x: &MatD, max_depth: i32, depth: i32) -> Vec<Vec<f64>> {
        let k = Self::estimate_k(x);
        if k == 1 && depth < max_depth {
            if let Some(bvec) = Self::find_bimodal_axis(x) {
                let mu = Self::col_mean(x);
                let mut proj = vec![0.0f64; x.rows];
                for i in 0..x.rows {
                    let mut p = 0.0;
                    for j in 0..x.cols {
                        p += (x.get(i, j) - mu[j]) * bvec[j];
                    }
                    proj[i] = p;
                }
                let med = Self::median_val(proj.clone());
                let mut i0 = Vec::new();
                let mut i1 = Vec::new();
                for i in 0..x.rows {
                    if proj[i] <= med {
                        i0.push(i);
                    } else {
                        i1.push(i);
                    }
                }
                if i0.len() >= 32 && i1.len() >= 32 {
                    let mut p0 = Self::partition(&Self::select_rows_d(x, &i0), max_depth, depth + 1);
                    let p1 = Self::partition(&Self::select_rows_d(x, &i1), max_depth, depth + 1);
                    p0.extend(p1);
                    return p0;
                }
            }
        }
        let (centers, labels) = Self::kmeans_pp_em(x, k, 12110 + (depth as u64) * 31);
        if depth >= max_depth || centers.len() <= 1 {
            return centers;
        }
        let mut out = Vec::new();
        for (c, ctr) in centers.into_iter().enumerate() {
            let idx: Vec<usize> = (0..x.rows).filter(|&i| labels[i] == c).collect();
            if idx.len() < 32 {
                continue;
            }
            if idx.len() < x.rows {
                let grp = Self::select_rows_d(x, &idx);
                if Self::find_bimodal_axis(&grp).is_some() {
                    let sub = Self::partition(&grp, max_depth, depth + 1);
                    if sub.len() > 1 {
                        out.extend(sub);
                        continue;
                    }
                }
            }
            out.push(ctr);
        }
        out
    }

    pub fn discover(&mut self, x_raw: &MatF, min_cluster: usize) -> Vec<i64> {
        let xd = x_raw.to_mat_d();
        let n = xd.rows;
        let mut novel_idx = Vec::new();
        for i in 0..n {
            let row = xd.row(i);
            let mut matched = false;
            for m in &self.manifolds {
                let md = Self::mahal_d_row(row, &m.center, &m.inv_cov);
                let mut ed = 0.0;
                for j in 0..self.dim {
                    let df = row[j] - m.center[j];
                    ed += df * df;
                }
                ed = ed.sqrt();
                if md <= m.mahal_radius && ed <= m.euclid_radius {
                    matched = true;
                    break;
                }
            }
            if !matched {
                novel_idx.push(i);
            }
        }
        if novel_idx.len() < min_cluster {
            return Vec::new();
        }
        let xn = Self::select_rows_d(&xd, &novel_idx);
        let centers = Self::partition(&xn, 3, 0);
        let mut groups: Vec<Vec<usize>> = vec![Vec::new(); centers.len()];
        for i in 0..xn.rows {
            let r = xn.row(i);
            let mut bc = 0;
            let mut bd = f64::INFINITY;
            for (c, ctr) in centers.iter().enumerate() {
                let mut ds = 0.0;
                for j in 0..self.dim {
                    let df = r[j] - ctr[j];
                    ds += df * df;
                }
                if ds < bd {
                    bd = ds;
                    bc = c;
                }
            }
            groups[bc].push(i);
        }

        let mut created = Vec::new();
        for g_idx in groups {
            if g_idx.len() < min_cluster {
                continue;
            }
            let grp = Self::select_rows_d(&xn, &g_idx);
            let center = Self::col_mean(&grp);
            let (cov, inv_cov, _ld) = Self::fit_regularized_cov(&grp, -1.0);
            let mut max_m = 0.0f64;
            let mut max_e = 0.0f64;
            for i in 0..grp.rows {
                let r = grp.row(i);
                max_m = max_m.max(Self::mahal_d_row(r, &center, &inv_cov));
                let mut ed = 0.0;
                for j in 0..self.dim {
                    let df = r[j] - center[j];
                    ed += df * df;
                }
                max_e = max_e.max(ed.sqrt());
            }
            let cid = self.manifolds.len() as i64;
            self.manifolds.push(ConceptManifold {
                concept_id: cid,
                center,
                cov,
                inv_cov,
                mahal_radius: Self::BASE_RADIUS.max(max_m * 1.45),
                euclid_radius: Self::BASE_RADIUS.max(max_e * 1.45),
                wave: self.next_wave,
                parent_id: -1,
                version: 1,
                task_type: "binary".to_string(),
                out_dim: 2,
            });
            created.push(cid);
        }
        if !created.is_empty() {
            self.next_wave += 1;
        }
        created
    }

    pub fn discover_nested(
        &mut self,
        parent_id: i64,
        x_raw: &MatF,
        mask: Option<&[u8]>,
        min_pts: usize,
    ) -> i64 {
        let mut idx = Vec::new();
        for i in 0..x_raw.rows {
            if mask.map(|m| m[i] != 0).unwrap_or(true) {
                idx.push(i);
            }
        }
        if idx.len() < min_pts {
            return -1;
        }
        let sub = x_raw.select_rows(&idx).to_mat_d();
        let center = Self::col_mean(&sub);
        let (cov, inv_cov, _ld) = Self::fit_regularized_cov(&sub, 0.35);
        let mut max_m = 0.0f64;
        let mut max_e = 0.0f64;
        for i in 0..sub.rows {
            let r = sub.row(i);
            max_m = max_m.max(Self::mahal_d_row(r, &center, &inv_cov));
            let mut ed = 0.0;
            for j in 0..self.dim {
                let df = r[j] - center[j];
                ed += df * df;
            }
            max_e = max_e.max(ed.sqrt());
        }
        let cid = self.manifolds.len() as i64;
        self.manifolds.push(ConceptManifold {
            concept_id: cid,
            center,
            cov,
            inv_cov,
            mahal_radius: (max_m * 1.45).max(1.8),
            euclid_radius: (max_e * 1.45).max(1.8),
            wave: self.next_wave,
            parent_id,
            version: 1,
            task_type: "binary".to_string(),
            out_dim: 2,
        });
        self.next_wave += 1;
        cid
    }

    pub fn route(&self, x: &MatF) -> Vec<i64> {
        let mut out = vec![-1i64; x.rows];
        for i in 0..x.rows {
            let r = x.row(i);
            // Nested child manifolds take priority over their parents when strictly inside
            let mut best_child = -1i64;
            let mut best_child_d = f64::INFINITY;
            let mut best_top = -1i64;
            let mut best_top_d = f64::INFINITY;
            for m in &self.manifolds {
                let md = m.mahal_dist_row(r);
                let ed = m.euclid_dist_row(r);
                if md <= m.mahal_radius && ed <= m.euclid_radius {
                    if m.parent_id >= 0 {
                        if md < best_child_d {
                            best_child_d = md;
                            best_child = m.concept_id;
                        }
                    } else if md < best_top_d {
                        best_top_d = md;
                        best_top = m.concept_id;
                    }
                }
            }
            out[i] = if best_child >= 0 { best_child } else { best_top };
        }
        out
    }

    pub fn serialize<W: Write>(&self, w: &mut W) -> io::Result<()> {
        w.write_all(&(self.dim as u32).to_le_bytes())?;
        w.write_all(&self.next_wave.to_le_bytes())?;
        w.write_all(&(self.manifolds.len() as u32).to_le_bytes())?;
        for m in &self.manifolds {
            m.serialize(w)?;
        }
        Ok(())
    }

    pub fn deserialize<R: Read>(r: &mut R) -> io::Result<Self> {
        let mut b4 = [0u8; 4];
        let mut b8 = [0u8; 8];
        r.read_exact(&mut b4)?;
        let dim = u32::from_le_bytes(b4) as usize;
        r.read_exact(&mut b8)?;
        let next_wave = i64::from_le_bytes(b8);
        r.read_exact(&mut b4)?;
        let n = u32::from_le_bytes(b4) as usize;
        let mut manifolds = Vec::with_capacity(n);
        for _ in 0..n {
            manifolds.push(ConceptManifold::deserialize(r)?);
        }
        Ok(Self {
            dim,
            manifolds,
            next_wave,
        })
    }
}

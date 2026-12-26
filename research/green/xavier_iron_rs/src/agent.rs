//! `XavierIronAgent` — full continual-learning agent uniting discovery, nullspace trunk,
//! FastDeltaKV, autonomous noisy learning, Procrustes rotation transfer, nested sub-concepts,
//! non-stationary rule revision, sleep SFPE consolidation, and binary `XIRA` checkpoint IO.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;

use crate::core::{
    accuracy_cls, eval_acc, fit_clean_net, ConceptSkillNet, FastDeltaKVBankD, SkillEnsemble,
    UnifiedContinualTrunkD,
};
use crate::discovery::AutonomousConceptDiscoverer;
use crate::learning::{
    find_transferable_skill, learn_verified_and_correct, AffineAdapter, AutoNoisyStats,
};
use crate::tensor::{MatD, MatF, Rng};

pub struct LearnReport {
    pub concept_id: i64,
    pub event: String,
    pub head_idx: i64,
    pub transfer_mode: String,
    pub shared_audit: f64,
    pub agreement: f64,
    pub draft_audit: f64,
    pub corrected_audit: f64,
    pub accepted: bool,
    pub auto_stats: AutoNoisyStats,
}

pub struct ReviseReport {
    pub revised: bool,
    pub concept_id: i64,
    pub new_version: i64,
    pub old_acc_on_new_rule: f64,
    pub new_acc_on_new_rule: f64,
}

pub struct SleepReport {
    pub trunk_width_before: usize,
    pub trunk_width_after: usize,
    pub sfpe_max_drift: f64,
    pub anchor_exact_matches: usize,
    pub anchor_total: usize,
    pub anchor_retention_rate: f64,
}

pub struct XavierIronAgent {
    pub dim: usize,
    pub discoverer: AutonomousConceptDiscoverer,
    pub trunk: UnifiedContinualTrunkD,
    pub fast_kv: FastDeltaKVBankD,
    pub heads: Vec<SkillEnsemble>,
    pub head_task_types: Vec<String>,
    pub links: BTreeMap<i64, i64>,
    pub adapters: BTreeMap<i64, AffineAdapter>,
    pub anchors: BTreeMap<i64, (MatF, Vec<i64>)>,
}

impl XavierIronAgent {
    pub fn new(dim: usize, trunk_h: usize) -> Self {
        Self {
            dim,
            discoverer: AutonomousConceptDiscoverer::new(dim),
            trunk: UnifiedContinualTrunkD::new(dim, trunk_h, 12101),
            fast_kv: FastDeltaKVBankD::new(dim, dim),
            heads: Vec::new(),
            head_task_types: Vec::new(),
            links: BTreeMap::new(),
            adapters: BTreeMap::new(),
            anchors: BTreeMap::new(),
        }
    }

    pub fn discover(&mut self, x: &MatF, min_cluster: usize) -> Vec<i64> {
        self.discoverer.discover(x, min_cluster)
    }

    pub fn discover_nested(
        &mut self,
        parent_id: i64,
        x: &MatF,
        mask: Option<&[u8]>,
        min_pts: usize,
    ) -> i64 {
        self.discoverer
            .discover_nested(parent_id, x, mask, min_pts)
    }

    pub fn route(&self, x: &MatF) -> Vec<i64> {
        self.discoverer.route(x)
    }

    fn subset_centered(&self, x: &MatF, cid: i64) -> (MatF, Vec<usize>) {
        let r = self.discoverer.route(x);
        let idx: Vec<usize> = (0..x.rows).filter(|&i| r[i] == cid).collect();
        let mut out = x.select_rows(&idx);
        let ctr = &self.discoverer.manifolds[cid as usize].center;
        for i in 0..out.rows {
            let row = out.row_mut(i);
            for j in 0..self.dim {
                row[j] -= ctr[j] as f32;
            }
        }
        (out, idx)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn learn_concept(
        &mut self,
        cid: i64,
        xn_raw: &MatF,
        yn_cls: Option<&[i64]>,
        yn_reg: Option<&MatF>,
        xv_raw: Option<&MatF>,
        yv_cls: Option<&[i64]>,
        yv_reg: Option<&MatF>,
        xa_raw: Option<&MatF>,
        ya_cls: Option<&[i64]>,
        ya_reg: Option<&MatF>,
        task_type: &str,
        out_dim: usize,
        seed: u64,
        allow_sharing: bool,
    ) -> LearnReport {
        let (xn, in_idx) = self.subset_centered(xn_raw, cid);
        if xn.rows < 24 {
            return LearnReport {
                concept_id: cid,
                event: "query".to_string(),
                head_idx: -1,
                transfer_mode: "none".to_string(),
                shared_audit: 0.0,
                agreement: 0.0,
                draft_audit: 0.0,
                corrected_audit: 0.0,
                accepted: false,
                auto_stats: AutoNoisyStats::default(),
            };
        }

        let ync: Option<Vec<i64>> = if task_type != "regression" {
            yn_cls.map(|ys| in_idx.iter().map(|&i| ys[i]).collect())
        } else {
            None
        };
        let ynr: Option<MatF> = if task_type == "regression" {
            yn_reg.map(|yr| yr.select_rows(&in_idx))
        } else {
            None
        };

        let mut xv = None;
        let mut yvc: Option<Vec<i64>> = None;
        let mut yvr = None;
        if let Some(xvr) = xv_raw {
            let (s, iv) = self.subset_centered(xvr, cid);
            if s.rows > 0 {
                if task_type == "regression" {
                    yvr = yv_reg.map(|yr| yr.select_rows(&iv));
                } else {
                    yvc = yv_cls.map(|ys| iv.iter().map(|&i| ys[i]).collect());
                }
                xv = Some(s);
            }
        }

        let mut xa = None;
        let mut yac: Option<Vec<i64>> = None;
        let mut yar = None;
        if let Some(xar) = xa_raw {
            let (s, ia) = self.subset_centered(xar, cid);
            if s.rows > 0 {
                if task_type == "regression" {
                    yar = ya_reg.map(|yr| yr.select_rows(&ia));
                } else {
                    yac = ya_cls.map(|ys| ia.iter().map(|&i| ys[i]).collect());
                }
                xa = Some(s);
            }
        }

        let lr = learn_verified_and_correct(
            &xn,
            ync.as_deref(),
            ynr.as_ref(),
            xv.as_ref(),
            yvc.as_deref(),
            yvr.as_ref(),
            xa.as_ref(),
            yac.as_deref(),
            yar.as_ref(),
            task_type,
            out_dim,
            seed + (cid as u64) * 17,
        );
        let loc_aud = if lr.accepted {
            lr.corrected_audit
        } else {
            lr.draft_audit
        };

        let tr = if allow_sharing && task_type == "binary" {
            if let (Some(ref xv_m), Some(ref yvc_v), Some(ref xa_m), Some(ref yac_v)) =
                (&xv, &yvc, &xa, &yac)
            {
                find_transferable_skill(
                    &self.heads,
                    &self.head_task_types,
                    xv_m,
                    yvc_v,
                    xa_m,
                    yac_v,
                    &lr.selected,
                    loc_aud,
                    task_type,
                )
            } else {
                crate::learning::TransferResult::none(self.dim)
            }
        } else {
            crate::learning::TransferResult::none(self.dim)
        };

        let event = if tr.matched {
            self.links.insert(cid, tr.head_idx);
            self.adapters.insert(cid, tr.adapter);
            "shared".to_string()
        } else if task_type == "binary" && xa.is_some() && loc_aud < 0.72 {
            "defer".to_string()
        } else {
            let j = self.heads.len() as i64;
            self.heads.push(lr.selected);
            self.head_task_types.push(task_type.to_string());
            self.links.insert(cid, j);
            self.adapters.insert(cid, AffineAdapter::new(self.dim));
            "learned".to_string()
        };

        let m = &mut self.discoverer.manifolds[cid as usize];
        m.task_type = task_type.to_string();
        m.out_dim = out_dim;
        let ctr = m.center.clone();

        if event == "learned" || event == "shared" {
            let src = xa.as_ref().unwrap_or(&xn);
            let mut ax = src.slice_rows(0, src.rows.min(64));
            for i in 0..ax.rows {
                for j in 0..self.dim {
                    ax.set(i, j, ax.get(i, j) + ctr[j] as f32);
                }
            }
            let ap = self.predict(&ax);
            self.anchors.insert(cid, (ax, ap));
        }

        LearnReport {
            concept_id: cid,
            event,
            head_idx: *self.links.get(&cid).unwrap_or(&-1),
            transfer_mode: tr.mode,
            shared_audit: tr.shared_audit,
            agreement: tr.agreement,
            draft_audit: lr.draft_audit,
            corrected_audit: lr.corrected_audit,
            accepted: lr.accepted,
            auto_stats: lr.auto_stats,
        }
    }

    pub fn revise_concept(
        &mut self,
        cid: i64,
        xv_raw: &MatF,
        yv_cls: &[i64],
        xa_raw: &MatF,
        ya_cls: &[i64],
        seed: u64,
    ) -> ReviseReport {
        let (xv, iv) = self.subset_centered(xv_raw, cid);
        let (xa, ia) = self.subset_centered(xa_raw, cid);
        if xv.rows < 16 || xa.rows < 16 {
            return ReviseReport {
                revised: false,
                concept_id: cid,
                new_version: 1,
                old_acc_on_new_rule: 0.0,
                new_acc_on_new_rule: 0.0,
            };
        }
        let yv: Vec<i64> = iv.iter().map(|&i| yv_cls[i]).collect();
        let ya: Vec<i64> = ia.iter().map(|&i| ya_cls[i]).collect();
        let ctr = self.discoverer.manifolds[cid as usize].center.clone();
        let ver = self.discoverer.manifolds[cid as usize].version;

        let mut xa_abs = xa.clone();
        for i in 0..xa_abs.rows {
            for j in 0..self.dim {
                xa_abs.set(i, j, xa_abs.get(i, j) + ctr[j] as f32);
            }
        }
        let old_acc = accuracy_cls(&self.predict(&xa_abs), &ya);

        let base = seed + (cid as u64) * 31 + (ver as u64);
        let mut f1 = ConceptSkillNet::new(self.dim, 96, 48, 2, true, base);
        let mut f2 = ConceptSkillNet::new(self.dim, 96, 48, 2, true, base + 77);
        fit_clean_net(&mut f1, &xv, Some(&yv), None, false, 90, 0.006, 0.02, 0.0, base);
        fit_clean_net(&mut f2, &xv, Some(&yv), None, false, 90, 0.006, 0.02, 0.0, base + 77);
        let fresh = SkillEnsemble {
            members: vec![f1, f2],
        };
        let new_acc = eval_acc(&fresh, &xa, &ya);
        if new_acc <= old_acc {
            return ReviseReport {
                revised: false,
                concept_id: cid,
                new_version: ver,
                old_acc_on_new_rule: old_acc,
                new_acc_on_new_rule: new_acc,
            };
        }
        let j = self.heads.len() as i64;
        self.heads.push(fresh);
        self.head_task_types.push("binary".to_string());
        self.links.insert(cid, j);
        self.adapters.insert(cid, AffineAdapter::new(self.dim));
        self.discoverer.manifolds[cid as usize].version = ver + 1;
        let ax = xa_abs.slice_rows(0, xa_abs.rows.min(64));
        let ap = self.predict(&ax);
        self.anchors.insert(cid, (ax, ap));
        ReviseReport {
            revised: true,
            concept_id: cid,
            new_version: ver + 1,
            old_acc_on_new_rule: old_acc,
            new_acc_on_new_rule: new_acc,
        }
    }

    pub fn predict(&self, x: &MatF) -> Vec<i64> {
        let r = self.discoverer.route(x);
        let mut out = vec![-1i64; x.rows];
        for (&cid, &hidx) in &self.links {
            let idx: Vec<usize> = (0..x.rows).filter(|&i| r[i] == cid).collect();
            if idx.is_empty() {
                continue;
            }
            let m = &self.discoverer.manifolds[cid as usize];
            let mut loc = x.select_rows(&idx);
            for i in 0..loc.rows {
                for j in 0..self.dim {
                    loc.set(i, j, loc.get(i, j) - m.center[j] as f32);
                }
            }
            let z = self.adapters[&cid].apply(&loc);
            if m.task_type == "regression" {
                for i in idx {
                    out[i] = 0;
                }
            } else {
                let p = self.heads[hidx as usize].predict_cls(&z);
                for (k, &orig) in idx.iter().enumerate() {
                    out[orig] = p[k];
                }
            }
        }
        out
    }

    pub fn predict_concept_logits(&self, cid: i64, x: &MatF) -> MatF {
        let m = &self.discoverer.manifolds[cid as usize];
        let mut loc = x.clone();
        for i in 0..loc.rows {
            for j in 0..self.dim {
                loc.set(i, j, loc.get(i, j) - m.center[j] as f32);
            }
        }
        let z = self.adapters[&cid].apply(&loc);
        self.heads[self.links[&cid] as usize].forward(&z)
    }

    pub fn sleep_consolidate(&mut self, sfpe_grow: usize) -> SleepReport {
        let before_w = self.trunk.hidden_dim;
        let mut prng = Rng::new(999);
        let mut probe = MatD::zeros(32, self.dim);
        for v in &mut probe.data {
            *v = prng.normal01();
        }
        let before: Vec<MatD> = (0..self.trunk.readouts.len())
            .map(|i| self.trunk.forward_skill(&probe, i))
            .collect();
        let after_w = self.trunk.expand_sfpe(sfpe_grow);
        let mut sfpe_drift = 0.0f64;
        for (i, b) in before.iter().enumerate() {
            let a = self.trunk.forward_skill(&probe, i);
            for k in 0..a.data.len() {
                sfpe_drift = sfpe_drift.max((a.data[k] - b.data[k]).abs());
            }
        }
        let mut matches = 0usize;
        let mut total = 0usize;
        for (ax, ap) in self.anchors.values() {
            let p = self.predict(ax);
            total += ap.len();
            for (&pi, &ai) in p.iter().zip(ap.iter()) {
                if pi == ai {
                    matches += 1;
                }
            }
        }
        let rate = if total == 0 {
            1.0
        } else {
            matches as f64 / total as f64
        };
        SleepReport {
            trunk_width_before: before_w,
            trunk_width_after: after_w,
            sfpe_max_drift: sfpe_drift,
            anchor_exact_matches: matches,
            anchor_total: total,
            anchor_retention_rate: rate,
        }
    }

    pub fn save_bin(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let mut f = File::create(path)?;
        f.write_all(b"XIRA")?;
        f.write_all(&1u32.to_le_bytes())?;
        f.write_all(&(self.dim as u32).to_le_bytes())?;
        self.discoverer.serialize(&mut f)?;
        self.fast_kv.serialize(&mut f)?;
        f.write_all(&(self.heads.len() as u32).to_le_bytes())?;
        for (i, h) in self.heads.iter().enumerate() {
            h.serialize(&mut f)?;
            let tb = self.head_task_types[i].as_bytes();
            f.write_all(&(tb.len() as u32).to_le_bytes())?;
            f.write_all(tb)?;
        }
        f.write_all(&(self.links.len() as u32).to_le_bytes())?;
        for (&cid, &hidx) in &self.links {
            f.write_all(&cid.to_le_bytes())?;
            f.write_all(&hidx.to_le_bytes())?;
            self.adapters[&cid].serialize(&mut f)?;
        }
        Ok(())
    }

    pub fn load_bin(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic)?;
        if &magic != b"XIRA" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad XIRA magic"));
        }
        let mut b4 = [0u8; 4];
        let mut b8 = [0u8; 8];
        f.read_exact(&mut b4)?;
        let _ver = u32::from_le_bytes(b4);
        f.read_exact(&mut b4)?;
        let dim = u32::from_le_bytes(b4) as usize;
        let mut agent = Self::new(dim, 64);
        agent.discoverer = AutonomousConceptDiscoverer::deserialize(&mut f)?;
        agent.fast_kv = FastDeltaKVBankD::deserialize(&mut f)?;
        f.read_exact(&mut b4)?;
        let nh = u32::from_le_bytes(b4) as usize;
        for _ in 0..nh {
            agent.heads.push(SkillEnsemble::deserialize(&mut f)?);
            f.read_exact(&mut b4)?;
            let tl = u32::from_le_bytes(b4) as usize;
            let mut tb = vec![0u8; tl];
            f.read_exact(&mut tb)?;
            let tt = String::from_utf8(tb)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad task_type"))?;
            agent.head_task_types.push(tt);
        }
        f.read_exact(&mut b4)?;
        let nl = u32::from_le_bytes(b4) as usize;
        for _ in 0..nl {
            f.read_exact(&mut b8)?;
            let cid = i64::from_le_bytes(b8);
            f.read_exact(&mut b8)?;
            let hidx = i64::from_le_bytes(b8);
            agent.links.insert(cid, hidx);
            agent.adapters.insert(cid, AffineAdapter::deserialize(&mut f)?);
        }
        Ok(agent)
    }
}

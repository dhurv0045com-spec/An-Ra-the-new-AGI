//! Hyperion X17 Bounded Multi-Hypothesis & Deterministic Continual Memory Engine (`hyperion_mem`).
//!
//! Pure Rust `cdylib` (`f64` numerical core, deterministic `SplitMix64` PRNG, zero unsafe leaks)
//! implementing four integrated subsystems for Project AN-RA Hyperion X17:
//!   A. Bounded Multi-Hypothesis Bayesian Belief & Conflict-Driven Slot Manager (BALAH DIA-29..34)
//!   B. Bounded Associative Delta-KV Episodic Store with Exact Erasure & Tombstones
//!   C. Surprise-Prioritized Deterministic Continual Replay Sampler (16 balanced stages S1..S16)
//!   D. Active VOI / Exact Shannon Expected Information Gain (EIG, in bits) Query Ranker

use std::f64::consts::PI;
use std::mem;
use std::slice;

// ============================================================================
// Constants (exact shared specification with Python reference)
// ============================================================================

const NUM_REPLAY_STAGES: usize = 16;
const MAX_ANCHORS: usize = 4;

// Subsystem A: Source reliability discounted Beta-Bernoulli posterior
const TRUST_INIT_A: f64 = 1.0;
const TRUST_INIT_B: f64 = 1.0;
const TRUST_DECAY: f64 = 0.92;
const TRUST_PRIOR_A: f64 = 0.25;
const TRUST_PRIOR_B: f64 = 0.25;

// Subsystem A: Multi-hypothesis Bayesian belief & conflict-splitting constants
const VAR_INIT: f64 = 1.0;
const VAR_FLOOR: f64 = 1e-4;
const MIN_SPLIT_TRUST: f64 = 0.25;
const LOG_EV_DECAY: f64 = 0.98;
const EMA_BETA: f64 = 0.2;
const SPLIT_PRIOR_PENALTY: f64 = 0.5;
const ANCHOR_KEY_CONFLICT_COS: f64 = 0.5;

// ============================================================================
// Deterministic PRNG: SplitMix64
// ============================================================================

#[derive(Clone, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Exact IEEE-754 53-bit uniform float in [0.0, 1.0).
    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

// ============================================================================
// Math helpers (strict IEEE-754 f64, zero NaN/div-by-zero)
// ============================================================================

#[inline]
fn all_finite(v: &[f64]) -> bool {
    v.iter().all(|x| x.is_finite())
}

#[inline]
fn l2_sq(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for i in 0..a.len() {
        let diff = a[i] - b[i];
        s += diff * diff;
    }
    s
}

#[inline]
fn l2_dist(a: &[f64], b: &[f64]) -> f64 {
    l2_sq(a, b).sqrt()
}

#[inline]
fn cosine_sim(a: &[f64], b: &[f64]) -> f64 {
    let mut dot = 0.0;
    let mut na2 = 0.0;
    let mut nb2 = 0.0;
    for i in 0..a.len() {
        let x = a[i];
        let y = b[i];
        dot += x * y;
        na2 += x * x;
        nb2 += y * y;
    }
    let denom = (na2 * nb2).sqrt();
    if denom <= 1e-18 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

#[inline]
fn logaddexp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let hi = a.max(b);
    let lo = a.min(b);
    hi + (lo - hi).exp().ln_1p()
}

// ============================================================================
// FFI-safe stats & slot metadata structs
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HMemStats {
    pub max_hyps: u64,
    pub active_hyps: u64,
    pub total_splits: u64,
    pub total_merges: u64,
    pub poison_discounted: u64,
    pub eviction_blocked: u64,
    pub kv_cap: u64,
    pub kv_active: u64,
    pub kv_tombstones: u64,
    pub kv_erases: u64,
    pub kv_surprise_skipped: u64,
    pub kv_evictions: u64,
    pub replay_cap: u64,
    pub replay_len: u64,
    pub replay_active_stages: u64,
    pub state_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HMemHypMeta {
    pub active: u8,
    pub tombstone: u8,
    pub rare_protected: u8,
    pub anchor_count: u8,
    pub _pad: u32,
    pub age: u64,
    pub log_evidence: f64,
    pub variance: f64,
    pub evidence_count: f64,
    pub source_rel_ema: f64,
}

// ============================================================================
// Internal Subsystem Data Structures
// ============================================================================

#[derive(Clone, Debug)]
struct SourceTracker {
    alpha: f64,
    beta: f64,
}

impl SourceTracker {
    fn new() -> Self {
        Self {
            alpha: TRUST_INIT_A,
            beta: TRUST_INIT_B,
        }
    }

    #[inline]
    fn trust(&self) -> f64 {
        let denom = self.alpha + self.beta;
        if denom <= 0.0 {
            0.5
        } else {
            (self.alpha / denom).clamp(0.0, 1.0)
        }
    }

    #[inline]
    fn update(&mut self, outcome: f64, weight: f64) -> f64 {
        let y = outcome.clamp(0.0, 1.0);
        self.alpha = TRUST_DECAY * self.alpha + (1.0 - TRUST_DECAY) * TRUST_PRIOR_A + weight * y;
        self.beta =
            TRUST_DECAY * self.beta + (1.0 - TRUST_DECAY) * TRUST_PRIOR_B + weight * (1.0 - y);
        self.trust()
    }
}

#[derive(Clone, Debug)]
struct AnchorPair {
    key: Vec<f64>,
    val: Vec<f64>,
}

#[derive(Clone, Debug)]
struct HypSlot {
    active: bool,
    tombstone: bool,
    rare_protected: bool,
    proto: Vec<f64>,
    key_proto: Vec<f64>,
    anchors: Vec<AnchorPair>,
    anchor_cursor: usize,
    log_evidence: f64,
    variance: f64,
    evidence_count: f64,
    age: u64,
    source_rel_ema: f64,
}

impl HypSlot {
    fn dormant(dim: usize) -> Self {
        Self {
            active: false,
            tombstone: false,
            rare_protected: false,
            proto: vec![0.0; dim],
            key_proto: vec![0.0; dim],
            anchors: Vec::with_capacity(MAX_ANCHORS),
            anchor_cursor: 0,
            log_evidence: f64::NEG_INFINITY,
            variance: VAR_INIT,
            evidence_count: 0.0,
            age: 0,
            source_rel_ema: 0.5,
        }
    }

    fn reset_dormant(&mut self, mark_tombstone: bool) {
        self.active = false;
        self.tombstone = mark_tombstone;
        self.rare_protected = false;
        self.proto.fill(0.0);
        self.key_proto.fill(0.0);
        self.anchors.clear();
        self.anchor_cursor = 0;
        self.log_evidence = f64::NEG_INFINITY;
        self.variance = VAR_INIT;
        self.evidence_count = 0.0;
        self.age = 0;
        self.source_rel_ema = 0.5;
    }

    fn activate(
        &mut self,
        key: &[f64],
        value: &[f64],
        log_evidence: f64,
        trust: f64,
        is_rare: bool,
    ) {
        self.active = true;
        self.tombstone = false;
        self.rare_protected = is_rare;
        self.proto.copy_from_slice(value);
        self.key_proto.copy_from_slice(key);
        self.anchors.clear();
        self.anchors.push(AnchorPair {
            key: key.to_vec(),
            val: value.to_vec(),
        });
        self.anchor_cursor = 1;
        self.log_evidence = log_evidence;
        self.variance = VAR_INIT;
        self.evidence_count = trust;
        self.age = 0;
        self.source_rel_ema = trust;
    }

    /// Record anchor while preserving anchor[0] (the founding invariant of this slot).
    fn push_anchor(&mut self, key: &[f64], value: &[f64]) {
        let pair = AnchorPair {
            key: key.to_vec(),
            val: value.to_vec(),
        };
        if self.anchors.len() < MAX_ANCHORS {
            self.anchors.push(pair);
            self.anchor_cursor = self.anchors.len();
        } else {
            // Preserve founding anchor at index 0; rotate indices 1..MAX_ANCHORS
            let rot = 1 + ((self.anchor_cursor.saturating_sub(1)) % (MAX_ANCHORS - 1));
            self.anchors[rot] = pair;
            self.anchor_cursor = self.anchor_cursor.wrapping_add(1);
        }
    }
}

#[derive(Clone, Debug)]
struct KvEntry {
    active: bool,
    tombstone: bool,
    key_id: u64,
    key: Vec<f64>,
    value: Vec<f64>,
    salience: f64,
    stage_id: u32,
    rare_anchor: bool,
    write_tick: u64,
}

impl KvEntry {
    fn empty(dim: usize) -> Self {
        Self {
            active: false,
            tombstone: false,
            key_id: 0,
            key: vec![0.0; dim],
            value: vec![0.0; dim],
            salience: 0.0,
            stage_id: 0,
            rare_anchor: false,
            write_tick: 0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ReplayItem {
    sample_id: u64,
    surprise: f64,
}

#[derive(Clone, Debug)]
struct ReplayStage {
    items: Vec<ReplayItem>,
    seen_count: u64,
}

impl ReplayStage {
    fn new(cap: usize) -> Self {
        Self {
            items: Vec::with_capacity(cap),
            seen_count: 0,
        }
    }
}

// ============================================================================
// Core Engine: HyperionMem
// ============================================================================

pub struct HyperionMem {
    dim: usize,
    max_hyps: usize,
    split_threshold: f64,
    merge_cos_threshold: f64,

    // Subsystem A: Multi-Hypothesis Slot Manager & Source Trust
    hyps: Vec<HypSlot>,
    sources: Vec<SourceTracker>,
    hyp_tick: u64,
    total_splits: u64,
    total_merges: u64,
    poison_discounted: u64,
    eviction_blocked: u64,

    // Subsystem B: Bounded Associative Delta-KV Store
    kv_entries: Vec<KvEntry>,
    kv_tick: u64,
    kv_erases: u64,
    kv_surprise_skipped: u64,
    kv_evictions: u64,

    // Subsystem C: Stage-Balanced Continual Replay Sampler (16 stages)
    replay_stage_cap: usize,
    replay_stages: Vec<ReplayStage>,
    replay_ids_buf: Vec<u64>,
    replay_cdf_buf: Vec<f64>,

    // Deterministic seeded PRNG
    rng: SplitMix64,
}

impl HyperionMem {
    pub fn new(
        max_hyps: usize,
        dim: usize,
        kv_cap: usize,
        replay_cap: usize,
        max_sources: usize,
        split_threshold: f64,
        merge_cos_threshold: f64,
        seed: u64,
    ) -> Self {
        let d = dim.max(1);
        let m = max_hyps.max(1);
        let kcap = kv_cap.max(1);
        let n_src = max_sources.max(1);
        let stage_cap = (replay_cap / NUM_REPLAY_STAGES).max(1);
        let total_rcap = stage_cap * NUM_REPLAY_STAGES;

        let s_thresh = if split_threshold.is_finite() {
            split_threshold.max(1e-9)
        } else {
            0.5
        };
        let m_thresh = if merge_cos_threshold.is_finite() {
            merge_cos_threshold.clamp(-1.0, 1.0)
        } else {
            0.95
        };

        Self {
            dim: d,
            max_hyps: m,
            split_threshold: s_thresh,
            merge_cos_threshold: m_thresh,
            hyps: (0..m).map(|_| HypSlot::dormant(d)).collect(),
            sources: (0..n_src).map(|_| SourceTracker::new()).collect(),
            hyp_tick: 0,
            total_splits: 0,
            total_merges: 0,
            poison_discounted: 0,
            eviction_blocked: 0,
            kv_entries: (0..kcap).map(|_| KvEntry::empty(d)).collect(),
            kv_tick: 0,
            kv_erases: 0,
            kv_surprise_skipped: 0,
            kv_evictions: 0,
            replay_stage_cap: stage_cap,
            replay_stages: (0..NUM_REPLAY_STAGES)
                .map(|_| ReplayStage::new(stage_cap))
                .collect(),
            replay_ids_buf: Vec::with_capacity(total_rcap),
            replay_cdf_buf: Vec::with_capacity(total_rcap),
            rng: SplitMix64::new(seed),
        }
    }

    // ------------------------------------------------------------------------
    // Subsystem A: Multi-Hypothesis Bayesian Belief, Conflict Split & Merge
    // ------------------------------------------------------------------------

    pub fn update_source_trust(&mut self, source_id: usize, outcome: f64, weight: f64) -> f64 {
        if source_id >= self.sources.len()
            || !outcome.is_finite()
            || !weight.is_finite()
            || weight < 0.0
        {
            return -1.0;
        }
        self.sources[source_id].update(outcome, weight)
    }

    pub fn get_source_trust(&self, source_id: usize) -> f64 {
        if source_id >= self.sources.len() {
            return -1.0;
        }
        self.sources[source_id].trust()
    }

    fn normalize_log_evidences(&mut self) {
        let mut max_le = f64::NEG_INFINITY;
        for h in &self.hyps {
            if h.active && !h.tombstone && h.log_evidence > max_le {
                max_le = h.log_evidence;
            }
        }
        if max_le.is_finite() {
            for h in &mut self.hyps {
                if h.active && !h.tombstone {
                    h.log_evidence -= max_le;
                }
            }
        }
    }

    fn winning_active_slot(&self) -> Option<usize> {
        let mut best: Option<(usize, f64)> = None;
        for (idx, h) in self.hyps.iter().enumerate() {
            if h.active && !h.tombstone {
                match best {
                    None => best = Some((idx, h.log_evidence)),
                    Some((_, b_le)) if h.log_evidence > b_le => best = Some((idx, h.log_evidence)),
                    _ => {}
                }
            }
        }
        best.map(|(idx, _)| idx)
    }

    fn anchors_compatible(&self, i: usize, j: usize) -> bool {
        let hi = &self.hyps[i];
        let hj = &self.hyps[j];
        let tol = self.split_threshold;

        for a in &hi.anchors {
            if l2_dist(&hj.proto, &a.val) > tol {
                return false;
            }
        }
        for b in &hj.anchors {
            if l2_dist(&hi.proto, &b.val) > tol {
                return false;
            }
        }
        for a in &hi.anchors {
            for b in &hj.anchors {
                if cosine_sim(&a.key, &b.key) > ANCHOR_KEY_CONFLICT_COS
                    && l2_dist(&a.val, &b.val) > tol
                {
                    return false;
                }
            }
        }
        true
    }

    fn merge_compatible_hyps(&mut self) -> usize {
        let mut merged_count = 0;
        let m = self.max_hyps;
        let d = self.dim;

        loop {
            let mut candidate: Option<(usize, usize)> = None;
            'outer: for i in 0..m {
                if !self.hyps[i].active || self.hyps[i].tombstone {
                    continue;
                }
                for j in (i + 1)..m {
                    if !self.hyps[j].active || self.hyps[j].tombstone {
                        continue;
                    }
                    // Never dilute a rare-exception-protected slot with a non-rare slot
                    if self.hyps[i].rare_protected != self.hyps[j].rare_protected {
                        continue;
                    }
                    let cos = cosine_sim(&self.hyps[i].proto, &self.hyps[j].proto);
                    if cos > self.merge_cos_threshold && self.anchors_compatible(i, j) {
                        candidate = Some((i, j));
                        break 'outer;
                    }
                }
            }

            let Some((i, j)) = candidate else {
                break;
            };

            let (keeper, absorbed) = if self.hyps[i].evidence_count >= self.hyps[j].evidence_count {
                (i, j)
            } else {
                (j, i)
            };

            let nk = self.hyps[keeper].evidence_count.max(1e-12);
            let na = self.hyps[absorbed].evidence_count.max(1e-12);
            let n_tot = nk + na;
            let wk = nk / n_tot;
            let wa = na / n_tot;

            let mut new_proto = vec![0.0; d];
            let mut new_key_proto = vec![0.0; d];
            for k in 0..d {
                new_proto[k] = wk * self.hyps[keeper].proto[k] + wa * self.hyps[absorbed].proto[k];
                new_key_proto[k] =
                    wk * self.hyps[keeper].key_proto[k] + wa * self.hyps[absorbed].key_proto[k];
            }

            // Exact law-of-total-variance pooled isotropic variance
            let msd_k = l2_sq(&self.hyps[keeper].proto, &new_proto) / (d as f64);
            let msd_a = l2_sq(&self.hyps[absorbed].proto, &new_proto) / (d as f64);
            let new_var = (wk * (self.hyps[keeper].variance + msd_k)
                + wa * (self.hyps[absorbed].variance + msd_a))
                .max(VAR_FLOOR);

            let new_log_ev = logaddexp(
                self.hyps[keeper].log_evidence,
                self.hyps[absorbed].log_evidence,
            );
            let new_ema =
                wk * self.hyps[keeper].source_rel_ema + wa * self.hyps[absorbed].source_rel_ema;
            let new_age = self.hyps[keeper].age.max(self.hyps[absorbed].age);
            let new_rare = self.hyps[keeper].rare_protected || self.hyps[absorbed].rare_protected;

            // Preserve founding anchor of both parent slots first, then fill up to MAX_ANCHORS
            let mut merged_anchors = Vec::with_capacity(MAX_ANCHORS);
            if !self.hyps[keeper].anchors.is_empty() {
                merged_anchors.push(self.hyps[keeper].anchors[0].clone());
            }
            if !self.hyps[absorbed].anchors.is_empty() && merged_anchors.len() < MAX_ANCHORS {
                merged_anchors.push(self.hyps[absorbed].anchors[0].clone());
            }
            for a in self.hyps[keeper].anchors.iter().skip(1) {
                if merged_anchors.len() >= MAX_ANCHORS {
                    break;
                }
                merged_anchors.push(a.clone());
            }
            for a in self.hyps[absorbed].anchors.iter().skip(1) {
                if merged_anchors.len() >= MAX_ANCHORS {
                    break;
                }
                merged_anchors.push(a.clone());
            }

            {
                let hk = &mut self.hyps[keeper];
                hk.proto = new_proto;
                hk.key_proto = new_key_proto;
                hk.variance = new_var;
                hk.log_evidence = new_log_ev;
                hk.evidence_count = n_tot;
                hk.source_rel_ema = new_ema;
                hk.age = new_age;
                hk.rare_protected = new_rare;
                hk.anchor_cursor = merged_anchors.len();
                hk.anchors = merged_anchors;
            }
            self.hyps[absorbed].reset_dormant(false);

            self.total_merges += 1;
            merged_count += 1;
        }

        if merged_count > 0 {
            self.normalize_log_evidences();
        }
        merged_count
    }

    pub fn observe_hyp(
        &mut self,
        key: &[f64],
        value: &[f64],
        source_id: usize,
        is_rare: bool,
    ) -> i32 {
        if key.len() != self.dim
            || value.len() != self.dim
            || source_id >= self.sources.len()
            || !all_finite(key)
            || !all_finite(value)
        {
            return -1;
        }

        self.hyp_tick += 1;
        for h in &mut self.hyps {
            if h.active && !h.tombstone {
                h.age += 1;
            }
        }

        let trust = self.sources[source_id].trust();
        let d_f = self.dim as f64;

        let Some(m_win) = self.winning_active_slot() else {
            // No active hypothesis yet
            if trust < MIN_SPLIT_TRUST {
                self.poison_discounted += 1;
                return -2;
            }
            self.hyps[0].activate(key, value, 0.0, trust, is_rare);
            return 0;
        };

        // Find closest active slot and residuals BEFORE updating prototypes
        let r_win = l2_dist(value, &self.hyps[m_win].proto);
        let mut m_closest = m_win;
        let mut r_closest = r_win;
        for (idx, h) in self.hyps.iter().enumerate() {
            if h.active && !h.tombstone {
                let r = l2_dist(value, &h.proto);
                if r < r_closest {
                    r_closest = r;
                    m_closest = idx;
                }
            }
        }

        // Tempered Gaussian Bayesian log-evidence update for ALL active hypotheses
        for h in &mut self.hyps {
            if h.active && !h.tombstone {
                let r2 = l2_sq(value, &h.proto);
                let var = h.variance.max(VAR_FLOOR);
                let log_lik = -0.5 * (d_f * (2.0 * PI * var).ln() + r2 / var);
                h.log_evidence = LOG_EV_DECAY * h.log_evidence + trust * log_lik;
            }
        }

        // Conflict-driven splitting check
        if r_win > self.split_threshold && r_closest > self.split_threshold {
            if trust < MIN_SPLIT_TRUST {
                // Poisoned source cannot spawn conflicting slots or corrupt prototypes
                self.poison_discounted += 1;
                self.normalize_log_evidences();
                return self.winning_active_slot().map(|i| i as i32).unwrap_or(-2);
            }

            // Allocate dormant/tombstoned slot first, else evict lowest-log-evidence non-rare slot
            let dst = self
                .hyps
                .iter()
                .position(|h| !h.active || h.tombstone)
                .or_else(|| {
                    let mut victim: Option<(usize, f64, f64)> = None;
                    for (idx, h) in self.hyps.iter().enumerate() {
                        if h.active && !h.tombstone && !h.rare_protected {
                            match victim {
                                None => victim = Some((idx, h.log_evidence, h.evidence_count)),
                                Some((_, v_le, v_ec)) => {
                                    if h.log_evidence < v_le
                                        || (h.log_evidence == v_le && h.evidence_count < v_ec)
                                    {
                                        victim = Some((idx, h.log_evidence, h.evidence_count));
                                    }
                                }
                            }
                        }
                    }
                    victim.map(|(idx, _, _)| idx)
                });

            let Some(slot_idx) = dst else {
                // All M slots are rare-exception protected: refuse eviction!
                self.eviction_blocked += 1;
                self.normalize_log_evidences();
                return -2;
            };

            let log_lik_new = -0.5 * d_f * (2.0 * PI * VAR_INIT).ln();
            let init_log_ev = trust * log_lik_new - SPLIT_PRIOR_PENALTY;
            self.hyps[slot_idx].activate(key, value, init_log_ev, trust, is_rare);
            self.total_splits += 1;
            self.normalize_log_evidences();
            return slot_idx as i32;
        }

        // Non-conflict update: refine best-matching active hypothesis weighted by source trust
        self.normalize_log_evidences();
        {
            let slot = &mut self.hyps[m_closest];
            let new_n = slot.evidence_count + trust;
            let lr = if new_n > 1e-12 { trust / new_n } else { 0.0 };
            let mut err2_welford = 0.0;
            for k in 0..self.dim {
                let diff_before = value[k] - slot.proto[k];
                slot.proto[k] += lr * diff_before;
                let diff_after = value[k] - slot.proto[k];
                err2_welford += diff_before * diff_after;
                slot.key_proto[k] += lr * (key[k] - slot.key_proto[k]);
            }
            let obs_var = err2_welford / d_f;
            slot.variance = ((1.0 - lr) * slot.variance + lr * obs_var).max(VAR_FLOOR);
            slot.evidence_count = new_n;
            slot.source_rel_ema = (1.0 - EMA_BETA) * slot.source_rel_ema + EMA_BETA * trust;
            if is_rare {
                slot.rare_protected = true;
            }
            if trust >= MIN_SPLIT_TRUST {
                slot.push_anchor(key, value);
            }
        }

        self.merge_compatible_hyps();
        self.winning_active_slot().map(|i| i as i32).unwrap_or(-2)
    }

    pub fn get_hyp_weights(&self, out_weights: &mut [f64]) -> i32 {
        if out_weights.len() < self.max_hyps {
            return -1;
        }
        let mut max_le = f64::NEG_INFINITY;
        let mut active_cnt: i32 = 0;
        for h in &self.hyps {
            if h.active && !h.tombstone {
                active_cnt += 1;
                if h.log_evidence > max_le {
                    max_le = h.log_evidence;
                }
            }
        }
        if active_cnt == 0 {
            for w in out_weights.iter_mut().take(self.max_hyps) {
                *w = 0.0;
            }
            return 0;
        }
        let mut sum_exp = 0.0;
        for (i, h) in self.hyps.iter().enumerate() {
            if h.active && !h.tombstone {
                let e = (h.log_evidence - max_le).exp();
                out_weights[i] = e;
                sum_exp += e;
            } else {
                out_weights[i] = 0.0;
            }
        }
        if sum_exp > 0.0 {
            for w in out_weights.iter_mut().take(self.max_hyps) {
                *w /= sum_exp;
            }
        }
        active_cnt
    }

    pub fn tombstone_hyp(&mut self, slot_idx: usize) -> i32 {
        if slot_idx >= self.max_hyps {
            return -1;
        }
        self.hyps[slot_idx].reset_dormant(true);
        self.normalize_log_evidences();
        0
    }

    pub fn get_hyp_proto(&self, slot_idx: usize, out_proto: &mut [f64]) -> i32 {
        if slot_idx >= self.max_hyps || out_proto.len() != self.dim {
            return -1;
        }
        out_proto.copy_from_slice(&self.hyps[slot_idx].proto);
        0
    }

    pub fn get_hyp_meta(&self, slot_idx: usize) -> Option<HMemHypMeta> {
        let h = self.hyps.get(slot_idx)?;
        Some(HMemHypMeta {
            active: u8::from(h.active),
            tombstone: u8::from(h.tombstone),
            rare_protected: u8::from(h.rare_protected),
            anchor_count: h.anchors.len().min(255) as u8,
            _pad: 0,
            age: h.age,
            log_evidence: h.log_evidence,
            variance: h.variance,
            evidence_count: h.evidence_count,
            source_rel_ema: h.source_rel_ema,
        })
    }

    // ------------------------------------------------------------------------
    // Subsystem B: Bounded Associative Delta-KV Store with Exact Erasure
    // ------------------------------------------------------------------------

    fn kv_query_associative(&self, key: &[f64], out: &mut [f64]) -> bool {
        out.fill(0.0);
        let mut sum_w = 0.0;
        for entry in &self.kv_entries {
            if entry.active && !entry.tombstone {
                let c = cosine_sim(key, &entry.key);
                if c > 1e-12 {
                    sum_w += c;
                    for k in 0..self.dim {
                        out[k] += c * entry.value[k];
                    }
                }
            }
        }
        if sum_w > 0.0 {
            for v in out.iter_mut() {
                *v /= sum_w;
            }
            true
        } else {
            false
        }
    }

    pub fn kv_write(
        &mut self,
        key_id: u64,
        key: &[f64],
        value: &[f64],
        salience: f64,
        stage_id: u32,
        beta: f64,
        surprise_threshold: f64,
        is_rare_anchor: bool,
    ) -> i32 {
        if key_id == 0
            || key.len() != self.dim
            || value.len() != self.dim
            || !all_finite(key)
            || !all_finite(value)
            || !salience.is_finite()
            || !beta.is_finite()
            || !surprise_threshold.is_finite()
        {
            return -1;
        }

        let existing_active = self
            .kv_entries
            .iter()
            .position(|e| e.active && !e.tombstone && e.key_id == key_id);
        let existing_tomb = if existing_active.is_none() {
            self.kv_entries
                .iter()
                .position(|e| !e.active && e.tombstone && e.key_id == key_id)
        } else {
            None
        };

        // Compute current memory prediction for surprise gating
        let mut pred = vec![0.0; self.dim];
        if let Some(idx) = existing_active {
            pred.copy_from_slice(&self.kv_entries[idx].value);
        } else if existing_tomb.is_none() {
            let _ = self.kv_query_associative(key, &mut pred);
        }

        let surprise = l2_dist(value, &pred);
        if surprise_threshold > 0.0 && surprise < surprise_threshold {
            self.kv_surprise_skipped += 1;
            return 0;
        }

        self.kv_tick += 1;
        let tick = self.kv_tick;

        // In-place surprise-gated delta update
        if let Some(idx) = existing_active {
            let b = beta.clamp(0.0, 1.0);
            let e = &mut self.kv_entries[idx];
            for k in 0..self.dim {
                e.value[k] += b * (value[k] - e.value[k]);
                e.key[k] += b * (key[k] - e.key[k]);
            }
            e.salience = salience;
            e.stage_id = stage_id;
            e.rare_anchor |= is_rare_anchor;
            e.write_tick = tick;
            return 1;
        }

        // Insert new entry: reuse matching tombstone -> empty slot -> oldest tombstone -> bounded eviction
        let mut evicted = false;
        let dst = if let Some(idx) = existing_tomb {
            idx
        } else if let Some(idx) = self
            .kv_entries
            .iter()
            .position(|e| !e.active && !e.tombstone)
        {
            idx
        } else if let Some((idx, _)) = self
            .kv_entries
            .iter()
            .enumerate()
            .filter(|(_, e)| !e.active && e.tombstone)
            .min_by_key(|(idx, e)| (e.write_tick, *idx))
        {
            idx
        } else {
            // Capacity-bounded eviction protecting explicit rare anchors AND singleton rare-stage anchors
            let mut tier3_victim: Option<(usize, f64, u64)> = None;
            let mut tier2_victim: Option<(usize, f64, u64)> = None;

            for (idx, e) in self.kv_entries.iter().enumerate() {
                if !e.active || e.tombstone || e.rare_anchor {
                    continue;
                }
                let stage_cnt = self
                    .kv_entries
                    .iter()
                    .filter(|o| o.active && !o.tombstone && o.stage_id == e.stage_id)
                    .count();

                let target = if stage_cnt > 1 {
                    &mut tier3_victim
                } else {
                    &mut tier2_victim
                };
                let replace = match *target {
                    None => true,
                    Some((_, v_sal, v_tick)) => {
                        e.salience < v_sal || (e.salience == v_sal && e.write_tick < v_tick)
                    }
                };
                if replace {
                    *target = Some((idx, e.salience, e.write_tick));
                }
            }

            let Some((victim_idx, _, _)) = tier3_victim.or(tier2_victim) else {
                self.eviction_blocked += 1;
                return -2;
            };
            evicted = true;
            self.kv_evictions += 1;
            victim_idx
        };

        let e = &mut self.kv_entries[dst];
        e.active = true;
        e.tombstone = false;
        e.key_id = key_id;
        e.key.copy_from_slice(key);
        e.value.copy_from_slice(value);
        e.salience = salience;
        e.stage_id = stage_id;
        e.rare_anchor = is_rare_anchor;
        e.write_tick = tick;

        if evicted {
            3
        } else {
            2
        }
    }

    pub fn kv_query(&self, key_id: u64, key: Option<&[f64]>, out_value: &mut [f64]) -> i32 {
        if out_value.len() != self.dim {
            return -1;
        }
        if key_id != 0 {
            for e in &self.kv_entries {
                if e.active && !e.tombstone && e.key_id == key_id {
                    out_value.copy_from_slice(&e.value);
                    return 1;
                }
            }
            out_value.fill(0.0);
            return 0;
        }

        let Some(kvec) = key else {
            return -1;
        };
        if kvec.len() != self.dim || !all_finite(kvec) {
            return -1;
        }
        if self.kv_query_associative(kvec, out_value) {
            1
        } else {
            0
        }
    }

    pub fn kv_erase(&mut self, key_id: u64) -> f64 {
        if key_id == 0 {
            return -1.0;
        }
        self.kv_tick += 1;
        let tick = self.kv_tick;
        for e in &mut self.kv_entries {
            if e.active && !e.tombstone && e.key_id == key_id {
                e.active = false;
                e.tombstone = true;
                e.key.fill(0.0);
                e.value.fill(0.0);
                e.salience = 0.0;
                e.rare_anchor = false;
                e.write_tick = tick;
                self.kv_erases += 1;
                break;
            }
        }
        // Verify exact post-erasure residual norm on key_id (must be identically 0.0)
        let mut check = vec![0.0; self.dim];
        let _ = self.kv_query(key_id, None, &mut check);
        check.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    // ------------------------------------------------------------------------
    // Subsystem C: Surprise-Prioritized Stage-Balanced Replay Sampler
    // ------------------------------------------------------------------------

    pub fn replay_add(&mut self, sample_id: u64, stage_id: u32, surprise: f64) -> i32 {
        let s = stage_id as usize;
        if s >= NUM_REPLAY_STAGES || !surprise.is_finite() {
            return -1;
        }
        let surp = surprise.max(0.0);
        let stage_cap = self.replay_stage_cap;

        let stage = &mut self.replay_stages[s];
        stage.seen_count += 1;
        if stage.items.len() < stage_cap {
            stage.items.push(ReplayItem {
                sample_id,
                surprise: surp,
            });
        } else {
            // Deterministic Algorithm R reservoir update per stage
            let j = self.rng.next_u64() % stage.seen_count;
            if (j as usize) < stage_cap {
                stage.items[j as usize] = ReplayItem {
                    sample_id,
                    surprise: surp,
                };
            }
        }

        let total: usize = self.replay_stages.iter().map(|st| st.items.len()).sum();
        total as i32
    }

    pub fn replay_sample(&mut self, alpha: f64, out_ids: &mut [u64]) -> usize {
        if out_ids.is_empty() || !alpha.is_finite() {
            return 0;
        }
        let a = alpha.clamp(0.0, 1.0);

        let mut k_active: usize = 0;
        let mut n_total: usize = 0;
        let mut sum_surprise = 0.0;
        for st in &self.replay_stages {
            if !st.items.is_empty() {
                k_active += 1;
                n_total += st.items.len();
                for it in &st.items {
                    sum_surprise += it.surprise;
                }
            }
        }
        if n_total == 0 {
            return 0;
        }

        self.replay_ids_buf.clear();
        self.replay_cdf_buf.clear();

        let inv_k = 1.0 / (k_active as f64);
        let mut acc = 0.0;
        for st in &self.replay_stages {
            let ns = st.items.len();
            if ns == 0 {
                continue;
            }
            let u_w = inv_k / (ns as f64);
            for it in &st.items {
                let q_w = if sum_surprise > 0.0 {
                    it.surprise / sum_surprise
                } else {
                    u_w
                };
                let p_w = (1.0 - a) * u_w + a * q_w;
                acc += p_w;
                self.replay_ids_buf.push(it.sample_id);
                self.replay_cdf_buf.push(acc);
            }
        }
        if let Some(last) = self.replay_cdf_buf.last_mut() {
            *last = 1.0;
        }

        let last_idx = n_total - 1;
        for slot in out_ids.iter_mut() {
            let u = self.rng.next_f64();
            let idx = self.replay_cdf_buf.partition_point(|&c| c <= u).min(last_idx);
            *slot = self.replay_ids_buf[idx];
        }
        out_ids.len()
    }

    // ------------------------------------------------------------------------
    // Stats & Exact Memory Footprint Accounting
    // ------------------------------------------------------------------------

    pub fn stats(&self) -> HMemStats {
        let active_hyps = self
            .hyps
            .iter()
            .filter(|h| h.active && !h.tombstone)
            .count() as u64;
        let kv_active = self
            .kv_entries
            .iter()
            .filter(|e| e.active && !e.tombstone)
            .count() as u64;
        let kv_tombstones = self
            .kv_entries
            .iter()
            .filter(|e| !e.active && e.tombstone)
            .count() as u64;
        let replay_len = self
            .replay_stages
            .iter()
            .map(|st| st.items.len() as u64)
            .sum::<u64>();
        let replay_active_stages = self
            .replay_stages
            .iter()
            .filter(|st| !st.items.is_empty())
            .count() as u64;

        let hyp_bytes: usize = self
            .hyps
            .iter()
            .map(|h| {
                mem::size_of::<HypSlot>()
                    + (h.proto.capacity() + h.key_proto.capacity()) * 8
                    + h.anchors.capacity() * mem::size_of::<AnchorPair>()
                    + h.anchors
                        .iter()
                        .map(|a| (a.key.capacity() + a.val.capacity()) * 8)
                        .sum::<usize>()
            })
            .sum();
        let src_bytes = self.sources.capacity() * mem::size_of::<SourceTracker>();
        let kv_bytes: usize = self
            .kv_entries
            .iter()
            .map(|e| mem::size_of::<KvEntry>() + (e.key.capacity() + e.value.capacity()) * 8)
            .sum();
        let replay_bytes: usize = self
            .replay_stages
            .iter()
            .map(|st| mem::size_of::<ReplayStage>() + st.items.capacity() * mem::size_of::<ReplayItem>())
            .sum::<usize>()
            + self.replay_ids_buf.capacity() * 8
            + self.replay_cdf_buf.capacity() * 8;

        HMemStats {
            max_hyps: self.max_hyps as u64,
            active_hyps,
            total_splits: self.total_splits,
            total_merges: self.total_merges,
            poison_discounted: self.poison_discounted,
            eviction_blocked: self.eviction_blocked,
            kv_cap: self.kv_entries.len() as u64,
            kv_active,
            kv_tombstones,
            kv_erases: self.kv_erases,
            kv_surprise_skipped: self.kv_surprise_skipped,
            kv_evictions: self.kv_evictions,
            replay_cap: (self.replay_stage_cap * NUM_REPLAY_STAGES) as u64,
            replay_len,
            replay_active_stages,
            state_bytes: (mem::size_of::<Self>() + hyp_bytes + src_bytes + kv_bytes + replay_bytes)
                as u64,
        }
    }
}

// ============================================================================
// Subsystem D: Active VOI / Exact Shannon Expected Information Gain (EIG)
// ============================================================================

/// Computes exact Shannon Expected Information Gain in bits (`log2`):
///     EIG(q) = H(O | q) - sum_m p_m * H(O | q, m)
/// for candidate queries `q in 0..q_count` over `m_count` hypotheses and `o_count` outcomes.
/// `likelihoods` has C-contiguous shape `[q_count, m_count, o_count]`.
/// Returns optimal query index `best_q` (deterministic lowest-index tie break), or `-1` on error.
pub fn voi_rank_eig(
    p: &[f64],
    likelihoods: &[f64],
    q_count: usize,
    m_count: usize,
    o_count: usize,
    mut out_eig: Option<&mut [f64]>,
) -> i32 {
    if q_count == 0 || m_count == 0 || o_count == 0 {
        return -1;
    }
    let Some(expected_l_len) = q_count
        .checked_mul(m_count)
        .and_then(|qm| qm.checked_mul(o_count))
    else {
        return -1;
    };
    if p.len() != m_count || likelihoods.len() != expected_l_len {
        return -1;
    }
    if let Some(ref out) = out_eig {
        if out.len() < q_count {
            return -1;
        }
    }

    // Validate & normalize posterior p[0..M]
    let mut p_sum = 0.0;
    for &pm in p {
        if !pm.is_finite() || pm < 0.0 {
            return -1;
        }
        p_sum += pm;
    }
    if p_sum <= 0.0 {
        return -1;
    }

    let mut pm_stack = [0.0f64; 64];
    let mut pm_heap: Vec<f64>;
    let pm_norm: &mut [f64] = if m_count <= 64 {
        &mut pm_stack[..m_count]
    } else {
        pm_heap = vec![0.0; m_count];
        &mut pm_heap
    };
    for m in 0..m_count {
        pm_norm[m] = p[m] / p_sum;
    }

    let mut po_stack = [0.0f64; 64];
    let mut po_heap: Vec<f64>;
    let po_buf: &mut [f64] = if o_count <= 64 {
        &mut po_stack[..o_count]
    } else {
        po_heap = vec![0.0; o_count];
        &mut po_heap
    };

    let mut best_q: usize = 0;
    let mut best_eig = f64::NEG_INFINITY;

    for q in 0..q_count {
        po_buf.fill(0.0);
        let mut h_cond = 0.0;
        let q_base = q * m_count * o_count;

        for m in 0..m_count {
            let row_base = q_base + m * o_count;
            let row = &likelihoods[row_base..row_base + o_count];
            let mut row_sum = 0.0;
            for &val in row {
                if !val.is_finite() || val < 0.0 {
                    return -1;
                }
                row_sum += val;
            }
            if row_sum <= 0.0 {
                return -1;
            }

            let pm = pm_norm[m];
            if pm > 0.0 {
                let mut h_m = 0.0;
                for o in 0..o_count {
                    let prob = row[o] / row_sum;
                    po_buf[o] += pm * prob;
                    if prob > 0.0 {
                        h_m -= prob * prob.log2();
                    }
                }
                h_cond += pm * h_m;
            }
        }

        let mut h_marg = 0.0;
        for &po in po_buf.iter() {
            if po > 0.0 {
                h_marg -= po * po.log2();
            }
        }

        let eig = (h_marg - h_cond).max(0.0);
        if let Some(ref mut out) = out_eig {
            out[q] = eig;
        }
        if eig > best_eig {
            best_eig = eig;
            best_q = q;
        }
    }

    best_q as i32
}

// ============================================================================
// Clean C ABI (`extern "C"`)
// ============================================================================

#[no_mangle]
pub extern "C" fn hmem_create(
    max_hyps: usize,
    dim: usize,
    kv_cap: usize,
    replay_cap: usize,
    max_sources: usize,
    split_threshold: f64,
    merge_cos_threshold: f64,
    seed: u64,
) -> *mut HyperionMem {
    Box::into_raw(Box::new(HyperionMem::new(
        max_hyps,
        dim,
        kv_cap,
        replay_cap,
        max_sources,
        split_threshold,
        merge_cos_threshold,
        seed,
    )))
}

#[no_mangle]
pub unsafe extern "C" fn hmem_free(ptr: *mut HyperionMem) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn hmem_observe_hyp(
    ptr: *mut HyperionMem,
    key: *const f64,
    value: *const f64,
    dim: usize,
    source_id: usize,
    is_rare: u8,
) -> i32 {
    if ptr.is_null() || key.is_null() || value.is_null() {
        return -1;
    }
    let st = &mut *ptr;
    st.observe_hyp(
        slice::from_raw_parts(key, dim),
        slice::from_raw_parts(value, dim),
        source_id,
        is_rare != 0,
    )
}

#[no_mangle]
pub unsafe extern "C" fn hmem_get_hyp_weights(
    ptr: *const HyperionMem,
    out_weights: *mut f64,
    max_len: usize,
) -> i32 {
    if ptr.is_null() || out_weights.is_null() {
        return -1;
    }
    (*ptr).get_hyp_weights(slice::from_raw_parts_mut(out_weights, max_len))
}

#[no_mangle]
pub unsafe extern "C" fn hmem_update_source_trust(
    ptr: *mut HyperionMem,
    source_id: usize,
    outcome: f64,
    weight: f64,
) -> f64 {
    if ptr.is_null() {
        return -1.0;
    }
    (*ptr).update_source_trust(source_id, outcome, weight)
}

#[no_mangle]
pub unsafe extern "C" fn hmem_kv_write(
    ptr: *mut HyperionMem,
    key_id: u64,
    key: *const f64,
    value: *const f64,
    dim: usize,
    salience: f64,
    stage_id: u32,
    beta: f64,
    surprise_threshold: f64,
    is_rare_anchor: u8,
) -> i32 {
    if ptr.is_null() || key.is_null() || value.is_null() {
        return -1;
    }
    (*ptr).kv_write(
        key_id,
        slice::from_raw_parts(key, dim),
        slice::from_raw_parts(value, dim),
        salience,
        stage_id,
        beta,
        surprise_threshold,
        is_rare_anchor != 0,
    )
}

#[no_mangle]
pub unsafe extern "C" fn hmem_kv_query(
    ptr: *const HyperionMem,
    key_id: u64,
    key: *const f64,
    out_value: *mut f64,
    dim: usize,
) -> i32 {
    if ptr.is_null() || out_value.is_null() {
        return -1;
    }
    let key_opt = if key.is_null() {
        None
    } else {
        Some(slice::from_raw_parts(key, dim))
    };
    (*ptr).kv_query(key_id, key_opt, slice::from_raw_parts_mut(out_value, dim))
}

#[no_mangle]
pub unsafe extern "C" fn hmem_kv_erase(ptr: *mut HyperionMem, key_id: u64) -> f64 {
    if ptr.is_null() {
        return -1.0;
    }
    (*ptr).kv_erase(key_id)
}

#[no_mangle]
pub unsafe extern "C" fn hmem_replay_add(
    ptr: *mut HyperionMem,
    sample_id: u64,
    stage_id: u32,
    surprise: f64,
) -> i32 {
    if ptr.is_null() {
        return -1;
    }
    (*ptr).replay_add(sample_id, stage_id, surprise)
}

#[no_mangle]
pub unsafe extern "C" fn hmem_replay_sample(
    ptr: *mut HyperionMem,
    alpha: f64,
    out_ids: *mut u64,
    batch_size: usize,
) -> usize {
    if ptr.is_null() || out_ids.is_null() || batch_size == 0 {
        return 0;
    }
    (*ptr).replay_sample(alpha, slice::from_raw_parts_mut(out_ids, batch_size))
}

#[no_mangle]
pub unsafe extern "C" fn hmem_voi_rank(
    p: *const f64,
    likelihoods: *const f64,
    q_count: usize,
    m_count: usize,
    o_count: usize,
    out_eig: *mut f64,
) -> i32 {
    if p.is_null() || likelihoods.is_null() || q_count == 0 || m_count == 0 || o_count == 0 {
        return -1;
    }
    let Some(l_len) = q_count
        .checked_mul(m_count)
        .and_then(|qm| qm.checked_mul(o_count))
    else {
        return -1;
    };
    let out_opt = if out_eig.is_null() {
        None
    } else {
        Some(slice::from_raw_parts_mut(out_eig, q_count))
    };
    voi_rank_eig(
        slice::from_raw_parts(p, m_count),
        slice::from_raw_parts(likelihoods, l_len),
        q_count,
        m_count,
        o_count,
        out_opt,
    )
}

#[no_mangle]
pub unsafe extern "C" fn hmem_stats(ptr: *const HyperionMem, out_stats: *mut HMemStats) -> i32 {
    if ptr.is_null() || out_stats.is_null() {
        return -1;
    }
    *out_stats = (*ptr).stats();
    0
}

// Read-only / utility inspection helpers for full-state auditability
#[no_mangle]
pub unsafe extern "C" fn hmem_get_source_trust(ptr: *const HyperionMem, source_id: usize) -> f64 {
    if ptr.is_null() {
        return -1.0;
    }
    (*ptr).get_source_trust(source_id)
}

#[no_mangle]
pub unsafe extern "C" fn hmem_get_hyp_proto(
    ptr: *const HyperionMem,
    slot_idx: usize,
    out_proto: *mut f64,
    dim: usize,
) -> i32 {
    if ptr.is_null() || out_proto.is_null() {
        return -1;
    }
    (*ptr).get_hyp_proto(slot_idx, slice::from_raw_parts_mut(out_proto, dim))
}

#[no_mangle]
pub unsafe extern "C" fn hmem_get_hyp_meta(
    ptr: *const HyperionMem,
    slot_idx: usize,
    out_meta: *mut HMemHypMeta,
) -> i32 {
    if ptr.is_null() || out_meta.is_null() {
        return -1;
    }
    match (*ptr).get_hyp_meta(slot_idx) {
        Some(meta) => {
            *out_meta = meta;
            0
        }
        None => -1,
    }
}

#[no_mangle]
pub unsafe extern "C" fn hmem_tombstone_hyp(ptr: *mut HyperionMem, slot_idx: usize) -> i32 {
    if ptr.is_null() {
        return -1;
    }
    (*ptr).tombstone_hyp(slot_idx)
}

// ============================================================================
// Unit Tests covering all 4 subsystems & error/edge invariants
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_subsystem_a_conflict_split_rare_protection_and_poison_discount() {
        let mut eng = HyperionMem::new(3, 4, 16, 64, 4, 0.5, 0.95, 17001);

        // Source 0 verified reliable; Source 1 verified poisoned
        for _ in 0..12 {
            eng.update_source_trust(0, 1.0, 1.0);
            eng.update_source_trust(1, 0.0, 1.0);
        }
        let t0 = eng.get_source_trust(0);
        let t1 = eng.get_source_trust(1);
        assert!(t0 > 0.90, "trusted source should be > 0.90, got {t0}");
        assert!(t1 < 0.10, "poisoned source should be < 0.10, got {t1}");

        // Establish rare-protected hypothesis in slot 0
        let k0 = [1.0, 0.0, 0.0, 0.0];
        let v0 = [1.0, 0.0, 0.0, 0.0];
        assert_eq!(eng.observe_hyp(&k0, &v0, 0, true), 0);

        // Poisoned source attempts conflicting attack: must NOT split or corrupt slot 0!
        let v_poison = [-5.0, 5.0, 0.0, 0.0];
        let rc_p = eng.observe_hyp(&k0, &v_poison, 1, false);
        assert_eq!(rc_p, 0);
        assert_eq!(eng.stats().active_hyps, 1);
        assert_eq!(eng.stats().poison_discounted, 1);
        let mut proto0 = [0.0; 4];
        eng.get_hyp_proto(0, &mut proto0);
        assert!(l2_dist(&proto0, &v0) < 1e-12);

        // Genuine trusted conflicts split cleanly into slots 1 and 2
        let k1 = [0.0, 1.0, 0.0, 0.0];
        let v1 = [0.0, 1.0, 0.0, 0.0];
        assert_eq!(eng.observe_hyp(&k1, &v1, 0, false), 1);

        let k2 = [0.0, 0.0, 1.0, 0.0];
        let v2 = [0.0, 0.0, 1.0, 0.0];
        assert_eq!(eng.observe_hyp(&k2, &v2, 0, false), 2);
        assert_eq!(eng.stats().active_hyps, 3);
        assert_eq!(eng.stats().total_splits, 2);

        // Slot 0 prototype remained completely uncorrupted!
        eng.get_hyp_proto(0, &mut proto0);
        assert!(l2_dist(&proto0, &v0) < 1e-12);

        // Even if slot 0 has lowest evidence (after many slot 2 observations),
        // a 4th conflict must evict non-rare slot 1, NEVER rare-protected slot 0!
        for _ in 0..5 {
            eng.observe_hyp(&k2, &v2, 0, false);
        }
        let k3 = [0.0, 0.0, 0.0, 1.0];
        let v3 = [0.0, 0.0, 0.0, 1.0];
        let assigned = eng.observe_hyp(&k3, &v3, 0, false);
        assert_ne!(assigned, 0, "rare-protected slot 0 must never be evicted!");
        let meta0 = eng.get_hyp_meta(0).unwrap();
        assert_eq!(meta0.rare_protected, 1);
        eng.get_hyp_proto(0, &mut proto0);
        assert!(l2_dist(&proto0, &v0) < 1e-12);

        // Posterior weights sum cleanly to 1.0
        let mut weights = [0.0; 3];
        assert_eq!(eng.get_hyp_weights(&mut weights), 3);
        let wsum: f64 = weights.iter().sum();
        assert!((wsum - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_subsystem_a_dynamic_merge_and_anchor_conflict_guard() {
        // Part 1: Compatible hypotheses on distinct key contexts merge when prototypes converge
        let mut eng = HyperionMem::new(4, 4, 8, 32, 2, 0.5, 0.95, 17002);
        let k_a = [1.0, 0.0, 0.0, 0.0];
        let k_b = [0.0, 1.0, 0.0, 0.0]; // orthogonal key context (cos = 0 <= 0.5)
        assert_eq!(eng.observe_hyp(&k_a, &[1.0, 0.0, 0.0, 0.0], 0, false), 0);
        // Dist = sqrt(0.09 + 0.36) = 0.6708 > 0.5 -> split into slot 1
        assert_eq!(eng.observe_hyp(&k_b, &[0.7, 0.6, 0.0, 0.0], 0, false), 1);
        assert_eq!(eng.stats().active_hyps, 2);

        // Observations pull slot 0 toward [0.915, 0.245] and slot 1 toward [0.814, 0.454]:
        // cos > 0.969 > 0.95 and both prototypes come within <= 0.491 <= 0.5 of each other's anchors
        let seq_a = [
            [0.90, 0.28, 0.0, 0.0],
            [0.88, 0.34, 0.0, 0.0],
            [0.88, 0.36, 0.0, 0.0],
        ];
        let seq_b = [
            [0.80, 0.48, 0.0, 0.0],
            [0.84, 0.42, 0.0, 0.0],
            [0.86, 0.39, 0.0, 0.0],
            [0.87, 0.38, 0.0, 0.0],
        ];
        for v in &seq_a {
            eng.observe_hyp(&k_a, v, 0, false);
        }
        for v in &seq_b {
            eng.observe_hyp(&k_b, v, 0, false);
        }
        assert!(
            eng.stats().total_merges >= 1,
            "compatible converged slots should merge"
        );
        assert_eq!(eng.stats().active_hyps, 1);

        // Part 2: Collinear vectors (cos = 1.0) with different magnitudes MUST NOT merge
        // because anchor residuals exceed split_threshold!
        let mut eng2 = HyperionMem::new(4, 4, 8, 32, 2, 0.5, 0.95, 17003);
        assert_eq!(eng2.observe_hyp(&k_a, &[1.0, 0.0, 0.0, 0.0], 0, false), 0);
        assert_eq!(eng2.observe_hyp(&k_b, &[2.5, 0.0, 0.0, 0.0], 0, false), 1);
        assert_eq!(eng2.stats().active_hyps, 2);
        assert_eq!(eng2.stats().total_merges, 0);

        // Part 3: Same-key contradicting anchors MUST block merge on the EXACT same value trajectory
        let mut eng3 = HyperionMem::new(4, 4, 8, 32, 2, 0.5, 0.95, 17004);
        assert_eq!(eng3.observe_hyp(&k_a, &[1.0, 0.0, 0.0, 0.0], 0, false), 0);
        assert_eq!(eng3.observe_hyp(&k_a, &[0.7, 0.6, 0.0, 0.0], 0, false), 1);
        for v in &seq_a {
            eng3.observe_hyp(&k_a, v, 0, false);
        }
        for v in &seq_b {
            eng3.observe_hyp(&k_a, v, 0, false);
        }
        assert_eq!(
            eng3.stats().total_merges,
            0,
            "same-key contradicting anchors must block merge!"
        );
        assert_eq!(eng3.stats().active_hyps, 2);
    }

    #[test]
    fn test_all_rare_protected_eviction_blocked() {
        let mut eng = HyperionMem::new(2, 4, 2, 32, 2, 0.5, 0.95, 17009);
        assert_eq!(eng.observe_hyp(&[1.0, 0.0, 0.0, 0.0], &[1.0, 0.0, 0.0, 0.0], 0, true), 0);
        assert_eq!(eng.observe_hyp(&[0.0, 1.0, 0.0, 0.0], &[0.0, 1.0, 0.0, 0.0], 0, true), 1);
        // 3rd conflicting observation must NOT evict either rare-protected slot
        assert_eq!(eng.observe_hyp(&[0.0, 0.0, 1.0, 0.0], &[0.0, 0.0, 1.0, 0.0], 0, false), -2);
        assert_eq!(eng.stats().eviction_blocked, 1);

        // Same strict rare-anchor protection in Delta-KV store
        assert_eq!(eng.kv_write(1, &[1.0, 0.0, 0.0, 0.0], &[1.0, 0.0, 0.0, 0.0], 0.1, 0, 1.0, 0.0, true), 2);
        assert_eq!(eng.kv_write(2, &[0.0, 1.0, 0.0, 0.0], &[0.0, 1.0, 0.0, 0.0], 0.1, 0, 1.0, 0.0, true), 2);
        assert_eq!(eng.kv_write(3, &[0.0, 0.0, 1.0, 0.0], &[0.0, 0.0, 1.0, 0.0], 9.9, 0, 1.0, 0.0, false), -2);
        assert_eq!(eng.stats().eviction_blocked, 2);
    }

    #[test]
    fn test_subsystem_b_delta_kv_exact_erasure_surprise_and_rare_eviction() {
        let mut eng = HyperionMem::new(2, 4, 4, 32, 2, 0.5, 0.95, 17005);
        let k1 = [1.0, 0.0, 0.0, 0.0];
        let v1 = [2.0, -1.0, 0.5, 3.0];
        let k2 = [0.0, 1.0, 0.0, 0.0];
        let v2 = [-4.0, 1.5, 2.5, 0.25];
        let k3 = [0.0, 0.0, 1.0, 0.0];
        let v3 = [0.1, 0.2, 0.3, 0.4];
        let k4 = [0.0, 0.0, 0.0, 1.0];
        let v4 = [9.0, 8.0, 7.0, 6.0];

        // Write 4 entries across stages 0 (singleton rare stage!) and 1 (3 entries)
        assert_eq!(eng.kv_write(101, &k1, &v1, 0.1, 0, 1.0, 0.05, false), 2);
        assert_eq!(eng.kv_write(102, &k2, &v2, 0.5, 1, 1.0, 0.05, false), 2);
        assert_eq!(eng.kv_write(103, &k3, &v3, 0.2, 1, 1.0, 0.05, false), 2);
        assert_eq!(eng.kv_write(104, &k4, &v4, 0.9, 1, 1.0, 0.05, false), 2);

        // Surprise gate skips near-identical redundant update
        let v2_near = [-4.0 + 1e-4, 1.5, 2.5, 0.25];
        assert_eq!(eng.kv_write(102, &k2, &v2_near, 0.5, 1, 1.0, 0.05, false), 0);
        assert_eq!(eng.stats().kv_surprise_skipped, 1);

        // Capacity overflow: 5th entry from stage 1 MUST NOT evict singleton stage-0 anchor (key 101)
        // despite key 101 having lower salience (0.1) than key 103 (0.2)!
        let k5 = [0.0, 0.0, -1.0, 0.0];
        let v5 = [1.0, 1.0, 1.0, 1.0];
        assert_eq!(eng.kv_write(105, &k5, &v5, 0.8, 1, 1.0, 0.05, false), 3);

        let mut out = [0.0; 4];
        assert_eq!(eng.kv_query(101, None, &mut out), 1);
        assert!(l2_dist(&out, &v1) < 1e-15, "rare-stage anchor 101 must survive!");
        assert_eq!(eng.kv_query(103, None, &mut out), 0, "lowest-salience stage-1 key 103 evicted");

        // Exact tombstone erasure of key 102 leaves residual 0.0 with zero interference on 101 & 104
        let res = eng.kv_erase(102);
        assert_eq!(res, 0.0);
        assert_eq!(eng.kv_query(102, None, &mut out), 0);
        assert_eq!(out, [0.0; 4]);
        // Vector-only lookup on orthogonal k2 also returns 0.0
        assert_eq!(eng.kv_query(0, Some(&k2), &mut out), 0);
        assert_eq!(out, [0.0; 4]);
        // Unrelated keys remain completely intact
        assert_eq!(eng.kv_query(101, None, &mut out), 1);
        assert_eq!(out, v1);
        assert_eq!(eng.kv_query(104, None, &mut out), 1);
        assert_eq!(out, v4);
    }

    #[test]
    fn test_subsystem_c_replay_stage_balance_surprise_and_determinism() {
        let mut a = HyperionMem::new(2, 4, 8, 256, 2, 0.5, 0.95, 424242);
        let mut b = HyperionMem::new(2, 4, 8, 256, 2, 0.5, 0.95, 424242);

        // Populate all 16 stages S1..S16; stage 0 has 1 ultra-high-surprise sample
        for s in 0..16u32 {
            for j in 0..32u64 {
                let id = (s as u64) * 1000 + j;
                let surp = if s == 0 && j == 0 { 100.0 } else { 1.0 };
                a.replay_add(id, s, surp);
                b.replay_add(id, s, surp);
            }
        }
        assert_eq!(a.stats().replay_active_stages, 16);
        assert_eq!(a.stats().replay_len, 256);

        // Exact determinism across identical seeds
        let mut out_a = vec![0u64; 128];
        let mut out_b = vec![0u64; 128];
        assert_eq!(a.replay_sample(0.5, &mut out_a), 128);
        assert_eq!(b.replay_sample(0.5, &mut out_b), 128);
        assert_eq!(out_a, out_b);

        // Check stage-uniform mode (alpha = 0.0) hits all 16 stages roughly equally
        let mut big_u = vec![0u64; 8000];
        a.replay_sample(0.0, &mut big_u);
        let mut counts = [0usize; 16];
        for id in &big_u {
            counts[(*id / 1000) as usize] += 1;
        }
        for c in counts {
            assert!(c > 350 && c < 650, "stage count {c} drifted from expected 500");
        }

        // Check surprise-prioritized mode (alpha = 1.0) strongly concentrates on high-surprise item 0
        // (Wait: confirm id=0 stayed in stage 0 or create fresh with cap >= n)
        let mut c_eng = HyperionMem::new(2, 4, 8, 256, 2, 0.5, 0.95, 999);
        c_eng.replay_add(777, 0, 100.0);
        for i in 1..16u64 {
            c_eng.replay_add(i, (i % 16) as u32, 1.0);
        }
        let mut big_s = vec![0u64; 4000];
        c_eng.replay_sample(1.0, &mut big_s);
        let hits_777 = big_s.iter().filter(|&&x| x == 777).count();
        // Expected p = 100 / 115 = 0.8696 -> ~3478 hits
        assert!(hits_777 > 3200 && hits_777 < 3750, "unexpected surprise hits {hits_777}");
    }

    #[test]
    fn test_subsystem_d_voi_exact_shannon_eig() {
        // 2 equiprobable hypotheses, 3 candidate queries, 2 outcomes:
        // q=0: useless (0.5/0.5 for both) -> EIG = 0.0 bits
        // q=1: noisy informative (0.8/0.2 vs 0.2/0.8) -> EIG = 1 - H(0.8) = 0.2780719051126377 bits
        // q=2: perfect separator (1/0 vs 0/1) -> EIG = 1.0 bits
        let p = [0.5, 0.5];
        let l = [
            0.5, 0.5, 0.5, 0.5, // q=0
            0.8, 0.2, 0.2, 0.8, // q=1
            1.0, 0.0, 0.0, 1.0, // q=2
        ];
        let mut eigs = [0.0; 3];
        let best = voi_rank_eig(&p, &l, 3, 2, 2, Some(&mut eigs));
        assert_eq!(best, 2);
        assert!(eigs[0].abs() < 1e-15);
        let expected_q1 = 1.0 - (-0.8f64 * 0.8f64.log2() - 0.2f64 * 0.2f64.log2());
        assert!((eigs[1] - expected_q1).abs() < 1e-15);
        assert!((eigs[2] - 1.0).abs() < 1e-15);

        // Error handling on invalid inputs
        assert_eq!(voi_rank_eig(&[0.0, 0.0], &l, 3, 2, 2, Some(&mut eigs)), -1);
        assert_eq!(voi_rank_eig(&[-0.5, 1.5], &l, 3, 2, 2, Some(&mut eigs)), -1);
    }

    #[test]
    fn test_c_abi_null_and_bounds_safety() {
        unsafe {
            assert_eq!(hmem_observe_hyp(std::ptr::null_mut(), std::ptr::null(), std::ptr::null(), 4, 0, 0), -1);
            assert_eq!(hmem_get_hyp_weights(std::ptr::null(), std::ptr::null_mut(), 4), -1);
            assert_eq!(hmem_update_source_trust(std::ptr::null_mut(), 0, 1.0, 1.0), -1.0);
            assert_eq!(hmem_kv_erase(std::ptr::null_mut(), 1), -1.0);
            assert_eq!(hmem_replay_add(std::ptr::null_mut(), 1, 0, 1.0), -1);
            assert_eq!(hmem_replay_sample(std::ptr::null_mut(), 0.5, std::ptr::null_mut(), 8), 0);
            assert_eq!(hmem_voi_rank(std::ptr::null(), std::ptr::null(), 1, 1, 1, std::ptr::null_mut()), -1);
            assert_eq!(hmem_stats(std::ptr::null(), std::ptr::null_mut()), -1);
            hmem_free(std::ptr::null_mut());
        }
    }
}

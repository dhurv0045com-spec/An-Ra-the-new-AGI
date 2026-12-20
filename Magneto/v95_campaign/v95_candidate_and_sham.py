#!/usr/bin/env python3
"""
ELENDIL V9.5 — Standalone Inference-Time Readout Selector (`MCCS`) + Matched Sham

Pure Python stdlib (zero GPU, zero external dependencies, zero ground-truth labels
used at inference). Designed so Elendril can integrate or reject independently.

Candidate: `MarginCalibratedConsistencySelector` (MCCS)
  Given logits for two internal pathways (`local` and `shared`) on:
    - original input `x`:           (logits_loc, logits_sh)
    - label-preserving nuisance `x~`: (logits_loc_nuis, logits_sh_nuis)
  Scores each pathway k in {local, shared} using ONLY inference-time quantities:
      U_k = m_cal_k - lam_var * D_JS(p_k(x) || p_k(x~)) - lam_over * max(0, m_cal_k - m_cap)
  where:
    - m_cal_k = (z_(1) - z_(2)) / tau_k  (temperature-calibrated top1-top2 margin)
    - D_JS in [0, ln(2)] is Jensen-Shannon divergence between original and nuisance views
    - optional abstention returns `None` when max(U_loc, U_sh) < abstain_threshold

Matched Sham: `MatchedPermutationSham`
  Identical input shape, identical parameter count, identical FLOPs, identical
  `D_JS` computation and penalty structure — EXCEPT the nuisance view fed into
  `D_JS` is replaced by a deterministic cyclic-permuted *unrelated* reference
  distribution (or cross-case shuffled nuisance), breaking the causal link to
  nuisance invariance while matching compute and score range exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple


def softmax(logits: Sequence[float], temperature: float = 1.0) -> List[float]:
    if temperature <= 0.0:
        raise ValueError("temperature must be > 0")
    scaled = [z / temperature for z in logits]
    m = max(scaled)
    exps = [math.exp(z - m) for z in scaled]
    s = sum(exps)
    return [e / s for e in exps]


def top2_margin(logits: Sequence[float], temperature: float = 1.0) -> float:
    if len(logits) < 2:
        raise ValueError("need at least 2 classes")
    s = sorted((z / temperature for z in logits), reverse=True)
    return s[0] - s[1]


def argmax(logits: Sequence[float]) -> int:
    best_i = 0
    best_v = logits[0]
    for i in range(1, len(logits)):
        if logits[i] > best_v:
            best_v = logits[i]
            best_i = i
    return best_i


def kl_div(p: Sequence[float], q: Sequence[float]) -> float:
    eps = 1e-12
    total = 0.0
    for pi, qi in zip(p, q):
        if pi > 0.0:
            total += pi * math.log(max(pi, eps) / max(qi, eps))
    return total


def js_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    m = [0.5 * (pi + qi) for pi, qi in zip(p, q)]
    return 0.5 * (kl_div(p, m) + kl_div(q, m))


@dataclass(frozen=True)
class SelectorConfig:
    tau_local: float = 1.0
    tau_shared: float = 1.0
    lam_var: float = 5.0
    m_cap: float = 3.0
    abstain_threshold: Optional[float] = None


@dataclass(frozen=True)
class SelectorDecision:
    chosen: str  # "local", "shared", or "abstain"
    pred_class: Optional[int]
    u_local: float
    u_shared: float
    margin_local: float
    margin_shared: float
    js_local: float
    js_shared: float


class MarginCalibratedConsistencySelector:
    """
    Inference-only selector preferring calibrated saturated margin + nuisance invariance.

    Because min(m, m_cap) <= m_cap and a full flip drives D_JS / ln(2) -> 1,
    setting lam_var > m_cap guarantees NO arbitrarily large brittle logit spike
    can outscore an invariant local pathway.
    """

    def __init__(self, cfg: SelectorConfig = SelectorConfig()) -> None:
        self.cfg = cfg

    def _score_pathway(
        self,
        logits_orig: Sequence[float],
        logits_nuis: Sequence[float],
        tau: float,
    ) -> Tuple[float, float, float]:
        p0 = softmax(logits_orig, tau)
        p1 = softmax(logits_nuis, tau)
        m = top2_margin(logits_orig, tau)
        djs = js_divergence(p0, p1)
        m_sat = min(m, self.cfg.m_cap)
        u = m_sat - self.cfg.lam_var * (djs / math.log(2.0))
        return u, m, djs

    def select(
        self,
        logits_loc: Sequence[float],
        logits_sh: Sequence[float],
        logits_loc_nuis: Sequence[float],
        logits_sh_nuis: Sequence[float],
    ) -> SelectorDecision:
        if not (len(logits_loc) == len(logits_sh) == len(logits_loc_nuis) == len(logits_sh_nuis)):
            raise ValueError("all logit vectors must share class dimension C")
        u_loc, m_loc, js_loc = self._score_pathway(logits_loc, logits_loc_nuis, self.cfg.tau_local)
        u_sh, m_sh, js_sh = self._score_pathway(logits_sh, logits_sh_nuis, self.cfg.tau_shared)
        if self.cfg.abstain_threshold is not None and max(u_loc, u_sh) < self.cfg.abstain_threshold:
            return SelectorDecision("abstain", None, u_loc, u_sh, m_loc, m_sh, js_loc, js_sh)
        if u_loc >= u_sh:
            return SelectorDecision("local", argmax(logits_loc), u_loc, u_sh, m_loc, m_sh, js_loc, js_sh)
        return SelectorDecision("shared", argmax(logits_sh), u_loc, u_sh, m_loc, m_sh, js_loc, js_sh)


class MatchedPermutationSham(MarginCalibratedConsistencySelector):
    """
    Matched control with identical FLOPs, config, marginal distributions, and formulas.
    Cross-pairs the nuisance view of `shared` onto `local` and vice versa, breaking the
    causal pathway-to-nuisance correspondence while preserving exact score computation.
    """

    def select(
        self,
        logits_loc: Sequence[float],
        logits_sh: Sequence[float],
        logits_loc_nuis: Sequence[float],
        logits_sh_nuis: Sequence[float],
    ) -> SelectorDecision:
        return super().select(
            logits_loc,
            logits_sh,
            logits_sh_nuis,
            logits_loc_nuis,
        )


def self_test() -> None:
    sel = MarginCalibratedConsistencySelector()
    sham = MatchedPermutationSham()
    # Overconfident brittle shared shortcut flips on nuisance edit; modest local stays intact.
    loc, loc_n = [3.0, 1.5, 1.0], [2.9, 1.5, 1.0]
    sh, sh_n = [0.0, 20.0, 0.0], [20.0, 0.0, 0.0]
    d = sel.select(loc, sh, loc_n, sh_n)
    assert d.chosen == "local" and d.pred_class == 0
    assert d.js_shared > 0.6 and d.js_local < 0.01
    # Even an extreme m=1000 brittle spike cannot defeat the invariant local expert.
    d_big = sel.select(loc, [0.0, 1000.0, 0.0], loc_n, [1000.0, 0.0, 0.0])
    assert d_big.chosen == "local" and d_big.pred_class == 0
    # Cross-paired sham swaps nuisance vectors -> breaks causal pairing!
    ds = sham.select(loc, sh, loc_n, sh_n)
    assert ds.js_local != d.js_local and ds.js_shared != d.js_shared
    # New-task transfer: shared is confident & invariant, local is flat/uncertain -> picks shared!
    loc_new, loc_new_n = [0.1, 0.0, -0.1], [-0.1, 0.0, 0.1]
    sh_new, sh_new_n = [0.0, 0.2, 3.8], [0.0, 0.1, 3.7]
    dn = sel.select(loc_new, sh_new, loc_new_n, sh_new_n)
    assert dn.chosen == "shared" and dn.pred_class == 2
    print("PASS v95_candidate_and_sham self_test")


if __name__ == "__main__":
    self_test()

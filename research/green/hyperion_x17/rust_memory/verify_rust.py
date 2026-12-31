"""Build, test, verify (<1e-12 exact parity), and benchmark Rust `hyperion_mem` cdylib.

CRITICAL BUILD HYGIENE:
- Always compiles and runs `cargo test` inside a temporary `CARGO_TARGET_DIR`.
- Explicitly unloads the dynamic library handle before deleting the temp directory.
- Leaves ZERO compiled binaries (`.dll`/`.so`/`.dylib`/`.exe`/`.rlib`/`target/`) in the workspace.
"""

from __future__ import annotations

from bisect import bisect_right
import ctypes
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "Cargo.toml"

# Shared mathematical constants matching `src/lib.rs`
NUM_REPLAY_STAGES = 16
MAX_ANCHORS = 4
TRUST_INIT_A = 1.0
TRUST_INIT_B = 1.0
TRUST_DECAY = 0.92
TRUST_PRIOR_A = 0.25
TRUST_PRIOR_B = 0.25
VAR_INIT = 1.0
VAR_FLOOR = 1e-4
MIN_SPLIT_TRUST = 0.25
LOG_EV_DECAY = 0.98
EMA_BETA = 0.2
SPLIT_PRIOR_PENALTY = 0.5
ANCHOR_KEY_CONFLICT_COS = 0.5
MASK64 = 0xFFFFFFFFFFFFFFFF


# ============================================================================
# ctypes FFI Bindings for `hyperion_mem`
# ============================================================================


class HMemStats(ctypes.Structure):
    _fields_ = [
        ("max_hyps", ctypes.c_uint64),
        ("active_hyps", ctypes.c_uint64),
        ("total_splits", ctypes.c_uint64),
        ("total_merges", ctypes.c_uint64),
        ("poison_discounted", ctypes.c_uint64),
        ("eviction_blocked", ctypes.c_uint64),
        ("kv_cap", ctypes.c_uint64),
        ("kv_active", ctypes.c_uint64),
        ("kv_tombstones", ctypes.c_uint64),
        ("kv_erases", ctypes.c_uint64),
        ("kv_surprise_skipped", ctypes.c_uint64),
        ("kv_evictions", ctypes.c_uint64),
        ("replay_cap", ctypes.c_uint64),
        ("replay_len", ctypes.c_uint64),
        ("replay_active_stages", ctypes.c_uint64),
        ("state_bytes", ctypes.c_uint64),
    ]

    def as_dict(self) -> dict[str, int]:
        return {name: int(getattr(self, name)) for name, _ in self._fields_}


class HMemHypMeta(ctypes.Structure):
    _fields_ = [
        ("active", ctypes.c_uint8),
        ("tombstone", ctypes.c_uint8),
        ("rare_protected", ctypes.c_uint8),
        ("anchor_count", ctypes.c_uint8),
        ("_pad", ctypes.c_uint32),
        ("age", ctypes.c_uint64),
        ("log_evidence", ctypes.c_double),
        ("variance", ctypes.c_double),
        ("evidence_count", ctypes.c_double),
        ("source_rel_ema", ctypes.c_double),
    ]


class HyperionMemCDLL:
    """Typed ctypes wrapper around the `hyperion_mem` C ABI."""

    def __init__(self, lib_path: str | Path):
        self.path = Path(lib_path)
        lib = ctypes.CDLL(str(self.path))

        lib.hmem_create.argtypes = [
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_uint64,
        ]
        lib.hmem_create.restype = ctypes.c_void_p

        lib.hmem_free.argtypes = [ctypes.c_void_p]
        lib.hmem_free.restype = None

        lib.hmem_observe_hyp.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_uint8,
        ]
        lib.hmem_observe_hyp.restype = ctypes.c_int32

        lib.hmem_get_hyp_weights.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.hmem_get_hyp_weights.restype = ctypes.c_int32

        lib.hmem_update_source_trust.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_double,
            ctypes.c_double,
        ]
        lib.hmem_update_source_trust.restype = ctypes.c_double

        lib.hmem_kv_write.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_double,
            ctypes.c_uint32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_uint8,
        ]
        lib.hmem_kv_write.restype = ctypes.c_int32

        lib.hmem_kv_query.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.hmem_kv_query.restype = ctypes.c_int32

        lib.hmem_kv_erase.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        lib.hmem_kv_erase.restype = ctypes.c_double

        lib.hmem_replay_add.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_double,
        ]
        lib.hmem_replay_add.restype = ctypes.c_int32

        lib.hmem_replay_sample.argtypes = [
            ctypes.c_void_p,
            ctypes.c_double,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.hmem_replay_sample.restype = ctypes.c_size_t

        lib.hmem_voi_rank.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        lib.hmem_voi_rank.restype = ctypes.c_int32

        lib.hmem_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(HMemStats)]
        lib.hmem_stats.restype = ctypes.c_int32

        # Inspection helpers
        lib.hmem_get_source_trust.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.hmem_get_source_trust.restype = ctypes.c_double

        lib.hmem_get_hyp_proto.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.hmem_get_hyp_proto.restype = ctypes.c_int32

        lib.hmem_get_hyp_meta.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(HMemHypMeta),
        ]
        lib.hmem_get_hyp_meta.restype = ctypes.c_int32

        lib.hmem_tombstone_hyp.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.hmem_tombstone_hyp.restype = ctypes.c_int32

        self.lib = lib

    def unload(self) -> None:
        handle = getattr(self.lib, "_handle", None)
        if handle is None:
            return
        self.lib = None  # drop reference before unloading
        import _ctypes

        if platform.system().lower().startswith("win"):
            _ctypes.FreeLibrary(handle)
        else:
            _ctypes.dlclose(handle)


# ============================================================================
# Pure-Python IEEE-754 f64 Reference Implementation (Zero Rust Calls)
# ============================================================================


class PySplitMix64:
    def __init__(self, seed: int):
        self.state = seed & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def next_f64(self) -> float:
        return float(self.next_u64() >> 11) * (1.0 / float(1 << 53))


def _py_l2_sq(a: list[float], b: list[float]) -> float:
    s = 0.0
    for i in range(len(a)):
        d = a[i] - b[i]
        s += d * d
    return s


def _py_l2_dist(a: list[float], b: list[float]) -> float:
    return math.sqrt(_py_l2_sq(a, b))


def _py_cosine(a: list[float], b: list[float]) -> float:
    dot = 0.0
    na2 = 0.0
    nb2 = 0.0
    for i in range(len(a)):
        x = a[i]
        y = b[i]
        dot += x * y
        na2 += x * x
        nb2 += y * y
    denom = math.sqrt(na2 * nb2)
    if denom <= 1e-18:
        return 0.0
    c = dot / denom
    return max(-1.0, min(1.0, c))


def _py_logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    hi = max(a, b)
    lo = min(a, b)
    return hi + math.log1p(math.exp(lo - hi))


@dataclass
class _PyHypSlot:
    dim: int
    active: bool = False
    tombstone: bool = False
    rare_protected: bool = False
    proto: list[float] = field(default_factory=list)
    key_proto: list[float] = field(default_factory=list)
    anchors: list[tuple[list[float], list[float]]] = field(default_factory=list)
    anchor_cursor: int = 0
    log_evidence: float = -math.inf
    variance: float = VAR_INIT
    evidence_count: float = 0.0
    age: int = 0
    source_rel_ema: float = 0.5

    def __post_init__(self) -> None:
        if not self.proto:
            self.proto = [0.0] * self.dim
        if not self.key_proto:
            self.key_proto = [0.0] * self.dim

    def reset_dormant(self, mark_tombstone: bool) -> None:
        self.active = False
        self.tombstone = mark_tombstone
        self.rare_protected = False
        self.proto = [0.0] * self.dim
        self.key_proto = [0.0] * self.dim
        self.anchors = []
        self.anchor_cursor = 0
        self.log_evidence = -math.inf
        self.variance = VAR_INIT
        self.evidence_count = 0.0
        self.age = 0
        self.source_rel_ema = 0.5

    def activate(
        self,
        key: list[float],
        value: list[float],
        log_evidence: float,
        trust: float,
        is_rare: bool,
    ) -> None:
        self.active = True
        self.tombstone = False
        self.rare_protected = is_rare
        self.proto = list(value)
        self.key_proto = list(key)
        self.anchors = [(list(key), list(value))]
        self.anchor_cursor = 1
        self.log_evidence = log_evidence
        self.variance = VAR_INIT
        self.evidence_count = trust
        self.age = 0
        self.source_rel_ema = trust

    def push_anchor(self, key: list[float], value: list[float]) -> None:
        pair = (list(key), list(value))
        if len(self.anchors) < MAX_ANCHORS:
            self.anchors.append(pair)
            self.anchor_cursor = len(self.anchors)
        else:
            rot = 1 + (max(0, self.anchor_cursor - 1) % (MAX_ANCHORS - 1))
            self.anchors[rot] = pair
            self.anchor_cursor += 1


@dataclass
class _PyKvEntry:
    dim: int
    active: bool = False
    tombstone: bool = False
    key_id: int = 0
    key: list[float] = field(default_factory=list)
    value: list[float] = field(default_factory=list)
    salience: float = 0.0
    stage_id: int = 0
    rare_anchor: bool = False
    write_tick: int = 0

    def __post_init__(self) -> None:
        if not self.key:
            self.key = [0.0] * self.dim
        if not self.value:
            self.value = [0.0] * self.dim


class PyHyperionMemRef:
    """Exact pure-Python IEEE-754 f64 reference for all HyperionMem subsystems."""

    def __init__(
        self,
        max_hyps: int,
        dim: int,
        kv_cap: int,
        replay_cap: int,
        max_sources: int,
        split_threshold: float,
        merge_cos_threshold: float,
        seed: int,
    ):
        self.dim = max(1, dim)
        self.max_hyps = max(1, max_hyps)
        self.split_threshold = max(1e-9, split_threshold)
        self.merge_cos_threshold = max(-1.0, min(1.0, merge_cos_threshold))

        self.hyps = [_PyHypSlot(self.dim) for _ in range(self.max_hyps)]
        self.sources = [[TRUST_INIT_A, TRUST_INIT_B] for _ in range(max(1, max_sources))]
        self.hyp_tick = 0
        self.total_splits = 0
        self.total_merges = 0
        self.poison_discounted = 0
        self.eviction_blocked = 0

        self.kv_entries = [_PyKvEntry(self.dim) for _ in range(max(1, kv_cap))]
        self.kv_tick = 0
        self.kv_erases = 0
        self.kv_surprise_skipped = 0
        self.kv_evictions = 0

        self.replay_stage_cap = max(1, replay_cap // NUM_REPLAY_STAGES)
        self.replay_stages: list[list[tuple[int, float]]] = [[] for _ in range(NUM_REPLAY_STAGES)]
        self.replay_seen = [0] * NUM_REPLAY_STAGES
        self.rng = PySplitMix64(seed)

    def get_source_trust(self, source_id: int) -> float:
        a, b = self.sources[source_id]
        denom = a + b
        return 0.5 if denom <= 0.0 else max(0.0, min(1.0, a / denom))

    def update_source_trust(self, source_id: int, outcome: float, weight: float) -> float:
        y = max(0.0, min(1.0, outcome))
        a, b = self.sources[source_id]
        a = TRUST_DECAY * a + (1.0 - TRUST_DECAY) * TRUST_PRIOR_A + weight * y
        b = TRUST_DECAY * b + (1.0 - TRUST_DECAY) * TRUST_PRIOR_B + weight * (1.0 - y)
        self.sources[source_id] = [a, b]
        return self.get_source_trust(source_id)

    def _normalize_log_evidences(self) -> None:
        active = [h for h in self.hyps if h.active and not h.tombstone]
        if not active:
            return
        max_le = max(h.log_evidence for h in active)
        if math.isfinite(max_le):
            for h in active:
                h.log_evidence -= max_le

    def _winning_active_slot(self) -> int | None:
        best_idx = None
        best_le = -math.inf
        for i, h in enumerate(self.hyps):
            if h.active and not h.tombstone:
                if best_idx is None or h.log_evidence > best_le:
                    best_idx = i
                    best_le = h.log_evidence
        return best_idx

    def _anchors_compatible(self, i: int, j: int) -> bool:
        hi, hj = self.hyps[i], self.hyps[j]
        tol = self.split_threshold
        for _, va in hi.anchors:
            if _py_l2_dist(hj.proto, va) > tol:
                return False
        for _, vb in hj.anchors:
            if _py_l2_dist(hi.proto, vb) > tol:
                return False
        for ka, va in hi.anchors:
            for kb, vb in hj.anchors:
                if _py_cosine(ka, kb) > ANCHOR_KEY_CONFLICT_COS and _py_l2_dist(va, vb) > tol:
                    return False
        return True

    def _merge_compatible_hyps(self) -> int:
        merged_count = 0
        m = self.max_hyps
        d = self.dim
        while True:
            cand = None
            for i in range(m):
                if not self.hyps[i].active or self.hyps[i].tombstone:
                    continue
                for j in range(i + 1, m):
                    if not self.hyps[j].active or self.hyps[j].tombstone:
                        continue
                    if self.hyps[i].rare_protected != self.hyps[j].rare_protected:
                        continue
                    if _py_cosine(self.hyps[i].proto, self.hyps[j].proto) > self.merge_cos_threshold:
                        if self._anchors_compatible(i, j):
                            cand = (i, j)
                            break
                if cand is not None:
                    break
            if cand is None:
                break
            i, j = cand
            if self.hyps[i].evidence_count >= self.hyps[j].evidence_count:
                keeper, absorbed = i, j
            else:
                keeper, absorbed = j, i
            hk, ha = self.hyps[keeper], self.hyps[absorbed]
            nk = max(1e-12, hk.evidence_count)
            na = max(1e-12, ha.evidence_count)
            n_tot = nk + na
            wk = nk / n_tot
            wa = na / n_tot
            new_proto = [wk * hk.proto[k] + wa * ha.proto[k] for k in range(d)]
            new_key_proto = [wk * hk.key_proto[k] + wa * ha.key_proto[k] for k in range(d)]
            msd_k = _py_l2_sq(hk.proto, new_proto) / float(d)
            msd_a = _py_l2_sq(ha.proto, new_proto) / float(d)
            new_var = max(VAR_FLOOR, wk * (hk.variance + msd_k) + wa * (ha.variance + msd_a))
            new_le = _py_logaddexp(hk.log_evidence, ha.log_evidence)
            new_ema = wk * hk.source_rel_ema + wa * ha.source_rel_ema
            new_age = max(hk.age, ha.age)
            new_rare = hk.rare_protected or ha.rare_protected

            merged_anchors: list[tuple[list[float], list[float]]] = []
            if hk.anchors:
                merged_anchors.append((list(hk.anchors[0][0]), list(hk.anchors[0][1])))
            if ha.anchors and len(merged_anchors) < MAX_ANCHORS:
                merged_anchors.append((list(ha.anchors[0][0]), list(ha.anchors[0][1])))
            for ka, va in hk.anchors[1:]:
                if len(merged_anchors) >= MAX_ANCHORS:
                    break
                merged_anchors.append((list(ka), list(va)))
            for ka, va in ha.anchors[1:]:
                if len(merged_anchors) >= MAX_ANCHORS:
                    break
                merged_anchors.append((list(ka), list(va)))

            hk.proto = new_proto
            hk.key_proto = new_key_proto
            hk.variance = new_var
            hk.log_evidence = new_le
            hk.evidence_count = n_tot
            hk.source_rel_ema = new_ema
            hk.age = new_age
            hk.rare_protected = new_rare
            hk.anchors = merged_anchors
            hk.anchor_cursor = len(merged_anchors)
            ha.reset_dormant(False)
            self.total_merges += 1
            merged_count += 1
        if merged_count > 0:
            self._normalize_log_evidences()
        return merged_count

    def observe_hyp(self, key: list[float], value: list[float], source_id: int, is_rare: bool) -> int:
        self.hyp_tick += 1
        for h in self.hyps:
            if h.active and not h.tombstone:
                h.age += 1
        trust = self.get_source_trust(source_id)
        d_f = float(self.dim)

        m_win = self._winning_active_slot()
        if m_win is None:
            if trust < MIN_SPLIT_TRUST:
                self.poison_discounted += 1
                return -2
            self.hyps[0].activate(key, value, 0.0, trust, is_rare)
            return 0

        r_win = _py_l2_dist(value, self.hyps[m_win].proto)
        m_closest = m_win
        r_closest = r_win
        for idx, h in enumerate(self.hyps):
            if h.active and not h.tombstone:
                r = _py_l2_dist(value, h.proto)
                if r < r_closest:
                    r_closest = r
                    m_closest = idx

        for h in self.hyps:
            if h.active and not h.tombstone:
                r2 = _py_l2_sq(value, h.proto)
                var = max(VAR_FLOOR, h.variance)
                log_lik = -0.5 * (d_f * math.log(2.0 * math.pi * var) + r2 / var)
                h.log_evidence = LOG_EV_DECAY * h.log_evidence + trust * log_lik

        if r_win > self.split_threshold and r_closest > self.split_threshold:
            if trust < MIN_SPLIT_TRUST:
                self.poison_discounted += 1
                self._normalize_log_evidences()
                w = self._winning_active_slot()
                return w if w is not None else -2

            dst = None
            for idx, h in enumerate(self.hyps):
                if not h.active or h.tombstone:
                    dst = idx
                    break
            if dst is None:
                victim = None
                for idx, h in enumerate(self.hyps):
                    if h.active and not h.tombstone and not h.rare_protected:
                        if victim is None or (h.log_evidence < victim[1]) or (
                            h.log_evidence == victim[1] and h.evidence_count < victim[2]
                        ):
                            victim = (idx, h.log_evidence, h.evidence_count)
                if victim is None:
                    self.eviction_blocked += 1
                    self._normalize_log_evidences()
                    return -2
                dst = victim[0]

            log_lik_new = -0.5 * d_f * math.log(2.0 * math.pi * VAR_INIT)
            self.hyps[dst].activate(key, value, trust * log_lik_new - SPLIT_PRIOR_PENALTY, trust, is_rare)
            self.total_splits += 1
            self._normalize_log_evidences()
            return dst

        self._normalize_log_evidences()
        slot = self.hyps[m_closest]
        new_n = slot.evidence_count + trust
        lr = (trust / new_n) if new_n > 1e-12 else 0.0
        err2_welford = 0.0
        for k in range(self.dim):
            db = value[k] - slot.proto[k]
            slot.proto[k] += lr * db
            da = value[k] - slot.proto[k]
            err2_welford += db * da
            slot.key_proto[k] += lr * (key[k] - slot.key_proto[k])
        obs_var = err2_welford / d_f
        slot.variance = max(VAR_FLOOR, (1.0 - lr) * slot.variance + lr * obs_var)
        slot.evidence_count = new_n
        slot.source_rel_ema = (1.0 - EMA_BETA) * slot.source_rel_ema + EMA_BETA * trust
        if is_rare:
            slot.rare_protected = True
        if trust >= MIN_SPLIT_TRUST:
            slot.push_anchor(key, value)

        self._merge_compatible_hyps()
        w = self._winning_active_slot()
        return w if w is not None else -2

    def get_hyp_weights(self) -> tuple[int, list[float]]:
        active = [(i, h) for i, h in enumerate(self.hyps) if h.active and not h.tombstone]
        out = [0.0] * self.max_hyps
        if not active:
            return 0, out
        max_le = max(h.log_evidence for _, h in active)
        s = 0.0
        for i, h in active:
            e = math.exp(h.log_evidence - max_le)
            out[i] = e
            s += e
        if s > 0.0:
            out = [w / s for w in out]
        return len(active), out

    def _kv_query_associative(self, key: list[float]) -> tuple[bool, list[float]]:
        out = [0.0] * self.dim
        sum_w = 0.0
        for e in self.kv_entries:
            if e.active and not e.tombstone:
                c = _py_cosine(key, e.key)
                if c > 1e-12:
                    sum_w += c
                    for k in range(self.dim):
                        out[k] += c * e.value[k]
        if sum_w > 0.0:
            return True, [v / sum_w for v in out]
        return False, out

    def kv_write(
        self,
        key_id: int,
        key: list[float],
        value: list[float],
        salience: float,
        stage_id: int,
        beta: float,
        surprise_threshold: float,
        is_rare_anchor: bool,
    ) -> int:
        existing_active = next(
            (i for i, e in enumerate(self.kv_entries) if e.active and not e.tombstone and e.key_id == key_id),
            None,
        )
        existing_tomb = (
            next(
                (i for i, e in enumerate(self.kv_entries) if (not e.active) and e.tombstone and e.key_id == key_id),
                None,
            )
            if existing_active is None
            else None
        )
        if existing_active is not None:
            pred = list(self.kv_entries[existing_active].value)
        elif existing_tomb is not None:
            pred = [0.0] * self.dim
        else:
            _, pred = self._kv_query_associative(key)

        surprise = _py_l2_dist(value, pred)
        if surprise_threshold > 0.0 and surprise < surprise_threshold:
            self.kv_surprise_skipped += 1
            return 0

        self.kv_tick += 1
        tick = self.kv_tick
        if existing_active is not None:
            b = max(0.0, min(1.0, beta))
            e = self.kv_entries[existing_active]
            for k in range(self.dim):
                e.value[k] += b * (value[k] - e.value[k])
                e.key[k] += b * (key[k] - e.key[k])
            e.salience = salience
            e.stage_id = stage_id
            e.rare_anchor = e.rare_anchor or is_rare_anchor
            e.write_tick = tick
            return 1

        evicted = False
        dst = existing_tomb
        if dst is None:
            dst = next((i for i, e in enumerate(self.kv_entries) if not e.active and not e.tombstone), None)
        if dst is None:
            tombs = [(e.write_tick, i) for i, e in enumerate(self.kv_entries) if (not e.active) and e.tombstone]
            if tombs:
                dst = min(tombs)[1]
        if dst is None:
            t3 = None
            t2 = None
            for i, e in enumerate(self.kv_entries):
                if not e.active or e.tombstone or e.rare_anchor:
                    continue
                cnt = sum(1 for o in self.kv_entries if o.active and not o.tombstone and o.stage_id == e.stage_id)
                cand = (e.salience, e.write_tick, i)
                if cnt > 1:
                    if t3 is None or cand < t3:
                        t3 = cand
                else:
                    if t2 is None or cand < t2:
                        t2 = cand
            chosen = t3 if t3 is not None else t2
            if chosen is None:
                self.eviction_blocked += 1
                return -2
            dst = chosen[2]
            evicted = True
            self.kv_evictions += 1

        e = self.kv_entries[dst]
        e.active = True
        e.tombstone = False
        e.key_id = key_id
        e.key = list(key)
        e.value = list(value)
        e.salience = salience
        e.stage_id = stage_id
        e.rare_anchor = is_rare_anchor
        e.write_tick = tick
        return 3 if evicted else 2

    def kv_query(self, key_id: int, key: list[float] | None = None) -> tuple[int, list[float]]:
        if key_id != 0:
            for e in self.kv_entries:
                if e.active and not e.tombstone and e.key_id == key_id:
                    return 1, list(e.value)
            return 0, [0.0] * self.dim
        assert key is not None
        ok, out = self._kv_query_associative(key)
        return (1 if ok else 0), out

    def kv_erase(self, key_id: int) -> float:
        self.kv_tick += 1
        tick = self.kv_tick
        for e in self.kv_entries:
            if e.active and not e.tombstone and e.key_id == key_id:
                e.active = False
                e.tombstone = True
                e.key = [0.0] * self.dim
                e.value = [0.0] * self.dim
                e.salience = 0.0
                e.rare_anchor = False
                e.write_tick = tick
                self.kv_erases += 1
                break
        _, out = self.kv_query(key_id)
        return math.sqrt(sum(x * x for x in out))

    def replay_add(self, sample_id: int, stage_id: int, surprise: float) -> int:
        surp = max(0.0, surprise)
        self.replay_seen[stage_id] += 1
        st = self.replay_stages[stage_id]
        if len(st) < self.replay_stage_cap:
            st.append((sample_id, surp))
        else:
            j = self.rng.next_u64() % self.replay_seen[stage_id]
            if j < self.replay_stage_cap:
                st[j] = (sample_id, surp)
        return sum(len(s) for s in self.replay_stages)

    def replay_sample(self, alpha: float, batch_size: int) -> list[int]:
        a = max(0.0, min(1.0, alpha))
        k_active = sum(1 for st in self.replay_stages if st)
        if k_active == 0 or batch_size == 0:
            return []
        sum_surp = sum(surp for st in self.replay_stages for _, surp in st)
        inv_k = 1.0 / float(k_active)
        ids: list[int] = []
        cdf: list[float] = []
        acc = 0.0
        for st in self.replay_stages:
            ns = len(st)
            if ns == 0:
                continue
            u_w = inv_k / float(ns)
            for sid, surp in st:
                q_w = (surp / sum_surp) if sum_surp > 0.0 else u_w
                p_w = (1.0 - a) * u_w + a * q_w
                acc += p_w
                ids.append(sid)
                cdf.append(acc)
        cdf[-1] = 1.0
        last_idx = len(ids) - 1
        out = []
        for _ in range(batch_size):
            u = self.rng.next_f64()
            idx = min(bisect_right(cdf, u), last_idx)
            out.append(ids[idx])
        return out


def py_voi_rank_eig(p: list[float], L: np.ndarray) -> tuple[int, list[float]]:
    """Exact pure-Python f64 Shannon EIG(q) = H(O|q) - sum_m p_m H(O|q,m) in bits."""
    q_cnt, m_cnt, o_cnt = L.shape
    p_sum = sum(p)
    pm = [x / p_sum for x in p]
    eigs: list[float] = []
    best_q = 0
    best_eig = -math.inf
    for q in range(q_cnt):
        po = [0.0] * o_cnt
        h_cond = 0.0
        for m in range(m_cnt):
            row = L[q, m]
            rsum = float(sum(float(row[o]) for o in range(o_cnt)))
            if pm[m] > 0.0:
                hm = 0.0
                for o in range(o_cnt):
                    prob = float(row[o]) / rsum
                    po[o] += pm[m] * prob
                    if prob > 0.0:
                        hm -= prob * math.log2(prob)
                h_cond += pm[m] * hm
        h_marg = 0.0
        for o in range(o_cnt):
            if po[o] > 0.0:
                h_marg -= po[o] * math.log2(po[o])
        eig = max(0.0, h_marg - h_cond)
        eigs.append(eig)
        if eig > best_eig:
            best_eig = eig
            best_q = q
    return best_q, eigs


# ============================================================================
# Build & Verification Runner
# ============================================================================


def _cdylib_name() -> str:
    sys_name = platform.system().lower()
    if sys_name.startswith("win"):
        return "hyperion_mem.dll"
    if sys_name == "darwin":
        return "libhyperion_mem.dylib"
    return "libhyperion_mem.so"


def _build_and_test_in_temp(tmp_target: Path) -> tuple[Path, dict[str, Any]]:
    cargo = shutil.which("cargo")
    if not cargo:
        raise RuntimeError("`cargo` not found on PATH")
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(tmp_target)

    # 1. Run `cargo test` in temp target dir
    test_cmd = [cargo, "test", "--manifest-path", str(MANIFEST), "--", "--nocapture"]
    t0 = time.perf_counter()
    test_proc = subprocess.run(test_cmd, env=env, capture_output=True, text=True, check=False)
    test_elapsed = time.perf_counter() - t0
    if test_proc.returncode != 0:
        raise RuntimeError(
            f"cargo test failed (rc={test_proc.returncode}):\nSTDOUT:\n{test_proc.stdout}\nSTDERR:\n{test_proc.stderr}"
        )
    m = re.search(r"test result: (\w+)\.\s+(\d+) passed;\s+(\d+) failed;", test_proc.stdout)
    test_info = {
        "status": m.group(1) if m else "ok",
        "passed": int(m.group(2)) if m else 0,
        "failed": int(m.group(3)) if m else 0,
        "elapsed_s": round(test_elapsed, 3),
    }

    # 2. Build optimized release cdylib in temp target dir
    build_cmd = [cargo, "build", "--release", "--manifest-path", str(MANIFEST)]
    t1 = time.perf_counter()
    build_proc = subprocess.run(build_cmd, env=env, capture_output=True, text=True, check=False)
    build_elapsed = time.perf_counter() - t1
    if build_proc.returncode != 0:
        raise RuntimeError(
            f"cargo build --release failed (rc={build_proc.returncode}):\n{build_proc.stderr}"
        )

    lib_path = tmp_target / "release" / _cdylib_name()
    if not lib_path.is_file():
        raise FileNotFoundError(f"Built cdylib not found at {lib_path}")
    test_info["release_build_s"] = round(build_elapsed, 3)
    test_info["cdylib_bytes"] = lib_path.stat().st_size
    return lib_path, test_info


def _pct(vals_us: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals_us, dtype=np.float64)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 99))


def verify_all(tol: float = 1e-12) -> dict[str, Any]:
    had_lock = (HERE / "Cargo.lock").exists()
    tmp_dir = Path(tempfile.mkdtemp(prefix="hyperion_mem_target_"))
    wrapper: HyperionMemCDLL | None = None
    try:
        lib_path, cargo_info = _build_and_test_in_temp(tmp_dir)
        wrapper = HyperionMemCDLL(lib_path)
        lib = wrapper.lib

        # ====================================================================
        # Parity 1: Subsystem A (Multi-Hyp, Conflict Split, Merge, Poison Trust)
        # ====================================================================
        M, D, KV_CAP, REPLAY_CAP, N_SRC = 6, 8, 12, 256, 4
        SPLIT_TH, MERGE_COS, SEED = 0.5, 0.95, 172026

        h = lib.hmem_create(M, D, KV_CAP, REPLAY_CAP, N_SRC, SPLIT_TH, MERGE_COS, SEED)
        assert h, "hmem_create returned null"
        ref = PyHyperionMemRef(M, D, KV_CAP, REPLAY_CAP, N_SRC, SPLIT_TH, MERGE_COS, SEED)

        try:
            max_trust_err = 0.0
            max_weight_err = 0.0
            max_proto_err = 0.0
            max_var_err = 0.0
            max_logev_err = 0.0
            max_ema_err = 0.0

            # Train source reliabilities: s0=clean, s1=poisoned, s2=switches clean->poison, s3=noisy
            feedback_schedule = (
                [(0, 1.0, 1.0)] * 12
                + [(1, 0.0, 1.0)] * 12
                + [(2, 1.0, 1.0)] * 6
                + [(3, 0.6, 0.8)] * 4
            )
            for sid, outcome, wt in feedback_schedule:
                t_r = float(lib.hmem_update_source_trust(h, sid, outcome, wt))
                t_p = ref.update_source_trust(sid, outcome, wt)
                max_trust_err = max(max_trust_err, abs(t_r - t_p))

            assert ref.get_source_trust(0) > 0.90
            assert ref.get_source_trust(1) < 0.10

            rng_np = np.random.default_rng(1701)
            # Construct rich multi-regime stream covering splits, merges, poison attacks & rare protection
            k_a = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            k_b = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            k_c = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            k_d = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

            stream: list[tuple[np.ndarray, np.ndarray, int, bool]] = [
                # Rare-protected anchor in slot 0
                (k_a, np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), 0, True),
                # Poisoned attack from source 1 -> must NOT split or corrupt slot 0
                (k_a, np.array([-4.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), 1, False),
                # Trusted conflicting regimes -> slots 1 and 2 (eligible for later merge)
                (k_b, np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), 0, False),
                (k_c, np.array([0.0, 0.7, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0]), 0, False),
                # Pull slots 1 & 2 into compatible convergence -> triggers dynamic merge!
                (k_b, np.array([0.0, 0.90, 0.28, 0.0, 0.0, 0.0, 0.0, 0.0]), 0, False),
                (k_b, np.array([0.0, 0.88, 0.34, 0.0, 0.0, 0.0, 0.0, 0.0]), 0, False),
                (k_b, np.array([0.0, 0.88, 0.36, 0.0, 0.0, 0.0, 0.0, 0.0]), 0, False),
                (k_c, np.array([0.0, 0.80, 0.48, 0.0, 0.0, 0.0, 0.0, 0.0]), 0, False),
                (k_c, np.array([0.0, 0.84, 0.42, 0.0, 0.0, 0.0, 0.0, 0.0]), 0, False),
                (k_c, np.array([0.0, 0.86, 0.39, 0.0, 0.0, 0.0, 0.0, 0.0]), 0, False),
                (k_c, np.array([0.0, 0.87, 0.38, 0.0, 0.0, 0.0, 0.0, 0.0]), 0, False),
                # Fill remaining slots and force bounded eviction while slot 0 stays protected
                (k_d, np.array([0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 0.0]), 2, False),
                (k_d, np.array([0.0, 0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0]), 2, False),
                (k_d, np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.5, 0.0, 0.0]), 0, False),
                (k_d, np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5, 0.0]), 0, False),
                (k_d, np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5]), 0, False),
                (k_d, np.array([0.0, 0.0, 0.0, -1.5, 0.0, 0.0, 0.0, 0.0]), 0, False),
            ]
            # Add 25 noisy stochastic regime observations
            for step in range(25):
                sid = [0, 0, 2, 3, 1][step % 5]
                kv = np.ascontiguousarray(rng_np.standard_normal(D), dtype=np.float64)
                base_idx = step % 4
                vv = np.zeros(D, dtype=np.float64)
                vv[base_idx] = 1.0 + 0.12 * rng_np.standard_normal()
                vv[(base_idx + 1) % D] = 0.08 * rng_np.standard_normal()
                stream.append((kv, vv, sid, False))

            w_buf = np.zeros(M, dtype=np.float64)
            p_buf = np.zeros(D, dtype=np.float64)
            meta = HMemHypMeta()

            for idx_step, (kv, vv, sid, is_rare) in enumerate(stream):
                # Mid-stream: compromise source 2!
                if idx_step == 18:
                    for _ in range(15):
                        t_r = float(lib.hmem_update_source_trust(h, 2, 0.0, 1.0))
                        t_p = ref.update_source_trust(2, 0.0, 1.0)
                        max_trust_err = max(max_trust_err, abs(t_r - t_p))

                kc = np.ascontiguousarray(kv, dtype=np.float64)
                vc = np.ascontiguousarray(vv, dtype=np.float64)
                rc_r = int(lib.hmem_observe_hyp(h, kc.ctypes.data, vc.ctypes.data, D, sid, int(is_rare)))
                rc_p = ref.observe_hyp(kc.tolist(), vc.tolist(), sid, is_rare)
                assert rc_r == rc_p, f"observe_hyp rc mismatch at step {idx_step}: rust={rc_r}, py={rc_p}"

                act_r = int(lib.hmem_get_hyp_weights(h, w_buf.ctypes.data, M))
                act_p, w_ref = ref.get_hyp_weights()
                assert act_r == act_p, f"active hyp count mismatch at step {idx_step}"
                max_weight_err = max(max_weight_err, float(np.max(np.abs(w_buf - np.asarray(w_ref)))))

                for slot_i in range(M):
                    assert lib.hmem_get_hyp_proto(h, slot_i, p_buf.ctypes.data, D) == 0
                    assert lib.hmem_get_hyp_meta(h, slot_i, ctypes.byref(meta)) == 0
                    hs = ref.hyps[slot_i]
                    assert bool(meta.active) == hs.active
                    assert bool(meta.tombstone) == hs.tombstone
                    assert bool(meta.rare_protected) == hs.rare_protected
                    assert int(meta.age) == hs.age
                    assert int(meta.anchor_count) == len(hs.anchors)
                    max_proto_err = max(max_proto_err, float(np.max(np.abs(p_buf - np.asarray(hs.proto)))))
                    if hs.active:
                        max_var_err = max(max_var_err, abs(float(meta.variance) - hs.variance))
                        max_logev_err = max(max_logev_err, abs(float(meta.log_evidence) - hs.log_evidence))
                        max_ema_err = max(max_ema_err, abs(float(meta.source_rel_ema) - hs.source_rel_ema))

            # Confirm rare slot 0 survived intact & splits/merges/poison-discounts actually occurred
            assert lib.hmem_get_hyp_meta(h, 0, ctypes.byref(meta)) == 0
            assert meta.rare_protected == 1 and meta.active == 1
            st_a = HMemStats()
            assert lib.hmem_stats(h, ctypes.byref(st_a)) == 0
            assert st_a.total_splits >= 5 and st_a.total_merges >= 1 and st_a.poison_discounted >= 1
            assert st_a.total_splits == ref.total_splits
            assert st_a.total_merges == ref.total_merges
            assert st_a.poison_discounted == ref.poison_discounted

            # ================================================================
            # Parity 2: Subsystem B (Delta-KV Surprise Gate, Eviction, Erasure)
            # ================================================================
            Q_orth, _ = np.linalg.qr(rng_np.standard_normal((D, D)))
            max_kv_err = 0.0
            max_erase_res = 0.0
            kv_out = np.zeros(D, dtype=np.float64)

            # Write 1 rare-stage singleton (stage 0, low salience) + 11 stage-1 entries + 4 overflow writes
            for i in range(KV_CAP + 4):
                kid = 1000 + i
                k_vec = np.ascontiguousarray(Q_orth[:, i % D] * (1.0 if i < D else -1.0), dtype=np.float64)
                v_vec = np.ascontiguousarray(rng_np.standard_normal(D) * 2.0, dtype=np.float64)
                stage = 0 if i == 0 else (1 if i < KV_CAP else 2)
                sal = 0.05 if i == 0 else float(0.1 + 0.08 * ((i * 7) % 11))
                rc_r = int(lib.hmem_kv_write(h, kid, k_vec.ctypes.data, v_vec.ctypes.data, D, sal, stage, 1.0, 0.05, 0))
                rc_p = ref.kv_write(kid, k_vec.tolist(), v_vec.tolist(), sal, stage, 1.0, 0.05, False)
                assert rc_r == rc_p, f"kv_write rc mismatch at i={i}: rust={rc_r}, py={rc_p}"

            # Singleton stage-0 anchor (key_id=1000) MUST survive overflow eviction!
            q_rc_r = int(lib.hmem_kv_query(h, 1000, None, kv_out.ctypes.data, D))
            q_rc_p, q_val_p = ref.kv_query(1000)
            assert q_rc_r == 1 and q_rc_p == 1
            max_kv_err = max(max_kv_err, float(np.max(np.abs(kv_out - np.asarray(q_val_p)))))

            # Surprise-gated skip test & damped delta update (beta=0.35)
            k_1000 = np.ascontiguousarray(Q_orth[:, 0], dtype=np.float64)
            v_near = np.asarray(q_val_p, dtype=np.float64) + 1e-4
            assert lib.hmem_kv_write(h, 1000, k_1000.ctypes.data, v_near.ctypes.data, D, 0.9, 0, 0.35, 0.05, 0) == 0
            assert ref.kv_write(1000, k_1000.tolist(), v_near.tolist(), 0.9, 0, 0.35, 0.05, False) == 0

            v_delta = np.asarray(q_val_p, dtype=np.float64) + 1.5
            assert lib.hmem_kv_write(h, 1000, k_1000.ctypes.data, v_delta.ctypes.data, D, 0.9, 0, 0.35, 0.05, 0) == 1
            assert ref.kv_write(1000, k_1000.tolist(), v_delta.tolist(), 0.9, 0, 0.35, 0.05, False) == 1

            # Exact erasure of an active key + zero interference check on all other active keys
            active_kids = [e.key_id for e in ref.kv_entries if e.active and not e.tombstone]
            erased_kid = active_kids[1]
            survivor_snapshots = {}
            for sk in active_kids:
                if sk != erased_kid:
                    _, sval = ref.kv_query(sk)
                    survivor_snapshots[sk] = np.asarray(sval, dtype=np.float64)

            er_r = float(lib.hmem_kv_erase(h, erased_kid))
            er_p = ref.kv_erase(erased_kid)
            max_erase_res = max(max_erase_res, er_r, er_p)
            assert er_r == 0.0 and er_p == 0.0
            assert lib.hmem_kv_query(h, erased_kid, None, kv_out.ctypes.data, D) == 0
            assert float(np.linalg.norm(kv_out)) == 0.0

            max_interference = 0.0
            for sk, before in survivor_snapshots.items():
                assert lib.hmem_kv_query(h, sk, None, kv_out.ctypes.data, D) == 1
                max_interference = max(max_interference, float(np.max(np.abs(kv_out - before))))
                q_rc_p, q_val_p = ref.kv_query(sk)
                assert q_rc_p == 1
                max_kv_err = max(max_kv_err, float(np.max(np.abs(kv_out - np.asarray(q_val_p)))))

            # Associative vector query (key_id = 0) parity check
            for _ in range(10):
                q_vec = np.ascontiguousarray(rng_np.standard_normal(D), dtype=np.float64)
                rc_r = int(lib.hmem_kv_query(h, 0, q_vec.ctypes.data, kv_out.ctypes.data, D))
                rc_p, val_p = ref.kv_query(0, q_vec.tolist())
                assert rc_r == rc_p
                max_kv_err = max(max_kv_err, float(np.max(np.abs(kv_out - np.asarray(val_p)))))

            # ================================================================
            # Parity 3: Subsystem C (16-Stage Deterministic Replay Sampler)
            # ================================================================
            for s in range(NUM_REPLAY_STAGES):
                for j in range(30):  # > 16 per-stage cap to exercise Algorithm R reservoir replacement!
                    sample_id = s * 10000 + j + 1
                    surp = float(0.1 + (j % 7) * 0.5 + (12.0 if (s == 3 and j == 2) else 0.0))
                    n_r = int(lib.hmem_replay_add(h, sample_id, s, surp))
                    n_p = ref.replay_add(sample_id, s, surp)
                    assert n_r == n_p

            replay_mismatches = 0
            total_replay_draws = 0
            for alpha in (0.0, 0.35, 0.75, 1.0):
                bsz = 256
                ids_r = np.zeros(bsz, dtype=np.uint64)
                got = int(lib.hmem_replay_sample(h, alpha, ids_r.ctypes.data, bsz))
                assert got == bsz
                ids_p = ref.replay_sample(alpha, bsz)
                replay_mismatches += int(np.sum(ids_r != np.asarray(ids_p, dtype=np.uint64)))
                total_replay_draws += bsz
            assert replay_mismatches == 0, f"Replay determinism mismatch: {replay_mismatches}"

            # ================================================================
            # Parity 4: Subsystem D (Active VOI / Exact Shannon EIG Ranker)
            # ================================================================
            max_voi_err = 0.0
            voi_cases = [
                (
                    np.array([0.5, 0.5], dtype=np.float64),
                    np.array(
                        [
                            [[0.5, 0.5], [0.5, 0.5]],
                            [[0.8, 0.2], [0.2, 0.8]],
                            [[1.0, 0.0], [0.0, 1.0]],
                        ],
                        dtype=np.float64,
                    ),
                ),
                (
                    np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64),
                    np.array(
                        [
                            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                            [[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1], [0.1, 0.1, 0.7, 0.1], [0.1, 0.1, 0.1, 0.7]],
                        ],
                        dtype=np.float64,
                    ),
                ),
            ]
            # Add 5 dense randomized tables (including unnormalized weights & near-zero probs)
            for q_c, m_c, o_c in ((16, 6, 4), (32, 8, 6), (64, 16, 8), (24, 12, 5), (8, 4, 3)):
                p_rand = rng_np.dirichlet(np.ones(m_c)) * rng_np.uniform(0.5, 3.0)
                L_rand = rng_np.dirichlet(np.full(o_c, 0.4), size=(q_c, m_c))
                # Inject exact zeros to verify 0 * log2(0) == 0 edge case
                L_rand[0, 0, 0] = 0.0
                L_rand[0, 0] /= L_rand[0, 0].sum()
                voi_cases.append((np.ascontiguousarray(p_rand, dtype=np.float64), np.ascontiguousarray(L_rand, dtype=np.float64)))

            for p_vec, L_mat in voi_cases:
                q_c, m_c, o_c = L_mat.shape
                eig_r = np.zeros(q_c, dtype=np.float64)
                best_r = int(lib.hmem_voi_rank(p_vec.ctypes.data, L_mat.ctypes.data, q_c, m_c, o_c, eig_r.ctypes.data))
                best_p, eig_p = py_voi_rank_eig(p_vec.tolist(), L_mat)
                assert best_r == best_p, f"VOI argmax mismatch: rust={best_r}, py={best_p}"
                max_voi_err = max(max_voi_err, float(np.max(np.abs(eig_r - np.asarray(eig_p)))))

            # Negative control: perturbed EIG MUST FAIL tolerance!
            pert_eig = eig_r.copy()
            pert_eig[0] += 1e-6
            pert_diff = float(np.max(np.abs(pert_eig - np.asarray(eig_p))))
            pert_caught = pert_diff > tol
            assert pert_caught

            # Final stats parity check
            final_stats = HMemStats()
            assert lib.hmem_stats(h, ctypes.byref(final_stats)) == 0
            stats_dict = final_stats.as_dict()
            assert stats_dict["kv_erases"] == ref.kv_erases
            assert stats_dict["kv_surprise_skipped"] == ref.kv_surprise_skipped
            assert stats_dict["kv_evictions"] == ref.kv_evictions
            assert stats_dict["replay_active_stages"] == NUM_REPLAY_STAGES

        finally:
            lib.hmem_free(h)

        # ====================================================================
        # Microsecond Latency Benchmarks: Rust vs Pure-Python Reference
        # ====================================================================
        bench_d = 16
        bench_m = 8
        bench_h = lib.hmem_create(bench_m, bench_d, 64, 256, 4, 0.5, 0.95, 77777)
        bench_ref = PyHyperionMemRef(bench_m, bench_d, 64, 256, 4, 0.5, 0.95, 77777)
        try:
            # Seed benchmark instances identically
            for m_i in range(bench_m):
                kv = np.zeros(bench_d, dtype=np.float64)
                kv[m_i] = 1.0
                lib.hmem_observe_hyp(bench_h, kv.ctypes.data, kv.ctypes.data, bench_d, 0, 0)
                bench_ref.observe_hyp(kv.tolist(), kv.tolist(), 0, False)
            for k_i in range(64):
                kv = np.ascontiguousarray(rng_np.standard_normal(bench_d), dtype=np.float64)
                vv = np.ascontiguousarray(rng_np.standard_normal(bench_d), dtype=np.float64)
                lib.hmem_kv_write(bench_h, k_i + 1, kv.ctypes.data, vv.ctypes.data, bench_d, 1.0, k_i % 16, 1.0, 0.0, 0)
                bench_ref.kv_write(k_i + 1, kv.tolist(), vv.tolist(), 1.0, k_i % 16, 1.0, 0.0, False)
            for s in range(NUM_REPLAY_STAGES):
                for j in range(16):
                    lib.hmem_replay_add(bench_h, s * 100 + j + 1, s, 0.5 + j * 0.2)
                    bench_ref.replay_add(s * 100 + j + 1, s, 0.5 + j * 0.2)

            # 1. Benchmark observe_hyp (M=8, d=16)
            bk = np.zeros(bench_d, dtype=np.float64)
            bk[0] = 1.0
            bv = bk.copy()
            bv[1] = 0.05
            bk_list, bv_list = bk.tolist(), bv.tolist()
            for _ in range(50):
                lib.hmem_observe_hyp(bench_h, bk.ctypes.data, bv.ctypes.data, bench_d, 0, 0)
                bench_ref.observe_hyp(bk_list, bv_list, 0, False)
            lat_r, lat_p = [], []
            for _ in range(500):
                t0 = time.perf_counter()
                lib.hmem_observe_hyp(bench_h, bk.ctypes.data, bv.ctypes.data, bench_d, 0, 0)
                lat_r.append((time.perf_counter() - t0) * 1e6)
                t0 = time.perf_counter()
                bench_ref.observe_hyp(bk_list, bv_list, 0, False)
                lat_p.append((time.perf_counter() - t0) * 1e6)
            hyp_r_p50, hyp_r_p99 = _pct(lat_r)
            hyp_p_p50, hyp_p_p99 = _pct(lat_p)

            # 2. Benchmark kv_query associative (cap=64, d=16)
            q_vec = np.ascontiguousarray(rng_np.standard_normal(bench_d), dtype=np.float64)
            q_list = q_vec.tolist()
            q_out = np.zeros(bench_d, dtype=np.float64)
            for _ in range(50):
                lib.hmem_kv_query(bench_h, 0, q_vec.ctypes.data, q_out.ctypes.data, bench_d)
                bench_ref.kv_query(0, q_list)
            lat_r, lat_p = [], []
            for _ in range(500):
                t0 = time.perf_counter()
                lib.hmem_kv_query(bench_h, 0, q_vec.ctypes.data, q_out.ctypes.data, bench_d)
                lat_r.append((time.perf_counter() - t0) * 1e6)
                t0 = time.perf_counter()
                bench_ref.kv_query(0, q_list)
                lat_p.append((time.perf_counter() - t0) * 1e6)
            kv_r_p50, kv_r_p99 = _pct(lat_r)
            kv_p_p50, kv_p_p99 = _pct(lat_p)

            # 3. Benchmark replay_sample (256 items across 16 stages, batch=32)
            r_ids = np.zeros(32, dtype=np.uint64)
            for _ in range(50):
                lib.hmem_replay_sample(bench_h, 0.5, r_ids.ctypes.data, 32)
                bench_ref.replay_sample(0.5, 32)
            lat_r, lat_p = [], []
            for _ in range(500):
                t0 = time.perf_counter()
                lib.hmem_replay_sample(bench_h, 0.5, r_ids.ctypes.data, 32)
                lat_r.append((time.perf_counter() - t0) * 1e6)
                t0 = time.perf_counter()
                bench_ref.replay_sample(0.5, 32)
                lat_p.append((time.perf_counter() - t0) * 1e6)
            rep_r_p50, rep_r_p99 = _pct(lat_r)
            rep_p_p50, rep_p_p99 = _pct(lat_p)

            # 4. Benchmark voi_rank (Q=64, M=16, O=8)
            p_b = np.ascontiguousarray(rng_np.dirichlet(np.ones(16)), dtype=np.float64)
            L_b = np.ascontiguousarray(rng_np.dirichlet(np.ones(8), size=(64, 16)), dtype=np.float64)
            p_b_list = p_b.tolist()
            eig_b = np.zeros(64, dtype=np.float64)
            for _ in range(20):
                lib.hmem_voi_rank(p_b.ctypes.data, L_b.ctypes.data, 64, 16, 8, eig_b.ctypes.data)
                py_voi_rank_eig(p_b_list, L_b)
            lat_r, lat_p = [], []
            for _ in range(200):
                t0 = time.perf_counter()
                lib.hmem_voi_rank(p_b.ctypes.data, L_b.ctypes.data, 64, 16, 8, eig_b.ctypes.data)
                lat_r.append((time.perf_counter() - t0) * 1e6)
                t0 = time.perf_counter()
                py_voi_rank_eig(p_b_list, L_b)
                lat_p.append((time.perf_counter() - t0) * 1e6)
            voi_r_p50, voi_r_p99 = _pct(lat_r)
            voi_p_p50, voi_p_p99 = _pct(lat_p)
        finally:
            lib.hmem_free(bench_h)

        all_errs = {
            "source_trust_max_err": max_trust_err,
            "hyp_weights_max_err": max_weight_err,
            "hyp_proto_max_err": max_proto_err,
            "hyp_variance_max_err": max_var_err,
            "hyp_log_evidence_max_err": max_logev_err,
            "hyp_source_ema_max_err": max_ema_err,
            "kv_query_max_err": max_kv_err,
            "kv_erase_residual": max_erase_res,
            "kv_unrelated_interference": max_interference,
            "replay_determinism_mismatches": replay_mismatches,
            "replay_total_draws_verified": total_replay_draws,
            "voi_eig_max_err": max_voi_err,
        }
        max_numerical_err = max(
            max_trust_err,
            max_weight_err,
            max_proto_err,
            max_var_err,
            max_logev_err,
            max_ema_err,
            max_kv_err,
            max_erase_res,
            max_interference,
            max_voi_err,
        )
        passed = (
            cargo_info["failed"] == 0
            and cargo_info["passed"] >= 7
            and max_numerical_err < tol
            and replay_mismatches == 0
            and max_erase_res == 0.0
            and max_interference == 0.0
            and pert_caught
        )

        report = {
            "status": "VERIFIED" if passed else "FAIL",
            "tolerance": tol,
            "max_numerical_parity_err": max_numerical_err,
            "cargo_tests": cargo_info,
            "parity": all_errs,
            "negative_control_perturbation_caught": pert_caught,
            "stats_snapshot": stats_dict,
            "latency_us": {
                "observe_hyp_M8_D16": {
                    "rust_p50": round(hyp_r_p50, 3),
                    "rust_p99": round(hyp_r_p99, 3),
                    "py_p50": round(hyp_p_p50, 3),
                    "py_p99": round(hyp_p_p99, 3),
                    "speedup_p50x": round(hyp_p_p50 / max(hyp_r_p50, 1e-9), 2),
                },
                "kv_query_assoc_C64_D16": {
                    "rust_p50": round(kv_r_p50, 3),
                    "rust_p99": round(kv_r_p99, 3),
                    "py_p50": round(kv_p_p50, 3),
                    "py_p99": round(kv_p_p99, 3),
                    "speedup_p50x": round(kv_p_p50 / max(kv_r_p50, 1e-9), 2),
                },
                "replay_sample_S16x16_B32": {
                    "rust_p50": round(rep_r_p50, 3),
                    "rust_p99": round(rep_r_p99, 3),
                    "py_p50": round(rep_p_p50, 3),
                    "py_p99": round(rep_p_p99, 3),
                    "speedup_p50x": round(rep_p_p50 / max(rep_r_p50, 1e-9), 2),
                },
                "voi_rank_Q64_M16_O8": {
                    "rust_p50": round(voi_r_p50, 3),
                    "rust_p99": round(voi_r_p99, 3),
                    "py_p50": round(voi_p_p50, 3),
                    "py_p99": round(voi_p_p99, 3),
                    "speedup_p50x": round(voi_p_p50 / max(voi_r_p50, 1e-9), 2),
                },
            },
        }
        return report
    finally:
        if wrapper is not None:
            wrapper.unload()
        shutil.rmtree(tmp_dir, ignore_errors=False)
        if not had_lock:
            lock_path = HERE / "Cargo.lock"
            if lock_path.exists():
                lock_path.unlink()


def _audit_workspace_clean() -> list[str]:
    bad_exts = {".dll", ".so", ".dylib", ".exe", ".lib", ".rlib", ".rmeta", ".pdb", ".exp", ".o"}
    stray: list[str] = []
    for p in HERE.rglob("*"):
        if p.name == "target" or p.suffix.lower() in bad_exts:
            stray.append(str(p.relative_to(HERE)))
    return stray


def main() -> int:
    report = verify_all(tol=1e-12)
    stray = _audit_workspace_clean()
    report["workspace_clean_zero_binaries"] = len(stray) == 0
    if stray:
        report["stray_artifacts"] = stray
        report["status"] = "FAIL"
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "VERIFIED" else 1


if __name__ == "__main__":
    raise SystemExit(main())

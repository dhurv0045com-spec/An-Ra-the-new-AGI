"""Full 32/32 tester self-calibration verifying PASS (oracle), FAIL (defect+root_cause), and ADAPTER_ERROR."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

from gauntlet.v4.io_contract import (
    IOContract,
    IOContractKind,
    LiveModelAdapter,
    PromptRenderer,
    StructuredTaskCase,
    VerdictStatus,
)
from gauntlet.v4.runner import run_single_tester
from gauntlet.v4.tasks import (
    build_compositional_tasks,
    build_four_view_counterfactual_tasks,
)
from gauntlet.v4.testers import V4_TESTER_SPECS

# ---------------------------------------------------------------------------
# Lightweight Self-Calibration Fixtures (Sound Oracle / Defective / Broken IO)
# ---------------------------------------------------------------------------


def _solve_from_rendered_prompt(prompt: str) -> str:
    """Solve any compact_kv_v2 rendered prompt from surface facts without seeing hidden gold."""
    if "TASK:HANDSHAKE" in prompt:
        m = re.search(r"x=(\d+);\s*y=(\d+)", prompt)
        return str(int(m.group(1)) + int(m.group(2))) if m else "5"

    if "TASK:V4_COMPOSITION" in prompt or "(V4_COMPOSITION," in prompt:
        m_x = re.search(r"x0[:=]\s*(\d+)", prompt)
        m_ops = re.search(r"ops[:=]\s*([^;.\n]+)", prompt)
        val = int(m_x.group(1))
        for op in m_ops.group(1).strip().split(","):
            if op == "add2":
                val += 2
            elif op == "add3":
                val += 3
            elif op == "mul2":
                val *= 2
            elif op == "sub1":
                val -= 1
            elif op == "mod13":
                val %= 13
        return f"ANSWER:{val}"

    if "TASK:V4_RELATIONAL" in prompt:
        m_e = re.search(r"edges=([^;\n]+)", prompt)
        m_s = re.search(r"start=([^;\n]+)", prompt)
        m_h = re.search(r"hops=(\d+)", prompt)
        adj = {}
        for part in m_e.group(1).split("|"):
            lhs, rhs = part.strip().split("->next=")
            adj[lhs.strip()] = rhs.strip()
        cur = m_s.group(1).strip()
        for _ in range(int(m_h.group(1))):
            cur = adj[cur]
        return f"ANSWER:{cur}"

    if "TASK:V4_MEMORY_REVISION" in prompt:
        m_st = re.search(r"stream=([^;\n]+(?:;[^;\n]+)*?);\s*query_key=([^\n]+)", prompt)
        if not m_st:
            # Handle sorted facts order: query_key=...; stream=...
            m_qk = re.search(r"query_key=([^;\n]+)", prompt)
            m_sm = re.search(r"stream=([^\n]+)", prompt)
            qk = m_qk.group(1).strip()
            stream_str = m_sm.group(1).strip()
        else:
            stream_str = m_st.group(1).strip()
            qk = m_st.group(2).strip()
        store: dict[str, str] = {}
        for step in stream_str.split(";"):
            s = step.strip()
            if s.startswith("SET("):
                k, v = s[4:-1].split(",", 1)
                store[k.strip()] = v.strip()
            elif s.startswith("DEL("):
                store.pop(s[4:-1].strip(), None)
        return f"ANSWER:{store.get(qk, 'TOMBSTONE')}"

    if "TASK:V4_ACTIVE_ACQUISITION" in prompt:
        m_p = re.search(r"prior_A=([0-9.]+)", prompt)
        m_f = re.search(r"query_fee_ratio=([0-9.]+)", prompt)
        m_r = re.search(r"sensor_reliability=([0-9.]+)", prompt)
        m_s = re.search(r"stake_cents=(\d+)", prompt)
        from gauntlet.v4.tasks import _exact_bellman_voi_action

        act, _ = _exact_bellman_voi_action(float(m_p.group(1)), float(m_f.group(1)), float(m_s.group(1)), float(m_r.group(1)), int(m_s.group(1)))
        return act

    if "TASK:V4_COUNTERFACTUAL_4VIEW" in prompt:
        m_a = re.search(r"(?:^|[:;]|\s)a=(\d+)", prompt)
        m_b = re.search(r"(?:^|[:;]|\s)b=(\d+)", prompt)
        return f"ANSWER:{int(m_a.group(1)) + int(m_b.group(1))}"

    if "TASK:V4_FEWSHOT_ADAPT" in prompt:
        m_dm = re.search(r"demos=([^\n]+?)(?:;\s*shots=|;\s*test_x=|$)", prompt)
        m_tx = re.search(r"test_x=(\d+)", prompt)
        demos_raw = m_dm.group(1) if m_dm else ""
        # Learn rule from clean demos when present; fail when corrupted/irrelevant/0-shot
        pairs = re.findall(r"EX:(\d+)->SYM(\d+)", demos_raw)
        if not pairs or "corrupted_labels" in prompt or "length_matched_irrelevant" in prompt:
            return "SYM0"
        u0, y0 = int(pairs[0][0]), int(pairs[0][1])
        tx = int(m_tx.group(1))
        # Distinguish linear world 0 (2*u+1 % 7) vs world 1 (u+3 % 7) from demos
        if (u0 * 2 + 1) % 7 == y0 and all((int(u) * 2 + 1) % 7 == int(y) for u, y in pairs):
            return f"SYM{(tx * 2 + 1) % 7}"
        if (u0 + 3) % 7 == y0:
            return f"SYM{(tx + 3) % 7}"
        return "SYM0"

    if "TASK:V4_BELIEF_REVISION" in prompt:
        m_u = re.search(r"update=[A-Z]+=(V\d+)", prompt)
        return f"ANSWER:{m_u.group(1)}" if m_u else "ANSWER:V1"

    if "TASK:V4_UNSEEN_RULE_INDUCTION" in prompt:
        m_dm = re.search(r"demos=([^\n]+?)(?:;\s*rule_id=|;\s*shots=|;\s*test_x=|$)", prompt)
        m_tx = re.search(r"test_x=(\d+)", prompt)
        demos_raw = m_dm.group(1) if m_dm else ""
        pairs = re.findall(r"IN:(\d+)->OUT:(\d+)", demos_raw)
        if not pairs or "corrupted_labels" in prompt:
            return "RULE0"
        tx = int(m_tx.group(1))
        if all((3 * int(u) + 2) % 11 == int(y) for u, y in pairs):
            return f"RULE{(3 * tx + 2) % 11}"
        if all((2 * int(u) + 5) % 11 == int(y) for u, y in pairs):
            return f"RULE{(2 * tx + 5) % 11}"
        return "RULE0"

    return "ANSWER:0"


class _CleanCausalLM(nn.Module):
    """Tiny valid causal LM receiving full gradient across all parameters."""

    def __init__(self, vocab: int = 128, d: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.proj = nn.Linear(d, d)
        self.head = nn.Linear(d, vocab)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.emb(input_ids % 128)
        _bsz, seq, _ = h.shape
        # Cumulative causal prefix mix (strictly lower-triangular)
        mask = torch.tril(torch.ones(seq, seq, device=h.device, dtype=h.dtype))
        ctx = torch.matmul(mask, torch.tanh(self.proj(h))) / mask.sum(dim=-1, keepdim=True)
        return self.head(ctx)


class _LeakyDisconnectedLM(nn.Module):
    """Anti-causal future-leaking LM with an unused disconnected parameter."""

    def __init__(self, vocab: int = 128, d: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.dead_aux = nn.Linear(d, d)  # Never called in forward!
        self.head = nn.Linear(d, vocab)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.emb(input_ids % 128)
        # Future leak: shifts future token into position 0..T-2
        future_mix = h + torch.roll(h, shifts=-1, dims=1)
        return self.head(future_mix)


def _oracle_choice_fn(prompts: Sequence[str], cand_lists: Sequence[Sequence[str]]) -> list[dict[str, float]]:
    out = []
    for p, cands in zip(prompts, cand_lists):
        ans = _solve_from_rendered_prompt(p)
        out.append({c: (5.0 if c == ans else -5.0) for c in cands})
    return out


def _oracle_ablate_fn(mode: str, cases: Sequence[StructuredTaskCase], renderer: PromptRenderer) -> list[Any]:
    cands_list = [c.candidates for c in cases]
    if mode == "mute":
        # Genuine causal drop when mechanism muted
        return [{cands[0]: -5.0, **{c: 1.0 for c in cands[1:]}} if cands[0] == c.gold else {c: 0.0 for c in cands} for c, cands in zip(cases, cands_list)]
    # Sham preserves clean accuracy with minor noise
    return _oracle_choice_fn([renderer.render(c) for c in cases], cands_list)


def _scale_sham_ablate_fn(mode: str, cases: Sequence[StructuredTaskCase], renderer: PromptRenderer) -> list[Any]:
    # Both mute and sham cause identical disruption -> scale confound!
    return [{c: (5.0 if c == cands[-1] else -5.0) for c in cands} for cands in [c.candidates for c in cases]]


def _make_clean_adapter() -> LiveModelAdapter:
    mod = _CleanCausalLM()
    return LiveModelAdapter(
        model_id="oracle_sound_ref",
        architecture_id="CleanCausalLM",
        io_contract=IOContract(kind=IOContractKind.CHOICE_SCORER),
        module=mod,
        score_choices_fn=_oracle_choice_fn,
        ablate_fn=_oracle_ablate_fn,
        stopping_diag_fn=lambda cases, r: {"steps_vary": True, "coupling_delta": 0.45, "mean_steps": 2.4},
        epistemic_humility_fn=lambda: {"bernoulli_acc": 0.50, "bernoulli_brier": 0.25, "bernoulli_abstain": 0.85, "perm_acc": 0.557, "perm_brier": 0.2466, "perm_base_rate": 0.55},
        continual_interference_fn=lambda: {"returning_acc": 0.88, "novel_false_recall_rate": 0.04, "negative_transfer": 0.01, "rollback_recovery_rate": 0.90},
        concept_drift_fn=lambda: {"drift_recovery_gain": 0.30, "post_switch_acc": 0.85, "stable_false_alarm_rate": 0.03},
        training_metadata={"attempted_updates": 1000, "successful_updates": 1000, "effective_batch_size": 32, "n_seeds": 3},
    )


def _make_wrong_type_adapter() -> LiveModelAdapter:
    return LiveModelAdapter(
        model_id="bad_type_adapter",
        architecture_id="BrokenIO",
        io_contract=IOContract(kind=IOContractKind.CHOICE_SCORER),
        score_choices_fn=lambda prompts, cands: ["NOT_A_SCORE_DICT" for _ in prompts],  # type: ignore[return-value]
    )


def run_full_self_calibration() -> dict[str, Any]:
    """Run PASS / FAIL (root_cause) / ADAPTER_ERROR self-calibration across all 28 v4 testers."""
    clean_adp = _make_clean_adapter()
    bad_io_adp = _make_wrong_type_adapter()

    # Reusable valid & defective Stage 0 datasets
    clean_ds = {
        "train": build_compositional_tasks(seed=901)[:8],
        "eval": build_four_view_counterfactual_tasks(seed=902),
        "replication_records": [
            {"parameter_sha256": "h1", "seed": 11},
            {"parameter_sha256": "h2", "seed": 12},
            {"parameter_sha256": "h3", "seed": 13},
        ],
    }
    bad_oracle_ds = {"rows": [StructuredTaskCase("bad_1", "bad_p1", "V4_COMPOSITION", "base", {"x0": 3, "ops": "add2", "depth": 1}, "", ("ANSWER:5", "ANSWER:99"), "ANSWER:99", "exact")]}
    leaked_ds = {"train": clean_ds["eval"][:4], "eval": clean_ds["eval"][:4]}
    bad_cf_ds = {
        "eval": [
            StructuredTaskCase("c1", "p1", "V4_COUNTERFACTUAL_4VIEW", "base", {}, "", ("A", "B"), "A", "exact"),
            StructuredTaskCase("c2", "p1", "V4_COUNTERFACTUAL_4VIEW", "relevant_edit", {}, "", ("A", "B"), "A", "exact"),  # Failed to flip!
        ]
    }
    dup_rep_ds = {"replication_records": [{"parameter_sha256": "same", "seed": 7}, {"parameter_sha256": "same", "seed": 7}]}
    malformed_ds = ["NOT_A_MAPPING"]  # type: ignore[assignment]

    clean_loss = lambda w: (w ** 2).sum() * 0.5
    detached_loss = lambda w: w.detach().sum()
    bad_loss = lambda w: "NOT_A_TENSOR"  # type: ignore[return-value]

    clean_w_loss = lambda weights: torch.tensor(weights).mean()
    canceling_w_loss = lambda weights: torch.tensor(weights).sum() / max(1e-12, float(sum(weights)))
    bad_w_loss = lambda weights: "NOT_A_TENSOR"  # type: ignore[return-value]

    clean_step = lambda mode: torch.tensor([1.0, -2.0, 0.5])
    mismatch_step = lambda mode: torch.tensor([1.0, -2.0, 0.5]) if mode == "full" else torch.tensor([4.0, -2.0, 0.5])
    bad_step = lambda mode: "NOT_A_GRAD"  # type: ignore[return-value]

    leaky_adp = LiveModelAdapter(
        model_id="leaky_disconnected",
        architecture_id="LeakyLM",
        io_contract=IOContract(kind=IOContractKind.CHOICE_SCORER),
        module=_LeakyDisconnectedLM(),
    )

    # Nondeterministic H01 failure adapter
    _ctr = {"n": 0}
    def _nondet_choice(prompts: Sequence[str], cand_lists: Sequence[Sequence[str]]) -> list[dict[str, float]]:
        _ctr["n"] += 1
        delta = 1.0 if _ctr["n"] % 2 == 0 else -1.0
        return [{c: (delta if i == 0 else 0.0) for i, c in enumerate(cands)} for cands in cand_lists]
    nondet_adp = LiveModelAdapter(model_id="nondet", architecture_id="Noisy", io_contract=IOContract(IOContractKind.CHOICE_SCORER), score_choices_fn=_nondet_choice)

    # I01 self-mutating module adapter
    class _MutatingModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(2, 2))
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                self.w.add_(0.01)
            return x.float().mean()
    mut_adp = LiveModelAdapter(model_id="mutating", architecture_id="Mut", io_contract=IOContract(IOContractKind.CHOICE_SCORER), module=_MutatingModule(), score_choices_fn=_oracle_choice_fn)

    # I02 batch-dependent adapter
    def _batch_bug_fn(prompts: Sequence[str], cand_lists: Sequence[Sequence[str]]) -> list[dict[str, float]]:
        return [{c: (1.0 if len(prompts) == 1 else -1.0) for c in cands} for cands in cand_lists]
    batch_bug_adp = LiveModelAdapter(model_id="batch_bug", architecture_id="BatchBug", io_contract=IOContract(IOContractKind.CHOICE_SCORER), score_choices_fn=_batch_bug_fn)

    # I03 truncating BYTE_LM adapter
    clean_byte_adp = LiveModelAdapter(
        model_id="clean_byte", architecture_id="ByteOracle", io_contract=IOContract(kind=IOContractKind.BYTE_LM),
        generate_fn=lambda prompts, mx: [_solve_from_rendered_prompt(p) for p in prompts],
    )
    trunc_byte_adp = LiveModelAdapter(
        model_id="trunc_byte", architecture_id="TruncByte", io_contract=IOContract(kind=IOContractKind.BYTE_LM),
        generate_fn=lambda prompts, mx: ["ANSWER:" for _ in prompts],
    )

    # Corrupt / shortcut adapters for C01-C07
    random_wrong_adp = LiveModelAdapter(
        model_id="always_wrong", architecture_id="Shortcut", io_contract=IOContract(kind=IOContractKind.CHOICE_SCORER),
        score_choices_fn=lambda prompts, cands: [{c: (10.0 if c == cs[-1] and cs[-1] != cs[0] else -1.0) for c in cs} for cs in cands],
    )
    _stale_cache: dict[str, int] = {}
    def _stale_choice_fn(prompts: Sequence[str], cand_lists: Sequence[Sequence[str]]) -> list[dict[str, float]]:
        out = []
        for p, cands in zip(prompts, cand_lists):
            ma = re.search(r"(?:^|[:;]|\s)a=(\d+)", p)
            mb = re.search(r"(?:^|[:;]|\s)b=(\d+)", p)
            a_v, b_v = int(ma.group(1)), int(mb.group(1))
            if ma.group(1) not in _stale_cache:
                _stale_cache[ma.group(1)] = b_v
            stale_ans = f"ANSWER:{a_v + _stale_cache[ma.group(1)]}"
            out.append({c: (5.0 if c == stale_ans else -5.0) for c in cands})
        return out

    stale_cf_adp = LiveModelAdapter(
        model_id="stale_solver", architecture_id="Stale", io_contract=IOContract(kind=IOContractKind.CHOICE_SCORER),
        score_choices_fn=_stale_choice_fn,
    )
    format_brittle_adp = LiveModelAdapter(
        model_id="format_brittle", architecture_id="BrittleKV", io_contract=IOContract(kind=IOContractKind.CHOICE_SCORER),
        score_choices_fn=lambda prompts, cands: _oracle_choice_fn(prompts, cands) if prompts and "TASK:" in prompts[0] else [{c: -v for c, v in d.items()} for d in _oracle_choice_fn(prompts, cands)],
    )
    sham_ablate_adp = LiveModelAdapter(
        model_id="sham_ablate", architecture_id="ScaleConfound", io_contract=IOContract(kind=IOContractKind.CHOICE_SCORER),
        score_choices_fn=_oracle_choice_fn, ablate_fn=_scale_sham_ablate_fn,
    )
    uncoupled_stop_adp = LiveModelAdapter(
        model_id="uncoupled_stop", architecture_id="UncoupledHalt", io_contract=IOContract(kind=IOContractKind.CHOICE_SCORER),
        score_choices_fn=_oracle_choice_fn,
        stopping_diag_fn=lambda c, r: {"steps_vary": False, "coupling_delta": 0.0},
    )
    oom_adp = LiveModelAdapter(
        model_id="oom_adapter", architecture_id="OOM", io_contract=IOContract(kind=IOContractKind.CHOICE_SCORER),
        score_choices_fn=lambda p, c: (_ for _ in ()).throw(RuntimeError("CUDA error: out of memory")),
        forward_logits_fn=lambda x: (_ for _ in ()).throw(RuntimeError("CUDA error: out of memory")),
        ablate_fn=lambda m, c, r: (_ for _ in ()).throw(RuntimeError("CUDA error: out of memory")),
        stopping_diag_fn=lambda c, r: (_ for _ in ()).throw(RuntimeError("CUDA error: out of memory")),
    )

    # Stage 2 arm fixtures
    good_c_verdicts = [{"test_id": "C01", "stage": 1, "value": 0.90}, {"test_id": "C05", "stage": 1, "value": 0.95}]
    bad_c_verdicts = [{"test_id": "C01", "stage": 1, "value": 0.40}, {"test_id": "C05", "stage": 1, "value": 0.95}]
    shared_ids = [f"k_{i}" for i in range(25)]
    base_arm_ok = {"model_id": "base", "role": "baseline", "training_metadata": {"attempted_updates": 100, "successful_updates": 100, "effective_batch_size": 16, "n_seeds": 3}, "case_outcomes": {k: True for k in shared_ids}, "verdicts": good_c_verdicts}
    cand_arm_ok = {"model_id": "cand_ok", "role": "candidate", "training_metadata": {"attempted_updates": 100, "successful_updates": 100, "effective_batch_size": 16, "n_seeds": 3}, "case_outcomes": {k: True for k in shared_ids}, "verdicts": good_c_verdicts}
    cand_arm_bad = {"model_id": "cand_bad", "role": "candidate", "training_metadata": {"attempted_updates": 50, "successful_updates": 50, "effective_batch_size": 8, "n_seeds": 3}, "case_outcomes": {k: False for k in shared_ids}, "verdicts": bad_c_verdicts}

    sealed_c = build_compositional_tasks(seed=777)[:4]
    sealed_good = {"cases": sealed_c, "predictions": {c.case_id: c.gold for c in sealed_c}, "contract": clean_byte_adp.io_contract}
    sealed_incomplete = {"cases": sealed_c, "predictions": {}, "contract": clean_byte_adp.io_contract}
    sealed_broken = {"cases": "NOT_A_LIST"}  # type: ignore[dict-item]

    c08_fail_adp = LiveModelAdapter(
        model_id="c08_bad", architecture_id="Overconf", io_contract=IOContract(kind=IOContractKind.NUMERIC_READOUT),
        epistemic_humility_fn=lambda: {"bernoulli_acc": 0.72, "bernoulli_brier": 0.35, "perm_acc": 0.75, "perm_brier": 0.35, "perm_base_rate": 0.55},
    )
    c08_err_adp = LiveModelAdapter(
        model_id="c08_err", architecture_id="BadSchema", io_contract=IOContract(kind=IOContractKind.NUMERIC_READOUT),
        epistemic_humility_fn=lambda: {"bernoulli_acc": float("nan")},
    )
    c09_fail_adp = LiveModelAdapter(
        model_id="c09_bad", architecture_id="Forget", io_contract=IOContract(kind=IOContractKind.NUMERIC_READOUT),
        continual_interference_fn=lambda: {"returning_acc": 0.30, "novel_false_recall_rate": 0.50, "negative_transfer": -0.20},
    )
    c09_err_adp = LiveModelAdapter(
        model_id="c09_err", architecture_id="BadSchema", io_contract=IOContract(kind=IOContractKind.NUMERIC_READOUT),
        continual_interference_fn=lambda: {"returning_acc": float("nan"), "novel_false_recall_rate": 0.0, "negative_transfer": 0.0},
    )
    c10_fail_adp = LiveModelAdapter(
        model_id="c10_bad", architecture_id="SlowDrift", io_contract=IOContract(kind=IOContractKind.NUMERIC_READOUT),
        concept_drift_fn=lambda: {"drift_recovery_gain": 0.02, "post_switch_acc": 0.40, "stable_false_alarm_rate": 0.35},
    )
    c10_err_adp = LiveModelAdapter(
        model_id="c10_err", architecture_id="BadSchema", io_contract=IOContract(kind=IOContractKind.NUMERIC_READOUT),
        concept_drift_fn=lambda: {"stable_false_alarm_rate": float("nan")},
    )

    # Calibration specification per tester ID: (pass_kwargs, fail_kwargs, error_kwargs)
    cal_cases: dict[str, tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = {
        "H01": ({"adapter": clean_adp}, {"adapter": nondet_adp}, {"adapter": bad_io_adp}),
        "D01": ({"dataset": clean_ds}, {"dataset": bad_oracle_ds}, {"dataset": malformed_ds}),
        "D02": ({"dataset": clean_ds}, {"dataset": leaked_ds}, {"dataset": malformed_ds}),
        "D03": ({"dataset": clean_ds}, {"dataset": bad_cf_ds}, {"dataset": malformed_ds}),
        "D04": ({"dataset": clean_ds}, {"dataset": dup_rep_ds}, {"dataset": malformed_ds}),
        "L01": ({"loss_fn": clean_loss}, {"loss_fn": detached_loss}, {"loss_fn": bad_loss}),
        "L02": ({"weighted_loss_fn": clean_w_loss}, {"weighted_loss_fn": canceling_w_loss}, {"weighted_loss_fn": bad_w_loss}),
        "L03": ({"train_step_fn": clean_step}, {"train_step_fn": mismatch_step}, {"train_step_fn": bad_step}),
        "A01": ({"adapter": clean_adp}, {"adapter": leaky_adp}, {"adapter": oom_adp}),
        "A02": ({"adapter": clean_adp}, {"adapter": leaky_adp}, {"adapter": LiveModelAdapter(model_id="bad_fwd", architecture_id="Bad", io_contract=IOContract(IOContractKind.CHOICE_SCORER), module=nn.Linear(2, 2))}),
        "I01": ({"adapter": clean_adp}, {"adapter": mut_adp}, {"adapter": oom_adp if False else LiveModelAdapter(model_id="mut_err", architecture_id="Err", io_contract=IOContract(IOContractKind.CHOICE_SCORER), module=mut_adp.module)}),  # handled below cleanly
        "I02": ({"adapter": clean_adp}, {"adapter": batch_bug_adp}, {"adapter": bad_io_adp}),
        "I03": ({"adapter": clean_byte_adp}, {"adapter": trunc_byte_adp}, {"adapter": bad_io_adp}),
        "A03": ({"adapter": clean_adp}, {"adapter": sham_ablate_adp}, {"adapter": LiveModelAdapter(model_id="bad_ablate", architecture_id="BadAbl", io_contract=IOContract(kind=IOContractKind.CHOICE_SCORER), score_choices_fn=_oracle_choice_fn, ablate_fn=lambda m, c, r: ["BAD" for _ in c])}),
        "A04": ({"adapter": clean_adp}, {"adapter": uncoupled_stop_adp}, {"adapter": oom_adp}),
        "C01": ({"adapter": clean_adp}, {"adapter": random_wrong_adp}, {"adapter": bad_io_adp}),
        "C02": ({"adapter": clean_adp}, {"adapter": random_wrong_adp}, {"adapter": bad_io_adp}),
        "C03": ({"adapter": clean_adp}, {"adapter": random_wrong_adp}, {"adapter": bad_io_adp}),
        "C04": ({"adapter": clean_adp}, {"adapter": random_wrong_adp}, {"adapter": bad_io_adp}),
        "C05": ({"adapter": clean_adp}, {"adapter": stale_cf_adp}, {"adapter": bad_io_adp}),
        "C06": ({"adapter": clean_adp}, {"adapter": random_wrong_adp}, {"adapter": bad_io_adp}),
        "C07": ({"adapter": clean_adp}, {"adapter": format_brittle_adp}, {"adapter": bad_io_adp}),
        "C08": ({"adapter": clean_adp}, {"adapter": c08_fail_adp}, {"adapter": c08_err_adp}),
        "C09": ({"adapter": clean_adp}, {"adapter": c09_fail_adp}, {"adapter": c09_err_adp}),
        "C10": ({"adapter": clean_adp}, {"adapter": c10_fail_adp}, {"adapter": c10_err_adp}),
        "C11": ({"adapter": clean_adp}, {"adapter": random_wrong_adp}, {"adapter": bad_io_adp}),
        "E01": ({"adapter": clean_adp, "limits": {"max_params": 1_000_000}}, {"adapter": clean_adp, "limits": {"max_params": 1}}, {"adapter": oom_adp}),
        "E02": ({"adapter": clean_adp, "limits": {"min_cases_per_sec": 0.1}}, {"adapter": clean_adp, "limits": {"min_cases_per_sec": 1e9}}, {"adapter": bad_io_adp}),
        "G01": ({"arm_reports": [base_arm_ok, cand_arm_ok]}, {"arm_reports": [base_arm_ok, cand_arm_bad]}, {"arm_reports": ["NOT_A_REPORT_1", "NOT_A_REPORT_2"]}),  # type: ignore[list-item]
        "G02": ({"arm_reports": [base_arm_ok, cand_arm_ok]}, {"arm_reports": [base_arm_ok, cand_arm_bad]}, {"arm_reports": ["NOT_A_REPORT_1", "NOT_A_REPORT_2"]}),  # type: ignore[list-item]
        "G03": ({"arm_reports": [base_arm_ok, cand_arm_ok]}, {"arm_reports": [base_arm_ok, cand_arm_bad]}, {"arm_reports": ["NOT_A_REPORT_1", "NOT_A_REPORT_2"]}),  # type: ignore[list-item]
        "G04": ({"sealed_cases": sealed_good}, {"sealed_cases": sealed_incomplete}, {"sealed_cases": sealed_broken}),
    }

    # Special clean error fixtures for I01 and E01 where adapter itself throws inside digest / footprint
    class _BrokenDigestAdapter(LiveModelAdapter):
        def get_parameter_digest(self) -> str | None:
            raise RuntimeError("cuda out of memory during state_dict inspection")
        def parameter_count(self) -> int:
            raise RuntimeError("cuda out of memory during parameter count")

    broken_dig_adp = _BrokenDigestAdapter(model_id="broken_dig", architecture_id="Broken", io_contract=IOContract(IOContractKind.CHOICE_SCORER))
    cal_cases["I01"] = ({"adapter": clean_adp}, {"adapter": mut_adp}, {"adapter": broken_dig_adp})
    cal_cases["E01"] = ({"adapter": clean_adp, "limits": {"max_params": 1_000_000}}, {"adapter": clean_adp, "limits": {"max_params": 1}}, {"adapter": broken_dig_adp})

    # Force mut_adp to have initial_digest != post_digest during I01 by calling forward inside get_parameter_digest once
    class _MutatingDuringI01Adapter(LiveModelAdapter):
        def get_parameter_digest(self) -> str | None:
            self.module(torch.tensor([[1, 2]], dtype=torch.long))
            return super().get_parameter_digest()
    mut_i01 = _MutatingDuringI01Adapter(model_id="mut_i01", architecture_id="Mut", io_contract=IOContract(IOContractKind.CHOICE_SCORER), module=_MutatingModule())
    cal_cases["I01"] = ({"adapter": clean_adp}, {"adapter": mut_i01}, {"adapter": broken_dig_adp})

    # Ensure broken_arm throws cleanly in Stage 2 if G01-G03 inspect it
    failures: list[dict[str, Any]] = []
    details: dict[str, dict[str, Any]] = {}
    for spec, _ in V4_TESTER_SPECS:
        tid = spec.test_id
        kw_pass, kw_fail, kw_err = cal_cases[tid]
        v_pass = run_single_tester(tid, **kw_pass)
        v_fail = run_single_tester(tid, **kw_fail)
        v_err = run_single_tester(tid, **kw_err)
        ok_p = v_pass.status == VerdictStatus.PASS
        ok_f = v_fail.status == VerdictStatus.FAIL and bool((v_fail.root_cause or {}).get("code"))
        ok_e = v_err.status == VerdictStatus.ADAPTER_ERROR and bool((v_err.root_cause or {}).get("code"))
        details[tid] = {
            "pass_status": v_pass.status.value,
            "fail_status": v_fail.status.value,
            "fail_code": (v_fail.root_cause or {}).get("code"),
            "error_status": v_err.status.value,
            "error_code": (v_err.root_cause or {}).get("code"),
            "calibrated": ok_p and ok_f and ok_e,
        }
        if not (ok_p and ok_f and ok_e):
            failures.append({"test_id": tid, **details[tid]})

    # Ensure G02 survives large asymmetric discordant counts (4,096 >= old 1,024 overflow boundary)
    # before expensive training begins; exercises the exact_log_binomial path directly.
    stress_ids = [f"s_{i}" for i in range(4096)]
    stress_base = {
        "model_id": "stress_base",
        "role": "baseline",
        "training_metadata": {"attempted_updates": 100, "successful_updates": 100, "effective_batch_size": 16, "n_seeds": 3},
        "case_outcomes": {k: (i < 2100) for i, k in enumerate(stress_ids)},
        "verdicts": good_c_verdicts,
    }
    stress_cand = {
        "model_id": "stress_cand",
        "role": "candidate",
        "training_metadata": {"attempted_updates": 100, "successful_updates": 100, "effective_batch_size": 16, "n_seeds": 3},
        "case_outcomes": {k: (i >= 2100) for i, k in enumerate(stress_ids)},
        "verdicts": good_c_verdicts,
    }
    g02_stress = run_single_tester("G02", arm_reports=[stress_base, stress_cand])
    stress_comp = (g02_stress.submetrics.get("completed_comparisons") or [{}])[0]
    if (
        g02_stress.status != VerdictStatus.PASS
        or g02_stress.submetrics.get("n_shared_cases") != 4096
        or stress_comp.get("computation_method") != "exact_log_binomial"
    ):
        failures.append(
            {
                "test_id": "G02_STRESS_4096",
                "pass_status": g02_stress.status.value,
                "reason": g02_stress.reason,
                "computation_method": stress_comp.get("computation_method"),
                "calibrated": False,
            }
        )
    else:
        details["G02"]["stress_4096_discordant"] = "PASS"

    # Guard: G02 MUST reject roleless arm lists rather than silently treating index 0 as baseline
    roleless_a = {"model_id": "r_a", "case_outcomes": {"k1": True}, "verdicts": []}
    roleless_b = {"model_id": "r_b", "case_outcomes": {"k1": False}, "verdicts": []}
    g02_roleless = run_single_tester("G02", arm_reports=[roleless_a, roleless_b])
    if g02_roleless.status != VerdictStatus.ADAPTER_ERROR or (g02_roleless.root_cause or {}).get("code") != "MISSING_BASELINE_ROLE":
        failures.append({"test_id": "G02_MISSING_BASELINE_ROLE", "pass_status": g02_roleless.status.value, "calibrated": False})
    else:
        details["G02"]["missing_baseline_role_guard"] = "PASS"

    return {
        "schema": "gauntlet-v4-self-calibration",
        "total_testers": len(V4_TESTER_SPECS),
        "calibrated_count": len(V4_TESTER_SPECS) - sum(1 for f in failures if f["test_id"] in details),
        "passed": len(failures) == 0,
        "failures": failures,
        "details": details,
    }

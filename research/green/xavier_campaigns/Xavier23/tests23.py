"""Comprehensive regression & contract tests for Xavier 23 (TPU v5e-8 offline suite)."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from anra_v5.palantiri import audit_tpu_xla_hygiene, run_tpu_u0000_preflight_gate
from build23 import build_notebook
from eval23 import build_x23_gauntlet_adapter, build_x23_ivil_subject, run_gauntlet_stage2_paired
from exposure import audit as audit_exposure
from exposure import plan as plan_exposure
from gauntlet.ivil.diagnostics import audit_causal_future_mask
from model23 import Xavier23LM, get_x23_spec, weight_digest
from prepare_data23 import (
    TARGETS_PER_WINDOW,
    deduplicate_and_split,
    pack_split_exact_windows,
    prepare_corpus,
    verify_shards_and_manifest,
)
from skills23 import PromptSelector23, run_sandbox_file_tasks
from tokenizer23 import (
    bits_per_byte,
    extend_vocabulary_fork,
    migrate_lm_embeddings_for_fork,
    tokenizer_diagnostics,
    train_shared_tokenizer,
)
from train23 import compute_lm_and_aux_loss, run_x23_job


def test_exposure_contract_valid_and_six_invalid() -> None:
    cfg = plan_exposure(cycles=20)
    h = "a" * 64
    valid = {
        "kind": "measured",
        "jobs": [
            {**{k: j[k] for k in ("id", "size_m", "seed", "recipe", "successful_updates", "real_windows", "real_target_tokens", "skill_episodes", "total_presentations", "shared_prefix_updates")}, "prefix_sha256": h}
            for j in cfg["jobs"]
        ],
    }
    assert audit_exposure(valid, cfg)["ledger_contract_passed"] is True

    # 6 invalid ledgers
    invalids = []
    # 1. Plan mistaken for receipt
    d1 = copy.deepcopy(valid); d1["kind"] = "targets_only"; invalids.append(d1)
    # 2. Missing job
    d2 = copy.deepcopy(valid); d2["jobs"].pop(); invalids.append(d2)
    # 3. 50M below 2.5x target
    d3 = copy.deepcopy(valid); d3["jobs"][0]["real_target_tokens"] -= 1; invalids.append(d3)
    # 4. Inflated tokens > 128 * windows
    d4 = copy.deepcopy(valid); d4["jobs"][0]["real_target_tokens"] = d4["jobs"][0]["real_windows"] * 129; invalids.append(d4)
    # 5. Prefix SHA mismatch between 20M and 50M
    d5 = copy.deepcopy(valid); d5["jobs"][4]["prefix_sha256"] = "b" * 64; invalids.append(d5)
    # 6. Wrong curriculum ratio
    d6 = copy.deepcopy(valid); d6["jobs"][0]["skill_episodes"] += 1; d6["jobs"][0]["total_presentations"] += 1; invalids.append(d6)

    for idx, bad in enumerate(invalids, 1):
        try:
            audit_exposure(bad, cfg)
            raise AssertionError(f"Invalid ledger #{idx} unexpectedly passed!")
        except ValueError:
            pass


def test_tokenizer_roundtrip_diagnostics_and_vocab_fork() -> None:
    texts = [
        "Controlled interventions identify causal effects despite hidden confounders.",
        "Hello Unicode café naïve 中文 हिंदी 12345!",
        "<SYS>task:qa\n<USR>Why does memory decay?\n<AST>Recency decay overwrites stale bindings.",
    ] * 12
    tok = train_shared_tokenizer(texts, vocab_size=384, min_freq=2)
    diag = tokenizer_diagnostics(tok, {"en": texts[:6]})
    assert diag["roundtrip_exact_rate"] == 1.0, diag
    assert bits_per_byte(1.5, 100, 300) > 0.0

    # Separate-fork extension preserves old IDs & migrates AdamW state cleanly
    m = Xavier23LM(get_x23_spec("tiny", "reference", vocab_size=384))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x = torch.tensor([[1, 20, 21, 22, 2]], dtype=torch.long)
    loss = m.forward(x).pow(2).mean()
    loss.backward()
    opt.step()
    old_emb_copy = m.embed.weight.detach().clone()

    ext_tok, diff = extend_vocabulary_fork(tok, ["supercalifragilistic expialidocious"] * 10, extra_merges=16)
    assert diff["old_vocab_size"] == 384
    mig = migrate_lm_embeddings_for_fork(m, opt, ext_tok.vocab_size)
    assert mig["tied_verified"] is True
    assert torch.equal(m.embed.weight[:384], old_emb_copy)
    # If vocab grew, verify optimizer state migrated
    if ext_tok.vocab_size > 384:
        assert mig["migrated_optimizer_state"] is True


def test_data_dedup_packing_and_full_mode_guard() -> None:
    recs = [
        {"source_family": "d", "doc_id": "1", "text": "Unique document alpha with sufficient length for testing packing windows properly."},
        {"source_family": "d", "doc_id": "2", "text": "Unique document alpha with sufficient length for testing packing windows properly."},  # exact dup
        {"source_family": "d", "doc_id": "3", "text": "Another distinct document beta explaining causal graphs and interventional queries in detail."},
    ]
    splits, stats = deduplicate_and_split(recs)
    assert stats["dropped_exact_dup"] == 1
    assert stats["kept_records"] == 2

    with tempfile.TemporaryDirectory() as td:
        m = prepare_corpus(mode="smoke", out_dir=td, vocab_size=384)
        chk = verify_shards_and_manifest(td, require_real_corpus=False)
        assert chk["passed"] is True
        assert m["splits"]["train"]["packed_windows"] > 0
        # Full mode MUST reject synthetic_smoke_only!
        try:
            verify_shards_and_manifest(td, require_real_corpus=True)
            raise AssertionError("full mode accepted synthetic_smoke_only!")
        except ValueError as e:
            assert "MISSING_REAL_CORPUS_SHARDS" in str(e)

    # Confirm pack_split_exact_windows produces EXACTLY 128 valid targets per row
    tok = train_shared_tokenizer([r["text"] for r in recs], vocab_size=384, min_freq=1)
    long_recs = [{"source_family": "d", "doc_id": f"id_{i}", "text": ("word " * 50) + f"unique_{i}"} for i in range(10)]
    arrs, pstats = pack_split_exact_windows(long_recs, tok)
    assert pstats["packed_windows"] > 0
    assert np.all(arrs["loss_mask"].sum(axis=1) == TARGETS_PER_WINDOW)


def test_model_param_matching_causality_sham_and_cache_parity() -> None:
    for sz, tgt in ((20, 20_000_000), (50, 50_000_000)):
        for rec in ("reference", "integrated"):
            m = Xavier23LM(get_x23_spec(sz, rec))
            inv = m.parameter_inventory()
            assert abs(inv["unique_trainable_params"] - tgt) / tgt <= 0.05, f"{sz}M {rec}: {inv}"
            assert inv["tied_embed_lm_head"] is True

    # Document-aware causal mask & multi-chunk SSM zero future leak
    for rec, sham in (("reference", False), ("integrated", False), ("integrated", True)):
        m = Xavier23LM(get_x23_spec("tiny", rec, vocab_size=384), sham_mode=sham)
        m.eval()
        res = audit_causal_future_mask(m, seq_len=64, vocab_size=256, device="cpu", seed=31)
        assert float(res["max_future_leak"]) <= 1e-6, f"{rec} sham={sham} leak={res}"

    # Verify cross-document attention + memory isolation
    m_int = Xavier23LM(get_x23_spec("tiny", "integrated", vocab_size=384))
    m_int.eval()
    x1 = torch.randint(14, 250, (1, 24))
    x2 = x1.clone()
    x2[0, :12] = torch.randint(14, 250, (12,))
    docs = torch.tensor([[1] * 12 + [2] * 12], dtype=torch.long)
    with torch.inference_mode():
        y1 = m_int.forward(x1, doc_ids=docs)
        y2 = m_int.forward(x2, doc_ids=docs)
        doc2_diff = float((y1[0, 12:] - y2[0, 12:]).abs().max().item())
    assert doc2_diff <= 1e-5, f"Cross-document leak detected: {doc2_diff}"

    # Generation cache-on vs cache-off greedy parity
    g_on = m_int.generate([1, 20, 21, 22], max_new_tokens=10, temperature=0.0, use_cache=True, seed=0)
    g_off = m_int.generate([1, 20, 21, 22], max_new_tokens=10, temperature=0.0, use_cache=False, seed=0)
    assert g_on["generated_ids"] == g_off["generated_ids"], (g_on, g_off)

    # Ablation weight restoration
    d0 = weight_digest(m_int)
    m_int.set_ablation("no_evidence")
    _ = m_int.forward(x1, evidence=torch.ones(1, 16))
    m_int.set_ablation(None)
    assert weight_digest(m_int) == d0


def test_strict_tpu_xla_hygiene_and_u0000_gate() -> None:
    runtime_files = [
        str(HERE / fn) for fn in ("tokenizer23.py", "model23.py", "skills23.py", "eval23.py", "train23.py", "launch23.py", "predict23.py")
    ]
    hyg_results = {}
    for fp in runtime_files:
        r = audit_tpu_xla_hygiene(Path(fp), strict=False)
        hyg_results[Path(fp).name] = r
        assert r.get("passed") is True and int(r.get("blocking_count", 0)) == 0, f"TPU hygiene blocking defect in {fp}: {r}"

    def _mk_model():
        return Xavier23LM(get_x23_spec("tiny", "integrated", vocab_size=384))

    def _mk_mb(_i):
        return {
            "input_ids": torch.randint(14, 250, (2, 16)),
            "labels": torch.randint(14, 250, (2, 16)),
            "loss_mask": torch.ones(2, 16),
            "doc_ids": torch.ones(2, 16, dtype=torch.long),
        }

    with tempfile.TemporaryDirectory() as td:
        gate = run_tpu_u0000_preflight_gate(
            model_factory=_mk_model,
            optimizer_factory=lambda m: torch.optim.AdamW(m.parameters(), lr=1e-3),
            microbatch_fn=_mk_mb,
            loss_fn=lambda m, b: compute_lm_and_aux_loss(m, b, is_skill=False),
            source_files=runtime_files,
            mode="sweep_8way",
            out_dir=td,
        )
        assert gate["passed"] is True, gate["blocking_defects"]


def test_interrupt_resume_exact_parity_and_gauntlet_v41() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        data_dir = root / "data"
        prepare_corpus(mode="smoke", out_dir=data_dir, vocab_size=384)
        from tokenizer23 import Xavier23Tokenizer
        tok = Xavier23Tokenizer.load(data_dir / "tokenizer_artifact.json")
        tr = dict(np.load(data_dir / "shard_train.npz"))
        va = dict(np.load(data_dir / "shard_val.npz"))
        te = dict(np.load(data_dir / "shard_test.npz"))

        # Uninterrupted run (4 updates)
        r_ref = run_x23_job(
            job_id="x23-ref", size_m="tiny", seed=2003, recipe="integrated", cycles=1,
            out_dir=root / "ref", tok=tok, train_shard=tr, val_shard=va, test_shard=te,
            source_commit="test", mode="smoke", effective_batch=4, microbatch_size=2,
            eval_n_per_family=1, eval_max_windows=1, run_gauntlet_checks=True,
        )
        assert r_ref["stage0"]["preflight_passed"] is True
        assert r_ref["stage0"]["has_adapter_error"] is False
        assert r_ref["stage1"]["has_adapter_error"] is False

        # Interrupted at step 2 -> resumed to step 5
        env = dict(os.environ)
        env["X23_INTERRUPT_STEP"] = "2"
        code = (
            "import sys; sys.path.insert(0, r'" + str(HERE) + "'); sys.path.insert(0, r'" + str(REPO_ROOT) + "');"
            "from pathlib import Path; import numpy as np;"
            "from tokenizer23 import Xavier23Tokenizer; from train23 import run_x23_job;"
            f"d=Path(r'{data_dir}'); tok=Xavier23Tokenizer.load(d/'tokenizer_artifact.json');"
            "tr=dict(np.load(d/'shard_train.npz')); va=dict(np.load(d/'shard_val.npz')); te=dict(np.load(d/'shard_test.npz'));"
            f"run_x23_job(job_id='x23-ref', size_m='tiny', seed=2003, recipe='integrated', cycles=1, out_dir=Path(r'{root / 'res'}'), tok=tok, train_shard=tr, val_shard=va, test_shard=te, source_commit='test', mode='smoke', effective_batch=4, microbatch_size=2, eval_n_per_family=1, eval_max_windows=1, run_gauntlet_checks=False)"
        )
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        assert proc.returncode == 75, f"expected exit 75, got {proc.returncode}: {proc.stderr}"

        r_res = run_x23_job(
            job_id="x23-ref", size_m="tiny", seed=2003, recipe="integrated", cycles=1,
            out_dir=root / "res", tok=tok, train_shard=tr, val_shard=va, test_shard=te,
            source_commit="test", mode="smoke", effective_batch=4, microbatch_size=2,
            eval_n_per_family=1, eval_max_windows=1, run_gauntlet_checks=False,
        )
        assert r_res["final_weight_sha256"] == r_ref["final_weight_sha256"], "Interrupt-resume weight mismatch!"
        assert r_res["prefix_sha256"] == r_ref["prefix_sha256"], "Interrupt-resume prefix SHA mismatch!"

        # Explicit Stage 2 check with zero MISSING_BASELINE_ROLE
        s2 = run_gauntlet_stage2_paired(
            [
                {"model_id": "x23-ref", "device": "cpu", "case_outcomes": r_ref["case_outcomes"], "training_metadata": r_ref["training_metadata"]},
                {"model_id": "x23-cand", "device": "cpu", "case_outcomes": r_ref["case_outcomes"], "training_metadata": r_ref["training_metadata"]},
            ],
            baseline_model_id="x23-ref",
            out_dir=root / "s2",
        )
        assert s2.get("has_adapter_error", False) is False, s2.get("adapter_errors")

        # Verify IVIL 3.1 hook schema
        m_chk = Xavier23LM(get_x23_spec("tiny", "integrated", vocab_size=384))
        subj = build_x23_ivil_subject(m_chk, tok, subject_id="chk", source_commit="test")
        from anra_v5.palantiri import GauntletBridge
        hc = GauntletBridge.validate_ivil_subject_hooks(subj)
        assert hc["passed"] is True, hc
        _ = build_x23_gauntlet_adapter


def test_sandbox_files_selector_and_notebook_size() -> None:
    sb = run_sandbox_file_tasks(n_tasks=8, seed=23001)
    assert sb["pass_rate"] == 1.0
    sel = PromptSelector23()
    sel.fit({"x22_logic": [(0, 0.2), (2, 0.9)]})
    assert sel.select("x22_logic", mode="learned") == 2

    with tempfile.TemporaryDirectory() as td:
        info = build_notebook(source_commit="test", out_path=Path(td) / "X23.ipynb")
        assert info["bytes"] < 900_000, info


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))

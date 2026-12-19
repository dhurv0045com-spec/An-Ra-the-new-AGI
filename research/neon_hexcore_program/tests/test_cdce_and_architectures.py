"""Test all 5 complete architectures, parameter receipts, FP16 shields, and causal interventions."""
from __future__ import annotations

import pytest
import torch

from research.neon_hexcore_program.architectures.models import (
    SCALE_SPECS,
    HitchhikerHexcoreDecomposedModel,
    build_architecture,
    parameter_receipt,
)
from research.neon_hexcore_program.benchmarks.identifiable_worlds import (
    collate_execution_batch,
    sample_execution_dataset,
)
from research.neon_hexcore_program.core import contextual_compiler, geometries, parallel_scan
from research.neon_hexcore_program.architectures import models as arch_models
from research.neon_hexcore_program.observatory import run_frozen_causal_suite, run_preflight_shields


ALL_ARCH_NAMES = (
    "baseline_rope",
    "pointer_rope",
    "qios_v2",
    "neon_cdce",
    "graft_parent",
    "graft_cdce",
    "graft_dense",
    "graft_sham",
    "hitchhiker_hexcore",
)


def test_preflight_shields_and_fp16_ast_pass_all_architectures() -> None:
    fams = sample_execution_dataset("train", families=("automata",), depths=(1, 2), worlds_per_cell=1)
    x, y, _ = collate_execution_batch(fams[0]["views"], torch.device("cpu"))
    models = {name: build_architecture(name, scale="micro") for name in ALL_ARCH_NAMES}
    report = run_preflight_shields(
        models,
        x,
        y,
        source_modules=(parallel_scan, geometries, contextual_compiler, arch_models),
    )
    assert report["passed"], f"Preflight failed: {report}"


def test_non_diluted_router_and_causal_interventions_affect_logits() -> None:
    fams = sample_execution_dataset("train", families=("automata",), depths=(2,), worlds_per_cell=1)
    x, y, l = collate_execution_batch(fams[0]["views"], torch.device("cpu"))
    for name in ("qios_v2", "neon_cdce", "graft_cdce"):
        m = build_architecture(name, scale="micro")
        rep = run_frozen_causal_suite(m, x, y, lengths=l)
        if "disable_state_transport" in rep["interventions"]:
            assert rep["interventions"]["disable_state_transport"]["max_logit_delta"] > 1e-4
        if "disable_donor" in rep["interventions"]:
            assert rep["interventions"]["disable_donor"]["max_logit_delta"] > 1e-4


def test_scale_receipts_monotonic_s3_s9_s20() -> None:
    counts = {s: parameter_receipt(build_architecture("neon_cdce", scale=s))["total_params"] for s in SCALE_SPECS}
    assert 2_000_000 <= counts["S3"] <= 5_000_000
    assert 7_000_000 <= counts["S9"] <= 13_000_000
    assert 16_000_000 <= counts["S20"] <= 26_000_000


def test_hitchhiker_cosine_toggle_runs_cleanly() -> None:
    fams = sample_execution_dataset("train", families=("pointer_graph",), depths=(2,), worlds_per_cell=1)
    x, _, l = collate_execution_batch(fams[0]["views"], torch.device("cpu"))
    m = HitchhikerHexcoreDecomposedModel(scale="micro", use_cosine=True)
    _ = m(x, lengths=l)
    sc_cos = m._last_edge_scores.masked_fill(torch.isinf(m._last_edge_scores), 0.0)
    m.set_cosine_mode(False)
    _ = m(x, lengths=l)
    sc_dot = m._last_edge_scores.masked_fill(torch.isinf(m._last_edge_scores), 0.0)
    assert float((sc_cos - sc_dot).abs().max().item()) > 1e-2


def test_frozen_causal_suite_restores_all_switches_and_isolates_fibers() -> None:
    fams = sample_execution_dataset("train", families=("automata",), depths=(2,), worlds_per_cell=1)
    x, y, l = collate_execution_batch(fams[0]["views"], torch.device("cpu"))
    m = build_architecture("graft_cdce", scale="micro")
    # Run one tiny gradient step so weights leave zero-symmetric init
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    opt.zero_grad()
    torch.nn.functional.nll_loss(m(x, lengths=l)["logits"], y).backward()
    opt.step()

    m.eval()
    with torch.no_grad():
        pre_logits = m(x, lengths=l)["logits"].clone()

    rep = run_frozen_causal_suite(m, x, y, lengths=l)
    assert m.disable_donor is False
    assert m.donor.disable_donor is False
    assert m.donor.cdce.disable_state_transport is False
    assert m.donor.cdce.disable_discrete_fiber is False
    assert m.donor.cdce.disable_polar_fiber is False

    with torch.no_grad():
        post_logits = m(x, lengths=l)["logits"]
    assert float((pre_logits - post_logits).abs().max().item()) < 1e-6

    iv = rep["interventions"]
    assert iv["disable_discrete_fiber"]["kl_div"] != iv["disable_donor"]["kl_div"]
    assert iv["disable_polar_fiber"]["kl_div"] != iv["disable_donor"]["kl_div"]

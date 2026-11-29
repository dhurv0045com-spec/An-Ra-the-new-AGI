from __future__ import annotations

import pytest
import torch

from anra_v5.elendril.representation import UTF8
from experiments.avendi_y4.models import AvendiY4ByteModel, get_y4_byte_spec
from experiments.avendi_y6.models import (
    AvendiY6HaltingExecutor,
    AvendiY6MemoryBank,
    AvendiY6SyntaxReader,
    decode_bytes_safe,
    u0000_smoke_all_y6_models,
)
from experiments.avendi_y6.tasks import build_executor_episodes, build_reader_items
from experiments.avendi_y6.unified import (
    AvendiY6UnifiedAgent,
    evaluate_executor_batched,
    evaluate_monolithic_unified_batched,
    evaluate_reader_batched,
    evaluate_unified_agent_batched,
)


def test_u0000_amp_and_0xb5_shield_all_y6_architectures() -> None:
    res = u0000_smoke_all_y6_models("cpu")
    assert res["passed"] is True
    assert res["byte_0xb5_shield"]["passed"] is True
    expected_keys = {
        "Y6_SyntaxReader",
        "Y6_Exec_categorical",
        "Y6_Exec_continuous",
        "Y6_Exec_dense",
        "Mono_S3",
        "Mono_S20",
        "Y6_Unified_Cat",
    }
    assert expected_keys <= set(res["architectures"])
    assert all(v["amp_ok"] for v in res["architectures"].values())
    a0_ids = list(UTF8.encode_bytes(b"A0")) if hasattr(UTF8, "encode_bytes") else [int(x) for x in UTF8.frame("", "A0").ids if x >= 4][:2]
    assert decode_bytes_safe([4 + 0xB5, 4 + 0xFF, *a0_ids]) == "\ufffd\ufffdA0"


def test_memory_bank_write_overwrite_forget_and_freeze() -> None:
    bank = AvendiY6MemoryBank(slots=16)
    dev = torch.device("cpu")
    st = bank.blank_state(2, dev)
    st = bank.write_facts(st, [[("A0", "B1")], [("C0", "D1")]])
    assert int(st["valid"][0].sum().item()) == 1
    assert int(st["valid"][1].sum().item()) == 1

    # Overwrite A0 in batch 0 -> still 1 valid slot, value updated to E5
    st = bank.write_facts(st, [[("A0", "E5")], []])
    assert int(st["valid"][0].sum().item()) == 1
    # Forget C0 in batch 1 -> 0 valid slots
    st = bank.forget_keys(st, [[], ["C0"]])
    assert int(st["valid"][1].sum().item()) == 0

    # Frozen writer must not mutate state
    bank.freeze_writer = True
    st_after = bank.write_facts(st, [[], [("C1", "D2")]])
    assert int(st_after["valid"][1].sum().item()) == 0


def test_causal_ablation_hooks_and_batched_serial_parity() -> None:
    reader_items = build_reader_items(7, 2, "procedural", "confirm")
    rm = AvendiY6SyntaxReader(seed=7, cpu_canary=True)
    r_eval = evaluate_reader_batched(rm, reader_items, batch_size=8, verify_serial_n=8)
    assert r_eval["denominator"] == len(reader_items)
    assert r_eval["families"] == 2

    eps = build_executor_episodes(7, 3, "confirm")
    em = AvendiY6HaltingExecutor("categorical", width=32, seed=7)
    x_eval = evaluate_executor_batched(em, eps, batch_size=8, verify_serial_n=8)
    assert x_eval["denominator"] == len(eps)
    assert set(x_eval["ablations"]) == {"erase_memory", "shuffle_memory", "disable_halt", "disable_voi"}

    ua = AvendiY6UnifiedAgent("categorical", seed=7, cpu_canary=True)
    u_eval = evaluate_unified_agent_batched(ua, eps, batch_size=8, verify_serial_n=8)
    assert u_eval["denominator"] == len(eps)
    assert set(u_eval["ablations"]) == {"erase_memory", "shuffle_memory", "disable_halt", "disable_voi"}

    mono = AvendiY4ByteModel(get_y4_byte_spec("S3", cpu_canary=True), seed=7, use_aux=False)
    m_eval = evaluate_monolithic_unified_batched(mono, eps[:8], batch_size=4, verify_serial_n=4)
    assert m_eval["denominator"] == 8

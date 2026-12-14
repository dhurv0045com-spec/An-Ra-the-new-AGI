import json

import torch
from torch import nn

from experiments.v92 import history


class _FixedCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.calls = 0

    def forward(self, tokens, pos, mask):
        del pos, mask
        logits = torch.zeros((*tokens.shape, 260), device=tokens.device)
        # Emit bytes "OK" and EOS, regardless of the current prefix.
        token = (ord("O") + 4, ord("K") + 4, 2)[min(self.calls, 2)]
        self.calls += 1
        ends = (tokens != 0).sum(-1) - 1
        logits[torch.arange(tokens.shape[0]), ends, token] = 1
        return logits


class _FakeUtility(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = _FixedCore()


class _FakeAdapter:
    def __init__(self):
        self.model = _FakeUtility()

    def get_torch_module(self):
        return self.model


def test_decoder_matches_original_core_greedy_token_behavior():
    adapter = _FakeAdapter()
    prompts = ["a", "a longer prompt"]
    actual = history.V91LanguageAdapter(adapter).generate_token_ids(
        prompts, batch_size=2, max_new_tokens=12
    )

    # Original V9 evaluation.composition loop: same BOS/prompt/ANSWER input, argmax and EOS handling.
    from anra_v5.elendril.representation import UTF8, SpecialToken
    from v5_model.core import packed_layout

    ids = [
        [UTF8.bos_id, *UTF8.encode(p), UTF8.special(SpecialToken.ANSWER)]
        for p in prompts
    ]
    starts = list(map(len, ids))
    model = adapter.model
    model.core.calls = 0
    for _ in range(12):
        tokens = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(t) for t in ids], batch_first=True
        )
        pos, mask = packed_layout(torch.zeros_like(tokens), torch_module=torch)
        logits = model.core(tokens, pos, mask)
        ends = torch.tensor([len(t) - 1 for t in ids])
        choices = logits[torch.arange(len(ids)), ends].argmax(-1).tolist()
        for row, value in zip(ids, choices, strict=True):
            if row[-1] != UTF8.eos_id:
                row.append(value)
        if all(row[-1] == UTF8.eos_id for row in ids):
            break
    expected = [row[start:] for row, start in zip(ids, starts, strict=True)]
    assert actual == expected == [[ord("O") + 4, ord("K") + 4, UTF8.eos_id]] * 2
    assert history.V91LanguageAdapter.decode_token_ids(actual) == ["OK", "OK"]


def test_select_requires_matched_verified_seed_223_pair():
    records = [
        {
            "generation": "V9.1",
            "inference_compatible": True,
            "seed": 223,
            "treatment": f"core:{mode}",
            "artifact_sha256": mode,
            "checkpoint_id": mode,
        }
        for mode in ("numeric", "value")
    ]
    assert [r["checkpoint_id"] for r in history._select(records)] == [
        "numeric",
        "value",
    ]


def test_select_balances_all_five_core_seed_pairs():
    records = [
        {
            "generation": "V9.1",
            "inference_compatible": True,
            "seed": seed,
            "treatment": f"core:{mode}",
            "artifact_sha256": f"{seed}-{mode}",
            "checkpoint_id": f"{seed}-{mode}",
        }
        for seed in history.SEEDS
        for mode in ("numeric", "value")
    ]
    selected = history._select(records, limit=10)
    assert len(selected) == 10
    assert [(x["seed"], x["treatment"]) for x in selected] == [
        (seed, f"core:{mode}")
        for seed in history.SEEDS
        for mode in ("numeric", "value")
    ]


def test_screen_writes_atomic_evidence_and_resumes(tmp_path, monkeypatch):
    archive = tmp_path / "archive.zip"
    archive.write_bytes(b"fixture")
    out = tmp_path / "out"
    rows = [
        {
            "generation": "V9.1",
            "inference_compatible": True,
            "seed": 223,
            "treatment": f"core:{mode}",
            "parameter_sha256": mode,
            "artifact_sha256": mode,
            "checkpoint_id": mode,
        }
        for mode in ("numeric", "value")
    ]
    monkeypatch.setattr(
        history, "_selected_archive_records", lambda *a, **k: (rows, "archive-digest")
    )

    class Adapter:
        mode = "numeric"
        scale = "S20"
        seed = 223
        parameter_sha256 = "numeric"
        parameter_count = 1

        def __init__(self, record):
            self.mode = record["treatment"].split(":")[-1]
            self.parameter_sha256 = record["parameter_sha256"]

        def get_torch_module(self):
            return nn.Linear(1, 1)

    monkeypatch.setattr(history, "V91UtilityCheckpointAdapter", Adapter)
    monkeypatch.setattr(
        history,
        "_native_decision",
        lambda a: {"digest": "panel", "scores": {"accuracy": 0.5}},
    )
    monkeypatch.setattr(
        history,
        "_composition",
        lambda a: {"panel_sha256": "comp", "exact_match": 0.25, "correct": 1},
    )
    first = history.screen(archive, out, limit=2)
    assert first["paired_modes"] == ["numeric", "value"]
    assert first["n_checkpoints"] == 2 and first["training_performed"] is False
    calls = []
    monkeypatch.setattr(history, "_native_decision", lambda a: calls.append("decision"))
    second = history.screen(archive, out, limit=2)
    assert second["selected_checkpoints"] == first["selected_checkpoints"]
    assert calls == []
    for path in (out / "checkpoints").glob("*.json"):
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert (
            doc["weights_mutated"] is False
            and doc["strict_state_dict_verified"] is True
        )


def test_json_safe_rejects_nonfinite():
    try:
        history._json_safe({"x": float("nan")})
    except ValueError:
        pass
    else:
        raise AssertionError("NaN must not enter JSON evidence")

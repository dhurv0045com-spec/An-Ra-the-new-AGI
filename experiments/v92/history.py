"""Resumable frozen V9.1 decision and language-composition screen for Gauntlet."""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from hashlib import sha256
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import torch

from anra_v5.elendril.representation import UTF8, SpecialToken
from experiments.x9.data import build_x9_eval_panels, public_oracle_solve
from gauntlet.contracts import canonical_sha256
from gauntlet.v3.adapters import V91UtilityCheckpointAdapter
from gauntlet.v3.benchmarks import (
    build_v3_fresh_decision_panel,
    score_decision_predictions,
)
from v5_model.core import packed_layout

SEEDS = (223, 251, 277, 307, 347)
SCHEMA = "v92-v91-history-evidence-v1"


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _json_safe(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return _json_safe(value.detach().cpu().tolist())
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(x) for x in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        if isinstance(value, float) and not torch.isfinite(torch.tensor(value)).item():
            raise ValueError("Non-finite evidence")
        return value
    raise TypeError(f"Not JSON-safe: {type(value).__name__}")


def _hash_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _selected_archive_records(
    archive: Path, limit: int
) -> tuple[list[dict[str, Any]], str]:
    """Read index/receipts and hash only selected checkpoint members from a FULL V9.1 ZIP."""
    from experiments.v91.plan import PROTOCOL

    with ZipFile(archive) as zf:
        names = set(zf.namelist())
        index = json.loads(zf.read("INDEX.json"))
        if index.get("tiny") is not False or index.get("status") not in (
            "COMPLETE",
            "PARTIAL",
        ):
            raise ValueError("Expected a verified full, non-tiny V9.1 archive")
        if index.get("protocol") != PROTOCOL:
            raise ValueError("V9.1 archive protocol mismatch")
        roster = []
        for seed in SEEDS:
            for mode in ("numeric", "value"):
                job_id = f"core-{mode}-{seed}"
                member = f"nominees/{job_id}.pt"
                receipt_member = f"receipts/{job_id}.json"
                if (
                    job_id not in index.get("completed", [])
                    or member not in names
                    or receipt_member not in names
                ):
                    continue
                receipt = json.loads(zf.read(receipt_member))
                expected = str(receipt.get("weights", ""))
                if len(expected) != 64 or receipt.get("nominee") != expected:
                    raise ValueError(f"Missing nominee custody record for {job_id}")
                h = sha256()
                with zf.open(member) as stream:
                    for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                        h.update(block)
                if h.hexdigest() != expected:
                    raise ValueError(
                        f"Checkpoint member hash differs from receipt for {job_id}"
                    )
                spec = dict(receipt.get("spec") or {})
                job = dict(spec.get("job") or {})
                if (
                    job.get("block") != "core"
                    or job.get("mode") != mode
                    or int(job.get("seed", -1)) != seed
                ):
                    raise ValueError(f"Receipt identity mismatch for {job_id}")
                roster.append(
                    {
                        "checkpoint_id": job_id,
                        "archive_or_root": str(archive),
                        "member_path": member,
                        "generation": "V9.1",
                        "architecture_id": "X9-Metacog+Utility",
                        "treatment": f"core:{mode}",
                        "scale": str(spec.get("scale", "S20")),
                        "seed": seed,
                        "updates": int(spec.get("updates", 0)),
                        "source_commit": spec.get("source"),
                        "protocol_sha256": spec.get("protocol"),
                        "artifact_sha256": expected,
                        "parameter_sha256": None,
                        "receipt_parameter_sha256": receipt.get("params_sha256"),
                        "parameter_count": receipt.get("parameters"),
                        "inference_compatible": True,
                        "raw_spec": spec,
                    }
                )
        chosen = _select(roster, limit)
    return chosen, _hash_file(archive)


class V91LanguageAdapter:
    """Add V9.1's original core-only greedy byte decoder to the verified decision adapter."""

    def __init__(self, adapter: V91UtilityCheckpointAdapter):
        self.adapter = adapter
        self.module = adapter.get_torch_module()

    @torch.inference_mode()
    def generate_token_ids(
        self, prompts: Sequence[str], *, batch_size: int = 8, max_new_tokens: int = 12
    ) -> list[list[int]]:
        if batch_size < 1 or max_new_tokens < 1:
            raise ValueError("batch_size and max_new_tokens must be positive")
        model = self.module
        was_training = model.training
        model.eval()
        output: list[list[int]] = []
        device = next(model.parameters()).device
        try:
            for start in range(0, len(prompts), batch_size):
                group = prompts[start : start + batch_size]
                ids = [
                    [UTF8.bos_id, *UTF8.encode(p), UTF8.special(SpecialToken.ANSWER)]
                    for p in group
                ]
                starts = [len(row) for row in ids]
                for _ in range(max_new_tokens):
                    tokens = torch.nn.utils.rnn.pad_sequence(
                        [torch.tensor(row, dtype=torch.long) for row in ids],
                        batch_first=True,
                        padding_value=UTF8.pad_id,
                    ).to(device)
                    pos, mask = packed_layout(
                        torch.zeros_like(tokens), torch_module=torch
                    )
                    logits = model.core(tokens, pos, mask)
                    ends = torch.tensor([len(row) - 1 for row in ids], device=device)
                    next_ids = (
                        logits[torch.arange(len(ids), device=device), ends]
                        .argmax(-1)
                        .tolist()
                    )
                    for row, token in zip(ids, next_ids, strict=True):
                        if row[-1] != UTF8.eos_id:
                            row.append(int(token))
                    if all(row[-1] == UTF8.eos_id for row in ids):
                        break
                output.extend(
                    [row[first:] for row, first in zip(ids, starts, strict=True)]
                )
        finally:
            model.train(was_training)
        return output

    @staticmethod
    def decode_token_ids(rows: Sequence[Sequence[int]]) -> list[str]:
        texts = []
        for row in rows:
            content = []
            for token in row:
                if token == UTF8.eos_id:
                    break
                if token in (UTF8.pad_id, UTF8.bos_id) or token < 4:
                    continue
                content.append(int(token))
            try:
                texts.append(UTF8.decode(content))
            except (ValueError, UnicodeError):
                texts.append(
                    bytes(max(0, min(255, x - 4)) for x in content).decode(
                        "utf-8", errors="replace"
                    )
                )
        return texts

    def generate_text_batch(
        self, prompts: Sequence[str], *, max_new_bytes: int = 12
    ) -> list[str]:
        return self.decode_token_ids(
            self.generate_token_ids(prompts, max_new_tokens=max_new_bytes)
        )


def _native_decision(adapter: V91UtilityCheckpointAdapter) -> dict[str, Any]:
    panel = build_v3_fresh_decision_panel()
    model = adapter.get_torch_module()
    was_training = model.training
    model.eval()
    try:

        def predict(rows: Sequence[Mapping[str, Any]]) -> list[str]:
            return [
                action
                for batch in (rows[i : i + 16] for i in range(0, len(rows), 16))
                for action in adapter.predict_decision_batch(
                    [str(x["prompt"]) for x in batch], batch_size=16
                )["actions"]
            ]

        acts = predict(panel["cases"])
        views = predict(panel["format_cases"])
    finally:
        model.train(was_training)
    scores = score_decision_predictions(
        panel["cases"],
        acts,
        format_cases=panel["format_cases"],
        format_predictions=views,
    )
    return {
        "panel_id": panel["panel_id"],
        "benchmark_version": panel["benchmark_version"],
        "digest": panel["digest"],
        "n_cases": len(panel["cases"]),
        "n_format_cases": len(panel["format_cases"]),
        "scores": scores,
        "actions": {c["case_id"]: a for c, a in zip(panel["cases"], acts, strict=True)},
        "format_actions": views,
    }


def _composition(adapter: V91UtilityCheckpointAdapter) -> dict[str, Any]:
    rows = build_x9_eval_panels(per_panel=64, seed=58317)["dev_comp"]
    prompts = [r["prompt"] for r in rows]
    generator = V91LanguageAdapter(adapter)
    token_rows = generator.generate_token_ids(prompts, batch_size=8, max_new_tokens=12)
    if len(token_rows) != len(rows):
        raise ValueError("Composition decoder returned incomplete output")
    hits = []
    for row, prediction in zip(rows, token_rows, strict=True):
        answer = public_oracle_solve(row["prompt"])
        if not answer or answer != row["target"]:
            raise ValueError("Composition oracle disagrees with public panel target")
        hits.append(prediction == [*UTF8.encode(answer), UTF8.eos_id])
    return {
        "panel_id": "x9-dev_comp-seed-58317",
        "panel_sha256": canonical_sha256(rows),
        "n_cases": len(rows),
        "exact_match": sum(hits) / len(hits),
        "correct": sum(hits),
        "generated_token_ids": token_rows,
        "generated_text": generator.decode_token_ids(token_rows),
        "targets": [r["target"] for r in rows],
        "decoder": {
            "algorithm": "V9.1 original core-only greedy byte decoder",
            "max_new_bytes": 12,
            "batch_size": 8,
        },
    }


def _select(
    records: Sequence[Mapping[str, Any]], limit: int = 2
) -> list[dict[str, Any]]:
    if limit < 2 or limit % 2 or limit > 10:
        raise ValueError("limit must be even from 2 to 10")
    pairs: dict[int, dict[str, dict[str, Any]]] = {}
    for row in records:
        if row.get("generation") != "V9.1" or not row.get("inference_compatible"):
            continue
        trt = str(row.get("treatment", ""))
        seed = row.get("seed")
        mode = trt.rsplit(":", 1)[-1]
        if (
            trt.startswith("core:")
            and seed in SEEDS
            and mode in ("numeric", "value")
            and row.get("artifact_sha256")
        ):
            pairs.setdefault(int(seed), {}).setdefault(mode, dict(row))
    complete = [
        seed for seed in SEEDS if set(pairs.get(seed, {})) == {"numeric", "value"}
    ]
    wanted = min(len(SEEDS), limit // 2)
    if len(complete) < wanted:
        raise ValueError(
            f"Need {wanted} matched core Numeric/Value seed pairs; found {complete}"
        )
    return [
        pairs[seed][mode] for seed in complete[:wanted] for mode in ("numeric", "value")
    ]


def screen(archive: Path, output: Path, limit: int = 2) -> dict[str, Any]:
    """Screen up to ``limit`` checkpoints from the seed-223 Numeric/Value pair; persist resumable evidence."""
    archive, output = Path(archive), Path(output)
    if limit < 2 or limit % 2 or limit > 10:
        raise ValueError("limit must be even from 2 to 10")
    started = time.perf_counter()
    # Keep balanced pairs. The default limit of 2 evaluates seed 223 only; limit=10 spans all five core seeds.
    selected, archive_digest = _selected_archive_records(archive, limit)
    done: list[dict[str, Any]] = []
    for record in selected:
        out_path = output / "checkpoints" / f"{record['checkpoint_id']}.json"
        existing = None
        if out_path.exists():
            try:
                existing = json.loads(out_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                existing = None
        if (
            existing
            and existing.get("schema") == SCHEMA
            and existing.get("archive_sha256") == archive_digest
            and existing.get("artifact_sha256") == record["artifact_sha256"]
            and existing.get("receipt_parameter_sha256")
            == record.get("receipt_parameter_sha256")
            and (
                existing.get("parameter_sha256") == record["parameter_sha256"]
                if record["parameter_sha256"]
                else len(str(existing.get("parameter_sha256"))) == 64
            )
            and existing.get("checksum")
            == canonical_sha256({k: v for k, v in existing.items() if k != "checksum"})
        ):
            done.append(existing)
            continue
        adapter = V91UtilityCheckpointAdapter(record)
        if (
            record.get("parameter_sha256")
            and adapter.parameter_sha256 != record["parameter_sha256"]
        ):
            raise ValueError(
                "Hydrated checkpoint parameter digest differs from verified inventory"
            )
        native = _native_decision(adapter)
        composition = _composition(adapter)
        evidence = {
            "schema": SCHEMA,
            "checkpoint_id": record["checkpoint_id"],
            "generation": record["generation"],
            "treatment": record["treatment"],
            "mode": adapter.mode,
            "scale": adapter.scale,
            "seed": adapter.seed,
            "updates": record.get("updates"),
            "archive": str(archive),
            "archive_sha256": archive_digest,
            "artifact_sha256": record["artifact_sha256"],
            "receipt_parameter_sha256": record.get("receipt_parameter_sha256"),
            "parameter_sha256": adapter.parameter_sha256,
            "parameter_count": adapter.parameter_count,
            "strict_state_dict_verified": True,
            "weights_mutated": False,
            "decision_panel": native,
            "composition": composition,
        }
        evidence = _json_safe(evidence)
        evidence["checksum"] = canonical_sha256(evidence)
        _atomic_json(out_path, evidence)
        done.append(evidence)
    summary = {
        "schema": SCHEMA,
        "archive": str(archive),
        "archive_sha256": archive_digest,
        "selected_checkpoints": [x["checkpoint_id"] for x in done],
        "n_checkpoints": len(done),
        "paired_modes": sorted({x["mode"] for x in done}),
        "results": [
            {
                "checkpoint_id": x["checkpoint_id"],
                "mode": x["mode"],
                "seed": x["seed"],
                "decision_panel_digest": x["decision_panel"]["digest"],
                "decision_scores": x["decision_panel"]["scores"],
                "composition_panel_sha256": x["composition"]["panel_sha256"],
                "composition_exact_match": x["composition"]["exact_match"],
                "composition_correct": x["composition"]["correct"],
                "parameter_sha256": x["parameter_sha256"],
                "evidence_path": str(
                    output / "checkpoints" / f"{x['checkpoint_id']}.json"
                ),
            }
            for x in done
        ],
        "elapsed_seconds": time.perf_counter() - started,
        "training_performed": False,
    }
    _atomic_json(output / "SUMMARY.json", _json_safe(summary))
    return _json_safe(summary)

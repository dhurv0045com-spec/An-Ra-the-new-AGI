"""Complete-cohort sealed confirmation without single-winner tie-break & full checkpoint provenance."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from anra_v5.palantiri import (
    ConfirmLock,
    bootstrap_paired_families,
    dump_json_safe,
    exact_mcnemar_test,
    holm_bonferroni_adjust,
    write_json_safe,
)
from experiments.avendi_y8.scale import _episode_batch, _score
from . import scaling


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_public_family_panel(rows: list[dict[str, Any]], expected_families: int) -> dict[str, bool]:
    """Independently recompute graph walks from public edges/queries and score complete families."""
    groups: dict[Any, dict[Any, bool]] = {}
    for row in rows:
        g: dict[str, str] = {}
        for a, b in row["live_rows"]:
            if a in g and g[a] != b:
                raise ValueError("ambiguous functional graph")
            g[a] = b
        cur = row["query"]
        for _ in range(int(row["depth"])):
            cur = g[cur]
        if cur != row["gold"]:
            raise ValueError(f"oracle walk disagrees with gold: {cur} != {row['gold']}")
        fam = groups.setdefault(row["family_id"], {})
        if row["case_id"] in fam:
            raise ValueError(f"duplicate case_id {row['case_id']} in family {row['family_id']}")
        fam[row["case_id"]] = (cur == row["prediction"])
    if len(groups) != expected_families or any(len(g) != 8 for g in groups.values()):
        raise ValueError(f"incomplete family coverage: {len(groups)} vs {expected_families}")
    return {str(k): all(v.values()) for k, v in groups.items()}


def score_completed(
    rows: Mapping[str, Mapping[str, Any]],
    completed_receipts: Mapping[str, Any],
    *,
    source_commit: str,
    protocol_sha256: str,
    root: Path,
    device: str = "cpu",
    canary: bool = False,
) -> dict[str, Any]:
    """Run independent sealed confirmation across ALL S1 arms (no tie-break discard)."""
    required_ids = sorted(rows.keys())
    completed_ids = sorted(completed_receipts.keys())
    if set(required_ids) - set(completed_ids):
        pending = sorted(set(required_ids) - set(completed_ids))
        raise RuntimeError(f"Confirmation blocked: incomplete cohort ({len(pending)} pending jobs)")

    # Evaluate ALL S1 arms (every factorial cell, compact ref, expansion, & cross-arch arm)
    s1_jobs = sorted(k for k, v in rows.items() if v.get("worker") == "scaling")
    ckpt_digests: dict[str, str] = {}
    for jid in s1_jobs:
        ckpt = root / "jobs" / jid / f"{jid}.pt"
        if not ckpt.is_file():
            raise FileNotFoundError(f"missing checkpoint for sealed confirmation: {ckpt}")
        ckpt_digests[jid] = _sha256(ckpt)

    lock = ConfirmLock(root / "confirm.lock.json")
    lock.seal(
        required_ids,
        protocol_sha256=protocol_sha256,
        source_commit=source_commit,
        metadata={"s1_evaluated_jobs": s1_jobs, "checkpoints": ckpt_digests, "no_tie_break": True},
    )

    conf_dir = root / "confirmation"
    conf_dir.mkdir(parents=True, exist_ok=True)
    n_fams = 8 if canary else 128
    dev = torch.device(device)

    paired: dict[str, dict[str, Any]] = {"confirm": {}, "transfer": {}}
    evidence_lines: list[str] = []

    for jid in s1_jobs:
        cfg = rows[jid]
        arm = str(cfg["arm"])
        seed = int(cfg["seed"])
        width = int(cfg.get("target_width", cfg["width"]))
        size = str(cfg.get("size", "large" if width >= 512 else "small"))
        model = scaling.build_model(arm, width, seed, size).to(dev)
        ckpt = root / "jobs" / jid / f"{jid}.pt"
        payload = torch.load(ckpt, map_location=dev, weights_only=True)
        model.load_state_dict(payload["model"])
        model.eval()

        for split in ("confirm", "transfer"):
            episodes = _episode_batch(seed + (9_910_001 if split == "confirm" else 9_920_001), n_fams, split, data="fresh")
            pred_rows, _ = _score(model, episodes, mode="y9_sealed", arm=jid, seed=seed, split=split)
            out_file = conf_dir / f"{jid}-{split}.json"
            write_json_safe(out_file, pred_rows)
            fam = verify_public_family_panel(pred_rows, n_fams)
            paired[split][jid] = {
                "arm": arm,
                "seed": seed,
                "width": width,
                "families": n_fams,
                "complete": sum(fam.values()),
                "outcomes": fam,
                "checkpoint_sha256": ckpt_digests[jid],
            }
            for row in pred_rows:
                evidence_lines.append(
                    dump_json_safe({"job_id": jid, "split": split, "family_id": row["family_id"],
                                    "case_id": row["case_id"], "prediction": row["prediction"], "gold": row["gold"]})
                )
        del model

    ev_path = conf_dir / "confirm_evidence.jsonl"
    ev_path.write_text("\n".join(evidence_lines) + ("\n" if evidence_lines else ""), encoding="utf-8")
    ev_sha = _sha256(ev_path)

    # Paired contrasts vs native width-3091 reference per seed + Holm-Bonferroni
    contrasts: dict[str, Any] = {}
    pvalues: dict[str, float] = {}
    for split, records in paired.items():
        for jid, rec in records.items():
            ref_id = f"S1-S1_factorial-native-w3091-s{rec['seed']}"
            if ref_id not in records:
                continue
            a = records[ref_id]["outcomes"]
            b = rec["outcomes"]
            keys = sorted(a.keys())
            test = exact_mcnemar_test([a[k] for k in keys], [b[k] for k in keys])
            boot = bootstrap_paired_families(a, b, resamples=1000 if canary else 4000, seed=1801 + rec["seed"])
            label = f"{split}/{jid}"
            cells = Counter((a[k], b[k]) for k in keys)
            contrasts[label] = {
                "cells": {str(k): v for k, v in cells.items()},
                "paired_test": test,
                "bootstrap_ci": boot,
            }
            if jid != ref_id:
                pvalues[label] = float(test["p_value"])

    holm = holm_bonferroni_adjust(pvalues) if pvalues else {}
    lock.unlock_if_ready(
        completed_ids,
        reason="ALL_Y9_JOBS_COMPLETE",
        require_confirmation_evidence=True,
        confirmation_evidence_sha256=ev_sha,
        evaluated_checkpoints=ckpt_digests,
        cold_rescore_verified=True,
    )
    lock.record_confirmation_execution(
        completed_job_ids=completed_ids,
        confirmation_evidence_sha256=ev_sha,
        evaluated_checkpoints=ckpt_digests,
        cold_rescore_verified=True,
        panel_id="y9-sealed-v1",
    )

    payload = {
        "schema": "avendi-y9-confirmation-v1",
        "source_commit": source_commit,
        "protocol_sha256": protocol_sha256,
        "evaluated_jobs": s1_jobs,
        "checkpoint_sha256": ckpt_digests,
        "confirmation_evidence_sha256": ev_sha,
        "records": paired,
        "paired_vs_native_large": contrasts,
        "holm": holm,
    }
    write_json_safe(conf_dir / "scores.json", payload)
    return payload

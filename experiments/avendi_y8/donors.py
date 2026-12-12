"""Pinned, read-only recovery and qualification for Y7 learned donors.

The Y7 owner export is partial: X4 development jobs completed, while global
confirmation stayed sealed.  This module only evaluates the saved X4 dev
checkpoints and refuses to open confirmation data.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile
from typing import Any

import numpy as np
import torch

Y7_FULL = "AVENDI_Y7_Y4_Y5_FULL.zip"
ARCHIVE_PINS = {
    Y7_FULL: "f82c4f127d5efc222701c34545ef98e23f87713c34805ec436ff9008aab14674",
    "AVENDI_Y4_FULL.zip": "7d006b2e72c18ed5a763d873cb23c5bba053e6ce8426c79ad13cb1857c2bb4a1",
    "AVENDI_Y5_FULL.zip": "f144523c0e3f7822e53c6516913a3840a0ca2a5be9cc15105defd28526146797",
    "AVENDI_Y6_FULL.zip": "1edf8403508888f7ad00d2a3e669f44262aa0be412f4dcd11bc21e0e902bf4e4",
}
Y7_ARCHIVE_EXPECTED_SIZE = 1_326_751_912
Y7_SEEDS = (7, 19, 41)
Y7_UPDATES = 384
Y7_SOURCE = "8d18c1e68cfa9e17f638f9d952cb5d0ed75ca33b"
Y7_RECORDED_DEV = {
    7: {"action_rate": 0.75, "mean_regret": 0.019333333333333334,
        "noiseless_post_query": 1.0, "positive_value_gain": 0.3073809523809524, "utility": 0.5291666666666666},
    19: {"action_rate": 0.8, "mean_regret": 0.008666666666666666,
         "noiseless_post_query": 1.0, "positive_value_gain": 0.3073809523809524, "utility": 0.5398333333333334},
    41: {"action_rate": 0.8, "mean_regret": 0.008666666666666666,
         "noiseless_post_query": 1.0, "positive_value_gain": 0.3073809523809524, "utility": 0.5398333333333334},
}
Y7_EXECUTOR_RECORDED_DEV = {
    seed: {
        "X1-crossed": {"case_rate": 1.0, "cases": 2560, "cases_correct": 2560,
                       "families": 320, "families_correct": 320, "family_rate": 1.0,
                       "premature_stop_rate": 1.0, "false_abstention_rate": 0.0},
        "X2-engineered": {"case_rate": 1.0, "cases": 2560, "cases_correct": 2560,
                          "families": 320, "families_correct": 320, "family_rate": 1.0,
                          "premature_stop_rate": 0.0, "false_abstention_rate": 0.0},
    } for seed in Y7_SEEDS
}
_HASH_CACHE: dict[tuple[str, int, int, int], str] = {}


class DonorError(RuntimeError):
    """Archive/checkpoint custody or compatibility failed."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pinned_archive(path: str | Path, *, expected_name: str | None = None) -> Path:
    archive = Path(path).expanduser().resolve(strict=True)
    name = expected_name or archive.name
    if name not in ARCHIVE_PINS or archive.name != name:
        raise DonorError(f"unregistered donor archive: {archive.name}")
    stat = archive.stat()
    key = (str(archive), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    digest = _HASH_CACHE.get(key)
    if digest is None:
        digest = sha256_file(archive)
        _HASH_CACHE[key] = digest
    if digest != ARCHIVE_PINS[name]:
        raise DonorError(f"archive SHA-256 mismatch for {name}: {digest}")
    if name == Y7_FULL and stat.st_size != Y7_ARCHIVE_EXPECTED_SIZE:
        raise DonorError(f"unexpected Y7 archive size: {stat.st_size}")
    return archive


def load_named_weights(archive: str | Path, lineage: str, *, expected_updates: int | None = None,
                       expected_source: str | None = None) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Verify a named LATEST manifest and model payload, then load weights only."""
    path = Path(archive)
    subset = path.name in {"subset-" + Y7_FULL, "subset-AVENDI_Y4_FULL.zip"}
    if subset:
        from experiments.avendi_y8b.foundation import verify_subset
        verify_subset(path)
    else:
        path = _pinned_archive(archive)
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        if len(names) != len(set(names)):
            raise DonorError("duplicate ZIP members")
        pointer_members = [n for n in names if n.split("/")[-2:] == [lineage, "LATEST"]]
        if len(pointer_members) != 1:
            raise DonorError(f"expected one LATEST pointer for {lineage}, found {len(pointer_members)}")
        pointer = pointer_members[0]
        digest = zf.read(pointer).decode("ascii").strip()
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise DonorError(f"malformed checkpoint pointer for {lineage}")
        root = pointer.rsplit("/", 1)[0] + f"/objects/{digest}/"
        manifest_raw = zf.read(root + "manifest.json")
        if hashlib.sha256(manifest_raw).hexdigest() != digest:
            raise DonorError(f"manifest digest mismatch for {lineage}")
        manifest = json.loads(manifest_raw)
        state = manifest.get("state", {})
        identities = state.get("identities", {})
        if state.get("lineage_id") != lineage:
            raise DonorError(f"manifest lineage mismatch: {state.get('lineage_id')!r}")
        updates = int(state.get("global_update", -1))
        if expected_updates is not None and updates != expected_updates:
            raise DonorError(f"{lineage}: expected {expected_updates} updates, found {updates}")
        source = identities.get("source_commit")
        if expected_source is not None and source != expected_source:
            raise DonorError(f"{lineage}: source commit mismatch: {source!r}")
        components = manifest.get("components", [])
        model_records = [c for c in components if c.get("name") == "model.bin"]
        if len(model_records) != 1:
            raise DonorError(f"{lineage}: missing unique model.bin component record")
        raw = zf.read(root + "model.bin")
        record = model_records[0]
        if len(raw) != int(record.get("byte_size", -1)) or hashlib.sha256(raw).hexdigest() != record.get("sha256"):
            raise DonorError(f"{lineage}: model payload hash/size mismatch")
        weights = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if not isinstance(weights, dict) or not weights or not all(isinstance(k, str) for k in weights):
        raise DonorError(f"{lineage}: model payload is not a state_dict")
    return weights, {
        "archive": str(path), "archive_sha256": sha256_file(path) if subset else ARCHIVE_PINS[path.name],
        "lineage": lineage, "updates": updates, "source_commit": source,
        "checkpoint_sha256": digest, "model_sha256": record["sha256"],
        "model_spec_sha256": identities.get("model_spec_sha256"),
    }


def load_voi(archive: str | Path, seed: int, device: str | torch.device = "cpu"):
    """Return a verified, eval-mode original Y7 X4 policy for retention forks."""
    if int(seed) not in Y7_SEEDS:
        raise ValueError(f"X4 donor seed must be one of {Y7_SEEDS}")
    weights, provenance = load_named_weights(
        archive, f"X4-voi-s{int(seed)}", expected_updates=Y7_UPDATES, expected_source=Y7_SOURCE,
    )
    from experiments.avendi_y7.models import AvendiY7VoIAgent

    model = AvendiY7VoIAgent(seed=int(seed), cpu_canary=False)
    try:
        model.load_state_dict(weights, strict=True)
    except RuntimeError as exc:
        raise DonorError(f"X4 donor parameter schema mismatch: {exc}") from exc
    model.to(device).eval()
    model.donor_provenance = provenance
    return model


def evaluate_seed(archive: str | Path, seed: int, *, split: str = "dev", device: str = "cpu") -> dict[str, Any]:
    """Run the archived 20-cell Y7 X4 development evaluation, never confirmation."""
    if split != "dev":
        raise DonorError("this recovery path is development-only; confirmation is sealed/unavailable")
    if int(seed) not in Y7_SEEDS:
        raise ValueError(f"X4 donor seed must be one of {Y7_SEEDS}")
    from experiments.avendi_y7.evaluation import evaluate_voi

    model = load_voi(archive, seed, device)
    result = evaluate_voi(model, [0.04, 0.18, 0.27, 0.41, 0.60], [0.60, 0.72, 0.93, 1.0], device=device)
    expected = Y7_RECORDED_DEV[int(seed)]
    parity = {key: abs(float(result[key]) - value) <= 1e-12 for key, value in expected.items()}
    summary = {key: result[key] for key in ("n", "action_rate", "mean_regret", "noiseless_post_query",
                                             "positive_value_gain", "utility")}
    return {"seed": int(seed), "split": "dev", "provenance": model.donor_provenance,
            "qualified": result["positive_value_gain"] > 0 and result["mean_regret"] <= 0.05 and result["noiseless_post_query"] > 0.90,
            "parity_with_saved_metrics": parity, "parity_passed": all(parity.values()), "evaluation": summary}


def _load_executor_parent(archive: str | Path, seed: int, device: str):
    from experiments.avendi_y7.models import AvendiY7Executor

    weights, provenance = load_named_weights(
        archive, f"X1-crossed-s{int(seed)}", expected_updates=768, expected_source=Y7_SOURCE,
    )
    model = AvendiY7Executor("categorical", width=128, seed=int(seed), halt_mode="learned_evidence")
    try:
        model.load_state_dict(weights, strict=True)
    except RuntimeError as exc:
        raise DonorError(f"X1 crossed parameter schema mismatch: {exc}") from exc
    model.to(device).eval()
    return model, provenance


def _engineered_from_parent(model):
    # X2's engineered arm starts from this exact X1 parent and replaces only
    # the learned stopping head with the public evidence rule.
    model.halt_head = None
    model.halt_mode = "engineered"
    return model.eval()


def _executor_summary(result: dict[str, Any]) -> dict[str, Any]:
    n_cases = int(result["n_cases"])
    n_families = int(result["n_families"])
    cases_correct = int(round(float(result["case_rate"]) * n_cases))
    families_correct = int(round(float(result["family_rate"]) * n_families))
    summary = {"case_rate": result["case_rate"], "cases": n_cases, "cases_correct": cases_correct,
            "families": n_families, "families_correct": families_correct,
            "family_rate": result["family_rate"],
            "false_abstention_rate": result["false_abstention_rate"]}
    if "premature_stop_rate" in result:
        summary["premature_stop_rate"] = result["premature_stop_rate"]
    return summary


def _summary_parity(actual: dict[str, Any], expected: dict[str, Any]) -> dict[str, bool]:
    return {key: (int(actual[key]) == int(value) if isinstance(value, int)
                  else abs(float(actual[key]) - float(value)) <= 1e-12)
            for key, value in expected.items()}


def _saved_dev_result(archive: str | Path, job_id: str) -> dict[str, Any]:
    if Path(archive).name == "subset-" + Y7_FULL:
        from experiments.avendi_y8b.foundation import verify_subset
        path = verify_subset(Path(archive))
    else:
        path = _pinned_archive(archive, expected_name=Y7_FULL)
    with zipfile.ZipFile(path) as zf:
        member = f"dev/{job_id}.json"
        if member not in zf.namelist():
            raise DonorError(f"saved development evidence missing: {member}")
        doc = json.loads(zf.read(member))
    if doc.get("split") != "dev" or doc.get("job", {}).get("id") != job_id:
        raise DonorError(f"saved development evidence identity mismatch: {job_id}")
    return doc["result"]


def _row_parity(actual: list[dict[str, Any]], expected: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[str, Any]:
    if len(actual) != len(expected):
        return {"passed": False, "actual_rows": len(actual), "expected_rows": len(expected), "mismatches": ["row_count"]}
    mismatch = []
    for index, (a, b) in enumerate(zip(actual, expected)):
        different = [key for key in keys if a.get(key) != b.get(key)]
        if different:
            mismatch.append({"row": index, "fields": different, "world_id": a.get("world_id")})
            if len(mismatch) >= 10:
                break
    return {"passed": not mismatch, "actual_rows": len(actual), "expected_rows": len(expected), "mismatches": mismatch}


def foundation(seed: int, archive: str | Path, device: str = "cpu") -> dict[str, Any]:
    """Fresh inference on the saved X1/X2 dev panels plus X4 parity to Y7 receipts."""
    if int(seed) not in Y7_SEEDS:
        raise ValueError(f"foundation seed must be one of {Y7_SEEDS}")
    from experiments.avendi_y7.evaluation import evaluate_executor
    from experiments.avendi_y7.tasks import build_executor_episodes

    model, provenance = _load_executor_parent(archive, seed, device)
    x1 = evaluate_executor(model, build_executor_episodes(seed, 320, "dev", complete_only=True),
                           max_steps=12, depth_hint=True, transition_only=True, device=device)
    x1_summary = _executor_summary(x1)
    x1_summary.pop("premature_stop_rate", None)  # scorer is invalid in transition-only mode
    x1_expected = dict(Y7_EXECUTOR_RECORDED_DEV[int(seed)]["X1-crossed"])
    x1_expected.pop("premature_stop_rate", None)  # documented scorer defect in transition-only mode
    x1_saved = _saved_dev_result(archive, f"X1-crossed-s{seed}")["primary"]
    x1_parity = _summary_parity(x1_summary, x1_expected)
    x1_rows = _row_parity(x1["rows"], x1_saved["rows"],
                          ("world_id", "family_id", "depth", "expected_op", "predicted_op",
                           "expected_answer", "predicted_answer", "correct", "queried",
                           "request_attempted", "query_node", "cap_exhausted"))
    x2_model = _engineered_from_parent(model)
    x2 = evaluate_executor(x2_model, build_executor_episodes(seed, 320, "dev"),
                           variant="normal", max_steps=13, device=device, batch_size=16)
    x2_summary = _executor_summary(x2)
    x2_saved = _saved_dev_result(archive, f"X2-engineered-s{seed}")["primary"]
    x2_parity = _summary_parity(x2_summary, Y7_EXECUTOR_RECORDED_DEV[int(seed)]["X2-engineered"])
    x2_rows = _row_parity(x2["rows"], x2_saved["rows"],
                          ("world_id", "family_id", "depth", "expected_op", "predicted_op",
                           "expected_answer", "predicted_answer", "correct", "queried",
                           "request_attempted", "query_node", "cap_exhausted", "halt_at"))
    x4 = evaluate_seed(archive, seed, split="dev", device=device)
    x4_saved = _saved_dev_result(archive, f"X4-voi-s{seed}")["voi"]["rows"]
    x4_model = load_voi(archive, seed, device)
    from experiments.avendi_y7.evaluation import evaluate_voi
    x4_rows_actual = evaluate_voi(x4_model, [0.04, 0.18, 0.27, 0.41, 0.60],
                                  [0.60, 0.72, 0.93, 1.0], device=device)["rows"]
    x4_rows = _row_parity(x4_rows_actual, x4_saved,
                          ("cost", "reliability", "oracle_action", "predicted_action",
                           "action_correct", "direct_choice", "observation_choices"))
    x1_parity["raw_rows"] = x1_rows["passed"]
    x2_parity["raw_rows"] = x2_rows["passed"]
    x4["raw_row_parity"] = x4_rows
    x4["parity_passed"] = x4["parity_passed"] and x4_rows["passed"]
    return {"seed": int(seed), "split": "dev", "x1_provenance": provenance,
            "x1_crossed": {"summary": x1_summary, "row_parity": x1_rows, "parity": x1_parity,
                            "parity_passed": all(x1_parity.values())},
            "x2_engineered": {"summary": x2_summary, "row_parity": x2_rows, "parity": x2_parity,
                              "parity_passed": all(x2_parity.values())},
            "x4_voi": x4,
            "parity_passed": all(x1_parity.values()) and all(x2_parity.values()) and x4["parity_passed"]}


def _check_unlocked_cohort(lock_path: str | Path) -> dict[str, Any]:
    """Require an untampered, fully unlocked Palantiri cohort before any holdout generation."""
    path = Path(lock_path).expanduser().resolve(strict=True)
    doc = json.loads(path.read_text(encoding="utf-8"))
    required = [f"foundation-{seed}" for seed in Y7_SEEDS]
    if doc.get("schema") != "anra-planthir-confirm-lock-v1":
        raise DonorError("confirmation requires a Palantiri ConfirmLock document")
    if sorted(doc.get("required_job_ids", [])) != sorted(required):
        raise DonorError(f"ConfirmLock must seal the complete cohort: {required}")
    if not doc.get("source_commit") or not doc.get("protocol_sha256"):
        raise DonorError("ConfirmLock is missing source/protocol identity")
    from anra_v5.palantiri import ConfirmLock

    checked = ConfirmLock(path).inspect(completed_job_ids=required,
                                        expected_lock_sha256=doc.get("lock_sha256"))
    if not checked.get("unlocked") or checked.get("defects"):
        raise DonorError(f"confirmation cohort is not fully unlocked: {checked}")
    return {"path": str(path), "lock_sha256": checked["lock_sha256"],
            "source_commit": doc["source_commit"], "protocol_sha256": doc["protocol_sha256"],
            "required_job_ids": required}


def confirm(seed: int, archive: str | Path, device: str, lock_path: str | Path) -> dict[str, Any]:
    """Evaluate held-out X1/X2 and fresh continuous-grid X4 only after cohort unlock.

    The lock check happens before generating/reading any confirmation episodes.
    X1/X2 results include their per-case evidence rows. X4 confirmation uses a
    fixed, newly generated continuous grid independent of Y7's dev/confirm grids.
    """
    if int(seed) not in Y7_SEEDS:
        raise ValueError(f"confirmation seed must be one of {Y7_SEEDS}")
    lock = _check_unlocked_cohort(lock_path)
    from experiments.avendi_y7.evaluation import evaluate_executor, evaluate_voi
    from experiments.avendi_y7.tasks import build_executor_episodes

    # Custody/hash and checkpoint structure are established before holdout generation.
    model, provenance = _load_executor_parent(archive, seed, device)
    x1_eps = build_executor_episodes(seed, 320, "confirm", complete_only=True)
    x1 = evaluate_executor(model, x1_eps, max_steps=12, depth_hint=True,
                           transition_only=True, device=device)
    x2_model = _engineered_from_parent(model)
    x2_eps = build_executor_episodes(seed, 320, "confirm")
    x2 = evaluate_executor(x2_model, x2_eps, variant="normal", max_steps=13,
                           device=device, batch_size=16)
    x4_model = load_voi(archive, seed, device)
    rng = np.random.default_rng(20261203)
    costs = sorted(float(x) for x in rng.uniform(0.02, 0.65, size=5))
    reliabilities = sorted(float(x) for x in rng.uniform(0.55, 1.0, size=4)) + [1.0]
    x4 = evaluate_voi(x4_model, costs, reliabilities, device=device)
    from experiments.avendi_y7.evaluation import depth_gate
    x1_qualified = depth_gate(x1, (4, 5, 6, 7, 8))
    x2_qualified = (x2["family_rate"] > 0.90 and x2["premature_stop_rate"] < 0.05
                    and x2["false_abstention_rate"] < 0.05)
    x4_qualified = (x4["positive_value_gain"] > 0 and x4["mean_regret"] <= 0.05
                    and x4["noiseless_post_query"] > 0.90)
    return {"seed": int(seed), "split": "confirm", "confirmation_opened": True,
            "lock": lock, "x1_provenance": provenance,
            "x1_crossed": {"summary": _executor_summary(x1), "qualified": x1_qualified,
                            "rows": x1.get("rows", [])},
            "x2_engineered": {"summary": _executor_summary(x2), "qualified": x2_qualified,
                              "rows": x2.get("rows", [])},
            "x4_voi_continuous_grid": {"costs": costs, "reliabilities": reliabilities,
                                        "rng_seed": 20261203, "qualified": x4_qualified,
                                        "evaluation": x4},
            "all_qualified": x1_qualified and x2_qualified and x4_qualified}


def inventory(inputs: list[str | Path]) -> dict[str, Any]:
    """Report availability without loading checkpoints or opening evaluation splits."""
    found: dict[str, list[str]] = {name: [] for name in ARCHIVE_PINS}
    for raw in inputs:
        root = Path(raw).expanduser()
        if root.is_file() and root.name in found:
            found[root.name].append(str(root.resolve()))
        elif root.is_dir():
            for name in found:
                found[name].extend(str(p.resolve()) for p in root.rglob(name) if p.is_file())
    return {name: {"paths": sorted(set(paths)), "available": bool(paths), "expected_sha256": ARCHIVE_PINS[name]}
            for name, paths in found.items()}


def qualify(archive: str | Path, *, seeds: tuple[int, ...] = Y7_SEEDS) -> dict[str, Any]:
    """Verify original X1/X2/X4 checkpoints and replay only registered dev grids."""
    path = _pinned_archive(archive, expected_name=Y7_FULL)
    results = [foundation(seed, path, "cpu") for seed in seeds]
    return {"archive": str(path), "archive_sha256": ARCHIVE_PINS[Y7_FULL],
            "stages": ["X1-crossed", "X2-engineered", "X4-voi"], "split": "dev", "confirmation_opened": False,
            "seed_results": results,
            "all_qualified": all(x["parity_passed"] for x in results)}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    inv = sub.add_parser("inventory", help="list candidate archive paths")
    inv.add_argument("inputs", nargs="+", type=Path)
    check = sub.add_parser("qualify", help="verify X4 manifests and replay dev evaluations")
    check.add_argument("archive", type=Path)
    check.add_argument("--seeds", nargs="+", type=int, default=list(Y7_SEEDS))
    check.add_argument("--device", default="cpu", choices=("cpu",))
    check.add_argument("--split", default="dev", choices=("dev",), help="confirmation is intentionally unavailable")
    confirm_parser = sub.add_parser("confirm", help="fresh holdout inference after cohort ConfirmLock unlock")
    confirm_parser.add_argument("archive", type=Path)
    confirm_parser.add_argument("seed", type=int, choices=Y7_SEEDS)
    confirm_parser.add_argument("--lock", type=Path, required=True)
    confirm_parser.add_argument("--device", default="cpu", choices=("cpu",))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "inventory":
            result = inventory(args.inputs)
        elif args.command == "qualify":
            result = qualify(args.archive, seeds=tuple(args.seeds))
        else:
            result = confirm(args.seed, args.archive, args.device, args.lock)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if args.command == "inventory" or result.get("all_qualified", True) else 1
    except Exception as exc:
        print(json.dumps({"status": "FAILED", "error": str(exc)}, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

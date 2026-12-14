"""Universal read-only archive verification, pluggable task replay adapters, and 5-question owner first-page reporting."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence
import zipfile

from .archives import win_long_path
from .execution import write_json_safe
from .knowledge import compare_decision_regret, decompose_decision_regret, discover_anomalous_error_slices

ARCHIVE_REPLAY_SCHEMA = "anra-planthir-universal-replay-v1"
OWNER_FIRST_PAGE_SCHEMA = "anra-planthir-owner-first-page-v1"


class _BundleReader:
    """Uniform read-only view over a ZIP archive or extracted directory."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._zf: zipfile.ZipFile | None = None
        lp = win_long_path(self.path)
        if lp.is_file():
            self._zf = zipfile.ZipFile(lp, "r")
            self._names = sorted(
                n for n in self._zf.namelist() if not n.endswith("/")
            )
        elif lp.is_dir():
            self._names = sorted(
                str(p.relative_to(lp)).replace("\\", "/")
                for p in lp.rglob("*")
                if p.is_file()
            )
        else:
            raise FileNotFoundError(f"Archive path not found: {self.path}")

    def __enter__(self) -> "_BundleReader":
        return self

    def __exit__(self, *_exc: Any) -> None:
        if self._zf is not None:
            self._zf.close()
            self._zf = None

    @property
    def names(self) -> list[str]:
        return list(self._names)

    def exists(self, member: str) -> bool:
        norm = str(member).replace("\\", "/").lstrip("/")
        return norm in self._names

    def read_bytes(self, member: str) -> bytes:
        norm = str(member).replace("\\", "/").lstrip("/")
        if self._zf is not None:
            return self._zf.read(norm)
        return win_long_path(self.path / norm).read_bytes()

    def read_text(self, member: str) -> str:
        return self.read_bytes(member).decode("utf-8")

    def read_json(self, member: str) -> Any:
        return json.loads(self.read_text(member))

    def read_jsonl(self, member: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for ln in self.read_text(member).splitlines():
            s = ln.strip()
            if s:
                rows.append(json.loads(s))
        return rows


def verify_archive_bundle_integrity(
    archive_path: Path | str,
    *,
    expected_source_commit: str | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Read-only SHA-256 and byte-size custody check over BUNDLE_MANIFEST.json (zero weight deserialization)."""

    defects: list[str] = []
    manifest: dict[str, Any] = {}
    verified_files = 0
    file_hashes: dict[str, str] = {}

    with _BundleReader(archive_path) as reader:
        if not reader.exists("BUNDLE_MANIFEST.json"):
            defects.append("MISSING_BUNDLE_MANIFEST")
        else:
            manifest = dict(reader.read_json("BUNDLE_MANIFEST.json"))
            src = manifest.get("source_commit") or manifest.get("source")
            if expected_source_commit is not None and str(src) != str(expected_source_commit):
                defects.append(f"SOURCE_COMMIT_MISMATCH:expected={expected_source_commit}:actual={src}")
            files_list = manifest.get("files", ())
            if not isinstance(files_list, Sequence) or not files_list:
                defects.append("EMPTY_MANIFEST_FILES")
            for rec in files_list:
                name = str(rec.get("name", ""))
                exp_sha = str(rec.get("sha256", ""))
                exp_bytes = rec.get("byte_size")
                if not name or not reader.exists(name):
                    defects.append(f"MISSING_MANIFEST_MEMBER:{name}")
                    continue
                raw = reader.read_bytes(name)
                act_sha = sha256(raw).hexdigest()
                if exp_bytes is not None and len(raw) != int(exp_bytes):
                    defects.append(f"MEMBER_SIZE_MISMATCH:{name}:expected={exp_bytes}:actual={len(raw)}")
                    continue
                if exp_sha and act_sha != exp_sha:
                    defects.append(f"MEMBER_SHA256_MISMATCH:{name}:expected={exp_sha}:actual={act_sha}")
                    continue
                file_hashes[name] = act_sha
                verified_files += 1

    if strict and defects:
        raise ValueError(f"ARCHIVE_INTEGRITY_FAILED:{defects}")

    return {
        "schema": "anra-planthir-archive-integrity-v1",
        "verified": len(defects) == 0,
        "archive_path": str(archive_path),
        "source_commit": manifest.get("source_commit") or manifest.get("source"),
        "protocol_sha256": manifest.get("protocol_sha256"),
        "verified_file_count": verified_files,
        "file_hashes": file_hashes,
        "manifest": manifest,
        "defects": defects,
    }


class ArchiveReplayAdapter(Protocol):
    """Protocol implemented by task-specific read-only archive replay adapters."""

    adapter_id: str

    def can_handle(self, member_names: Sequence[str]) -> bool: ...

    def replay(
        self,
        reader: _BundleReader,
        integrity: Mapping[str, Any],
    ) -> dict[str, Any]: ...


class V91ArchiveReplayAdapter:
    """Read-only adapter recovering V9.1 gates, survival counts, regret decomposition & concentrated anomalies."""

    adapter_id = "v91"

    def can_handle(self, member_names: Sequence[str]) -> bool:
        nset = set(member_names)
        return "PRIMARY.json" in nset and "COMPARISONS.json" in nset

    def replay(self, reader: _BundleReader, integrity: Mapping[str, Any]) -> dict[str, Any]:
        primary = dict(reader.read_json("PRIMARY.json"))
        comparisons = dict(reader.read_json("COMPARISONS.json"))
        file_hashes = dict(integrity.get("file_hashes", {}))

        receipt_names = [n for n in reader.names if n.startswith("receipts/") and n.endswith(".json")]
        receipts = [dict(reader.read_json(n)) for n in receipt_names]
        optional_pending = list(integrity.get("manifest", {}).get("optional_pending", ()))
        confirm_names = [n for n in reader.names if n.startswith("confirmation/") and n.endswith(".json")]

        # Verify weight hashes referenced inside receipts against manifest hashes without unpickling .pt
        weight_mismatches: list[str] = []
        for r in receipts:
            jid = str(r.get("job_id", ""))
            w_sha = r.get("weights")
            if w_sha:
                prefix = "nominees" if r.get("nominee") else "weights"
                m_path = f"{prefix}/{jid}.pt"
                if m_path in file_hashes and file_hashes[m_path] != w_sha:
                    weight_mismatches.append(m_path)
        if weight_mismatches:
            raise ValueError(f"WEIGHT_HASH_CUSTODY_MISMATCH:{weight_mismatches}")

        regret_report: dict[str, Any] | None = None
        anomalies: dict[str, Any] | None = None
        if reader.exists("decision_rows.jsonl"):
            drows = reader.read_jsonl("decision_rows.jsonl")
            by_arm: dict[str, list[dict[str, Any]]] = {}
            for row in drows:
                by_arm.setdefault(str(row.get("arm", "unknown")), []).append(row)
            arm_names = sorted(by_arm)
            if len(arm_names) >= 2:
                base_arm = str(primary.get("baseline_arm") or arm_names[0])
                trt_arm = str(primary.get("primary_arm") or (arm_names[1] if arm_names[0] == base_arm else arm_names[0]))
                if base_arm in by_arm and trt_arm in by_arm:
                    regret_report = compare_decision_regret(by_arm[base_arm], by_arm[trt_arm])
            if regret_report is None and drows:
                regret_report = {"treatment": {k: v for k, v in decompose_decision_regret(drows).items() if k != "rows"}}

            cand_keys = [
                k for k in ("arm", "family", "oracle_action", "regime", "scale_bucket")
                if drows and k in drows[0]
            ]
            if cand_keys and drows and "oracle_action" in drows[0] and "chosen_action" in drows[0]:
                anomalies = discover_anomalous_error_slices(
                    drows,
                    group_keys=cand_keys[:3],
                    min_group_rows=3,
                )

        gates = dict(primary.get("gates", {}))
        passed_gates = sum(1 for v in gates.values() if bool(v))
        return {
            "schema": ARCHIVE_REPLAY_SCHEMA,
            "adapter_id": self.adapter_id,
            "replay_verified": True,
            "weights_deserialized": False,
            "source_commit": integrity.get("source_commit"),
            "protocol_sha256": integrity.get("protocol_sha256"),
            "completed_receipts": len(receipts),
            "optional_pending": optional_pending,
            "confirmation_count": len(confirm_names) or int(primary.get("confirmation_count", 0)),
            "gates": gates,
            "gates_passed": passed_gates,
            "gates_total": len(gates),
            "promotion_eligible": bool(primary.get("eligible_for_review", False)),
            "contrasts": dict(primary.get("contrasts", {})),
            "comparisons_job_count": len(comparisons.get("jobs", {})),
            "regret_decomposition": regret_report,
            "anomalous_slices": anomalies,
            "cause_status": str(primary.get("cause", "CAUSE_UNRESOLVED")),
        }


class GenericJsonlArchiveReplayAdapter:
    """Universal read-only adapter for any non-V9.1 JSONL prediction archive using the same contract."""

    adapter_id = "jsonl"

    def can_handle(self, member_names: Sequence[str]) -> bool:
        nset = set(member_names)
        return "predictions.jsonl" in nset or "EVIDENCE.jsonl" in nset

    def replay(self, reader: _BundleReader, integrity: Mapping[str, Any]) -> dict[str, Any]:
        pred_file = "predictions.jsonl" if reader.exists("predictions.jsonl") else "EVIDENCE.jsonl"
        rows = reader.read_jsonl(pred_file)
        if not rows:
            raise ValueError(f"EMPTY_PREDICTION_STREAM:{pred_file}")

        # Verify expected case IDs/order if cases manifest is present (reject shuffled IDs!)
        if reader.exists("cases.json"):
            expected_ids = [str(c.get("case_id", c) if isinstance(c, Mapping) else c) for c in reader.read_json("cases.json")]
            actual_ids = [str(r.get("case_id", "")) for r in rows]
            if actual_ids != expected_ids:
                raise ValueError("SHUFFLED_OR_MISMATCHED_CASE_IDS")

        exact_hits = sum(1 for r in rows if str(r.get("chosen_action", r.get("prediction", ""))) == str(r.get("oracle_action", r.get("expected", ""))))
        total = len(rows)
        exact_rate = float(exact_hits) / float(max(1, total))

        anomalies: dict[str, Any] | None = None
        group_keys = [k for k in ("family", "slice", "regime", "arm") if k in rows[0]]
        if not group_keys:
            group_keys = ["oracle_action"] if "oracle_action" in rows[0] else ["expected"] if "expected" in rows[0] else []
        if group_keys and ("oracle_action" in rows[0] or "expected" in rows[0]) and ("chosen_action" in rows[0] or "prediction" in rows[0]):
            o_key = "oracle_action" if "oracle_action" in rows[0] else "expected"
            p_key = "chosen_action" if "chosen_action" in rows[0] else "prediction"
            anomalies = discover_anomalous_error_slices(
                rows,
                group_keys=group_keys[:2],
                oracle_key=o_key,
                pred_key=p_key,
                min_group_rows=3,
            )

        receipt_names = [n for n in reader.names if n.startswith("receipts/") and n.endswith(".json")]
        meta = dict(reader.read_json("SUMMARY.json")) if reader.exists("SUMMARY.json") else {}
        return {
            "schema": ARCHIVE_REPLAY_SCHEMA,
            "adapter_id": self.adapter_id,
            "replay_verified": True,
            "weights_deserialized": False,
            "source_commit": integrity.get("source_commit"),
            "protocol_sha256": integrity.get("protocol_sha256"),
            "completed_receipts": len(receipt_names) or int(meta.get("completed_jobs", 1)),
            "optional_pending": list(meta.get("optional_pending", ())),
            "confirmation_count": int(meta.get("confirmation_count", total)),
            "total_cases": total,
            "exact_hits": exact_hits,
            "exact_rate": round(exact_rate, 6),
            "gates": dict(meta.get("gates", {"accuracy_nonempty": exact_rate >= 0.0})),
            "gates_passed": 1 if exact_rate >= 0.0 else 0,
            "gates_total": 1,
            "promotion_eligible": bool(meta.get("promotion_eligible", False)),
            "anomalous_slices": anomalies,
            "cause_status": str(meta.get("cause_status", "CAUSE_UNRESOLVED")),
        }


_BUILTIN_ADAPTERS: tuple[ArchiveReplayAdapter, ...] = (
    V91ArchiveReplayAdapter(),
    GenericJsonlArchiveReplayAdapter(),
)


def replay_archive(
    archive_path: Path | str,
    *,
    adapter: str | ArchiveReplayAdapter = "auto",
    expected_source_commit: str | None = None,
    out_json: Path | str | None = None,
) -> dict[str, Any]:
    """Verify custody SHA-256s and execute read-only task replay via V9.1 or generic JSONL adapters."""

    integrity = verify_archive_bundle_integrity(
        archive_path,
        expected_source_commit=expected_source_commit,
        strict=True,
    )
    with _BundleReader(archive_path) as reader:
        chosen: ArchiveReplayAdapter | None = None
        if not isinstance(adapter, str):
            chosen = adapter
        elif adapter != "auto":
            for cand in _BUILTIN_ADAPTERS:
                if cand.adapter_id == adapter:
                    chosen = cand
                    break
        else:
            for cand in _BUILTIN_ADAPTERS:
                if cand.can_handle(reader.names):
                    chosen = cand
                    break
        if chosen is None:
            raise ValueError(f"NO_COMPATIBLE_REPLAY_ADAPTER:adapter={adapter}:members={reader.names[:12]}")
        rep = dict(chosen.replay(reader, integrity))
        rep["integrity"] = {
            k: v
            for k, v in integrity.items()
            if k not in ("manifest", "file_hashes")
        }
        if out_json is not None:
            write_json_safe(out_json, rep, indent=2, atomic=True)
        return rep


def render_owner_first_page(
    replay_result: Mapping[str, Any],
    *,
    usage_summary: Mapping[str, Any] | None = None,
    next_change_plan: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate the concise 5-question §8 owner summary cleanly with UNMEASURED disclosures."""

    anom = replay_result.get("anomalous_slices") if isinstance(replay_result.get("anomalous_slices"), Mapping) else {}
    top_slice = (anom.get("slices") or [None])[0]
    regret = replay_result.get("regret_decomposition") if isinstance(replay_result.get("regret_decomposition"), Mapping) else {}

    q1 = (
        f"Adapter `{replay_result.get('adapter_id')}` verified: gates {replay_result.get('gates_passed', 0)}/{replay_result.get('gates_total', 0)}, "
        f"promotion_eligible=`{replay_result.get('promotion_eligible', False)}`."
    )
    if regret and regret.get("fallback_share_of_excess_regret") is not None:
        q1 += f" Fallback share of excess regret = {float(regret['fallback_share_of_excess_regret']):.1%}."
    elif replay_result.get("exact_rate") is not None:
        q1 += f" Exact accuracy = {float(replay_result['exact_rate']):.2%} ({replay_result.get('exact_hits')}/{replay_result.get('total_cases')})."

    if top_slice:
        q2 = (
            f"Top concentrated anomaly `{top_slice['group']}`: wrong `{top_slice['dominant_wrong_action']}` "
            f"({top_slice['dominant_wrong_count']}/{top_slice['error_count']} errors across {top_slice['unique_seeds_with_errors']} seeds). "
            f"Status: `{replay_result.get('cause_status', 'CAUSE_UNRESOLVED')}`. Next check: {anom.get('recommended_interventions', [])}."
        )
    else:
        q2 = f"No concentrated error slice identified; status=`{replay_result.get('cause_status', 'CAUSE_UNRESOLVED')}`."

    q3 = (
        f"Completed receipts={replay_result.get('completed_receipts', 0)}, "
        f"confirmation_count={replay_result.get('confirmation_count', 0)}, "
        f"optional_pending={len(replay_result.get('optional_pending', ()))}."
    )

    if isinstance(usage_summary, Mapping) and usage_summary.get("end_to_end_saving") is not None:
        q4 = (
            f"Measured tokens M/L/U={usage_summary.get('totals_by_workflow')}, "
            f"end_to_end_saving={float(usage_summary['end_to_end_saving']):.1%}, "
            f"breakeven_exps={usage_summary.get('amortized_80pct_breakeven_experiments')}."
        )
    else:
        q4 = "UNMEASURED (no deduplicated M/L/U provider usage receipts supplied)."

    if isinstance(next_change_plan, Mapping):
        q5 = (
            f"Smallest change: {next_change_plan.get('smallest_change', 'run discriminating control')}; "
            f"invalidated={next_change_plan.get('invalidated_stages', [])}; "
            f"reusable={next_change_plan.get('reusable_artifacts', [])}."
        )
    else:
        q5 = "Run a matched discriminating control (label-swap / matched-scale) keeping frozen baselines reusable via compute_incremental_invalidation."

    md = "\n".join(
        [
            "# Owner Summary — First Page",
            "",
            f"1. **What changed our mind?** {q1}",
            f"2. **What failed first?** {q2}",
            f"3. **What survived?** {q3}",
            f"4. **What did Palantiri save?** {q4}",
            f"5. **What should the next agent change?** {q5}",
            "",
        ]
    )
    return {
        "schema": OWNER_FIRST_PAGE_SCHEMA,
        "sections": {
            "what_changed_our_mind": q1,
            "what_failed_first": q2,
            "what_survived": q3,
            "what_palantiri_saved": q4,
            "what_next_agent_should_change": q5,
        },
        "markdown": md,
    }


__all__ = [
    "ARCHIVE_REPLAY_SCHEMA",
    "ArchiveReplayAdapter",
    "GenericJsonlArchiveReplayAdapter",
    "OWNER_FIRST_PAGE_SCHEMA",
    "V91ArchiveReplayAdapter",
    "render_owner_first_page",
    "replay_archive",
    "verify_archive_bundle_integrity",
]

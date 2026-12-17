"""Read-only V9.1 owner archive adapter, regret decomposition, generic anomaly slice discovery & §3 verification."""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from math import isfinite
from typing import Any, Mapping, Sequence
from zipfile import ZipFile

from .briefing import build_owner_handoff_summary
from .knowledge import compare_decision_regret, discover_anomalous_error_slices

V91_REPLAY_SCHEMA = "anra-planthir-v91-replay-v1"
EXPECTED_V91_SOURCE = "048e551d718e991de0567a2ac63cc8bfba9f9e36"
EXPECTED_V91_PROTOCOL = "38398682fa9d304a8ad531cbe22aba2efed61c77cc1f2ecc0d0e8eb7b20f3c04"
EXPECTED_V91_ARCHIVE_SHA256 = "2137d0eeeb2abbc2172f383e06065c36773c64cfba0603d2042f04c7932f179b"
_ACTIONS: tuple[str, ...] = ("QUERY", "ABSTAIN", "ANSWER:A", "ANSWER:B")
_PROMPT_WORLD_RE = re.compile(
    r"P\(([AB])\)=([0-9.]+).*Correct \+([0-9.]+), wrong -[0-9.]+, abstain \+([0-9.]+)\.\s*Perfect observation costs ([0-9.]+)\."
)


def _solve_public_prompt(prompt: str) -> dict[str, Any]:
    """Independent public-prompt Bellman payoff solver using zero gold labels."""

    m = _PROMPT_WORLD_RE.search(str(prompt))
    if not m:
        raise ValueError(f"UNPARSABLE_DECISION_PROMPT:{prompt!r}")
    sym = m.group(1)
    p_bps = int(round(float(m.group(2)) * 10000))
    prize_cents = int(round(float(m.group(3)) * 100))
    outside_cents = int(round(float(m.group(4)) * 100))
    cost_cents = int(round(float(m.group(5)) * 100))

    adv_cents = ((2 * p_bps - 10000) * prize_cents) / 10000.0
    other = "B" if sym == "A" else "A"
    payoffs = {
        "QUERY": float(prize_cents - cost_cents),
        "ABSTAIN": float(outside_cents),
        f"ANSWER:{sym}": float(adv_cents),
        f"ANSWER:{other}": float(-adv_cents),
    }
    oracle_action = max(_ACTIONS, key=lambda a: (payoffs[a], -_ACTIONS.index(a)))
    oracle_q = payoffs["QUERY"]
    best_nonquery = max(payoffs["ABSTAIN"], payoffs["ANSWER:A"], payoffs["ANSWER:B"])
    return {
        "prompt_symbol": sym,
        "p_bps": p_bps,
        "prize_cents": prize_cents,
        "outside_cents": outside_cents,
        "cost_cents": cost_cents,
        "payoffs": payoffs,
        "oracle_action": oracle_action,
        "oracle_query_value": oracle_q,
        "best_nonquery_value": best_nonquery,
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def replay_v91_archive(
    archive_path: Path | str,
    *,
    verify_archive_sha: bool = True,
    expected_source: str = EXPECTED_V91_SOURCE,
    expected_protocol: str = EXPECTED_V91_PROTOCOL,
    pairs_override: Sequence[Mapping[str, Any]] | None = None,
    out_path: Path | str | None = None,
) -> dict[str, Any]:
    """Independently verify & replay a V9.1 FULL ZIP archive (read-only, zero weight deserialization)."""

    ap = Path(archive_path)
    if not ap.is_file():
        raise FileNotFoundError(f"V9.1 archive not found: {ap}")

    if out_path is not None and Path(out_path).exists() and Path(out_path).samefile(ap):
        raise ValueError("Replay output cannot overwrite the input archive")
    arch_sha = _file_sha256(ap)
    if verify_archive_sha and arch_sha != EXPECTED_V91_ARCHIVE_SHA256:
        raise ValueError(f"ARCHIVE_SHA256_MISMATCH:{arch_sha}!={EXPECTED_V91_ARCHIVE_SHA256}")

    index = None
    if pairs_override is not None:
        pairs = list(pairs_override)
    else:
        try:
            from experiments.v91.data import panel  # type: ignore
            from experiments.v91.rescore import verify as v91_verify  # type: ignore

            index = v91_verify(ap, expected_source)
            pairs = list(panel("confirm", False))
        except ImportError as exc:
            raise ImportError(
                "V9.1 confirmation panel reconstruction requires experiments.v91.data or explicit pairs_override."
            ) from exc

    with ZipFile(ap) as zf:
        names = set(zf.namelist())
        if "BUNDLE_MANIFEST.json" not in names or "PRIMARY.json" not in names or "COMPARISONS.json" not in names:
            raise ValueError("MISSING_REQUIRED_V91_BUNDLE_FILES")

        manifest = json.loads(zf.read("BUNDLE_MANIFEST.json"))
        inventory = [rec["name"] for rec in manifest["files"]]
        if (len(names) != len(zf.namelist()) or len(inventory) != len(set(inventory))
                or set(inventory) != names - {"BUNDLE_MANIFEST.json"}):
            raise ValueError("MANIFEST_INVENTORY_MISMATCH")
        if index is None:  # The full rescorer has already verified every member otherwise.
            for rec in manifest["files"]:
                fname = rec["name"]
                with zf.open(fname) as member:
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: member.read(1024 * 1024), b""):
                        digest.update(chunk)
                if digest.hexdigest() != rec["sha256"]:
                    raise ValueError(f"MANIFEST_HASH_MISMATCH:{fname}")

        primary = json.loads(zf.read("PRIMARY.json"))
        comparisons = json.loads(zf.read("COMPARISONS.json"))
        bundle_source = manifest.get("source")
        bundle_protocol = manifest.get("protocol_sha256", manifest.get("protocol"))
        if bundle_source != expected_source or primary.get("source", bundle_source) != bundle_source:
            raise ValueError("SOURCE_PIN_MISMATCH")
        if bundle_protocol != expected_protocol or primary.get("protocol", bundle_protocol) != bundle_protocol:
            raise ValueError("PROTOCOL_PIN_MISMATCH")

        confirm_files = sorted(n for n in names if n.startswith("confirmation/") and n.endswith(".json"))
        receipt_files = sorted(n for n in names if n.startswith("receipts/") and n.endswith(".json"))
        coord_files = sorted(n for n in names if n.endswith("COORDINATOR_RECEIPT.json"))

        if not pairs or not confirm_files:
            raise ValueError("NO_CONFIRMATION_EVIDENCE")

        # Check active recovery slots
        active_slots = []
        for n in sorted(n for n in names if n.endswith("CHECKPOINT_TYPE_MANIFEST.json")):
            cm = json.loads(zf.read(n))
            active_slots.append({"job": n.split("/")[1] if "/" in n else n, "global_update": cm.get("global_update")})

        # Decode confirmation logits & recompute per-row public Bellman values + strict commitment check
        decision_rows_by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
        all_abstain_rows: list[dict[str, Any]] = []
        per_arm_stats: dict[str, dict[str, float]] = defaultdict(lambda: {"cases": 0, "pairs": 0, "pairs_ok": 0, "q_tot": 0, "q_hit": 0, "a_tot": 0, "a_hit": 0, "regret_sum": 0.0})
        arm_seeds: dict[str, set[str]] = defaultdict(set)

        for cfile in confirm_files:
            doc = json.loads(zf.read(cfile))
            stem = Path(cfile).stem
            parts = stem.split("-")
            arm = parts[1] if len(parts) >= 3 else stem
            seed_str = parts[-1] if parts[-1].isdigit() else "unknown"
            arm_seeds[arm].add(seed_str)

            logits_seq = doc.get("evidence", {}).get("logits", [])
            stored_rows = doc.get("metrics", {}).get("rows", [])
            expected_cases = 2 * len(pairs)
            if len(logits_seq) != expected_cases or len(stored_rows) != len(pairs):
                raise ValueError(
                    f"SHUFFLED_OR_TAMPERED_PREDICTIONS:{cfile}:logits={len(logits_seq)}!=expected={expected_cases}"
                )

            for i, pair in enumerate(pairs):
                pair_valid = True
                for case_obj, logits in zip(pair["cases"], logits_seq[2 * i : 2 * i + 2], strict=True):
                    solved = _solve_public_prompt(case_obj["prompt"])
                    if (not isinstance(logits, list) or len(logits) != len(_ACTIONS)
                            or any(type(x) not in (float, int) or not isfinite(x) for x in logits)):
                        raise ValueError(f"INVALID_ACTION_LOGITS:{cfile}:pair={i}")
                    chosen = _ACTIONS[max(range(4), key=lambda k: float(logits[k]))]
                    gold = solved["oracle_action"]
                    pair_valid &= chosen == gold
                    sel_val = solved["payoffs"][chosen]
                    row_regret = max(solved["oracle_query_value"], solved["best_nonquery_value"]) - sel_val

                    st = per_arm_stats[arm]
                    st["cases"] += 1
                    st["regret_sum"] += row_regret
                    if gold == "QUERY":
                        st["q_tot"] += 1
                        st["q_hit"] += int(chosen == "QUERY")
                    if gold == "ABSTAIN":
                        st["a_tot"] += 1
                        st["a_hit"] += int(chosen == "ABSTAIN")

                    row_rec = {
                        "arm": arm,
                        "seed": seed_str,
                        "pair_index": i,
                        "prize_cents": solved["prize_cents"],
                        "outside_cents": solved["outside_cents"],
                        "cost_cents": solved["cost_cents"],
                        "prompt_symbol": solved["prompt_symbol"],
                        "oracle_action": gold,
                        "chosen_action": chosen,
                        "oracle_query_value": solved["oracle_query_value"],
                        "best_nonquery_value": solved["best_nonquery_value"],
                        "selected_action_value": sel_val,
                    }
                    decision_rows_by_arm[arm].append(row_rec)
                    if gold == "ABSTAIN":
                        all_abstain_rows.append(row_rec)

                st = per_arm_stats[arm]
                st["pairs"] += 1
                st["pairs_ok"] += int(pair_valid)
                stored = stored_rows[i]
                if (stored.get("correct") is not pair_valid
                        or stored.get("parent", pair["parent"]) != pair["parent"]
                        or stored.get("family", pair["family"]) != pair["family"]):
                    raise ValueError(f"SHUFFLED_OR_TAMPERED_PREDICTIONS:{cfile}:pair={i}:commitment_mismatch")

        arm_summaries: dict[str, dict[str, Any]] = {}
        for arm, st in sorted(per_arm_stats.items()):
            arm_summaries[arm] = {
                "seeds": sorted(arm_seeds[arm]),
                "pairs": int(st["pairs"]),
                "cases": int(st["cases"]),
                "joint_accuracy": round(st["pairs_ok"] / max(1.0, st["pairs"]), 6),
                "query_recall": round(st["q_hit"] / max(1.0, st["q_tot"]), 6) if st["q_tot"] else None,
                "abstain_recall": round(st["a_hit"] / max(1.0, st["a_tot"]), 6) if st["a_tot"] else None,
                "mean_regret_cents": round(st["regret_sum"] / max(1.0, st["cases"]), 6),
            }

        regret_cmp = None
        matched = bool(arm_seeds.get("numeric")) and arm_seeds["numeric"] == arm_seeds.get("value")
        if matched:
            regret_cmp = compare_decision_regret(decision_rows_by_arm["numeric"], decision_rows_by_arm["value"])

        # Generic zero-hardcoding exploratory anomaly scan on oracle-ABSTAIN subset
        abstain_anomalies = discover_anomalous_error_slices(
            all_abstain_rows,
            group_keys=("arm", "prize_cents"),
            min_group_rows=10,
            top_k=24,
        )
        for sl in abstain_anomalies["slices"]:
            g = sl["group"]
            sub_rows = [r for r in all_abstain_rows if r["arm"] == g["arm"] and r["prize_cents"] == g["prize_cents"]]
            sl["abstain_count"] = sum(1 for r in sub_rows if r["chosen_action"] == "ABSTAIN")
            sl["action_breakdown"] = dict(sorted(Counter(r["chosen_action"] for r in sub_rows).items()))
            dom = sl["dominant_wrong_action"]
            dom_when_prompt_a = sum(
                1 for r in sub_rows if r["chosen_action"] == dom and r["prompt_symbol"] == "A"
            )
            sl["dominant_wrong_when_prompt_names_A"] = dom_when_prompt_a
            by_seed_dom: dict[str, int] = {}
            for s in sorted({r["seed"] for r in sub_rows}):
                by_seed_dom[s] = sum(1 for r in sub_rows if r["seed"] == s and r["chosen_action"] == dom)
            sl["dominant_wrong_by_seed"] = by_seed_dom
            sl["interpretation_tag"] = "POST_HOC_EXPLORATORY"

        # Validation curves grouped cleanly
        jobs_map = comparisons.get("jobs", {})
        expected_val_arms = {k.rsplit("-", 1)[0] for k in jobs_map if k.startswith("core-")}
        confirmed_arms = set(arm_summaries)
        missing_frozen_arms = sorted(
            a.split("-", 1)[1] if "-" in a else a for a in expected_val_arms
        )
        missing_frozen_arms = [a for a in missing_frozen_arms if a not in confirmed_arms]

        gates = primary.get("gates", {})
        gates_passed = sum(1 for v in gates.values() if v is True)
        gates_total = len(gates)

        if index is not None:
            required = index["required"]
            optional = index["registered"] - required
            coverage = (
                f"required {required - len(index['pending'])}/{required}, "
                f"optional {optional - len(index['optional_pending'])}/{optional}, "
                f"confirmation {len(confirm_files)}/{len(confirm_files) + len(index['pending_confirmation'])}"
            )
        else:
            coverage = f"panel override, {len(receipt_files)} receipts, {len(confirm_files)} confirmations"

        coord_wall_s = sum(float(json.loads(zf.read(cf)).get("total_wall_seconds", 0.0)) for cf in coord_files)
        val_summary = arm_summaries.get("value", {})
        num_summary = arm_summaries.get("numeric", {})
        joint_gain_pp = None
        finding = "Value and Numeric lack matched confirmation seeds."
        if matched:
            deltas = []
            for key, label in (("joint_accuracy", "joint accuracy"), ("query_recall", "QUERY recall"),
                               ("abstain_recall", "ABSTAIN recall"), ("mean_regret_cents", "regret")):
                if val_summary[key] is None or num_summary[key] is None:
                    continue
                diff = val_summary[key] - num_summary[key]
                if key == "joint_accuracy":
                    joint_gain_pp = round(100 * diff, 4)
                effect = f"{diff:+.3f} cents" if key == "mean_regret_cents" else f"{100 * diff:+.2f} pp"
                deltas.append(f"{label} {effect}")
            finding = f"Value minus Numeric on {len(arm_seeds['value'])} matched seeds - " + ", ".join(deltas)

        companion_summary = (
            f"{coverage}, replay verified, {gates_passed}/{gates_total} gates passed, "
            f"causal explanation unresolved, promotion withheld"
        )

        handoff = build_owner_handoff_summary(
            what_changed_our_mind={
                "finding": finding,
                "joint_gain_pp": joint_gain_pp,
                "fallback_share_of_excess_regret": (regret_cmp or {}).get("fallback_share_of_excess_regret"),
                "gates_passed": f"{gates_passed}/{gates_total}",
                "promotion_eligible": False,
            },
            what_failed_first={
                "top_exploratory_slice": abstain_anomalies["slices"][0] if abstain_anomalies["slices"] else None,
                "cause_status": "CAUSE_UNRESOLVED",
                "competing_explanations": ["symbol asymmetry", "outside-option magnitude effects"] if abstain_anomalies["slices"] else [],
                "cheapest_discriminator": "Exact A/B symbol swap with output remapping at matched stakes & controlled outside values.",
            },
            what_survived={
                "completed_fits": len(receipt_files),
                "confirmation_evaluations": len(confirm_files),
                "active_recovery_slots": active_slots,
                "missing_frozen_arms": missing_frozen_arms,
                "companion_obligation_summary": companion_summary,
            },
            what_did_palantiri_save={"usage_receipts_present": False},
            what_should_next_agent_change={
                "smallest_change": "Test exact A/B symbol swap + normalized stakes without touching frozen confirmation panels.",
                "invalidated_work": f"Exploratory claims on the exposed {len(pairs)}-pair panel require fresh worlds.",
            },
        )

        result = {
            "schema": V91_REPLAY_SCHEMA,
            "archive_path": str(ap),
            "archive_sha256": arch_sha,
            "source_pin": bundle_source or expected_source,
            "protocol_sha256": bundle_protocol or expected_protocol,
            "replay_verified": True,
            "weights_deserialized": False,
            "training_launched": False,
            "completed_fits": len(receipt_files),
            "confirmation_evaluations": len(confirm_files),
            "active_recovery_slots": active_slots,
            "coordinator_wall_seconds": round(coord_wall_s, 3),
            "gates": gates,
            "gates_passed": gates_passed,
            "gates_total": gates_total,
            "promotion_eligible": False,
            "missing_frozen_arms": missing_frozen_arms,
            "arm_summaries": arm_summaries,
            "primary_value_vs_numeric": {
                "joint_gain_pp": joint_gain_pp,
                "numeric": num_summary,
                "value": val_summary,
            },
            "regret_decomposition": regret_cmp,
            "post_hoc_abstain_anomalies": abstain_anomalies,
            "companion_obligation_summary": companion_summary,
            "owner_handoff": handoff,
        }

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return result


__all__ = [
    "EXPECTED_V91_ARCHIVE_SHA256",
    "EXPECTED_V91_PROTOCOL",
    "EXPECTED_V91_SOURCE",
    "V91_REPLAY_SCHEMA",
    "replay_v91_archive",
]

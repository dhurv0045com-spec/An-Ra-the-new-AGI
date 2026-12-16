"""Pure-Python structural & scientific integrity checks for RESEARCH_KNOWLEDGE_REGISTRY v2.0."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MD_PATH = ROOT / "research" / "neon_hexcore_program" / "RESEARCH_KNOWLEDGE_REGISTRY.md"
JSON_PATH = ROOT / "research" / "neon_hexcore_program" / "RESEARCH_KNOWLEDGE_REGISTRY.json"


def test_registry_files_exist_and_are_portable() -> None:
    assert MD_PATH.exists(), f"Missing {MD_PATH}"
    assert JSON_PATH.exists(), f"Missing {JSON_PATH}"
    md = MD_PATH.read_text(encoding="utf-8")
    assert "file:///C:/" not in md, "Registry must never contain local Windows file:// links"
    assert "file:///" not in md, "Registry must use repo-relative paths, not file:// URIs"
    assert len(md) > 15_000, "Registry markdown is unexpectedly short"


def test_registry_required_sections_and_epistemic_taxonomy() -> None:
    md = MD_PATH.read_text(encoding="utf-8")
    required_tags = [
        "[PROVEN-MATH]",
        "[EMPIRICAL-SPECIALIZED]",
        "[PROMISING-NEURAL]",
        "[ENGINEERED-CAPABILITY]",
        "[FAILED-HYPOTHESIS]",
        "[IMPL-DEFECT]",
        "[UNRESOLVED]",
    ]
    for tag in required_tags:
        assert tag in md, f"Missing epistemic status tag: {tag}"

    required_headings = [
        "## 0. Cross-Branch Zero-Merge Access Protocol",
        "## 1. Epistemic Classification System",
        "## 2. Capability-Organized Knowledge Classification",
        "## 3. Transferable Donor Registry (`D01–D27`)",
        "## 4. Compatibility & Interference Map",
        "## 5. Negative-Knowledge, Counterexample & Defect Registry",
        "## 6. Prioritized Research Queue (`Q-P0` through `Q-P3`)",
        "## 7. Maintenance & Update Protocol",
    ]
    for h in required_headings:
        assert h in md, f"Missing required section heading: {h}"

    for branch in ["Elendril", "hitchhiker", "palantiri", "anra-hexcore", "neon/hexcore-grand-discovery"]:
        assert branch in md, f"Missing cross-branch accessibility reference for {branch}"


def test_every_discovery_has_8_structured_agent_fields() -> None:
    md = MD_PATH.read_text(encoding="utf-8")
    entries = re.split(r"(?=^#### `K-\d+\.\d+`)", md, flags=re.MULTILINE)
    discovery_blocks = [e for e in entries if e.startswith("#### `K-")]
    assert len(discovery_blocks) == 40, f"Expected 40 capability discoveries in markdown, found {len(discovery_blocks)}"

    required_fields = [
        "**Epistemic Status:**",
        "**What it does:**",
        "**How it works:**",
        "**Experimental evidence",
        "**Limitations:**",
        "**Dependencies:**",
        "**Exact source implementation:**",
        "**Integration & independent test protocol:**",
    ]
    for block in discovery_blocks:
        header = block.splitlines()[0]
        fields = list(required_fields)
        if not header.startswith("#### `K-7."):
            fields.append("**Mathematical foundations:**")
        for field in fields:
            assert field in block, f"Discovery {header} missing required field {field}"


def test_v2_single_primary_status_and_json_companion_consistency() -> None:
    md = MD_PATH.read_text(encoding="utf-8")
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))

    assert data["schema"] == "anra-knowledge-registry-v2.6"
    assert len(data["capability_domains"]) == 7
    assert len(data["transferable_donors"]) == 27
    assert data["counterexamples_count"] == 64
    assert data["refuted_hypotheses_count"] == 8
    assert data["defects_count"] == 24
    assert data["regressions_repaired_count"] == 7
    assert data["gauntlet_hexcore_testers_count"] == 19

    valid_tags = set(data["epistemic_tags"])
    required_v2_fields = [
        "primary_status",
        "supporting_evidence",
        "mathematical_validity",
        "empirical_scope",
        "implementation_maturity",
        "integration_readiness",
        "outstanding_dependencies",
        "known_limitations",
        "latest_verification_commit",
    ]
    total_entries = 0
    for dom in data["capability_domains"]:
        for entry in dom["entries"]:
            total_entries += 1
            for f in required_v2_fields:
                assert f in entry, f"Entry {entry['id']} missing v2.1 field '{f}'"
            assert isinstance(entry["primary_status"], str), f"Entry {entry['id']} primary_status must be a single string"
            assert entry["primary_status"] in valid_tags, f"Invalid primary_status on {entry['id']}"
            assert isinstance(entry["supporting_evidence"], list)
    assert total_entries == 40, f"Expected 40 entries in v2.6 JSON, got {total_entries}"
    json_ids = {e["id"] for dom in data["capability_domains"] for e in dom["entries"]}
    md_ids = set(re.findall(r"^#### `(K-\d+\.\d+)`", md, flags=re.MULTILINE))
    assert json_ids == md_ids, f"MD/JSON capability ID mismatch: {json_ids ^ md_ids}"

    # Honest readiness check: prototype-only donors must NOT claim READY_NOW!
    donor_map = {d["id"]: d for d in data["transferable_donors"]}
    for did in ("D03", "D13", "D14", "D15", "D16", "D18", "D19", "D20", "D21", "D22", "D24", "D25", "D26"):
        assert donor_map[did]["readiness"] == "PROTOTYPE_VERIFIED_NEEDS_GPU_REPLICATION", f"{did} overclaimed readiness!"
    assert donor_map["D23"]["readiness"] == "READY_NOW"
    assert donor_map["D27"]["readiness"] == "READY_NOW"
    assert donor_map["D01"]["readiness"] == "CONDITIONAL_LAYERWISE_ONLY"
    assert donor_map["D12"]["readiness"] == "OPT_IN_PYTORCH_STATIC_QUALIFIED"

    for donor in data["transferable_donors"]:
        assert f"**{donor['id']}**" in md, f"Donor {donor['id']} missing from markdown table"

    for ce_id in [
        "CE-9", "CE-10", "CE-14", "CE-15", "CE-25", "CE-26", "CE-29",
        "CE-30", "CE-31", "CE-32", "CE-33", "CE-34", "CE-35", "CE-36",
        "CE-37", "CE-38", "CE-39", "CE-40", "CE-41",
        "CE-42", "CE-43", "CE-44", "CE-45", "CE-46", "CE-47", "CE-48", "CE-49", "CE-50",
        "CE-51", "CE-52", "CE-53", "CE-54", "CE-55", "CE-56", "CE-57",
        "CE-58", "CE-59", "CE-60", "CE-61", "CE-62", "CE-63", "CE-64",
    ]:
        assert f"**{ce_id}**" in md, f"Critical counterexample {ce_id} missing from ledger"

    for def_id in [f"DEF-{i:02d}" for i in range(1, 25)]:
        assert f"**{def_id}**" in md, f"Defect {def_id} missing from defect ledger"
    assert "**REG-01..07**" in md, "Historical regression ledger missing from markdown"


if __name__ == "__main__":
    test_registry_files_exist_and_are_portable()
    print("[PASS] test_registry_files_exist_and_are_portable")
    test_registry_required_sections_and_epistemic_taxonomy()
    print("[PASS] test_registry_required_sections_and_epistemic_taxonomy")
    test_every_discovery_has_8_structured_agent_fields()
    print("[PASS] test_every_discovery_has_8_structured_agent_fields")
    test_v2_single_primary_status_and_json_companion_consistency()
    print("[PASS] test_v2_single_primary_status_and_json_companion_consistency")
    print("ALL RESEARCH KNOWLEDGE REGISTRY v2.6 INTEGRITY TESTS PASSED.")

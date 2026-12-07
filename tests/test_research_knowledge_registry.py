"""Pure-Python structural & scientific integrity checks for RESEARCH_KNOWLEDGE_REGISTRY."""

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
        "## 3. Transferable Donor Registry (`D01–D14`)",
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
    assert len(discovery_blocks) >= 17, f"Expected >= 17 capability discoveries, found {len(discovery_blocks)}"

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
        # Domain 7 infra entries may omit "Mathematical foundations", all scientific domains K-1..K-6 include it
        fields = list(required_fields)
        if not header.startswith("#### `K-7."):
            fields.append("**Mathematical foundations:**")
        for field in fields:
            assert field in block, f"Discovery {header} missing required field {field}"


def test_negative_knowledge_and_json_companion_consistency() -> None:
    md = MD_PATH.read_text(encoding="utf-8")
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))

    assert data["schema"] == "anra-knowledge-registry-v1.1"
    assert len(data["capability_domains"]) == 7
    assert len(data["transferable_donors"]) == 14
    assert data["counterexamples_count"] == 33
    assert data["refuted_hypotheses_count"] == 8
    assert data["defects_count"] == 12

    for donor in data["transferable_donors"]:
        assert f"**{donor['id']}**" in md, f"Donor {donor['id']} missing from markdown table"

    for ce_id in ["CE-9", "CE-10", "CE-14", "CE-15", "CE-25", "CE-26", "CE-29", "CE-30", "CE-31", "CE-32", "CE-33"]:
        assert f"**{ce_id}**" in md, f"Critical counterexample {ce_id} missing from ledger"

    for def_id in [f"DEF-{i:02d}" for i in range(1, 13)]:
        assert f"**{def_id}**" in md, f"Defect {def_id} missing from defect ledger"


if __name__ == "__main__":
    test_registry_files_exist_and_are_portable()
    print("[PASS] test_registry_files_exist_and_are_portable")
    test_registry_required_sections_and_epistemic_taxonomy()
    print("[PASS] test_registry_required_sections_and_epistemic_taxonomy")
    test_every_discovery_has_8_structured_agent_fields()
    print("[PASS] test_every_discovery_has_8_structured_agent_fields")
    test_negative_knowledge_and_json_companion_consistency()
    print("[PASS] test_negative_knowledge_and_json_companion_consistency")
    print("ALL RESEARCH KNOWLEDGE REGISTRY INTEGRITY TESTS PASSED.")

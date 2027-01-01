"""Generate the official Palantiri Level-10 pinned Kaggle 2xT4 notebook for Nova 1 & Nova 2 (`S20/S50/S100`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from anra_v5.planthir.notebooks import (
    build_pinned_kaggle_notebook,
    serialize_pinned_notebook,
    verify_pinned_notebook_bytes,
)

REPO_URL = "https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI.git"
DEFAULT_OUT = (
    Path(__file__).resolve().parents[1]
    / "notebooks"
    / "BALAH_JANUS_NOVA1_NOVA2_S20_S50_S100_KAGGLE_T4X2.ipynb"
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-commit", required=True)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    sha = str(args.source_commit).strip()
    nb = build_pinned_kaggle_notebook(
        source_commit=sha,
        title="BALAH · JANUS NOVA ONE & TWO — Deep 10-Pillar DIA v2 (6.5h 2xT4 · S20 / S50 / S100)",
        launch_command=[
            "python", "-B", "-m", "janus_nova_two.campaign",
            "--profile", "full",
            "--scales", "s20_s50_s100",
            "--source", sha,
            "--out", "/kaggle/working/JANUS_NOVA12",
            "--device", "auto",
            "--session-minutes", "660",
            "--export-reserve-minutes", "30",
            "--kaggle-input-root", "/kaggle/input",
        ],
        owner_authorized=True,
        repo_url=REPO_URL,
        repo_dir=f"/tmp/anra-nova12-src-{sha[:12]}",
        branch_name="BALAH",
        campaign_mode="FULL",
        session_minutes=660,
        output_root="/kaggle/working/JANUS_NOVA12",
        mirror_outputs_to_working=True,
        require_dual_gpu=True,
        preflight_commands=[
            ["python", "-B", "-m", "anra_v5.palantiri", "doctor"],
            ["python", "-B", "-m", "anra_v5.palantiri", "shield"],
            ["python", "-B", "-m", "anra_v5.palantiri", "scientific-shield"],
            ["python", "-B", "-m", "anra_v5.palantiri", "level10-shield"],
            ["python", "-B", "-m", "gauntlet", "selfcheck"],
            ["python", "-B", "-m", "gauntlet", "calibrate-v4"],
            ["python", "-B", "-m", "gauntlet", "calibrate-ivil"],
            ["python", "-B", "-m", "janus_nova_two.campaign", "--selfcheck"],
        ],
        working_export_globs=["*.zip", "*.sha256", "FINAL_STATUS.json", "GAUNTLET_GPU_SCORECARD.*", "GAUNTLET_LEADERBOARD.jsonl"],
    )

    # Append a rich final inspection cell printing Nova 1 vs Nova 2 scorecards across S20/S50/S100
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "id": "nova12-final-scorecard-cell",
        "metadata": {},
        "outputs": [],
        "source": [
            "if globals().get('OWNER_AUTHORIZED', False):\n",
            "    import json\n",
            "    from pathlib import Path\n",
            "    fs = Path(OUTPUT_ROOT) / 'NOVA12_CAMPAIGN_SCORECARD.json'\n",
            "    if fs.is_file():\n",
            "        data = json.loads(fs.read_text(encoding='utf-8'))\n",
            "        print('=== JANUS NOVA 1 & 2 FINAL SCORECARD ===')\n",
            "        print('Stage 2:', data.get('stage2_counts'), '| ADAPTER_ERROR:', data.get('stage2_has_adapter_error'))\n",
            "        for j in data.get('jobs', []):\n",
            "            gn = j.get('gauntlet_nova', {})\n",
            "            print(f\"{j['job_id']:22s} | params={j['param_count']:>11,d} | S1={j.get('stage1_counts')} | T1_gap={gn.get('T1_delta_shortcut_pp')} | T2_cf={gn.get('T2_counterfactual_both_pct')}% | T3_null={gn.get('T3_null_abstention_pct')}% | T4_wide={gn.get('T4_wide_d64_d96_pct')}% | T5_seq={gn.get('T5_chaotic_seq_pct')}% | T7_p2={gn.get('T7_continual_phase2_pct')}% | T8_causal={gn.get('T8_causal_do_abstain_pct')}% | T9_icl={gn.get('T9_icl_rule_induction_pct')}% | T10_rev_rec={gn.get('T10_belief_rev_and_recall_pct')}%\")\n",
        ],
    })

    raw = serialize_pinned_notebook(nb)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(raw)
    verify = verify_pinned_notebook_bytes(args.out, nb)
    assert verify["match"] is True, f"Notebook byte verification failed: {verify}"
    print(json.dumps({"notebook": str(args.out), "bytes": len(raw), "source_commit": sha, "verified": verify}, indent=2))


if __name__ == "__main__":
    main()

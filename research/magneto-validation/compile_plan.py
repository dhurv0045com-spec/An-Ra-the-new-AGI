"""Compile development scope with a separate pinned Palantiri checkout. No dispatch."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = "d89707676e8407b1f2f29d70db048d4eb885ea4b"
PLATFORM = "fedaea5f79a4b401cb8b65efaa6896f319e763ec"
SEEDS = [7,19,41]
# Block, scale, candidate, comparison arms, proposed primary endpoint.
STUDIES = [
    ("acquire","S3","tied_executor","rope qios full gru shuffled_witness bypass_only",
     "retrieval plus identified composition at depths 2, 16 and 32"),
    ("E01","S9","true_prefix","bijective collision_2to1 nonisometric terminal_only inverse_adapter per_example_shuffle",
     "IID, tied length +1/+2, cross-operator and adapter rescue"),
    ("E02","S9","lift","bptt so_only both_parities l2_l4_sham shuffled_catalyst",
     "unseen one-step and mixed word correctness, split by parity and conditioning"),
    ("E03","S9","canonical_transfer","scratch rescrambled low_rank frozen_permutation",
     "first sustained crossing, total sample ratio, retention drift, both curriculum orders"),
    ("E03-reverse","S9","canonical_transfer","scratch rescrambled low_rank frozen_permutation",
     "first sustained crossing, total sample ratio, retention drift, both curriculum orders"),
    ("E04","S20","post_project_replay_expand","joint_ce_value phased_orthogonal pre_project dead_expand replay_only post_only expansion_only no_replay",
     "old skill and new skill rates, drift on expansion, actual applied update leakage"),
    ("E05","S20","delta_sparse","attention recency delta_only additive_sham",
     "erasure and stack accuracy at 64 and 128, time and active bytes"),
    ("E06","S9","factored_dp","mlp myopic price_rule stale_price no_guard no_dp no_crn",
     "paired realized utility, costly false purchases, correct causal flips, stopping regret"),
    ("E06-large","S20","factored_dp","mlp myopic price_rule stale_price no_guard no_dp no_crn",
     "same decision rule at larger scale after the S9 gate"),
    ("X6","S20","graft","parent sham dense",
     "four-view joint accuracy and supported terminal success with donor ablation")
]


def compile_scope(platform):
    revision = subprocess.check_output(["git","rev-parse","HEAD"],cwd=platform,text=True).strip()
    if revision != PLATFORM:
        raise ValueError(f"Use Palantiri at {PLATFORM}")
    sys.path.insert(0,str(platform))
    from anra_v5.palantiri import compile_campaign_plan
    blocks, contrasts, arms, endpoints = [], [], {}, {}
    for block,scale,proposal,controls,endpoint in STUDIES:
        variants = [proposal,*controls.split()]
        names = [block+"_"+v for v in variants]
        for name,variant in zip(names, variants):
            arms[name] = dict(arm_id=name, architecture=variant, recipe=block)
        blocks.append(dict(block_id=block,arms=names,updates=1024,scale=scale))
        endpoints[block]=endpoint
        for control in names[1:]:
            contrasts.append(dict(block_id=block,control_arm=control,treatment_arm=names[0],endpoint=endpoint))
    spec = dict(campaign_id="magneto-development",source_commit=SOURCE,
                question="Does a learned route acquire, transfer and retain usable operations at matched cost?",
                rival="Lookup, identity leakage, oracle side information or conditioning explains the gain.",
                falsifier="An intervention-insensitive prediction or an equal matched control defeats attribution.",
                focus=["core","mechanism","transfer","measurement","delivery","decisions","confirmation"],
                arms=list(arms.values()),seeds=SEEDS,blocks=blocks,contrasts=contrasts,
                required_observables=["case_predictions","cost","checkpoint_hash","world_ids","intervention_effects"],
                interventions=["route_off","shuffled_evidence","matched_counterfactual"],
                exposure={"effective_batch":16,"precision":"fp32","unit":"logical optimizer update"})
    plan=compile_campaign_plan(spec)
    expected={(b["block_id"],a,s) for b in blocks for a in b["arms"] for s in SEEDS}
    actual={(j["block_id"],j["arm_id"],j["init_seed"]) for j in plan["jobs"]}
    assert expected==actual and len(actual)==len(plan["jobs"]) and plan["scope_audit"]["passed"]
    assert not plan["confirm_nominees"]
    payload = dict(status="DESIGN_ONLY",platform_commit=revision,source=SOURCE,
                   decisions=endpoints,protocol_sha256=plan["protocol_sha256"],
                   scope=plan["scope_audit"],job_count=len(actual),contrast_count=len(contrasts),
                   spec=plan["spec"],obligations=plan["obligations"],
                   jobs=plan["jobs"],confirm_nominees=plan["confirm_nominees"])
    (HERE/"development_plan.json").write_text(json.dumps(payload,indent=2)+"\n")
    print(len(actual),len(contrasts),plan["protocol_sha256"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("platform",type=Path)
    compile_scope(parser.parse_args().platform.resolve())

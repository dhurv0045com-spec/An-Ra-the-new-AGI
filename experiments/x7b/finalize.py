"""Independent final-stage scoring with a cohort lock and per-artifact restart."""
import json
from pathlib import Path
from statistics import mean
import time

import torch

from experiments.x7.analysis import rescore, paired_report
from experiments.x7.custody import digest, file_sha, write_json
from experiments.x7.design import SEEDS, FRESH, TOP
from experiments.x7.evaluation import evaluate_panel, evaluate_x7_five_learning_modes
from experiments.x7.trajectories import trajectory_panel
from .models import build_x7b_model


def _find(roots, ids, name):
    hits=[r/j/name for r in roots for j in ids if (r/j/name).is_file()]
    if not hits:
        raise FileNotFoundError(f"Missing {ids[0]}/{name}")
    if len(hits)>1 and len({file_sha(p) for p in hits})!=1:
        raise ValueError(f"Conflicting evidence for {ids[0]}/{name}")
    return hits[0]


def _json(p):
    return json.loads(p.read_text(encoding="utf8"))


def _verified_dev(p, receipt):
    if "records" in p:
        g=rescore(p)
        score=mean(g.values())
        if len(g)!=receipt["spec"]["dev_parents_per_family"]*22:
            raise ValueError("Incomplete development panel")
    else:
        # X6 S1 keeps group outcomes only. Preserve that lower evidence resolution.
        groups=p["group_records"]
        if len(groups)!=p["total_parent_groups"] or len({r["group_id"] for r in groups})!=len(groups):
            raise ValueError("Incomplete historical S1 groups")
        score=mean(r["joint_success"] for r in groups)
    if abs(score-receipt["score"])>1e-9:
        raise ValueError("Receipt/independent replay mismatch")
    return score


def development_contrasts(jobs, scores):
    """Within-seed observed differences. Incomplete comparisons retain their denominators."""
    def control(j):
        stage,arm=j["stage"],j["arm"]
        if stage=="S2":
            if j["recipe"]=="broad_fresh" and j["objective"].endswith("-x7b-v1"):
                return "pure-ce-x7b-v1-broad_fresh"
            return {"belief":"belief-ce","episodes":"episodes-ce","broad_fresh":"pure-ce",
                    "broad_belief_mixed":"pure-ce-x7b-v1-broad_belief_mixed"}.get(j["recipe"])
        if stage=="TRACE":return "trace_unrelated"
        if stage=="S3B":return "binding-BindingRead-Parallel" if arm=="binding-BindingRead" else "binding-Base"
        if stage=="S4":return "random_prefix_practice" if arm=="first_error_practice" else "broad_fresh"
        if stage in ("S3","S7"):
            return {"P-Ref+":"P-Ref+-Sham","C-READ+":"C-READ+-Single","C-REL+":"C-REL+-NoMessage",
                    "C-OP+":"C-OP+-DenseCtrl","C-CE+":"C-CE+-Sham","replicate-D-GRAFT+":"replicate-D-GRAFT+-Sham"}.get(arm,"Base")
        if stage=="S6":return "permuted-parent-replay" if arm=="parent-replay" else "D-GRAFT+-Sham"
        return None
    index={(j["stage"],j["arm"],j["seed"],j["scale"]):j["job_id"] for j in jobs}
    out={}
    for j in jobs:
        other=control(j)
        if not other or other==j["arm"]:continue
        comparator=index.get((j["stage"],other,j["seed"],j["scale"]))
        if not comparator:continue
        key="/".join((j["stage"],j["arm"],other,j["scale"]))
        run=out.setdefault(key,{"paired_deltas":{},"missing":[]})
        if j["job_id"] in scores and comparator in scores:
            run["paired_deltas"][str(j["seed"])]=scores[j["job_id"]]-scores[comparator]
        else:run["missing"].append(j["seed"])
    return out


def finalize(root, roots, jobs, status, *, device, deadline):
    root=Path(root)
    paths=list(dict.fromkeys([root,*(Path(p) for p in roots)]))
    paths=list(dict.fromkeys([*paths,*(p/"legacy_x7" for p in paths if (p/"legacy_x7").exists())]))
    jobs=[j.to_dict() if hasattr(j,"to_dict") else j for j in jobs]
    ids={j["job_id"] for j in jobs}
    if not ids or ids!=set(status):raise ValueError("Finalizer requires complete registry dispositions")
    stages={j["job_id"]:j["stage"] for j in jobs}
    terminal=all(v=="COMPLETE" or v.startswith("GATED_") for v in status.values())
    summary=dict(status="PARTIAL",confirmation_open=False,completed_training={},sealed={},comparisons={})
    def flush():
        write_json(root/"SCIENTIFIC_STATUS.json",summary)
        return summary
    folders={}
    selected={}
    for j in jobs:
        jid=j["job_id"]
        if status[jid]!="COMPLETE":continue
        if j.get("kind")=="evaluation":
            from .ladders import ladder_case
            panel=_json(_find(paths,[jid],"ladder.json"))
            receipt=_json(_find(paths,[jid],"receipt.json"))
            expected={r["case_id"]:r for level in j["levels"] for i in range(64)
                      for r in [ladder_case(j["arm"],level,j["seed"]*64+i)]}
            rows=panel["records"]
            if (receipt["artifact"]!=digest(panel) or len(rows)!=len(expected)
                or {r["case_id"] for r in rows}!=set(expected)):
                raise ValueError("Incomplete ladder: "+jid)
            count=0
            for row in rows:
                case=expected[row["case_id"]]
                exact=row["prediction"].strip()==case["target"]
                if row["prompt"]!=case["prompt"] or row["target"]!=case["target"] or row["correct"]!=exact:
                    raise ValueError("Ladder replay mismatch: "+jid)
                count+=exact
            if receipt["score"]!=count/len(rows):raise ValueError("Ladder score mismatch")
            summary.setdefault("verified_ladders",{})[jid]={"n":len(rows),"correct":count}
            continue
        if time.time()>deadline:return flush()
        # Prefer the new lineage. Historical fallback is restricted to engine-verified migration.
        candidates=[jid]
        try:receipt_path=_find(paths,candidates,"receipt.json")
        except FileNotFoundError:
            candidates=list(j.get("original_job_ids",[]))
            if not candidates:raise
            receipt_path=_find(paths,candidates,"receipt.json")
        r=_json(receipt_path)
        if r["id"] not in candidates or r["spec_sha256"]!=digest(r["spec"]) or r["state"]["step"]!=j["updates"]:
            raise ValueError("Bad result lineage: "+jid)
        ev=_json(_find(paths,candidates,f"dev-{j['updates']}.json"))
        summary["completed_training"][jid]=_verified_dev(ev,r)
        folders[jid]=candidates
        if j["stage"] in ("S5","S7","S5CE","S5Q"):selected[jid]=r
    summary["development_contrasts"]=development_contrasts(jobs,summary["completed_training"])
    if not terminal:return flush()
    if not selected:
        summary.update(status="COMPLETE",confirmation_disposition="NO_ELIGIBLE_CONFIRMATION_FITS")
        return flush()
    lock={"checkpoints":{k:r["checkpoint"] for k,r in selected.items()},"dispositions":status}
    lock_id=digest(lock)
    for p in paths:
        if (p/"X7B_CONFIRM_LOCK.json").exists() and _json(p/"X7B_CONFIRM_LOCK.json")!=lock:
            raise ValueError("Confirmation cohort changed after lock")
    write_json(root/"X7B_CONFIRM_LOCK.json",lock)
    summary["confirmation_open"]=True
    for jid,r in selected.items():
        outdir=root/jid
        model=None
        for kind in ("confirm","ood_transfer","confirm-trajectories","ood_transfer-trajectories","learning_modes"):
            file=kind+".json"
            try:
                path=_find(paths,[jid],"sealed-"+file)
            except FileNotFoundError:
                # Leave time to materialize a usable checkpoint and release manifest.
                if time.time()+300>=deadline:return flush()
                if model is None:
                    ck=_find(paths,folders[jid],r["checkpoint"]+".pt")
                    if file_sha(ck)!=r["checkpoint"]:raise ValueError("Confirmation checkpoint mismatch")
                    model=build_x7b_model(r["spec"]["arch"],r["spec"]["scale"],seed=r["spec"]["seed"]).to(device)
                    model.load_state_dict(torch.load(ck,map_location="cpu",weights_only=True)["model"])
                    model.eval()
                if kind=="learning_modes":
                    ev=evaluate_x7_five_learning_modes(model,device=device,seed=712093,panel_size=64)
                elif kind.endswith("-trajectories"):
                    ev=trajectory_panel(model,kind.split("-")[0],712093,64,device)
                else:
                    ev=evaluate_panel(model,kind,712093,64,device=device,batch_size=8)
                record=dict(lock=lock_id,checkpoint=r["checkpoint"],kind=kind,payload=ev,sha256=digest(ev))
                outdir.mkdir(parents=True,exist_ok=True);path=outdir/("sealed-"+file);write_json(path,record)
            record=_json(path)
            if (record["lock"],record["checkpoint"],record["kind"],record["sha256"])!=(lock_id,r["checkpoint"],kind,digest(record["payload"])):
                raise ValueError("Unverified sealed output "+jid+"/"+kind)
            if kind in ("confirm","ood_transfer") and len(rescore(record["payload"]))!=22*64:
                raise ValueError("Incomplete sealed panel")
        summary["sealed"][jid]=r["checkpoint"]
    # Only enter seed-level inference for complete, matched cohorts with sealed data.
    for stage in sorted(set(stages.values()) & {"S5","S5CE","S5Q","S7"}):
        cohort=[j for j in jobs if j["stage"]==stage and j["job_id"] in selected]
        seeds=FRESH if stage=="S7" else SEEDS
        for arch,control in zip(TOP,("P-Ref+-Sham","C-READ+-Single","C-REL+-NoMessage")):
            for split in ("confirm","ood_transfer"):
                def collect(which):
                    rows={}
                    for j in cohort:
                        a=(arch if which or stage!="S7" else control)
                        scale=("S50" if which and stage!="S7" else "S20")
                        if j["arch"]!=a or j["scale"]!=scale or j["seed"] not in seeds:continue
                        if j["seed"] in rows:raise ValueError("Ambiguous matched cohort")
                        rows[j["seed"]]=_json(_find(paths,[j["job_id"]],"sealed-"+split+".json"))["payload"]
                    return rows
                a,b=collect(True),collect(False)
                key=f"{stage}/{arch}/{split}"
                summary["comparisons"][key]=paired_report(a,b) if set(a)==set(b)==set(seeds) else {"status":"INCOMPLETE_OR_GATED"}
    for comparator in ("replicate-D-GRAFT+-Sham","replicate-D-GRAFT+-DenseCtrl","replicate-D-GRAFT+-Parent"):
        for split in ("confirm","ood_transfer"):
            def graft(arm):
                return {j["seed"]:_json(_find(paths,[j["job_id"]],"sealed-"+split+".json"))["payload"]
                        for j in jobs if j["stage"]=="S7" and j["arm"]==arm and j["job_id"] in selected}
            a,b=graft("replicate-D-GRAFT+"),graft(comparator)
            summary["comparisons"][f"S7/graft/{comparator}/{split}"]=(
                paired_report(a,b) if set(a)==set(b)==set(FRESH) else {"status":"INCOMPLETE_OR_GATED"})
    from anra_v5.planthir.design import holm_bonferroni_adjust
    ps={k:v["paired_seed_randomization_p"] for k,v in summary["comparisons"].items() if "paired_seed_randomization_p" in v}
    summary.update(status="COMPLETE",holm=holm_bonferroni_adjust(ps) if ps else {})
    return flush()


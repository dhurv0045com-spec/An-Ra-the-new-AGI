"""Reject unequal streams before computing any size comparison."""
from statistics import mean
from check20 import read,save,Bridge
from model21 import milestones,DOMAINS,OLD,BATCH
from eval21 import averages,criterion
from select22 import superior
from launch20 import transfer


def pair(a,b,mode):
    marks = milestones(mode)
    for state in (a,b):
        if state["step"]!=marks[-1] or state["cfg"]["batch"]!=BATCH:
            raise ValueError("Incomplete run")
        if [r["step"] for r in state["curve"]]!=marks:
            raise ValueError("Missing curve")
        for r in state["curve"]:
            if sum(r["counts"].values())!=r["step"]:
                raise ValueError("Incomplete ledger")
    for l,r in zip(a["curve"],b["curve"]):
        if l["stream"]!=r["stream"] or l["counts"]!=r["counts"]:
            raise ValueError("Unequal examples or curriculum")


def summarize(plan,root):
    rows,comparisons = [],[]
    for recipe,seed in sorted({(k,i) for s,i,k in plan["jobs"]}):
        reports,run = [],[]
        for size in (20,50):
            tag = f"x22-{size}-{seed}/{recipe}"
            dest = root/tag
            data = read(dest/"complete.json")
            cfg = data["cfg"]
            if (cfg["source"],cfg["recipe"],cfg["size"],cfg["seed"])!=(plan["source"],recipe,size,seed):
                raise ValueError("Job identity mismatch")
            run.append(data)
            test = read(dest/"last.json")
            keep = read(dest/"protected.json")
            if not all(r["cold_replay"] and r["weights"]==data[k] for r,k in ((test,"last"),(keep,"protected"))):
                raise ValueError("Cold replay missing")
            curve = data["curve"]
            def points(key):
                return [averages(r[key]) for r in curve]
            before = curve[0]["standard"]
            after = test["standard"]
            lost = {k:sum(bool(u) and not v for u,v in zip(before[k]["hits"],after[k]["hits"])) for k in OLD}
            row = dict(size=size,seed=seed,recipe=recipe,parameters=data["parameters"],
                    stream=data["stream"],seconds=data["seconds"],updates=data["step"],
                    examples=data["step"]*BATCH,selected=data["best_step"],lost=lost,
                    standard=points("standard"),backbone=points("backbone"),
                    plain=points("plain" if recipe=="x22" else "backbone"),
                    fresh=criterion(test["fresh"]),protected=criterion(keep["fresh"]),
                    validation=data["best"],stage1=data["stage1"],command4=test["commands"]["4"],
                    direct=test["extra"]["direct"]["exact"],search=test["extra"]["repair"]["exact"],
                    drift=test["extra"]["drift_repair"]["exact"],
                    transfer15=transfer(test["native"],15,"fixed"))
            rows.append(row)
            hits = {f"{k}/{i}":bool(h) for k in DOMAINS for i,h in enumerate(after[k]["hits"])}
            reports.append(dict(model_id=tag.replace("/","-"),device="cuda:0",case_outcomes=hits,
                training_metadata=dict(effective_batch_size=BATCH,attempted_updates=data["step"],
                successful_updates=data["step"],n_seeds=1,seed=seed)))
        pair(*run,plan["mode"])
        path = root/f"stage2-{recipe}-{seed}"
        path.mkdir(exist_ok=True)
        result = Bridge.run_v4_stage2_campaign(reports,out_dir=path)
        save(path/"stage2.json",result)
        if result["has_adapter_error"] or result["counts"]["FAIL"]:
            raise RuntimeError("Inspect failed Stage 2")
        small,large = rows[-2:]
        # Pick solely on validation. This is a fallback decision, not a 50M score.
        pick = large if superior(large["validation"],small["validation"]) else small
        def diff(key):
            return [l["balanced"]-s["balanced"] for s,l in zip(small[key],large[key])]
        comparisons.append(dict(seed=seed,recipe=recipe,stage2=result["counts"],delta50minus20=diff("standard"),
              network_delta50minus20=diff("backbone"),plain_delta50minus20=diff("plain"),chosen_size=pick["size"],chosen_step=pick["selected"],
              fresh_selected=pick["protected"],fresh_large=large["fresh"],fresh_small=small["fresh"]))
        print("Stage 2",recipe,seed,result["counts"],flush=True)
    if plan["mode"]=="full":
        for size in (20,50):
            pair(*(read(root/f"x22-{size}-2003"/k/"complete.json") for k in ("x21","x22")),plan["mode"])
    cohort = [r for r in comparisons if r["recipe"]=="x22"]
    means = []
    for size in (20,50):
        group = [r for r in rows if r["size"]==size and r["recipe"]=="x22"]
        def series(key):
            return [mean(r[key][i]["balanced"] for r in group) for i in (1,3,4)]
        means.append(dict(size=size,standard=series("standard"),backbone=series("backbone"),plain=series("plain"),
            fresh=mean(r["fresh"]["balanced"] for r in group),
            protected=mean(r["protected"]["balanced"] for r in group),
            double_positive_all=all(r["standard"][3]["balanced"]>r["standard"][1]["balanced"] for r in group)))
    save(root/"SUMMARY.json",dict(rows=rows,comparisons=comparisons,means=means,
         all_seeds_larger_wins=all(r["delta50minus20"][-1]>0 for r in cohort),
         coverage_summary="Numeric adapter and open synthetic worlds. No sealed cognitive measurements.",
         warnings=["GAUNTLET_NO_COGNITIVE_BENCHMARKS_MEASURED","GAUNTLET_MAJORITY_NOT_APPLICABLE"],
         scientifically_complete=False))

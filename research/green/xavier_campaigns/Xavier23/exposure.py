"""Emit the proposed X23 plan or check actual ledgers. Standard library only."""
import argparse
import json
from pathlib import Path

PAIRS = [(seed, recipe) for seed in (2003,2011) for recipe in ("reference","integrated")]
COUNT = ("successful_updates","real_windows","real_target_tokens","skill_episodes","total_presentations")


def require(condition,msg):
    if not condition:
        raise ValueError(msg)


def plan(cycles=7500):
    require(cycles>0 and cycles%20==0,"Use positive multiples of 20 curriculum cycles")
    jobs = []
    for size in (50,20):
        for seed,recipe in PAIRS:
            blocks = cycles if size==20 else cycles*5//2
            windows = blocks*4*128
            jobs.append(dict(id=f"x23-{size}-{seed}-{recipe}",size_m=size,seed=seed,recipe=recipe,
                successful_updates=blocks*5,real_windows=windows,real_target_tokens=128*windows,
                skill_episodes=blocks*128,total_presentations=blocks*5*128,
                shared_prefix_updates=cycles*5,
                checkpoints=[blocks*5*i//100 for i in (10,20,40,60,80,100)]))
    return dict(kind="targets_only",purpose="Not proof of execution",effective_batch=128,
                ratio_numerator=5,ratio_denominator=2,real_updates_per_skill_update=4,
                real_targets_per_window=128,jobs=jobs)


def audit(records,targets):
    # These are contract checks on supplied receipts. Reconstruct hashes and token counts
    # independently from original records in the final campaign audit.
    jobs=targets["jobs"]
    require(records.get("kind")=="measured","A plan is not a receipt")
    rows=records["jobs"]
    require(len(rows)==len(jobs) and {r["id"] for r in rows}=={r["id"] for r in jobs},"Missing or duplicate jobs")
    byid={r["id"]:r for r in rows}
    for j in jobs:
        r=byid[j["id"]]
        for k in ("seed","recipe","size_m","shared_prefix_updates"):
            require(r[k]==j[k],j["id"]+" mismatch "+k)
        for k in COUNT:
            require(type(r[k]) is int and r[k]>=j[k],j["id"]+" below target "+k)
        require(r["real_windows"]+r["skill_episodes"]==r["total_presentations"],"Incorrect totals")
        require(r["total_presentations"]==targets["effective_batch"]*r["successful_updates"],"Incorrect batch")
        require(r["real_target_tokens"]<=r["real_windows"]*targets["real_targets_per_window"],"Inflated token count")
        require(r["real_windows"]==4*r["skill_episodes"],"Curriculum ratio changed")
        require(r["real_windows"]%512==0,"Partial curriculum block")
        h=r["prefix_sha256"]
        require(isinstance(h,str) and len(h)==64 and all(c in '0123456789abcdef' for c in h),"Expected SHA-256")
    for seed,recipe in PAIRS:
        a,b=[byid[f"x23-{size}-{seed}-{recipe}"] for size in (20,50)]
        for k in COUNT:
            require(2*b[k]>=5*a[k],f"Below 2.5x on {seed}/{recipe}/{k}")
        require(a["prefix_sha256"]==b["prefix_sha256"],"Size-pair streams differ")
        require(a["successful_updates"]==a["shared_prefix_updates"],"20M endpoint differs from shared prefix")
    for seed in (2003,2011):
        require(len({r["prefix_sha256"] for r in rows if r["seed"]==seed})==1,"Algorithm-control prefix mismatch")
    return dict(ledger_contract_passed=True,jobs=len(rows),scientific_confirmation=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--cycles",type=int,default=7500)
    ap.add_argument("--check",type=Path)
    args=ap.parse_args()
    cfg=plan(args.cycles)
    print(json.dumps(audit(json.loads(args.check.read_bytes()),cfg) if args.check else cfg,indent=2))

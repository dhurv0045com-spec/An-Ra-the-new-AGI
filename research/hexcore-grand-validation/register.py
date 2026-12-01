"""Expand the preregistered contrasts. Job identifiers are independent of scheduling."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
HEX = "591d3c5a7fc5ef274fe8274e3f4ffbd51a37a2ae"
ELF = "07a3a189b6fb2a7f119aefe9e5d0c65cb37ce9fd"
FRESH = (101, 202, 303, 404, 505, 606)
GROUPS = {
    "G": ("automata", "Can a native system acquire both blind tasks and retain them?", "retrieval, L16, L32, forgetting, overflow, perplexity", ("rope", "gru", "residual", "qios", "scratchpad", "full")),
    "S": ("register+pointer+prose", "Does native grounding transfer across rules and scale?", "L32 both-correct, retrieval, LM perplexity", ("rope", "qios")),
    "F": ("register", "Do transport, witness selection and structural initialization interact?", "L32 accuracy; all seven signed factorial contrasts", tuple(f"{i:03b}" for i in range(8))),
    "R": ("automata", "Can dormant skills survive continued acquisition at finite capacity?", "old minus post accuracy; new_a and new_b accuracy; rank and bytes", ("finetune", "ewc", "fixed-null", "fixed-null-zero-wd", "dsr", "dsr-gated", "expand", "replay")),
    "D": ("exp3b", "Does witness placement explain short-training failure?", "original L2/L10 accuracy and perplexity", ("fixed", "varied", "anchor", "both")),
    "O": ("register", "Does certification bound transient growth at acceptable cost?", "norm, L32 accuracy, nonfinite updates and elapsed time", ("adamw", "muon", "certified")),
    "E": ("X6-broad", "Does transport improve grounded byte generation on the genuine R-Ref?", "supported semantic pair, renderer conjunction and donor-off sensitivity", ("parent", "graft", "sham", "dense")),
    "B": ("X2-D1-H", "Are pointer and relational reference outcomes reproduced?", "six-view scores and five-hop accuracy", ("P", "R")),
}
def jid(group, arm, scale, seed):
    return f"{group}-{arm}-{scale}-{seed}-{1000+seed}"

def build():
    jobs = []
    for group, (data, hypothesis, endpoints, arms) in GROUPS.items():
        scales = {"S": ("S3","S9","S20"), "E": ("S20",), "B": ("S20",), "D": ("original",)}.get(group, ("S3",))
        for scale in scales:
            for arm in arms:
                seeds = (0,) if group == "D" else (7, 19, 41)
                if group in ("G","R","E","S"):
                    seeds += FRESH
                for seed in seeds:
                    parent = jid("G","qios",scale,seed) if group == "R" else None
                    comparison = {"G": ("rope","gru"),"S": ("rope",),"R": ("finetune","fixed-null"),"E": ("parent","sham","dense"),"B": ("P","R"),"O": ("adamw","muon"),"D": ("fixed",),"F": tuple(a for a in arms if sum(x!=y for x,y in zip(a,arm))==1)}[group]
                    budget = 520 if group=="D" else 2368 if group=="B" else 500 if group=="R" else 1024
                    rule = "initial whole comparison" if seed in (7,0) else "replicate development-qualified contrast plus matched controls" if seed not in FRESH else "complete fresh locked cohort for selected contrast"
                    if group in ("B","D"): rule="original seeds and instrument; no confirmation tuning"
                    jobs.append(dict(id=jid(group,arm,scale,seed), group=group, arm=arm, hypothesis=hypothesis, dataset=data, scale=scale,
                        initialization_seed=seed, order_seed=1000+seed, updates=budget, adaptation_updates=500 if group=="G" else 0,
                        historical_seeds=[0,1,2,3,4] if group=="D" else None, parent=parent,
                        comparators=[jid(group,a,scale,seed) for a in comparison if a!=arm], endpoints=endpoints, admission=rule,
                        algorithm=arm if group=="O" else "pinned historical recipe" if group in ("D","B") else "AdamW + registered arm-specific changes",
                        mechanisms=arm, resource_profile=f"{group}/{arm}/{scale}", cost="on-device p90 profile times full horizon + measured eval/IO, with 25% margin",
                        memory="measured peak reserved < 85% device; exact auxiliary and continuation bytes",
                        artifacts=["job specification","source/data digests","trajectory","checkpoint lineage","public predictions","timing and receipt"],
                        interpretation="Apply registered family thresholds and matched comparisons in EXECUTION_SPEC.md; distinguish invalid, negative, inconclusive and deferred."))
    return dict(hexcore=HEX, elendril=ELF, profiles={"S3":[256,4,4,32],"S9":[304,8,4,64],"S20":[408,10,6,96]},jobs=jobs)

if __name__ == "__main__":
    artifact = build()
    ids = {row["id"] for row in artifact["jobs"]}
    assert len(ids)==len(artifact["jobs"])
    assert all(set(row["comparators"])<=ids and (not row["parent"] or row["parent"] in ids) for row in artifact["jobs"])
    (HERE/"EXPERIMENT_REGISTRY.json").write_text(json.dumps(artifact,indent=2)+"\n", encoding="utf-8")


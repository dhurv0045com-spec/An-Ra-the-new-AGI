"""Reconstruct the combined V9 owner report from the original FULL, on CPU only."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import io
import json
import math
import re
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import torch

from anra_v5.palantiri import verify_session_archive
from experiments.v9.analysis import effects
from experiments.v9.data import training
from experiments.v9.evaluation import panel, replay, challenges, comp_panel
from experiments.v9.plan import BY_ID, JOBS, PARTS, PROTOCOL, SEEDS, UPDATES, scope
from experiments.v9.readout import ACTIONS, factor
from experiments.v9.scoring import contrast, oracle
from experiments.v9.train import create, identity
from gauntlet.contracts import canonical_sha256
from tools.a13_inference_repair import _model_param_sha256

SOURCE = "66c9cfbea832cd97a3a7b433afb86075e39cbb10"
ARCHIVE = "32f69d23499c43bd1f5c3a84e9ded3e3b5e1c6c00906b2bf39d0f3dd2d54ff90"


def require(ok, what):
    if not ok:
        raise ValueError(what)


def calc_area(curve):
    return math.fsum((b-a)*(curve[str(a)]+curve[str(b)])/16
                     for a, b in zip((0, 1, 2, 4), (1, 2, 4, 8)))


def analyze_panel(items, actions):
    """Count both views, preserving pair identity and the two answer labels."""
    counts, confusion = defaultdict(Counter), defaultdict(Counter)
    require(len(actions) == 2*len(items), "response count")
    for i, p in enumerate(items):
        gold = [c["target"] for c in p["cases"]]
        pred = actions[2*i:2*i+2]
        f = counts[p["family"]]
        f["pairs"] += 1
        f["both"] += int(pred == gold)
        f["one"] += int(sum(g == a for g,a in zip(gold,pred)) == 1)
        f["switch"] += int(pred[0] != pred[1])
        if "QUERY" in gold:
            j = gold.index("QUERY")
            f["cheap_query"] += int(pred[j] == "QUERY")
            f["expensive_query"] += int(pred[1-j] == "QUERY")
            f["right_direction"] += int(pred[j] == "QUERY" and pred[1-j] != "QUERY")
            f["reversed"] += int(pred[j] != "QUERY" and pred[1-j] == "QUERY")
        for g,a in zip(gold,pred):
            confusion[g][a] += 1
    return dict(families=counts, confusion=confusion)


def validate_score(j, rec, split):
    result = replay(j, rec["evidence"], False, split)
    if "diagnostics" in result:
        d = result["diagnostics"]
        d["normalized_area"] = {k: calc_area(v) for k,v in d["demonstration_curves"].items()}
    require(result == rec["metrics"], "cold rescore "+j.id)
    return result


def baselines(items):
    """Exploratory reference policies read only public probability, prize and fee."""
    out = {}
    for buy in (False, True):
        actions, regrets = [], []
        for p in items:
            for row in p["cases"]:
                prompt = row["prompt"]
                label = prompt[2]
                prior = float(prompt.split("=")[1].split(";")[0])
                if prior < .5:
                    label = "A" if label == "B" else "B"
                prize = round(100*float(prompt.split("Correct +")[1].split(",")[0]))
                action = "QUERY" if buy and factor(prompt)[1] < prize else "ANSWER:"+label
                values = oracle(prompt)
                regrets.append(max(values.values())-values[action])
                actions.append(action)
        by_family = analyze_panel(items, actions)["families"]
        out["fee_below_prize" if buy else "majority"] = dict(
            joint=sum(f["both"] for f in by_family.values())/len(items),
            regret_cents=mean(regrets), families=by_family)
    return out


def streams(records):
    # Regenerate only one copy per randomization group. Check every job against it.
    stats = {}
    comp_test = {r["prompt"] for r in comp_panel(False)}
    test = {c["prompt"] for split in ("validation", "confirm")
            for stakes in ([False, True] if split == "validation" else [False])
            for p in panel(split, stakes, False) for c in p["cases"]}
    for schedule in ("S0", "S1", "fixed", "variable"):
        stats[schedule] = {}
        for seed in SEEDS:
            prompts, comp, costs, expected = set(), set(), set(), []
            for step in range(UPDATES):
                stream = []
                for micro in (2*step, 2*step+1):
                    a, b = training(seed, micro, schedule)
                    prompts.update(c["prompt"] for c in a)
                    comp.update(c["prompt"] for c in b)
                    costs.update(factor(c["prompt"])[1] for c in a)
                    stream.extend([[c["prompt"], c["target"]] for c in a+b])
                expected.append(canonical_sha256(stream))
            for j in JOBS:
                if (j.schedule, j.seed) == (schedule, seed):
                    require([h["stream"] for h in records[j.id]["history"]] == expected, j.id+" stream")
            stats[schedule][seed] = dict(unique_voi=len(prompts), unique_comp=len(comp),
                test_prompt_overlap=len(test & prompts), composition_overlap=len(comp_test & comp),
                max_cost_cents=max(costs))
    return stats


@torch.inference_mode()
def intervention(j, model, rec):
    """Post-hoc replay only on internal validation. Clamp price sensitivity without retraining."""
    items = panel("validation", False, False)
    prompts = [c["prompt"] for p in items for c in p["cases"]]
    def predict(texts):
        return torch.cat([model(texts[i:i+8]) for i in range(0,len(texts),8)])
    logits = predict(prompts)
    padded = [re.sub(r"(?<==)(0\.\d\d);", r"\g<1>00;", p) for p in prompts]
    require(all(a != b and oracle(a)==oracle(b) for a,b in zip(prompts,padded)), "render mismatch")
    fee = torch.tensor([factor(p)[1]/100 for p in prompts])[:, None]
    slopes = (model.price.weight.flatten() if j.mode == "free" else
              torch.tensor([-torch.nn.functional.softplus(model.log_scale).item(), 0., 0., 0.]))
    baseline = logits - fee*slopes
    def assess(scores):
        pred = [ACTIONS[i] for i in scores.argmax(1).tolist()]
        correct = [a == c["target"] for a,c in zip(pred, (c for p in items for c in p["cases"]))]
        return dict(both=sum(x and y for x,y in zip(correct[::2], correct[1::2])),
                    identical_to_record=sum(x == y for x,y in zip(pred,rec["evidence"]["actions"])))
    return dict(slopes=slopes.tolist(), original=assess(logits), padded=assess(predict(padded)),
                zero=assess(baseline),
                fixed=assess(baseline+fee*torch.tensor([-math.log(2),0.,0.,0.])))


def check_weights(z, j, rec):
    name = ("nominees/" if j.nominee else "weights/")+j.id+".pt"
    blob = z.read(name)
    require(hashlib.sha256(blob).hexdigest() == rec["weights"], name)
    obj = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    require(obj["spec"] == rec["spec"], name+" identity")
    model = create(j, j.scale, torch.device("cpu")).eval()
    initial = model.price.weight.detach().flatten().tolist() if j.nominee and j.mode=="free" else None
    require(sum(p.numel() for p in model.parameters()) == rec["parameters"], name+" parameters")
    model.load_state_dict(obj["model"], strict=True)
    require(_model_param_sha256(model) == rec["params_sha256"], name+" parameter hash")
    if j.nominee:
        item = intervention(j, model, rec)
        require(_model_param_sha256(model) == rec["params_sha256"], name+" mutation")
        return dict(initial_free_slopes=initial, **item)


def summarize(j, r):
    m, h = r["metrics"], r["history"]
    d = m.get("diagnostics", {})
    row = {k:v for k,v in m.items() if k not in ("rows", "diagnostics")}
    row.update({k:v for k,v in d.items() if k!="demonstration_curves"})
    row.update(parameters=r["parameters"], early_loss=mean(x["loss"] for x in h[:32]),
               late_loss=mean(x["loss"] for x in h[-32:]), retries=sum(x["overflows"] for x in h),
               halt_positive=sum(x["halt_targets"] for x in h),
               seconds=round(r["elapsed"], 3))
    if "controller" in r["evidence"]:
        row["controller_actions"] = dict(Counter(a for t in r["evidence"]["controller"] for a in t["actions"]))
    return row


def main(path):
    torch.set_num_threads(2)
    verified = verify_session_archive(path, expected_source_commit=SOURCE, require_sidecar_sha256=False)
    require(verified["archive_sha256"] == ARCHIVE, "unexpected study")
    with ZipFile(path) as z:
        def read(k):
            return json.loads(z.read(k+".json"))
        idx, primary = read("INDEX"), read("PRIMARY")
        require(idx["source"] == SOURCE and idx["protocol"] == PROTOCOL and idx["part"]=="B2"
                and idx["status"] == verified["campaign_status"] == "COMPLETE"
                and idx["combined"] and not idx["tiny"] and idx["stage_complete"]
                and not any(idx[k] for k in ("failures","pending","pending_confirmation","active_slots"))
                and idx["obligations"]["scientifically_complete"]
                and sorted(idx["completed"]) == sorted(BY_ID)
                and idx["registry"] == {j.id:asdict(j) for j in JOBS}, "index")
        require(len([p for p in z.namelist() if p.endswith(".pt")]) == 110, "weights")
        recs, checks, arms, worlds = {}, {}, {}, {}
        confirmed = defaultdict(dict)
        noms = {}
        for j in JOBS:
            r = read("receipts/"+j.id)
            recs[j.id] = r
            require(r["spec"] == identity(j, SOURCE) and not r["profile"]
                    and r["digest"] == canonical_sha256({k:v for k,v in r.items() if k!="digest"})
                    and [x["update"] for x in r["history"]] == list(range(1, UPDATES+1))
                    and r["optimizer"] == "AdamW" and r["optimizer_ownership_verified"], j.id)
            validate_score(j, r, "validation")
            probe = check_weights(z, j, r)
            arms.setdefault(j.signature, {})[j.seed] = summarize(j, r)
            if j.nominee:
                checks[j.id] = probe
                c = read("confirmation/"+j.id)
                require(c["weights"] == r["weights"] == r["nominee"], j.id+" lineage")
                noms[j.id] = c["weights"]
                score = validate_score(j,c,"confirm")
                confirmed[j.mode][j.seed] = score["rows"]
                worlds[j.id] = analyze_panel(panel("confirm", False, False), c["evidence"]["actions"])
                worlds[j.id]["regret_cents"] = score["regret_cents"]
        require(read("CONFIRM_READY") == {k:r["digest"] for k,r in recs.items()}, "readiness")
        require(read("CONFIRM_LOCK")["confirmation_receipt"]["evaluated_checkpoints"] == noms, "nominees")
        require({k:hashlib.sha256(z.read("confirmation/"+k+".json")).hexdigest()
                 for k in noms} == primary["evidence"], "confirmation hashes")
        expected = contrast(confirmed["full"], confirmed["free"])
        require(all(primary[k]==v for k,v in expected.items()), "primary contrast")
        require(primary["passed"] is False and primary["eligible_for_review"] is False, "decision")
        pairs = read("COMPARISONS")["effects"]
        actual = effects(recs)
        require(len(pairs)==len(actual)==37, "effects count")
        for a,b in zip(actual,pairs):
            a["mean"] = {k:math.fsum(d[k] for d in a["by_seed"].values())/5 for k in a["mean"]}
            require(a==b, "contrast mismatch")
        print("Weights, confirmations and paired contrasts checked.", flush=True)
        sessions = {}
        for name in PARTS:
            prefix, = [p[:-len("/PREFLIGHT.json")] for p in z.namelist()
                       if p.startswith("sessions/"+name+"-") and p.endswith("/PREFLIGHT.json")]
            plan = read(prefix+"/SESSION_ADMISSION_PLAN")
            require(sorted(plan["admitted_job_ids"])==sorted(j.id for j in scope(name)), name)
            session = {}
            for mode in (["profile","chain","confirm"] if name=="B2" else ["profile","chain"]):
                coord = read(prefix+"/"+mode+"/COORDINATOR_RECEIPT")
                require(coord["status"]=="COMPLETE" and len(coord["workers"])==2
                        and all(w["exit_code"]==0 for w in coord["workers"]), name+" lanes")
                session[mode+"_seconds"] = coord["total_wall_seconds"]
            session.update(estimate_minutes=plan["estimated_wall_minutes"],
                mean_step_seconds=mean(h["seconds"] for j in scope(name) for h in recs[j.id]["history"]),
                lane_counts=Counter(recs[j.id]["physical"] for j in scope(name)))
            sessions[name] = session
        groups = defaultdict(list)
        for k,r in recs.items():
            groups[r["params_sha256"]].append(k)
        demos = challenges(False)[1]
        curves = {}
        for key in recs["B-full-fixed-ce-41"]["metrics"]["diagnostics"]["demonstration_curves"]:
            ds = [r["metrics"]["diagnostics"] for k,r in recs.items() if k.startswith("B-")]
            curves[key] = dict(accuracy={n:mean(d["demonstration_curves"][key][str(n)] for d in ds)
                                        for n in (0,1,2,4,8)},
                               area=mean(d["normalized_area"][key] for d in ds))
        suffix_changes = {}
        for seed in SEEDS:
            left, right = [recs[f"A-{mode}-S0-ce-{seed}"] for mode in ("cents", "full")]
            require(left["params_sha256"] == right["params_sha256"], "S0 parameter match")
            for p, a, b in zip((c for pair in panel("validation",False,False) for c in pair["cases"]),
                               left["evidence"]["actions"], right["evidence"]["actions"], strict=True):
                band = "below_one" if factor(p["prompt"])[1] < 100 else "at_least_one"
                counts = suffix_changes.setdefault(band, Counter())
                counts["views"] += 1
                counts["changes"] += int(a != b)
        trace = panel("confirm", False, False)[2]
        example = dict(prompts=[c["prompt"] for c in trace["cases"]],
                       targets=[c["target"] for c in trace["cases"]],
                       actions={k:read("confirmation/"+k)["evidence"]["actions"][4:6] for k in noms})
        references = {k: baselines(panel(split, stakes, False)) for k, split, stakes in
                      [("A","validation",False), ("B","validation",True), ("primary","confirm",False)]}
        return dict(source=SOURCE, archive_sha256=ARCHIVE, bytes=path.stat().st_size, references=references,
                    protocol=PROTOCOL, sessions=sessions, fits=arms, primary=primary,
                    demonstration_curves=curves, s0_price_changes=suffix_changes, example=example,
                    confirmation=worlds, validation_price_probe=checks,
                    matched_parameter_groups=[v for v in groups.values() if len(v)>1],
                    peak_allocated_bytes=max(r["peak_bytes"] for r in recs.values()),
                    streams=streams(recs),
                    demo_unique_prompts={n:len({p for m,_,_,p,_ in demos if n==m}) for n in (0,1,2,4,8)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("full", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.full.resolve() == args.out.resolve():
        parser.error("Never overwrite the input archive")
    result = main(args.full)
    args.out.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n", encoding="utf-8")

"""Frozen-cohort follow-up on new native world IDs using matched fresh training seeds."""
import os
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from full_campaign import CONTROLS, fresh_ids
from learner import atomic_json, collate, digest, family_list, policy_for, recipe, restore
from models import build_model
from public_machine import example
from register import FRESH, build, jid
from reporting import exact_sign_flip, holm_adjust

WORLDS = 32
CASES = 4
WORLD_START = 9_142_000
DOMAIN = {"S": "native", "G": "native", "R": "donor", "E": "graft"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@torch.inference_mode()
def panel(model, job, device, split, *, worlds=WORLDS, cases=CASES):
    """One column per latent twin-world pair, with both renderers in each case."""
    result = {}
    tasks = ["composition", "retrieval"]
    if job["group"] in ("R", "G"):
        tasks.extend(("new_a", "new_b"))
    for family in family_list(job):
        values = []
        for pair in range(worlds // 2):
            sums = {"primary": [], "retrieval": [], "old": [], "nll": [], "tokens": []}
            for task in tasks:
                sums.setdefault(task, [])
                for depth in (2, 16, 32):
                    for side in (0, 1):
                        w = WORLD_START + 2 * pair + side
                        rows = [example(family, split, w, case, depth, task,
                                        renderer=r, policy=policy_for(job))
                                for case in range(cases) for r in (2, 3)]
                        ids, labels = collate(rows, device)
                        lm, answer = model(ids)
                        if not torch.isfinite(answer).all() or not torch.isfinite(lm).all():
                            raise ValueError("nonfinite frozen evaluation")
                        correct = answer.argmax(-1).eq(labels)
                        accuracy = correct.float().mean().item()
                        sums[task].append(accuracy)
                        if task == "composition" and depth == 32:
                            sums["primary"].append(correct.reshape(-1, 2).all(1).float().mean().item())
                        if task in ("retrieval", "composition") and depth in (16, 32):
                            sums["old"].append(accuracy)
                        target = ids[:, 1:].reshape(-1)
                        loss = F.cross_entropy(lm[:, :-1].reshape(-1, 256).float(), target,
                                               ignore_index=0, reduction="sum")
                        sums["nll"].append(loss.item())
                        sums["tokens"].append(int(target.ne(0).sum()))
            values.append({k: float(sum(v) if k in ("tokens","nll") else np.mean(v))
                           for k, v in sums.items()})
        result[family] = values
    return result


def estimate(left, right, metric, draws=10_000):
    """Resample matched training seeds jointly across families and paired world clusters."""
    def arrays(panels, name):
        return np.array([[[row[name] for row in by_family[f]] for f in sorted(by_family)]
                         for by_family in panels], dtype=float)
    lc = arrays(left, "tokens" if metric == "ppl" else metric)
    rc = arrays(right, "tokens" if metric == "ppl" else metric)
    ln = arrays(left, "nll") if metric == "ppl" else None
    rn = arrays(right, "nll") if metric == "ppl" else None
    def score(a, b, c, d):
        if metric == "ppl":
            # Log perplexity ratio, positive favors the candidate.
            return ((d.sum(-1) / b.sum(-1)) - (c.sum(-1) / a.sum(-1))).mean(-1)
        return (a - b).mean(axis=(-1,-2))
    by_seed = score(lc, rc, ln, rn)
    rng = np.random.default_rng(9143)
    seeds, families, pairs = lc.shape
    boot = []
    for start in range(0, draws, 250):
        n = min(250, draws - start)
        si = rng.integers(seeds, size=(n,seeds,1,1))
        fi = np.arange(families)[None,None,:,None]
        wi = rng.integers(pairs, size=(n,seeds,families,pairs))
        ix = (si,fi,wi)
        boot.extend(score(lc[ix],rc[ix],ln[ix] if ln is not None else None,
                          rn[ix] if rn is not None else None).mean(-1))
    return {"mean": float(by_seed.mean()), "lower": float(np.quantile(boot,.025)),
            "upper": float(np.quantile(boot,.975)), "paired_seed_differences":by_seed.tolist(),
            "p":exact_sign_flip(by_seed.tolist(),directional=True)}


def load_native(job, folder, identity, device):
    ck, ptr = restore(folder, "latest", device)
    if ck.get("identity") != identity:
        raise ValueError("frozen checkpoint identity mismatch")
    model = build_model(recipe(job)[0],job["scale"]).to(device)
    state = ck["model"]
    if hasattr(model, "retention"):
        layer = model.retention
        width = state["retention.w1"].shape[0]
        if width != layer.hidden_features:
            layer = type(layer)(layer.in_features, width, layer.out_features).to(device)
            model.retention = layer
        for name in ("q1", "q2"):
            setattr(layer, name, torch.empty_like(state["retention."+name]))
    model.load_state_dict(state)
    return model.eval(), ptr["sha256"]


def cached_panel(folder, split, condition, checkpoint_sha, evaluate):
    protocol = digest(__file__)
    cache = Path(os.environ["HEXCORE_PANEL_CACHE"]) / folder.name if "HEXCORE_PANEL_CACHE" in os.environ else folder
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / ("followup_" + protocol[:12] + "_" + split + "_" + condition + ".json")
    if path.is_file():
        saved = read(path)
        if saved.get("checkpoint_sha256") == checkpoint_sha and saved.get("protocol") == protocol:
            return saved["panel"]
    panel_values = evaluate()
    atomic_json(path, {"protocol":protocol, "checkpoint_sha256":checkpoint_sha,"panel":panel_values})
    return panel_values


def review_native(j, root, by_id, source, device):
    group = j["group"]
    arms = (j["arm"], *CONTROLS[group])
    scores = {arm: {"confirm": [], "transfer": []} for arm in arms}
    disabled = {"confirm": [], "transfer": []}
    custody = {}
    for seed in FRESH:
        parents = set()
        for arm in arms:
            job_id = jid(group,arm,j["scale"],seed)
            job = by_id[job_id]
            if group == "R":
                p = read(root/job_id/"receipt.json").get("parent_checkpoint_sha256")
                if not p:
                    raise ValueError("missing acquired-parent custody")
                parents.add(p)
            model, custody[job_id] = load_native(job,root/job_id,source+job_id,device)
            for split in scores[arm]:
                def measure(condition):
                    return cached_panel(root/job_id,split,condition,custody[job_id],
                                        lambda:panel(model,job,device,split))
                scores[arm][split].append(measure("on"))
                if arm == j["arm"] and hasattr(model,"disable_state_transport"):
                    model.disable_state_transport = True
                    try:
                        disabled[split].append(measure("off"))
                    finally:
                        model.disable_state_transport = False
                elif arm == j["arm"] and arm == "scratchpad":
                    # Remove only the two generated scratchpad tokens from the answer path.
                    saved_forward = model.forward
                    model.forward = model._encode
                    try:
                        disabled[split].append(measure("off"))
                    finally:
                        model.forward = saved_forward
            del model
        if len(parents) > 1:
            raise ValueError("retention arms do not share an acquired parent")
    primary = "old" if group == "R" else "primary"
    contrasts = {}
    passed = True
    p_values = []
    for arm in arms[1:]:
        contrasts[arm] = {}
        for split in disabled:
            a,b = scores[j["arm"]][split],scores[arm][split]
            metrics = [primary,"retrieval","ppl"] + (["new_a","new_b"] if group in ("R","G") else [])
            stats = {m:estimate(a,b,m) for m in metrics}
            contrasts[arm][split] = stats
            passed &= stats[primary]["lower"] > 0 and stats["retrieval"]["lower"] >= -.02
            passed &= stats["ppl"]["lower"] >= -np.log(1.02)
            passed &= all(stats[m]["lower"] >= -.02 for m in ("new_a","new_b") if m in stats)
            if split == "confirm":
                passed &= stats[primary]["mean"] >= .03
                p_values.append(stats[primary]["p"])
    causal = {}
    for split, off in disabled.items():
        if len(off) == len(FRESH):
            causal[split] = estimate(scores[j["arm"]][split],off,primary)
    passed &= len(causal)==2 and all(v["lower"] > 0 for v in causal.values())
    return {"candidate": j["id"], "checkpoint_sha256": custody, "contrasts": contrasts,
            "primary":primary, "path_on_minus_off":causal,
            "path":"two generated scratchpad tokens" if j["arm"]=="scratchpad" else "state transport",
            "passed_endpoint_gates":bool(passed),"intersection_p":max(p_values),
            "interpretation":"Within-checkpoint transport necessity; retention arm contrasts additionally require shared acquisition custody."}


@torch.inference_mode()
def graft_panel(model, ev, device, split):
    """Paired semantic edits x two renderers, public LM and retrieval action accuracy."""
    from collections import defaultdict
    all_rows = defaultdict(list)
    retrieval_rows = defaultdict(list)
    for fam in ev.X6_22_FAMILIES:
        all_cases = []
        for k in range(16):
            pair = ev.build_semantic_group(fam, motif_id=k % ev.X6_MOTIFS_PER_FAMILY,
                    instance_index=3000+k, rng_namespace="hexcore_followup_9142",
                    split="confirm" if split=="confirm" else "ood_transfer",
                    edit_type="E" if fam in ("X04","X05","X08","X09","X11") else "B",
                    renderer_pair=(2,3))
            all_cases.extend(pair)
        hits = [ev.evaluate_x6_policy_cases(model,all_cases,batch_size=8,
                device=str(device),renderer_override=r) for r in (2,3)]
        for i in range(0,len(all_cases),2):
            rows = all_cases[i:i+2]
            flags = [bool(h[n]["correct"]) for h in hits for n in (i,i+1)]
            retrieval = [bool(h[n]["correct"]) for h in hits for n in (i,i+1)
                         if all_cases[n]["private_gold"]["gold_op"]=="RETRIEVE"]
            if retrieval:
                retrieval_rows[fam].append({"retrieval":float(np.mean(retrieval))})
            total_nll = count = 0
            for row in rows:
                seq = [ev.UTF8.bos_id, *ev.UTF8.encode(row["prompt"])]
                ids = torch.tensor([seq[-model.max_ctx:]],device=device)
                pos,mask=ev.packed_layout(torch.zeros_like(ids),torch_module=torch)
                end = torch.tensor([ids.shape[1]-1],device=device)
                logp = model(ids,pos,mask,prompt_end_positions=end)["log_p_unified"]
                loss = F.nll_loss(logp[0,:-1].float(),ids[0,1:],reduction="sum")
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite X6 public prompt log likelihood")
                total_nll += loss.item()
                count += ids.shape[1]-1
            all_rows[fam].append({"primary":float(all(flags)), "nll":total_nll, "tokens":count})
    return dict(all_rows), dict(retrieval_rows)


def graft_review(j,root,by_id,device):
    from historical_worker import _historical_x6_modules, _install_qios_variant
    models, _, ev, _ = _historical_x6_modules()
    arms=(j["arm"], *CONTROLS["E"])
    scores={a:{"confirm":[],"transfer":[]} for a in (*arms,"donor_off")}
    hashes={}
    for seed in FRESH:
        for arm in arms:
            i=jid("E",arm,j["scale"],seed)
            make,_=_install_qios_variant(models,arm)
            model=make("R-Ref",j["scale"],seed=seed)
            rec=read(root/i/"receipt.json")["development_metrics"]
            hashes[i]=rec["custody_checkpoint_sha256"]
            models.restore_x6_custody_checkpoint(root/i/"x6"/"jobs"/i/"c",
                  ckpt_sha256=hashes[i], model=model, expected_spec_sha256=rec["spec_sha256"],
                  device=str(device))
            model.to(device).eval()
            for split in scores[arm]:
                def measure(condition):
                    return cached_panel(root/i,split,condition,hashes[i],
                                        lambda:graft_panel(model,ev,device,split))
                scores[arm][split].append(measure("on"))
                if arm==j["arm"]:
                    hook=model.hexcore_byte_proj.register_forward_hook(
                        lambda module, args, output: torch.zeros_like(output))
                    try:
                        scores["donor_off"][split].append(measure("off"))
                    finally:
                        hook.remove()
            del model
    contrasts={}
    passed=True
    pvalues=[]
    for arm in (*arms[1:],"donor_off"):
        contrasts[arm]={}
        for split in scores[arm]:
            left,right=scores[j["arm"]][split],scores[arm][split]
            primary=estimate([v[0] for v in left],[v[0] for v in right],"primary")
            metrics={"primary":primary}
            passed &= primary["lower"]>0
            if arm!="donor_off":
                ppl=estimate([v[0] for v in left],[v[0] for v in right],"ppl")
                # RETRIEVE prevalence varies across families. Each family gets equal weight.
                fams=sorted(left[0][1])
                if not fams:
                    raise ValueError("sealed X6 panel contains no oracle-labelled RETRIEVE action")
                retrieval={}
                for f in fams:
                    retrieval[f]=estimate([{f:v[1][f]} for v in left],
                                          [{f:v[1][f]} for v in right],"retrieval")
                passed &= all(v["lower"]>=-.02 for v in retrieval.values()) and ppl["lower"]>=-np.log(1.02)
                metrics.update(retrieval_by_family=retrieval,ppl=ppl)
                if split=="confirm":
                    pvalues.append(primary["p"])
                    passed &= primary["mean"]>=.03
            contrasts[arm][split]=metrics
    return {"candidate":j["id"],"checkpoint_sha256":hashes,"contrasts":contrasts,
            "primary":"all four strict generated answers across base/edit and renderers 2/3",
            "causal_intervention":"zero the learned donor projection entering the generated byte distribution",
            "passed_endpoint_gates":bool(passed),"intersection_p":max(pvalues)}


def _run(root, lane):
    if not (root/"cohort.json").is_file():
        return {"status":"INCONCLUSIVE","reason":"Missing development-locked cohort.json."}
    lock = read(root/"cohort.json")
    jobs = build()["jobs"]
    by_id = {j["id"]:j for j in jobs}
    winners = [by_id[w] for w in lock["winners"]]
    if not winners:
        return {"status":"NO_NOMINATED_CANDIDATE"}
    domains = [DOMAIN[j["group"]] for j in winners]
    if len(domains)!=len(set(domains)) or any(j["initialization_seed"]!=7 or
            j["arm"] in CONTROLS[j["group"]] for j in winners):
        raise ValueError("invalid development cohort")
    required = fresh_ids(winners,jobs)
    if required != set(lock["required"]):
        raise ValueError("cohort membership differs from registered fresh controls and parents")
    source = read(root/"implementation.json")["commit"]
    for i in sorted(required):
        r = read(root/i/"receipt.json")
        identity = r.get("identity")
        if identity is None and by_id[i]["group"] in ("G", "S", "R"):
            identity = read(root/i/"latest.json").get("identity")
        if (identity!=source+i or r.get("status")!="COMPLETE" or
                r.get("complete_registered_job") is not True):
            raise ValueError("incomplete or mismatched training receipt " + i)
    device = torch.device(f"cuda:{lane}" if torch.cuda.is_available() else "cpu")
    claims = {}
    p = {d:1. for d in ("native","donor","graft")}
    for winner in winners:
        domain = DOMAIN[winner["group"]]
        if domain=="graft":
            item = graft_review(winner,root,by_id,device)
        else:
            item = review_native(winner,root,by_id,source,device)
        p[domain] = item["intersection_p"]
        claims[domain] = item
    for d,adjusted in holm_adjust(p).items():
        if d in claims and "passed_endpoint_gates" in claims[d]:
            item = claims[d]
            item["holm_p"] = adjusted
            item["decision"] = ("SUPPORTED_ON_FOLLOWUP_PANEL" if adjusted<=.05 and
                                item["passed_endpoint_gates"] else "SUPPORT_UNESTABLISHED")
    return {"status":"COHORT_REVIEWED","seeds":list(FRESH),"world_start":WORLD_START,
            "worlds_per_family":WORLDS,"cases_per_world":CASES,"claims":claims}


def run(evidence, output=None, *, lane=0):
    try:
        result = _run(Path(evidence),lane)
    except (FileNotFoundError, KeyError, ValueError, RuntimeError) as exc:
        result = {"status":"INCONCLUSIVE","reason":str(exc)}
    if output:
        output=Path(output)
        output.parent.mkdir(parents=True,exist_ok=True)
        atomic_json(output,result)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--lane",type=int,default=0)
    args=parser.parse_args()
    print(run(args.evidence,args.output,lane=args.lane)["status"])

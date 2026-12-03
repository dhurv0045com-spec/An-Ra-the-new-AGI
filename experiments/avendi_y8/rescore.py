"""Reconstruct endpoints from individual records without importing model evaluators."""
from collections import defaultdict
import json
from pathlib import Path

from .programs import expression


def family_rates(rows, key, good, case_id=None):
    scores, seen = defaultdict(list), set()
    for r in rows:
        if case_id:
            ident=case_id(r)
            if ident in seen:
                raise ValueError(f"duplicate case {ident}")
            seen.add(ident)
        scores[key(r)].append(bool(good(r)))
    return {"cases":sum(map(len,scores.values())),"families":len(scores),
            "correct_families":sum(all(g) for g in scores.values()),
            "correct_cases":sum(sum(g) for g in scores.values())}


def score(path):
    path=Path(path)
    r=json.loads(path.read_text(encoding="utf-8-sig"))
    kind=r["job"]["kind"]
    v=r["value"]
    if kind in ("screen","scale","factorial","scale_confirm","data"):
        items=[json.loads(l) for l in (path.parent/v["predictions"]).read_text().splitlines()]
        result=family_rates((x for x in items if x["answerable"]),lambda x:x["family_id"],
                            lambda x:x["prediction"]==x["gold"],lambda x:x["case_id"])
        if not result["families"]:
            raise ValueError("empty scale panel")
        recorded=v.get("metrics",{}).get("complete_family_accuracy")
        if recorded is not None and abs(recorded-result["correct_families"]/result["families"])>1e-8:
            raise ValueError("family accuracy disagrees")
        return result
    if kind=="foundation_confirm":
        out={}
        for tag in ("x1_crossed","x2_engineered"):
            def ok(x):
                if tag=="x1_crossed":return x["predicted_answer"]==x["expected_answer"] and not x["cap_exhausted"]
                if x["cap_exhausted"]:return False
                op=x["expected_op"]
                return ((x["queried"] and x["predicted_op"]=="ANSWER" and x["predicted_answer"]==x["expected_answer"]) if op=="QUERY"
                        else x["predicted_op"]==op and not x["request_attempted"] and (op=="ABSTAIN" or x["predicted_answer"]==x["expected_answer"]))
            out[tag]=family_rates(v[tag]["rows"],lambda x:x["family_id"],ok,lambda x:x["world_id"])
        return out
    if kind=="memory":
        groups=defaultdict(list)
        for x in v["rows"]:
            good=(x["predicted_op"]==x["expected_op"] and (not x["expected_answer"] or x["predicted_answer"]==x["expected_answer"]))
            groups[f'{x["operation"]}/{x["capacity"]}/{x["address"]}/{x["halt"]}'].append((good,x["returned"]==x["expected_value"]))
        return {k:{"cases":len(g),"answer_correct":sum(a for a,b in g),"read_correct":sum(b for a,b in g)} for k,g in groups.items()}
    if kind=="relations":
        out={}
        for row in v["rows"]:
            for fork,p in row["forks"].items():
                key=row["cell"]+"/"+fork
                groups=out.setdefault(key,{})
                match=set(map(tuple,p["mention_edges"]))==set(map(tuple,row["expected_edges"]))
                correct=match and p["query_mention"]==row["expected_query"] and p["answer"]==row["expected"]
                groups.setdefault(row["family"],[]).append(correct)
        return {k:{"families":len(g),"correct_families":sum(all(a) for a in g.values())} for k,g in out.items()}
    if kind in ("integrated","delayed_byte"):
        if v.get("status")=="GATED":return {"status":"GATED"}
        groups=defaultdict(list)
        for x in v["rows"]:groups[x["fork"]].append(x)
        return {k:family_rates(g,lambda x:x["family"],lambda x:x["purchased"] and x["predicted"]==x["expected"] and x["delayed_answer"]==x["truth_endpoint"]) for k,g in groups.items()}
    if kind=="controller":
        return family_rates(v["rows"],lambda r:r["id"],lambda r:r["predicted"]==r["expected"] and
                            (r["expected"]!=1 or r["predicted_answer"]==r["answer"]),lambda r:r["id"])
    if kind=="mechanism" and r["job"]["arm"]=="y8.information.learned_sequential":
        cases=v["result"]["raw_cases"]
        rewards=[]
        for x in cases:
            paid=sum(x["channels"][a["channel"]]["cost"] for a in x["policy_actions"] if a["queried"])
            actual=(1/3 if x["abstained"] else float(x["final_map_guess"]==x["true_state"]))-paid
            if abs(actual-x["reward"])>1e-6:raise ValueError("reward mismatch")
            rewards.append(actual)
        return {"realized_cases":len(cases),"net_reward":sum(rewards)/len(rewards)}
    if kind=="programs":
        for row in v["rows"]:
            if expression(row["registers"],row["operations"],row["query"])!=row["expected"]:
                raise ValueError("incorrect program target")
        return family_rates(v["rows"],lambda r:r["family"],lambda r:r["expected"]==r["predicted"],
                            lambda r:(r["family"],r["variant"]))
    if kind=="retention":
        groups=defaultdict(list)
        for x in v["rows"]:
            groups[(x["episode"],x["context"])].append(x["expected"]==x["predicted"])
        return {f"episode{a}_task{b}":{"correct":sum(vv),"cases":len(vv)} for (a,b),vv in groups.items()}
    if kind=="diagnostic" and r["job"]["arm"]=="twins":
        out={}
        for name in ("oracle","learned"):
            rows=[x for x in v["rows"] if x["parse_mode"]==name]
            out[name]=family_rates(rows,lambda x:x["pair_id"],
                  lambda x: not x.get("parse_failed") and x["original_answer"]==x["expected_original"] and x["changed_answer"]==x["expected_changed"])
        return out
    if kind=="diagnostic" and r["job"]["arm"]=="edge_memory":
        groups=defaultdict(list)
        for x in v["rows"]:
            groups[(x["control"],x["variant"])].append(x["predicted_op"]==x["expected_op"] and
                                                 (x["expected"] is None or x["predicted"]==x["expected"]))
        return {f"{a}/{b}":[sum(vals),len(vals)] for (a,b),vals in groups.items()}
    return {"status":"NO_INDEPENDENT_ENDPOINT_IMPLEMENTED","kind":kind}


def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    root=p.parse_args().root
    print(json.dumps({x.parent.name:score(x) for x in root.glob("jobs/*/result.json")},indent=2))


if __name__=="__main__":
    main()

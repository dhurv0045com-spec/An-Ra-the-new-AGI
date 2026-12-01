"""Compare sealed per-seed endpoints only after the full selected cohort has verified."""
from pathlib import Path
import json
from reporting import exact_sign_flip, holm_adjust
from register import FRESH,jid

def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}

def scores(r):
    if "primary_score" in r: return r
    endpoints=r.get("endpoints",{})
    comp=[v["both"] for k,v in endpoints.items() if k.endswith("/composition/32")]
    ret=[v["accuracy"] for k,v in endpoints.items() if "/retrieval/" in k]
    return {"primary_score":sum(comp)/len(comp) if comp else None,
            "retrieval_score":sum(ret)/len(ret) if ret else None,"perplexity":r.get("perplexity")}

def analyze_locked(evidence,jobs,controls):
    evidence=Path(evidence); lock=read(evidence/"cohort.json")
    ids=lock.get("required",[])
    if not ids or not all(read(evidence/i/(s+"_receipt.json")).get("status")=="COMPLETE" for i in ids for s in ("confirm","transfer")):
        return {"status":"INSUFFICIENT_SEALED_EVIDENCE","required_job_count":len(ids)}
    byid={j["id"]:j for j in jobs}
    pvals={x:1. for x in ("native","donor","graft")}
    claims={}
    for winner in lock["winners"]:
        j=byid[winner];g=j["group"];domain={"G":"native","S":"native","R":"donor","E":"graft"}[g]
        arms=(j["arm"],*controls[g])
        tests=[]
        for c in arms[1:]:
            pair={}
            for split in ("confirm","transfer"):
                deltas=[]
                for k in FRESH:
                    def get(arm):
                        job_id=jid(g,arm,j["scale"],k)
                        return scores(read(evidence/job_id/(split+"_receipt.json"))["result"])["primary_score"]
                    a,b=get(j["arm"]),get(c)
                    if a is None or b is None: break
                    deltas.append(a-b)
                pair[split]=deltas
            valid=all(len(d)==len(FRESH) for d in pair.values())
            tests.append({"control":c,"seed_differences":pair,"one_sided_p":exact_sign_flip(pair["confirm"],directional=True) if valid else 1.,
                          "practical_margin":valid and sum(pair["confirm"])/len(FRESH)>=.03,"transfer_positive":valid and sum(pair["transfer"])>0})
        pvals[domain]=max(t["one_sided_p"] for t in tests)
        claims[domain]={"candidate":winner,"contrasts":tests}
    adjusted=holm_adjust(pvals)
    for d,claim in claims.items():
        claim["holm_p"]=adjusted[d]
        claim["decision"]="REQUIRES_CAUSAL_AND_NONINFERIORITY_REVIEW" if adjusted[d]<=.05 and all(t["practical_margin"] and t["transfer_positive"] for t in claim["contrasts"]) else "SUPERIORITY_UNESTABLISHED"
    return {"status":"SEALED_COHORT_SCORED","claims":claims}


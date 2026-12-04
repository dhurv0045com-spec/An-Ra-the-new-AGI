"""Counterbalance a public split-specific clause on the frozen X7 CE checkpoint."""
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile
import torch
from experiments.x6.tasks import _exec_scan_cmd
from experiments.x7.custody import write_json
from .archive_probe import SOURCE
from .models import build_x7b_model


@torch.inference_mode()
def run(archive):
    from hashlib import sha256
    import re
    torch.set_num_threads(2)
    with ZipFile(archive) as z:
        fold=next(n.rsplit("/",1)[0] for n in z.namelist() if n.endswith("/S2_pure-ce_S20_7/receipt.json"))
        r=json.loads(z.read(fold+"/receipt.json"))
        raw=z.read(fold+"/"+r["checkpoint"]+".pt")
        if r["spec"]["source"]!=SOURCE or sha256(raw).hexdigest()!=r["checkpoint"]:raise ValueError("Wrong frozen model")
        model=build_x7b_model("P-Ref+","S20",seed=7).eval()
        model.load_state_dict(torch.load(BytesIO(raw),map_location="cpu",weights_only=True)["model"])
        rows=json.loads(z.read(fold+"/dev-1024.json"))["records"]
    del raw
    result={}
    for condition in ("original","omit","replace","move_last","primitive"):
        cases=[]
        for row in [r for r in rows if r["family"]=="C04_COMPOSITIONAL_SCAN"][:16]:
            v=row["outcomes"][0];prompt=v["prompt"]
            cmd=re.search(r"CMD=([^;]+)",prompt)[1].strip()
            assert cmd.startswith("jump L then ") and "ANSWER:"+_exec_scan_cmd(cmd)==v["expected"]
            clause="jump L";rest=cmd[len("jump L then "):]
            new={"original":cmd,"omit":rest,"replace":"run R then "+rest,"move_last":rest+" then "+clause,"primitive":clause}[condition]
            pr=prompt.replace("CMD="+cmd,"CMD="+new)
            cases.append((pr,"ANSWER:"+_exec_scan_cmd(new)))
        out=[]
        for i in range(0,len(cases),4):
            from experiments.x6.tasks import infer_x6_public_bound
            ps=[p for p,t in cases[i:i+4]]
            out.extend(r["text"] for r in model.generate_bytes_batch(ps,max_new_bytes_list=[infer_x6_public_bound(p) for p in ps]))
        result[condition]=dict(views=len(cases),distinct_prompts=len({p for p,t in cases}),exact=sum(o==t for o,(p,t) in zip(out,cases)),
                              first_action_token_correct=sum(o.split("_")[0]==t.split("_")[0] for o,(p,t) in zip(out,cases)))
    return {"checkpoint":r["checkpoint"],"condition_results":result}


if __name__=="__main__":
    import sys
    write_json(sys.argv[2],run(sys.argv[1]))


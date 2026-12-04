"""Check archived state, RNGs and donor provenance without advancing training."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import argparse
import hashlib
import json
import torch
from experiments.x7.custody import write_json,digest
from experiments.x7.design import registry,bind
from .archive_probe import SOURCE,OWNER_SHA


def audit(x7,x6):
    with Path(x7).open("rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest()!=OWNER_SHA:raise ValueError("Unexpected X7 archive")
    expected=json.loads(Path("Experiment Result/V8-X7/OWNER_RUN_01_METRICS.json").read_text())["arms"]
    reg={j.id:j for j in registry()};rows={}
    with ZipFile(x7) as z:
        prefix=z.namelist()[0].partition("/")[0]+"/"
        for jid,v in expected.items():
            spec,key=bind(reg[jid],reg[jid].objective,SOURCE)
            pointer=json.loads(z.read(prefix+jid+"/checkpoint.json"))
            blob=z.read(prefix+jid+"/"+pointer["file"])
            if hashlib.sha256(blob).hexdigest()!=v["checkpoint_sha256"] or pointer["spec"]!=key:
                raise ValueError("Checkpoint or binding mismatch")
            payload=torch.load(BytesIO(blob),map_location="cpu",weights_only=True);del blob
            state=payload["state"]
            if (state["step"],state["spec"])!=(v["checkpoint_step"],key) or not all(payload[k] is not None for k in ("model","optimizer","scaler","cpu_rng","cuda_rng","python_rng")):raise ValueError("Incomplete checkpoint")
            if not payload["optimizer"]["state"] or "scale" not in payload["scaler"]:raise ValueError("Missing optimizer moments or AMP state")
            rows[jid]=dict(checkpoint=pointer["sha256"],step=state["step"],successful=state["successful"],spec=key,
                           exposure=state["exposure"],examples=state["examples"],
                           disposition="VERIFIED_REUSABLE" if state["step"]==spec["updates"] else "EXACT_RESUME_COMPATIBLE")
            del payload
    leaves=json.loads(Path("research/x7/X6_BASELINE.json").read_text())["parent_leaves"]
    with ZipFile(x6) as z:
        for k,value in leaves.items():
            with z.open("jobs/"+k+"/leaf_model.pt") as stream:
                if hashlib.file_digest(stream,"sha256").hexdigest()!=value:raise ValueError("Invalid X6 donor "+k)
    return dict(source=SOURCE,archive_sha256=OWNER_SHA,legacy_protocol=digest([j.__dict__ for j in registry()]),jobs=rows,x6_verified_leaves=leaves)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("x7");p.add_argument("x6");p.add_argument("output");a=p.parse_args()
    write_json(a.output,audit(a.x7,a.x6))


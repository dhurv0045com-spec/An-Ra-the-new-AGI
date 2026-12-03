import json
from pathlib import Path

import pytest
import torch
from experiments.avendi_y8 import campaign as c, programs, rescore, retention
from experiments.avendi_y7.models import AvendiY7VoIAgent


def test_program_rename_and_opposing_labels():
    row=programs.generate(81,"train",4)[0]
    swap={k:str(i) for i,k in enumerate("abcdef")}
    alt=[(op,*[swap[x] for x in args]) for op,*args in row["operations"]]
    assert programs.family_key(alt,swap[row["query"]])==row["family"]
    seen=set()
    for split in programs.SPLITS:
        rows=programs.generate(81,split,6)
        keys={r["family"] for r in rows}
        assert seen.isdisjoint(keys)
        seen.update(keys)
        for i in range(0,len(rows),2):
            assert rows[i]["expected"]!=rows[i+1]["expected"]


def test_program_full_worker_evidence(tmp_path):
    torch.set_num_threads(1)
    job=c.registry()["programs-fixed-7"]
    c.worker(tmp_path,job,"a"*40,"b"*64,None,"cpu",True)
    assert c.verified(tmp_path,{job["id"]:job},"a"*40,"b"*64)=={job["id"]}
    result=tmp_path/"jobs"/job["id"]/"result.json"
    assert rescore.score(result)["families"]==4
    with result.open("a") as f:f.write(" ")
    with pytest.raises(ValueError,match="artifact"):
        c.verified(tmp_path,{job["id"]:job},"a"*40,"b"*64)


def test_archive_resume_and_missing_archive_cohorts(tmp_path):
    source="a"*40
    protocol="b"*64
    root=tmp_path/"first";root.mkdir()
    jobs=c.registry()
    eligible,held=c.classify(root,jobs,set(),None,source,protocol)
    assert "programs-fixed-7" in eligible and "foundation-7" in held
    c.write(root/"identity.json",{"source":source,"protocol":protocol})
    c.write(root/"CAMPAIGN.json",{"source":source,"protocol":protocol,"status":"PARTIAL"})
    out=tmp_path/"out"
    c.export(root,out,source,protocol,"PARTIAL")
    resume=tmp_path/"restored";resume.mkdir()
    with pytest.raises(ValueError,match="protocol"):
        c.restore(resume,out/"AVENDI_Y8_FULL.zip",source,"c"*64)
    c.restore(resume,out/"AVENDI_Y8_FULL.zip",source,protocol)
    assert c.read(resume/"identity.json")==c.read(root/"identity.json")


def test_lock_binds_full_peer_evidence(tmp_path):
    ids=["a","b"]
    assert not c.lock(tmp_path,"test",ids,{"a"},"a"*40,"b"*64)
    for key in ids:c.write(tmp_path/"jobs"/key/"done.json",{"key":key})
    assert c.lock(tmp_path,"test",ids,set(ids),"a"*40,"b"*64)
    c.write(tmp_path/"jobs"/"a"/"done.json",{"key":"changed"})
    with pytest.raises(ValueError,match="lineage"):c.lock(tmp_path,"test",ids,set(ids),"a"*40,"b"*64)


def test_retention_has_weight_updates_and_adapter_invariance():
    torch.set_num_threads(1)
    parent=AvendiY7VoIAgent()
    for arm in retention.ARMS:
        v=retention.run(parent,arm,7,"cpu",True)
        assert v["updates"]==6
        assert len(v["rows"])==4*4*16
        assert max(v["delta_norms"].values())>0
        if arm=="adapter":
            assert all(n==0 for k,n in v["delta_norms"].items() if k.startswith("base."))


def test_delayed_byte_uses_opposing_public_twins(tmp_path):
    from experiments.avendi_y8 import delayed_baseline
    torch.set_num_threads(1)
    result=delayed_baseline.run(7,"cpu",True,tmp_path/"weights.pt")
    for i in (0,2):
        a,b=result["rows"][i:i+2]
        assert a["public_prompt"]==b["public_prompt"]
        assert a["expected"]!=b["expected"]
        assert a["head_delta"]>0


def test_structural_key_detects_a_real_rename():
    from experiments.avendi_y8.splits import structure
    assert structure([("a","b"),("b","a"),("c","b")],"a")==structure([("x","y"),("z","x"),("y","x")],"y")
    assert structure([("a","b")],"a")!=structure([("a","b")],"b")

def test_two_lane_dispatch_and_verified_restart(tmp_path,monkeypatch):
    from argparse import Namespace
    from types import SimpleNamespace
    from threading import Barrier
    jobs={k:dict(id=k,arm="fixed",kind="programs",seed=s) for s,k in [(7,"programs-fixed-7"),(19,"programs-fixed-19")]}
    monkeypatch.setattr(c,"registry",lambda:jobs)
    monkeypatch.setattr(torch.cuda,"device_count",lambda:2)
    root=tmp_path/"state"
    args=Namespace(root=root,output=tmp_path/"out",archive=None,inputs=tmp_path/"empty",resume=None,
                   worker=None,canary=False,minutes=31,device="cpu")
    barrier=Barrier(2)
    lanes=[]
    original=c.subprocess.run
    def launch(cmd,**kwargs):
        if "--worker" not in cmd:return original(cmd,**kwargs)
        key=cmd[cmd.index("--worker")+1]
        dev=cmd[cmd.index("--device")+1]
        lanes.append(dev)
        barrier.wait(15)
        identity=c.read(root/"identity.json")
        c.finish_job(root/"jobs"/key,jobs[key],{"rows":[]},identity["source"],identity["protocol"])
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(c.subprocess,"run",launch)
    c.execute(args)
    assert sorted(lanes)==["cuda:0","cuda:1"]
    assert not c.read(root/"CAMPAIGN.json")["pending"]
    args.root=tmp_path/"restored";args.resume=args.output/"AVENDI_Y8_FULL.zip";args.output=tmp_path/"resumed-out"
    c.execute(args)
    assert len(lanes)==2

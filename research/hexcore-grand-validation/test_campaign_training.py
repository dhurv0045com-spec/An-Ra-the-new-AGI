"""Exercise actual optimizer updates, checkpoint resume and adaptation on a reduced engineering fixture."""
import time
import pytest
import torch
from register import build
import scientific_worker as sw
from learner import collate

@pytest.mark.parametrize("arm",["rope","qios","full"])
def test_two_phase_checkpoint_and_cold_resume(tmp_path,monkeypatch,arm):
    torch.set_num_threads(1)
    job=dict(next(j for j in build()["jobs"] if j["group"]=="G" and j["arm"]==arm),scale="tiny",updates=1,adaptation_updates=1)
    def fixtures(job,step,adapt=False,count=16):
        return [{"input_ids":[2,4,5+i%2],"target":7+i%2} for i in range(count)]
    def compute(model,job,device,split,output,**kw):
        x,y=collate(fixtures(job,0,count=2),device)
        with torch.no_grad(): accuracy=(model(x)[1].argmax(-1)==y).float().mean().item()
        return {"endpoints":{f"automata/{t}/{d}":{"accuracy":accuracy,"both":accuracy,"n":2} for t in (kw.get("tasks") or ("composition","retrieval")) for d in (2,16,32)},"perplexity":2.}
    monkeypatch.setattr(sw,"training_rows",fixtures)
    monkeypatch.setattr(sw,"evaluate",compute)
    a=sw.run(job,0,tmp_path,time.time()-1,"fixture")
    assert not a["complete_registered_job"]
    b=sw.run(job,0,tmp_path,time.time()+60,"fixture")
    assert b["status"]=="COMPLETE" and b["step"]==2
    assert (tmp_path/"acquired.json").is_file()


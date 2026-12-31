"""Verify experiment result archives and minimum training-time evidence without model weights."""
import json,sys,zipfile
from pathlib import Path
with zipfile.ZipFile(sys.argv[1]) as z:
    assert z.testzip() is None
    get=lambda k:json.loads(z.read(k+".json"))
    s=get("SUMMARY")
    p=get("plan")
    assert p==s["plan"]
    assert p["gpus"] in (1,2)
    assert len(s["rows"])==len(p["tasks"])*3
    if p["mode"]=="full":
        assert len(s["rows"])==18 and p["waves"]*p["seconds"]>=18000
    for k in ["v4","ivil","selfcheck"]:assert get("calibration/"+k)["passed"]
    totals=[0.]*p["gpus"]
    for i,(size,seed) in enumerate(p["tasks"]):
        folder=f"x19-{size}-{seed}/"
        done=get(folder+"complete")
        totals[i%p["gpus"]]+=done["seconds"]
        assert done["seconds"]>=p["seconds"]
        assert done["parameters"]>size*1e6
        assert done["cfg"]["source"]==p["source"]
        assert done["boundary"]==get(folder+"boundary")["weights"]
        assert get(folder+"stage2/score")["counts"]["PASS"]>=2
        assert get(folder+"causal")["passed"]
        assert get(folder+"stage0/GAUNTLET_GPU_SCORECARD")["counts"]["PASS"]>=9
        for arm in p["arms"]:
            rec=get(folder+arm)
            assert rec["reload"]
            assert rec["checks"]["ADAPTER_ERROR"]==0
            assert sum(done["counts"][arm].values())==done["tail"]
            assert len(rec["native"])==54
            for key,val in rec["native"].items():
                assert len(val["history"])==p["n"]
                assert val["correct"]==sum(val["history"])==sum(w.bit_count() for w in val["words"])
                assert all(len(q)==len(set(q))==3 for q in val["purchases"])
                assert len(val["purchases"])==p["n"]
            for key,val in rec["skills"].items():
                if "hits" in val:assert sum(val["hits"])==val["correct"]
    print(p["mode"],len(s["rows"]),"verified models, cumulative training seconds by GPU",totals)

"""Interrupt one smoke run immediately after the fork. Compare to uninterrupted training."""
from pathlib import Path
import sys,os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
root=Path(__file__).parent.resolve()
sys.path.insert(0,str(root/"runtime"))
import train19 as train
import torch,gc
test=root/"restart-validation"
other=Path(sys.argv[1]).resolve()/"XAVIER19_smoke"/"x19-20-1901"
class Interruption(Exception):pass
publish=train.atomic
def interrupt(path,data):
    publish(path,data)
    if path.name=="resume.pt" and "adaptive" in data["pairs"]:
        raise Interruption()
def check():
    assert not (test/"x19-20-1901"/"complete.json").exists()
    train.atomic=interrupt
    try:train.run(test,20,1901,.5,8,"smoke")
    except Interruption:print("Simulated interruption after saved fork")
    else:raise AssertionError("Checkpoint never saved")
    finally:train.atomic=publish
    gc.collect()
    torch.cuda.empty_cache()
    train.run(test,20,1901,.5,8,"smoke")
    checked=test/"x19-20-1901"
    for key in train.ARMS:
        a,b=[train.read(p/(key+".json")) for p in (checked,other)]
        assert a["native"]==b["native"] and a["skills"]==b["skills"] and a["weights"]==b["weights"],key
        print(key,"resumed weights and responses match")
check()

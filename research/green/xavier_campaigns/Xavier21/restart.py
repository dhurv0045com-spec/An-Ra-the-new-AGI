"""Deliberately interrupt after 24 updates, reload, then compare to a continuous run."""
import sys,os,subprocess,tempfile,json,hashlib
from pathlib import Path

def execute(runtime,dest,stop):
    proc=subprocess.run([sys.executable,"-B","-u",str(runtime/"train21.py"),
            str(dest),"20","2003","x21","8","smoke"],cwd=runtime,
            env=dict(os.environ,X21_INTERRUPT=str(stop),OMP_NUM_THREADS="1",MKL_NUM_THREADS="1"))
    if proc.returncode!=75:raise RuntimeError(f"Expected a checkpoint stop, got {proc.returncode}")


def state_hash(file):
    import torch
    state=torch.load(file,map_location="cpu",weights_only=True,mmap=True)
    digest=hashlib.sha256()
    def visit(x):
        if torch.is_tensor(x):
            digest.update(str((x.dtype,x.shape)).encode())
            digest.update(x.contiguous().numpy().tobytes())
        elif isinstance(x,dict):
            for k,v in x.items():visit(k);visit(v)
        elif isinstance(x,(list,tuple)):
            for v in x:visit(v)
        else:digest.update(repr(x).encode()+b"\0")
    # Time accounting intentionally differs across machines and restarts.
    state["state"]["seconds"]=0
    for row in state["state"]["curve"]:row["seconds"]=0
    assert state["state"]["step"]==38
    visit(state)
    return digest.hexdigest()


if __name__=="__main__":
    runtime=Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as t:
        a,b=Path(t)/"direct",Path(t)/"split"
        execute(runtime,a,38)
        execute(runtime,b,24)
        execute(runtime,b,38)
        result=[state_hash(path/"x21-20-2003/x21"/"resume.pt") for path in (a,b)]
        print(json.dumps(result))
        if result[0]!=result[1]:raise RuntimeError("State changed across resume")

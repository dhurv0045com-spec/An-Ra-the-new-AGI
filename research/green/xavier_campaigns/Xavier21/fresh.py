"""Independent open diagnostics on saved X21 checkpoints. Executes no optimizer steps."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
import torch
from check20 import save
from train21 import load_checkpoint,stamp
from eval21 import panel,criterion
from eval19 import infer,scores
from tasks19 import world,DOMAINS
from eval20 import tool_episode


@torch.inference_mode()
def measure(net,n):
    data = panel(net,n,998210000)
    x,y = world("language",998212102,n,"cuda",depth=4)
    commands = scores(infer(net,x),y)
    x,y = world("tools",998212103,n,"cuda",depth=3)
    exact = tool_episode(net,x,"direct")
    return dict(domains={k:data[k] for k in DOMAINS},summary=criterion(data),
            command4=commands,goal=exact["correct"],n=n)


def compare(root,seed,recipe,n=512):
    result = {}
    for size in (20,50):
        dest = root/f"x21-{size}-{seed}/{recipe}"
        records = {}
        for key in ("last","protected"):
            model = load_checkpoint(dest/(key+".pt"))
            fp = stamp(model)
            if key=="last" or fp!=records["fingerprint"]:
                records[key] = measure(model,n)
            else:
                records[key] = records["last"]
            if key=="last":
                records["fingerprint"] = fp
                model.structured = False
                records["backbone"] = measure(model,n)
                model.structured = True
            if stamp(model)!=fp:
                raise RuntimeError("Model changed")
            del model
        print(size,records["last"]["summary"],flush=True)
        result[str(size)] = records
    return result


if __name__=="__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[2])
    save(root/"fresh512.json",compare(root,2003,"x21"))

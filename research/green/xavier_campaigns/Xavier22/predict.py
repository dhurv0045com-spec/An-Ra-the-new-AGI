"""Run the exported toy instruction learner on CPU or CUDA after extracting the model ZIP."""
import argparse,json,sys
from pathlib import Path

base = Path(__file__).resolve().parent
sys.path.insert(0,str(base/"runtime"))
import torch
from train22 import load_checkpoint,stamp
from tasks19 import instruction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size",type=int,choices=(20,50),default=20)
    parser.add_argument("--seed",type=int,default=2003)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("program",nargs="?",default="start 7 then add then double then subtract then reflect")
    args = parser.parse_args()
    torch.set_num_threads(1)
    folder = base/f"x22-{args.size}-{args.seed}/x22"
    net = load_checkpoint(folder/"last.pt",args.device)
    patch = torch.load(folder/"policy.pt",map_location="cpu",weights_only=True)
    if stamp(net)!=patch["parent"]:
        raise ValueError("Wrong model for patch")
    if patch["adopted"]:
        net.policy.load_state_dict(patch["head"])
    if stamp(net)!=patch["selected"]:
        raise ValueError("Invalid selected model")
    x = instruction(args.program,args.device)
    with torch.inference_mode():
        output = {}
        for mode in ("routed","internal","plain"):
            net.structured = mode=="routed"
            net.plain = mode=="plain"
            z = net(x)
            output[mode] = int(z[0,:16].argmax())
    print(json.dumps(dict(program=args.program,modulus=16,answers=output)))


if __name__=="__main__":
    main()

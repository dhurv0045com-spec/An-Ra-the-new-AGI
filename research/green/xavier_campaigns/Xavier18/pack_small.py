from pathlib import Path
import shutil,sys,torch,zipfile,json,subprocess
root=Path(__file__).parent.resolve()
sys.path.insert(0,str(root/"runtime"))
from neural18 import restore_model
from campaign18 import load_xavier
from protocol18 import TRANSFER,ask,trial,byte
from belief18 import encode,prediction
from compact import open_model
from fit18 import setup
setup(1801)
out=root/"compact"
out.mkdir(exist_ok=True)
for name in ("neural18.py","belief18.py","LICENSE"):
    shutil.copyfile(root/"runtime"/name,out/name)
shutil.copyfile(root/"compact.py",out/"compact.py")
src=root/"results"/"main"
state=torch.load(src/"1801-features"/"adapter.pt",map_location="cpu",weights_only=True)["state"]
model=load_xavier(src/"XAVIER18.pt")
original=restore_model(model.base,state,"cuda")
smallfile=out/"XAVIER18_COMPACT.pt"
torch.save({k:v for k,v in state["prior"].items() if not k.startswith("project.")},smallfile)
small=open_model(smallfile,"cuda")
assert sum(p.numel() for p in small.parameters())==41766
records=json.loads((src/"trials.json").read_text(encoding="utf8"))
with torch.inference_mode():
    for i,p in enumerate(TRANSFER):
        t=trial(721007000+i,256,p,15,"cuda")
        record=next(r for r in records if r["panel"]==p and r["rate"]==15)
        for policy in ["fixed","active"]:
            for start in range(0,256,32):
                tt=t.subset(start,start+32)
                h,_=ask(tt,policy)
                ev=encode(h)
                torch.testing.assert_close(small(ev),original(ev),atol=0,rtol=0)
                for key,net in [("features-1801",small),("shared-1801",model)]:
                    chosen=prediction(ev,tt.query,net(ev)).argmax(-1)
                    test=byte(chosen==byte(tt.target)).tolist()
                    assert test==record["results"][key+"/"+policy]["word_mask"][start:start+32]
print("Shared and compact reloads matched all 12,288 decisions per model",flush=True)
(out/"README.md").write_text("""# Xavier 18 compact
Install NumPy and PyTorch, then run `python -B compact.py` to try the CPU example. Edit the four old pairs, up to three new replies and the query integer in the example. This is a bit permutation task. The model predicts from the registered set of possible reorderings and can suggest the next input if fewer than three new pairs are supplied. The 0.8 cutoff is illustrative. It has 41,766 learned parameters and uses the same enumerated solver as the full model. The 17 backbone skills are outside this small package. This package uses seed 1801.
""",encoding="utf8")
subprocess.run([sys.executable,"-B","compact.py"],cwd=out,check=True)
with zipfile.ZipFile(root/"XAVIER18_COMPACT.zip","w",zipfile.ZIP_DEFLATED) as z:
    for p in out.iterdir():
        if p.is_file():z.write(p,p.name)

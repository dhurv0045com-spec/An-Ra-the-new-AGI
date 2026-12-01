"""Read inventor evidence without rewriting it. Run original/derived JS in scratch directories."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
C7=ROOT/"research/xfactor_discovery_007"
BASE="exp3b_qios_theorem27_lm_and_state"


def source_audit():
    data=json.loads((C7/(BASE+".json")).read_text())
    means={k:round(sum(s["L10"] for s in v["perSeed"])/len(v["perSeed"]),4) for k,v in data["summary"].items()}
    if any(abs(v-data["summary"][k]["meanStateL10Acc"])>.00011 for k,v in means.items()):
        raise ValueError("inventor JSON inconsistent with per-seed values")
    if list(means.values())!=[.27,.3675,.3125]:
        raise ValueError("unexpected historical source identity")
    code=(C7/(BASE+".mjs")).read_text()
    if "0.025 * (this.ops" not in code:
        raise ValueError("inertia provenance mismatch")
    return {"point7_L10":means, "ppl_delta_percent":data["comparisons"]["theorem27_ppl_delta_pct_vs_base"],
            "registered_080_target_met":False, "basis":"archived predictions; experimental rerun is separate"}


def replace_once(src, old, new):
    if src.count(old)!=1: raise ValueError(f"unexpected source drift at {old[:50]}")
    return src.replace(old,new)


def point7(arm,out):
    if arm not in ("original","fixed","varied","anchor","both"):
        raise ValueError(arm)
    src=(C7/(BASE+".mjs")).read_text(encoding="utf-8")
    if arm!="original":
        src=replace_once(src,"0.025 * (this.ops","0.0 * (this.ops")
        src=replace_once(src,"['base', 'ce27_skip_hijack_arct', 'theorem27_qios_no_skip_delta1']","['theorem27_qios_no_skip_delta1']")
        src=replace_once(src,"const basePPL =","fs.writeFileSync(path.join(__dirname, 'derived.json'), JSON.stringify({summary})); return; const basePPL =")
        if arm in ("anchor","both"):
            src=replace_once(src,"...buildStateDataset(seed, 1, 40)","...Array.from({length:8}, (_,i)=>({toks:[12+i%N_STATE,23],targetState:i%N_STATE})), ...buildStateDataset(seed, 1, 32)")
        if arm in ("varied","both"):
            old="const stL2Test ="
            new="""// Training-only relocation. Keep the order of true operations, labels and length.
    const placement = mulberry32(99001 + seed);
    for (const row of stTrain) {
      const ops = row.toks.slice(1,-1).filter(t => t >= 16 && t < 20);
      const noise = row.toks.slice(1,-1).filter(t => t >= 20 && t < 23);
      for (const token of noise) ops.splice(Math.floor(placement()*(ops.length+1)),0,token);
      row.toks = [row.toks[0], ...ops, 23];
    }
    const stL2Test ="""
            src=replace_once(src,old,new)
    with tempfile.TemporaryDirectory() as folder:
        tmp=Path(folder)
        script=tmp/(BASE+".mjs")
        script.write_text(src,encoding="utf-8")
        result=subprocess.run(["node",str(script)],cwd=tmp,check=True,capture_output=True,text=True)
        files=list(tmp.glob("*.json"))
        data=json.loads(files[0].read_text() if files else result.stdout[result.stdout.index("{"):])
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    (out/"recipe.mjs").write_text(src,encoding="utf-8")
    (out/"result.json").write_text(json.dumps(data,indent=2),encoding="utf-8")
    if arm=="original":
        ref=json.loads((C7/(BASE+".json")).read_text())
        if data["summary"]!=ref["summary"]: raise ValueError("Point-7 reproduction failed")
    return {"arm":arm,"source_sha256":hashlib.sha256(src.encode()).hexdigest(),"summary":data["summary"]}

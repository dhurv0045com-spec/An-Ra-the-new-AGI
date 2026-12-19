"""Re-evaluate the public V10 fixture in isolation. Keep the historical receipt intact."""
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
src = HERE.parent / "gen_c_v10_nextgen"
sys.path.insert(0, str(src))
import verify_gen_c_v10_all_gates as verifier

if __name__ == "__main__":
    name = "gen_c_v10_verification_results.json"
    with tempfile.TemporaryDirectory() as folder:
        verifier.OUT_DIR = Path(folder)
        verifier.main()
        run = json.loads((Path(folder)/name).read_bytes())
    old = json.loads((src/name).read_bytes())
    report = {"scope":"Public synthetic V10 fixtures. Local bridge scores only.",
              "passed":run["gates_passed"], "total":run["gates_total"],
              "matching_gate_verdicts":{k:v["pass"]==old["gates"][k]["pass"] for k,v in run["gates"].items()},
              "gates":run["gates"]}
    (HERE/"v10_replay.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")

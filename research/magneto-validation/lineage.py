"""CPU-only public diagnostics, no model training or private evaluations."""
import hashlib
import itertools
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
ROOT = RESEARCH.parent


def proofs():
    sources = sorted(RESEARCH.glob("xfactor*/proof*.py"))
    sources.extend([RESEARCH / "xfactor_discovery_004" / script for script in
                    ("verify_ce11_conference_exact.py", "exp2_q2_wedderburn_exact.py")])
    sources.append(RESEARCH / "c4_priorities_and_retention/proof_c4_and_retention.py")
    outcomes = {}
    for script in sources:
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(shutil.copy(script, tmp))
            process = subprocess.run([sys.executable, "-I", "-X", "utf8", str(local)],
                                     cwd=tmp, capture_output=True, timeout=90, check=True)
            artifact, = Path(tmp).glob("*.json")
            new = json.loads(artifact.read_bytes())
            stored = json.loads((script.parent / artifact.name).read_bytes())
            outcomes[script.relative_to(ROOT).as_posix()] = {
                "matches_archived_json": new == stored,
                "artifact": artifact.name, "keys": list(new),
                "sha256_source_lf": hashlib.sha256(script.read_text(encoding="utf8").encode()).hexdigest()}
    return outcomes


def avendi():
    folder = RESEARCH / "avendi_five_problems"
    functions = runpy.run_path(str(folder / "independent_recompute_audit.py"))
    results = {}
    for i in range(1, 6):
        audit = functions[f"audit_p{i}"]
        audit.__globals__["BASE"] = folder
        results[f"P{i}"] = audit()
    stored = json.loads((folder / "INDEPENDENT_RECOMPUTE_AUDIT.json").read_bytes())
    return {"replayed": results, "matches_archived": all(v == stored[k] for k,v in results.items())}


def native():
    mod = runpy.run_path(str(ROOT / "training/hexcore_curator.py"))
    words = list(itertools.product("ab", repeat=2))
    anchors = [mod["audit_compositional_words"](sample, "ab")
               for sample in (words, words + [("a",)])]
    custody = mod["CanonicalSplitCustody"]()
    key = next(str(i) for i in range(100) if custody.admit_train_example(str(i)))
    overlap = custody.verify_disjoint({"transfer": [key]})
    assert not overlap["disjoint"]
    # A depth cutoff assigns the same problem to transfer when depth changes.
    # This is why the explicit overlap check is still needed.
    custody_test = {"same_key_depth_1": custody.assign_bucket(key),
                    "same_key_depth_4": custody.assign_bucket(key, depth=4),
                    "rejected_transfer_emission": not custody.admit_train_example(key, depth=4),
                    "overlap_detected": not overlap["disjoint"]}
    circle = tuple(range(4))
    rotation = circle[1:] + circle[:1]
    reflection = (0,3,2,1)
    def compose(a,b):
        return tuple(a[i] for i in b)
    bank = [rotation, reflection]
    central = compose(rotation, rotation)
    alt = [compose(central, op) for op in bank]
    assert [compose(x,y) for x in bank for y in bank] == [compose(x,y) for x in alt for y in alt]
    assert all(x!=y for a,b in zip(bank,alt) for x,y in zip(a,b))
    # Even exact L2 fits and noncommutation permit a global hidden involution.
    assert compose(*bank)!=compose(*bank[::-1])
    hypotheses = [dict(zip("ab", operators)) for operators in (bank, alt)]
    curator = mod["AdaptiveEpistemicCurator"]("ab", hypotheses)
    gains = {"redundant_pair":curator.candidate_eig_bits(0,"ab"),
             "singleton":curator.candidate_eig_bits(0,"a")}
    assert gains == {"redundant_pair":0.0, "singleton":1.0}
    return {"query_information_bits":gains, "parikh_fixed_and_anchored": anchors, "custody": custody_test,
            "noncommuting_twins": {"operators":bank,"alternative":alt,"identical_L2_cases":16,
                                    "opposite_L1_cases":8}}


def price():
    # Outside option is 10. The expensive-query action is taken strictly on gain.
    def count_unique(prizes):
        signatures = [tuple(prize-u > 10 for prize in prizes) for u in range(201)]
        return sum(signatures.count(s)==1 for s in signatures)
    steps=[]
    for hidden in range(201):
        low, high, calls = 0, 200, 0
        while low<high:
            k = (low+high+1)//2
            if k+10-hidden > 10:
                high = k-1
            else:
                low = k
            calls += 1
        assert hidden == low
        steps.append(calls)
    # Fixed prize 100, one unit and any fee 0..90, expiry at equality.
    return {"fixed_prize_fee_sweep_unique": count_unique(range(10,101)),
            "variable_prize_unique":count_unique(range(11,211)),
            "adaptive_worst_queries":max(steps), "units":len(steps)}


def registry():
    obj=json.loads((RESEARCH / "neon_hexcore_program/RESEARCH_KNOWLEDGE_REGISTRY.json").read_bytes())
    donors=obj["transferable_donors"]
    assert len(set(d["id"] for d in donors)) == len(donors)
    return {"donors":[dict(d,local_literal_path_exists=(ROOT/d["path"]).exists()) for d in donors],
            "queue": obj["prioritized_queue"]}


if __name__=="__main__":
    result={"proofs": proofs(), "avendi": avendi(), "native":native(),
            "decision_identifiability":price(),"registry":registry()}
    HERE.joinpath("lineage.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf8")

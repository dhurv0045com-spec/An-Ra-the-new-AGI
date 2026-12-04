"""Regenerate the full historical seed-7 exposure and compare public inputs with development."""
import argparse
from collections import Counter, defaultdict
import json
from zipfile import ZipFile

from experiments.x6.tasks import infer_x6_public_bound
from experiments.x7.custody import digest, write_json
from experiments.x7.tasks import training_batch, build_x7_paired_panel
from experiments.x7.models import build_x7_model


def run(archive):
    with ZipFile(archive) as z:
        prefix, = [n[:-len("receipt.json")] for n in z.namelist() if n.endswith("/S2_pure-ce_S20_7/receipt.json")]
        state=json.loads(z.read(prefix+"receipt.json"))["state"]
        panel=json.loads(z.read(prefix+"dev-1024.json"))
    exposure=digest([])
    prompts=set()
    structures=set()
    for i in range(state["step"]):
        rows=training_batch(7,i,"broad_fresh",16)
        exposure=digest([exposure,[(r["case_id"],r["prompt"],r["private_gold"]["typed_target"]) for r in rows]])
        prompts.update(r["prompt"] for r in rows)
        structures.update(r["structural_hash"] for r in rows)
    if exposure!=state["exposure"]:raise ValueError("Historical exposure mismatch")
    bounds=build_x7_model("P-Ref+","S20",seed=7).max_ctx
    families=defaultdict(Counter)
    for r in panel["records"]:
        counts=families[r["family"]]
        for v in r["outcomes"]:
            prompt=v["prompt"]; bound=infer_x6_public_bound(prompt)
            counts["views"]+=1
            counts["prompt_seen_training"]+=prompt in prompts
            counts["prompt_exceeds_generation_context"]+=len(prompt.encode())+2 > max(8,bounds-bound-2)
            counts["target_longer_than_public_output_bound"]+=len(v["expected"].encode())>bound
            counts["answer_payload_contiguous_in_prompt"]+=v["expected"].startswith("ANSWER:") and v["expected"][7:] in prompt
    pairs=build_x7_paired_panel("dev",82071,64)
    for pair in pairs:
        for r in pair:
            families[r["family"]]["worlds_matching_training_structure"]+=r["structural_hash"] in structures
    return dict(exposure=exposure,train_rows=state["examples"],distinct_training_prompts=len(prompts),
                distinct_training_structure_hashes=len(structures),model_context=bounds,families=dict(families))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("archive");p.add_argument("output");a=p.parse_args()
    write_json(a.output,run(a.archive))


"""Rerun the archived D1 graft input/output probe without fitting weights."""

import hashlib
import io
import zipfile
from pathlib import Path

import torch
from experiments.x6.eval import evaluate_x6_policy_cases
from experiments.x6.models import build_x6_model
from experiments.x6.tasks import build_x6_split
from .custody import digest, write_json
from .models import build_x7_model
from .interventions import _packed_prompt


@torch.no_grad()
def measure(archive):
    member = "jobs/X6-S4-D1-D-GRAFT-s7/leaf_model.pt"
    with zipfile.ZipFile(archive) as z:
        raw = z.read(member)
    h = hashlib.sha256(raw).hexdigest()
    if h != "a61e67e069bd7b8708fe5576fb6d42367b9b17a453ae8c51ad5476b4f4a21277":
        raise ValueError("Unexpected donor checkpoint")
    sd = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)[
        "model_state_dict"
    ]
    old = build_x6_model("D-GRAFT", "S20", seed=7).eval()
    old.load_state_dict(sd)
    model = build_x7_model("D-GRAFT+", "S20", seed=7).eval()
    n = model.graft_from_parent_state_dict(sd)
    families = (
        "C01_NOVEL_OP_INDUCTION",
        "C05_RELATIONAL_GRAPH_CF",
        "C08_ADAPTIVE_MEMORY_REVISION",
    )
    cases = build_x6_split(
        split="dev",
        per_family=1,
        families=families,
        start_index=73100,
        rng_namespace="x7_actual_x6_graft_probe",
    )
    x = evaluate_x6_policy_cases(old, cases, batch_size=3)
    y = evaluate_x6_policy_cases(model, cases, batch_size=3)
    rows = []
    for c, a, b in zip(cases, x, y, strict=True):
        ids, pos, mask = _packed_prompt(model, c["prompt"], "cpu")
        end = torch.tensor([ids.shape[1] - 1])

        def forward():
            return model(ids, pos, mask, prompt_end_positions=end)["log_p_unified"][
                0, -1
            ]

        on = forward()
        with model.ablate_mechanism("disable_donor"):
            off = forward()
        rows.append(
            dict(
                id=c["case_id"],
                gold=c["private_gold"]["typed_target"],
                x6=a["raw_text"],
                x7=b["raw_text"],
                first_byte_top1_changed=bool(on.argmax() != off.argmax()),
                max_abs_logp_delta=float((on - off).abs().max()),
                total_variation=float((on.exp() - off.exp()).abs().sum() / 2),
            )
        )
    return dict(
        member=member,
        member_sha256=h,
        archive=Path(archive).name,
        device="cpu",
        loaded_tensors=n,
        source_tensors=len(sd),
        weights_fitted=False,
        prompt_digest=digest([c["prompt"] for c in cases]),
        rows=rows,
    )


if __name__ == "__main__":
    import sys

    torch.set_num_threads(2)
    write_json(sys.argv[2], measure(sys.argv[1]))

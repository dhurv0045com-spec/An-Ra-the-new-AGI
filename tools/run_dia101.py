"""DIA-101 Foundation Verification Runner: Checks `JanusNovaThree v2.1` invariants & Stage 0."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from anra_v5.palantiri import GauntletBridge
from janus_nova_three.nova3_model import JanusNovaThree, get_nova3_spec
from janus_nova_two.curriculum import build_gauntlet_stage0_dataset
from janus_nova_two.gauntlet_wiring import (
    build_ivil_subject,
    build_stage0_loss_fns,
    build_v4_adapter,
    supported_ablations,
    weight_digest,
)
from janus_nova_two.specs import BYTE_PAD
from tools.run_dia95 import _verify_nova3_diagnostics


def main() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    res: dict[str, Any] = {"schema": "dia101-foundation-verification-v1", "device": str(dev)}

    # 1. Pilot diagnostics (prefix consistency, padding invariance, granular ablations, ALG07)
    torch.manual_seed(23)
    mp = JanusNovaThree(get_nova3_spec("pilot")).to(dev)
    res["pilot_params"] = int(mp.parameter_count())
    res["pilot_diagnostics"] = _verify_nova3_diagnostics(mp, dev)
    res["supported_ablations_nova3"] = list(supported_ablations(mp))

    # Prefix & padding invariance on CUDA/CPU
    mp.eval()
    prompt = torch.randint(32, 120, (1, 18), device=dev)
    ext = torch.cat([prompt, torch.tensor([[65]], device=dev)], dim=1)
    pad = torch.cat([prompt, torch.full((1, 8), BYTE_PAD, dtype=torch.long, device=dev)], dim=1)
    with torch.inference_mode():
        ap = mp.forward_with_aux(prompt)
        ae = mp.forward_with_aux(ext)
        apad = mp.forward_with_aux(pad)
    res["prefix_max_diff"] = float((ap["logits"][:, -1, :] - ae["logits"][:, -2, :]).abs().max().item())
    res["pad_dyn_loss_diff"] = abs(float(ap["dyn_loss"].item()) - float(apad["dyn_loss"].item()))
    res["pad_ent_loss_diff"] = abs(float(ap["hyp_ent_loss"].item()) - float(apad["hyp_ent_loss"].item()))

    # 2. Seeded init order invariance check
    torch.manual_seed(77)
    d_a = weight_digest(JanusNovaThree(get_nova3_spec("pilot")))
    _noise = torch.randn(1000, 1000)
    del _noise
    torch.manual_seed(77)
    d_b = weight_digest(JanusNovaThree(get_nova3_spec("pilot")))
    res["seeded_init_order_invariant"] = (d_a == d_b)

    # 3. Stage 0 & IVIL hook validation on pilot (CPU copy so Stage 0 is deterministic & fast)
    mp_cpu = JanusNovaThree(get_nova3_spec("pilot"))
    subj = build_ivil_subject(mp_cpu, subject_id="nova3_v21_pilot", display_name="nova3_v21_pilot", source_commit="dia101", seed=10101)
    hook_check = GauntletBridge.validate_ivil_subject_hooks(subj)
    res["ivil_hook_validation"] = {
        "passed": bool(hook_check.get("passed")),
        "status": hook_check.get("status"),
        "checked_probe_count": hook_check.get("checked_probe_count"),
        "adapter_error_count": hook_check.get("adapter_error_count"),
    }
    s0_ds = build_gauntlet_stage0_dataset(seed=101001)
    loss_fn, w_loss_fn, step_fn = build_stage0_loss_fns(mp_cpu, seed=10107)
    adp = build_v4_adapter(
        mp_cpu, model_id="nova3_v21_pilot", device="cpu",
        training_metadata={"seed": 7, "n_seeds": 1, "effective_batch_size": 8, "attempted_updates": 1, "successful_updates": 0},
    )
    with tempfile.TemporaryDirectory() as td:
        s0 = GauntletBridge.run_v4_stage0_preflight(
            adp, dataset=s0_ds, loss_fn=loss_fn, weighted_loss_fn=w_loss_fn, train_step_fn=step_fn,
            out_dir=Path(td), fail_fast=True, causal_subject=subj, require_causal_mask=True,
        )
    res["stage0_preflight"] = {
        "preflight_passed": bool(s0.get("preflight_passed")),
        "counts": s0.get("counts"),
        "has_adapter_error": bool(s0.get("has_adapter_error")),
    }

    # 4. S20 construction check (CPU only, no heavy training!)
    ms20 = JanusNovaThree(get_nova3_spec("s20"))
    res["s20_param_count"] = int(ms20.parameter_count())
    res["s20_note"] = "Instantiated and verified parameter count only; no trained S20 checkpoint exists yet."

    out_p = REPO_ROOT / "Experiment Result" / "Gauntlet" / "DIA101" / "summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

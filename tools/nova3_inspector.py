"""Interactive CLI Inspector for trained `JanusNovaThree` checkpoints.

Shows REAL internal model computation (zero fabricated explanations):
  - Candidate choice log-prob ranking
  - Multi-hypothesis belief weights across H=4 dynamics heads
  - Mean epistemic null/abstention probability
  - Pointwise adaptive-depth expected steps
  - Reversible component-ablation score shifts (`mute`, `zero_delta_memory`, `zero_adaptive_depth`)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from janus_nova_three.nova3_model import JanusNovaThree, Nova3Spec
from janus_nova_two.gauntlet_wiring import weight_digest
from janus_nova_two.specs import collate_byte_batch, encode_bytes


def load_nova3_checkpoint(ckpt_path: Path, device: str | torch.device = "cpu") -> tuple[JanusNovaThree, dict]:
    """Strictly load FP32 or FP16 `JanusNovaThree` checkpoints with schema & spec validation."""
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or "spec" not in ck or "state_dict" not in ck:
        raise ValueError(f"Invalid Nova3 checkpoint schema at {ckpt_path}: missing 'spec' or 'state_dict'")
    spec = Nova3Spec(**ck["spec"])
    m = JanusNovaThree(spec).eval()
    sd = {k: (v.float() if v.is_floating_point() and v.dtype != torch.float32 else v) for k, v in ck["state_dict"].items()}
    m.load_state_dict(sd, strict=True)
    m.to(device)
    meta = {k: v for k, v in ck.items() if k != "state_dict"}
    meta["recomputed_weight_sha256_fp32"] = weight_digest(m)
    return m, meta


def inspect_prompt(model: JanusNovaThree, prompt: str, candidates: tuple[str, ...]) -> dict:
    dev = next(model.parameters()).device
    ids, _ = collate_byte_batch([encode_bytes(prompt, add_bos=True, max_len=256)], device=dev, max_len=256)
    with torch.inference_mode():
        aux = model.forward_with_aux(ids)
        base_sc = model.score_choices([prompt], [candidates])[0]
        ablation_shifts = {}
        for mode in ("zero_delta_memory", "sham", "zero_mem_read", "zero_mem_write", "zero_adaptive_depth", "zero_pred_residual", "mute"):
            model.set_ablation(mode)
            sc = model.score_choices([prompt], [candidates])[0]
            model.set_ablation(None)
            ablation_shifts[mode] = {
                "top_choice": max(sc, key=sc.get),
                "max_delta": round(max(abs(base_sc[k] - sc[k]) for k in candidates), 5),
            }
    return {
        "prompt_bytes": len(prompt.encode("utf-8")),
        "top_choice": max(base_sc, key=base_sc.get),
        "scores": {k: round(v, 5) for k, v in base_sc.items()},
        "epistemic_null_prob": round(float(torch.sigmoid(aux["null_logit"].float()).item()), 4),
        "mean_expected_steps": round(float(aux["expected_steps"].float().mean().item()), 3),
        "mean_hypothesis_weights": [round(float(x), 4) for x in aux["hyp_weights"][0].float().mean(dim=0).cpu().tolist()],
        "hypothesis_disagreement": round(float(aux["hyp_disagreement"].item()), 6),
        "ablation_shifts": ablation_shifts,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect real internal state of JanusNovaThree")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--candidates", default="0,1,2,3")
    args = ap.parse_args()

    m, meta = load_nova3_checkpoint(args.ckpt, device="cpu")
    cands = tuple(c.strip() for c in args.candidates.split(",") if c.strip())
    out = inspect_prompt(m, args.prompt, cands)
    out["checkpoint_meta"] = {k: meta[k] for k in ("param_count", "weight_sha256", "recomputed_weight_sha256_fp32", "arch_name", "config_fingerprint") if k in meta}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

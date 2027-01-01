"""Standalone CPU/BF16 model loader and inference demo for Xavier 23."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from model23 import Xavier23LM, Xavier23Spec, weight_digest
from tokenizer23 import Xavier23Tokenizer


def load_x23_checkpoint(ckpt_path: str | Path, *, device: str = "cpu") -> Xavier23LM:
    data = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    spec = Xavier23Spec(**data["spec"])
    model = Xavier23LM(spec, sham_mode=bool(data.get("sham_mode", False)))
    model.load_state_dict(data["model"])
    expected_sha = data.get("weight_sha256")
    actual_sha = weight_digest(model)
    if expected_sha and expected_sha != actual_sha:
        raise ValueError(f"COLD_WEIGHT_SHA_MISMATCH: expected {expected_sha} != actual {actual_sha}")
    return model.to(torch.device(device)).eval()


def run_demo(
    ckpt_path: str | Path,
    tok_path: str | Path,
    prompt: str,
    *,
    max_new_tokens: int = 32,
    temperature: float = 0.0,
) -> dict[str, Any]:
    tok = Xavier23Tokenizer.load(tok_path)
    model = load_x23_checkpoint(ckpt_path, device="cpu")
    p_ids = tok.encode(prompt, add_bos=True, add_eos=False)
    gen = model.generate(p_ids, max_new_tokens=max_new_tokens, temperature=temperature, use_cache=True, seed=0)
    out_text = tok.decode(gen["generated_ids"], skip_special_tokens=True)
    return {
        "prompt": prompt,
        "output": out_text,
        "model_arch": model.arch_name,
        "params": model.parameter_count(),
        "tokenizer_sha256": tok.artifact_sha256,
        "decode_config": gen["decode_config"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--prompt", default="Explain why controlled interventions identify causal effects.")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()
    print(json.dumps(run_demo(args.ckpt, args.tokenizer, args.prompt, max_new_tokens=args.max_new_tokens, temperature=args.temperature), indent=2))


if __name__ == "__main__":
    main()

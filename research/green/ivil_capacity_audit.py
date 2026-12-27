"""Measure future leakage and gradient-connected capacity on identical synthetic inputs."""

import json
import torch
from gauntlet.ivil.diagnostics import audit_causal_future_mask
from .ivil_5model_20m import MODEL_IDS_6, build_20m_model, VOCAB_SIZE


def audit(device):
    rows = {}
    for name in MODEL_IDS_6:
        model = build_20m_model(name, seed=2026).to(device).eval()
        stats = audit_causal_future_mask(model, vocab_size=VOCAB_SIZE, device=device)
        ids = torch.randint(
            1, 120, (2, 33), generator=torch.Generator().manual_seed(91)
        ).to(device)
        logits = model(ids[:, :-1])
        torch.nn.functional.cross_entropy(logits.transpose(1, 2), ids[:, 1:]).backward()
        stats["total"] = sum(p.numel() for p in model.parameters())
        stats["connected"] = sum(
            p.numel() for p in model.parameters() if p.grad is not None
        )
        stats["finite"] = all(
            torch.isfinite(p.grad).all().item()
            for p in model.parameters()
            if p.grad is not None
        )
        rows[name] = stats
        print(name, stats, flush=True)
        del logits, model
    return rows


if __name__ == "__main__":
    import sys
    from pathlib import Path

    Path(sys.argv[1]).write_text(
        json.dumps(
            {"device": torch.cuda.get_device_name(), "rows": audit("cuda")}, indent=2
        )
        + "\n"
    )

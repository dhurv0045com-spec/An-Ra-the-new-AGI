"""Shared frozen encoder used in training and inside the same chat process."""

import hashlib
import json
import os
import sys
from pathlib import Path

from joint_data import training

CACHE = Path.home() / ".cache" / "xavier-desk"
sys.path.insert(0, str(CACHE / "libs"))
os.environ.update(
    HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"
)
import torch  # noqa: E402


def load_language():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        CACHE / "qwen", local_files_only=True, trust_remote_code=False
    )
    net = (
        AutoModelForCausalLM.from_pretrained(
            CACHE / "qwen",
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.float16,
        )
        .to("cuda")
        .eval()
    )
    return tok, net


@torch.inference_mode()
def encode(tok, net, texts):
    parts = []
    for start in range(0, len(texts), 32):
        batch = tok(
            [s.strip().lower() + "." for s in texts[start : start + 32]],
            padding=True,
            return_tensors="pt",
        ).to("cuda")
        out = net.model(**batch, use_cache=False, output_hidden_states=True)
        mask = batch.attention_mask.unsqueeze(-1)
        h = out.hidden_states[15].float()
        parts.append(torch.nn.functional.normalize((h * mask).sum(1) / mask.sum(1)))
    return torch.cat(parts)


def training_cache():
    data = training()
    key = hashlib.sha256(json.dumps(data).encode()).hexdigest()
    return CACHE / f"plan-features-{key[:12]}.pt"


if __name__ == "__main__":
    tok, net = load_language()
    data = training()
    emb = encode(tok, net, [q for q, y in data])
    torch.save(emb.cpu(), training_cache())
    print(emb.shape, training_cache(), torch.cuda.max_memory_allocated())

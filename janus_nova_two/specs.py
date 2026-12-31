"""Parameter-matched model tier specs (`PILOT`, `S20`, `S50`, `S100`) and byte codec."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch

BYTE_VOCAB = 259  # 0..255 raw UTF-8 bytes + PAD(256), BOS(257), EOS(258)
BYTE_PAD = 256
BYTE_BOS = 257
BYTE_EOS = 258


@dataclass(frozen=True)
class ModelTierSpec:
    """Architecture preset guaranteeing parameter-matched Nova 1 vs Nova 2 comparisons."""

    tier: str
    arch: str  # "nova1" | "nova2"
    n_layers: int
    d_model: int
    n_heads: int
    ffn_dim: int
    max_seq_len: int = 256
    ssm_d_state: int = 16
    kv_mem_rank: int = 64
    kv_every: int = 2
    ssm_every: int = 1
    dropout: float = 0.0
    grad_checkpointing: bool = False
    target_params: int = 20_000_000

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_TIERS: dict[tuple[str, str], ModelTierSpec] = {
    # Fast local RTX 4050 & CI verification (~0.85M params)
    ("pilot", "nova1"): ModelTierSpec(
        tier="pilot", arch="nova1", n_layers=4, d_model=128, n_heads=4,
        ffn_dim=320, max_seq_len=256, grad_checkpointing=False, target_params=850_000,
    ),
    ("pilot", "nova2"): ModelTierSpec(
        tier="pilot", arch="nova2", n_layers=4, d_model=128, n_heads=4,
        ffn_dim=64, max_seq_len=256, ssm_d_state=16, kv_mem_rank=32, kv_every=2,
        grad_checkpointing=False, target_params=800_000,
    ),
    # S20 (~20.1M params, parameter-matched!)
    ("s20", "nova1"): ModelTierSpec(
        tier="s20", arch="nova1", n_layers=10, d_model=384, n_heads=6,
        ffn_dim=1216, max_seq_len=256, grad_checkpointing=False, target_params=20_000_000,
    ),
    ("s20", "nova2"): ModelTierSpec(
        tier="s20", arch="nova2", n_layers=10, d_model=384, n_heads=6,
        ffn_dim=640, max_seq_len=256, ssm_d_state=16, kv_mem_rank=64, kv_every=2,
        grad_checkpointing=False, target_params=20_000_000,
    ),
    # S50 (~50.1M params, parameter-matched, grad checkpointing for safe T4 headroom)
    ("s50", "nova1"): ModelTierSpec(
        tier="s50", arch="nova1", n_layers=14, d_model=512, n_heads=8,
        ffn_dim=1664, max_seq_len=256, grad_checkpointing=True, target_params=50_000_000,
    ),
    ("s50", "nova2"): ModelTierSpec(
        tier="s50", arch="nova2", n_layers=14, d_model=512, n_heads=8,
        ffn_dim=896, max_seq_len=256, ssm_d_state=16, kv_mem_rank=64, kv_every=2,
        grad_checkpointing=True, target_params=50_000_000,
    ),
    # S100 (~100.3M params, parameter-matched, grad checkpointing mandatory on 15GB T4)
    ("s100", "nova1"): ModelTierSpec(
        tier="s100", arch="nova1", n_layers=18, d_model=640, n_heads=10,
        ffn_dim=2048, max_seq_len=256, grad_checkpointing=True, target_params=100_000_000,
    ),
    ("s100", "nova2"): ModelTierSpec(
        tier="s100", arch="nova2", n_layers=18, d_model=640, n_heads=10,
        ffn_dim=1088, max_seq_len=256, ssm_d_state=16, kv_mem_rank=96, kv_every=2,
        grad_checkpointing=True, target_params=100_000_000,
    ),
}


def get_tier_spec(tier: str, arch: str) -> ModelTierSpec:
    key = (str(tier).lower(), str(arch).lower())
    if key not in _TIERS:
        raise ValueError(f"Unknown tier/arch combination: {key}. Valid: {sorted(_TIERS)}")
    return _TIERS[key]


def encode_bytes(text: str, *, add_bos: bool = True, add_eos: bool = False, max_len: int = 256) -> list[int]:
    raw = list(str(text).encode("utf-8"))
    out: list[int] = [BYTE_BOS] if add_bos else []
    room = max(0, int(max_len) - len(out) - (1 if add_eos else 0))
    out.extend(raw[:room])
    if add_eos:
        out.append(BYTE_EOS)
    return out


def decode_bytes(ids: Sequence[int]) -> str:
    bs = bytes(int(t) for t in ids if 0 <= int(t) < 256)
    return bs.decode("utf-8", errors="replace")


def collate_byte_batch(
    sequences: Sequence[Sequence[int]],
    *,
    device: torch.device,
    pad_to_multiple: int = 8,
    max_len: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad byte token sequences returning `(input_ids [B, T], valid_mask [B, T])`."""
    trunc = [list(s[:max_len]) for s in sequences]
    mx = max((len(s) for s in trunc), default=1)
    if pad_to_multiple > 1:
        mx = ((mx + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple
    mx = min(max(mx, 2), max_len)
    b = len(trunc)
    ids = torch.full((b, mx), BYTE_PAD, dtype=torch.long, device=device)
    mask = torch.zeros((b, mx), dtype=torch.bool, device=device)
    for i, s in enumerate(trunc):
        k = min(len(s), mx)
        if k > 0:
            ids[i, :k] = torch.tensor(s[:k], dtype=torch.long, device=device)
            mask[i, :k] = True
    return ids, mask

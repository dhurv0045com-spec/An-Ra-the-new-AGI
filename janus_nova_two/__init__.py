"""JANUS NOVA TWO & Scaled JANUS NOVA ONE (`20M / 50M / 100M` + `PILOT`) package."""

from .nova1_scaled import JanusNovaOneScaledLM
from .nova2_model import JanusNovaTwoModel
from .specs import (
    BYTE_BOS,
    BYTE_EOS,
    BYTE_PAD,
    BYTE_VOCAB,
    ModelTierSpec,
    decode_bytes,
    encode_bytes,
    get_tier_spec,
)

__version__ = "2.0.0"
__all__ = [
    "BYTE_BOS",
    "BYTE_EOS",
    "BYTE_PAD",
    "BYTE_VOCAB",
    "JanusNovaOneScaledLM",
    "JanusNovaTwoModel",
    "ModelTierSpec",
    "__version__",
    "decode_bytes",
    "encode_bytes",
    "get_tier_spec",
]

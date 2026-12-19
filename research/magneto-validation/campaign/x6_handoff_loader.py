"""Standalone loader template. Export embeds the runtime archive in PAYLOAD."""
import base64
import hashlib
import io
from pathlib import Path
import sys
import tempfile
import zipfile

PAYLOAD = ""
PAYLOAD_SHA256 = ""


def load_for_gauntlet(checkpoint_path, device, io_contract, scale="S20", seed=7):
    import torch
    blob = base64.b85decode(PAYLOAD)
    if hashlib.sha256(blob).hexdigest() != PAYLOAD_SHA256:
        raise ValueError("X6 runtime snapshot digest mismatch")
    # The directory must remain available for lazy imports throughout evaluation.
    home = Path(tempfile.mkdtemp(prefix="magneto_x6_"))
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        for member in archive.namelist():
            target = (home / member).resolve()
            if home.resolve() not in target.parents:
                raise ValueError("Unsafe snapshot member")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(member))
    sys.path.insert(0, str(home))
    from magneto_historical_graft import _install_qios_variant
    from x6vend.v5_model.core import packed_layout
    build, _ = _install_qios_variant(None, "graft")
    model = build("R-Ref", scale, seed=seed)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    def generate(prompts, max_new_tokens):
        with torch.inference_mode():
            rows = model.generate_bytes_batch(prompts, max_new_bytes_list=[max_new_tokens] * len(prompts))
        return [{"text": r["text"], "truncated": not r["terminated_by_eos"] and
                 r["generated_bytes"] >= max_new_tokens} for r in rows]

    def forward_logits(raw_bytes):
        # Gauntlet's tensor probes use raw byte values. The X6 vocabulary
        # reserves its first four indices for special tokens.
        tokens = raw_bytes.long() + 4
        # X6 conditions its cognitive modules on the prompt boundary. Probe
        # each prefix at its own boundary to obtain autoregressive logits.
        logits = []
        for end in range(1, tokens.shape[1] + 1):
            prefix = tokens[:, :end]
            positions, mask = packed_layout(torch.zeros_like(prefix), torch_module=torch)
            logits.append(model(prefix, positions, mask)["log_p_unified"][:, -1:])
        return torch.cat(logits, dim=1)

    class ByteProbeModule(torch.nn.Module):
        """Expose the same trained model through Gauntlet's tensor probe API."""
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, raw_bytes):
            return forward_logits(raw_bytes)

    return {"module": ByteProbeModule(), "generate_fn": generate, "forward_logits_fn": forward_logits}

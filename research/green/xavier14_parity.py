"""Check separately compiled native stopping kernels against the CUDA hidden states."""

import argparse
import ctypes
import json
import sys
from pathlib import Path

import torch

from .xavier14 import Xavier14, prefix_mix


def verify(checkpoint, folder):
    m = Xavier14.load(checkpoint, "cuda")
    pairs = []

    def capture(module, args, output):
        pairs.append((args[0], output))

    handle = m.iron.register_forward_hook(capture)
    with torch.no_grad():
        for n in (1, 7, 33, 97):
            m(
                torch.randint(
                    1, 120, (1, n), generator=torch.Generator().manual_seed(2026 + n)
                ).cuda()
            )
    handle.remove()
    results = {}
    for lang in ("c", "cpp", "rust"):
        lib = ctypes.CDLL(
            str(
                (
                    folder / (lang + (".dll" if sys.platform == "win32" else ".so"))
                ).resolve()
            )
        )
        fn = lib.x14_mix
        fn.argtypes = [ctypes.c_void_p] * 3 + [
            ctypes.c_float,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        fn.restype = None
        errors = []
        for a, b in pairs:
            ref = prefix_mix(a, b, m.halt.weight, m.halt.bias)[0].detach().cpu()
            x, y, w = [t.detach().cpu().contiguous() for t in (a, b, m.halt.weight)]
            out = torch.empty_like(x)
            fn(
                x.data_ptr(),
                y.data_ptr(),
                w.data_ptr(),
                m.halt.bias.item(),
                x.size(1),
                x.size(2),
                out.data_ptr(),
            )
            torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
            errors.append(float((out - ref).abs().max()))
        results[lang] = errors
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    print(json.dumps(verify(args.checkpoint, args.folder)))

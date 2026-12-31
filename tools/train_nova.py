"""DIA-56/57 single-thread qualification and matched training. No GPU jobs here."""

import argparse
import hashlib
import subprocess
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from anra_v5.palantiri import GauntletBridge as Bridge
from experiments.nova.model import PRESETS, Nova, batch, loss
from gauntlet.ivil import IvilSubject
from tools.run_united42 import save

STEPS = 600
SEEDS = (561, 563)


def digest(m):
    h = hashlib.sha256()
    for p in m.state_dict().values():
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load(path):
    r = torch.load(path, map_location="cpu", weights_only=True)
    m = Nova(*r["config"])
    m.load_state_dict(r["model"])
    if digest(m) != r["digest"]:
        raise ValueError("checkpoint digest")
    return m.eval()


def fixture():
    result = {}
    for name, seed in (("train", 7901), ("eval", 7902)):
        g = torch.Generator().manual_seed(seed)
        rows = []
        for i in range(32):
            x = torch.randint(2, (17, 7), generator=g)
            y = x[:, 0] ^ x[:, 1]
            data = torch.cat((x[:-1], y[:-1, None]), 1).flatten().tolist()
            result_bit = int(y[-1])
            rows.append(
                {
                    "prompt": data + x[-1].tolist(),
                    "gold": str(result_bit),
                    "oracle_expected": str(int(x[-1, 0] != x[-1, 1])),
                    "parent_id": f"{name}/{i}",
                }
            )
        result[name] = rows
    return result


def live_adapter(m, name):
    device = str(next(m.parameters()).device)

    @torch.no_grad()
    def read(prompts):
        rows = [list(str(x).encode()[-32:]) for x in prompts]
        u = torch.tensor([r + [0] * (32 - len(r)) for r in rows], device=device)
        out = []
        for part in u.split(32):
            padded = F.pad(part, (0, 0, 0, 32 - len(part)))
            out.extend(m(padded).sigmoid().mean(-1)[: len(part)].cpu().tolist())
        return out

    return Bridge.build_live_adapter(
        model_id=name,
        architecture_id="janus_nova",
        io_contract="numeric_readout",
        module=m,
        device=device,
        predict_numeric_fn=read,
        batch_size=32,
    )


def qualify(m, name, path, commit=None):
    device = str(next(m.parameters()).device)
    x, y, *_ = batch(7777, 1, 4, device)
    with torch.no_grad():
        torch.testing.assert_close(
            m(x, y),
            torch.cat([m(a, b) for a, b in zip(x.split(1), y.split(1), strict=True)]),
            atol=1e-5,
            rtol=1e-4,
        )

    @torch.no_grad()
    def causal():
        other = y[:, :12].clone()
        other[:, 6:] = 1 - other[:, 6:]
        delta = (m.stream(x[:, :12], y[:, :12]) - m.stream(x[:, :12], other)).abs()
        return {
            "max_future_leak": delta[:, :6].max().item(),
            "future_sensitivity": delta[:, 6:].mean().item(),
        }

    subj = IvilSubject(
        subject_id=name,
        display_name="Janus Nova",
        model_family="janus_nova",
        backend_kind="pytorch",
        source_branch="BALAH",
        source_commit=commit
        or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        device=device,
        actual_param_count=sum(p.numel() for p in m.parameters()),
        causal_mask_fn=causal,
    )
    live = live_adapter(m, name)

    def grad(mode):
        m.zero_grad(set_to_none=True)
        n = 2 if mode == "micro" else 1
        for part in zip(*(t.chunk(n) for t in batch(7777, 1, 4, device)), strict=True):
            (loss(m, part) / n).backward()
        return torch.cat([p.grad.detach().flatten() for p in m.parameters()])

    def objective(w):
        return F.binary_cross_entropy_with_logits(w, w.new_tensor([0.0, 1.0, 0.0, 1.0]))

    report = Bridge.run_v4_stage0_preflight(
        live,
        dataset=fixture(),
        loss_fn=objective,
        train_step_fn=grad,
        causal_subject=subj,
        require_causal_mask=True,
        out_dir=path / "stage0",
        fail_fast=True,
    )
    save(path / "causal.json", report["causal_leakage_gate"])
    m.zero_grad(set_to_none=True)
    if report["has_adapter_error"] or not report["passed"] or report["counts"]["FAIL"]:
        raise RuntimeError(report["verdicts"])
    return live, report["counts"]


def fit(root, kind, seed, *, parent=None, layers=0, interactions=False):
    torch.manual_seed(seed)
    name = f"{kind}-{seed}"
    path = root / name
    path.mkdir(exist_ok=True, parents=True)
    if parent is None:
        cfg = PRESETS[kind]
        m = Nova(*cfg)
    else:
        cfg = (
            parent.width,
            len(parent.blocks),
            interactions,
            len(parent.twins) + layers,
        )
        m = parent.extend(layers, interactions)
        x, y, *_ = batch(9999, 1, 4)
        with torch.no_grad():
            torch.testing.assert_close(parent(x, y), m(x, y), rtol=0, atol=0)
    steps = STEPS if parent is None else 300
    live, gate = qualify(m, name, path)
    count = sum(p.numel() for p in m.parameters())
    print(name, count, gate, flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=0.01)

    def step(i):
        opt.zero_grad(set_to_none=True)
        l = loss(
            m,
            batch(seed, i if parent is None else 600 + i, enriched=parent is not None),
        )
        l.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        return float(l.detach())

    def snapshot(i, filename):
        tmp = path / "writing.tmp"
        torch.save(
            {
                "model": m.state_dict(),
                "optimizer": opt.state_dict(),
                "step": i,
                "config": cfg,
                "seed": seed,
                "rng": torch.get_rng_state(),
                "digest": digest(m),
            },
            tmp,
        )
        tmp.replace(path / filename)

    def restore(filename):
        state = torch.load(path / filename, map_location="cpu", weights_only=True)
        if state["config"] != cfg or state["seed"] != seed:
            raise ValueError("bad resume")
        m.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        return state["step"]

    m.train()
    info = {"params": count, "seed": seed, "config": cfg, "stage0": gate}
    step(0)
    snapshot(1, "parity.pt")
    first = step(1)
    before = digest(m)
    restore("parity.pt")
    if first != step(1) or before != digest(m):
        raise RuntimeError("restart divergence")
    info["resume_parity"] = True
    start = 2
    if (path / "resume.pt").exists():
        start = restore("resume.pt")
    curve = []
    then = time.perf_counter()
    for i in range(start, steps):
        v = step(i)
        if i + 1 in (100, 300, 600):
            snapshot(i + 1, f"step-{i + 1}.pt")
        if (i + 1) % 50 == 0:
            snapshot(i + 1, "resume.pt")
            curve.append([i + 1, v])
    info.update(seconds=time.perf_counter() - then, curve=curve, digest=digest(m))
    restored = load(path / f"step-{steps}.pt")
    x, y, *_ = batch(9300, 3, 8)
    with torch.no_grad():
        torch.testing.assert_close(m(x, y), restored(x, y), rtol=0, atol=0)
        torch.testing.assert_close(m(x, y), restored.grow()(x, y), rtol=0, atol=0)
    m.eval()
    stage = Bridge.run_v4_stage1_checkpoint(
        live, batch_size=32, out_dir=path / "stage1"
    )
    if (
        stage["has_adapter_error"]
        or stage["counts"]["FAIL"]
        or digest(m) != info["digest"]
    ):
        raise RuntimeError(stage["verdicts"])
    info.update(steps=steps, stage1=stage["counts"], cold=True, growth=True)
    save(path / "fit.json", info)
    print(name, info["seconds"], info["curve"][-1:])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for s in SEEDS:
        for k in ("micro", "small"):
            fit(args.root, k, s)

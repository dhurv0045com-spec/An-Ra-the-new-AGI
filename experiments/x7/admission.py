"""Production-shape preflight with disposable weights and measured resource receipts."""

import argparse
import gc
import time
from pathlib import Path

import torch
from .custody import write_json
from .design import TOP
from .models import X7_ARCHITECTURES, build_x7_model
from .objectives import compute_x7_objective_losses


def verify_next_update(device):
    from tempfile import TemporaryDirectory
    from .custody import save_checkpoint, locate, restore

    cases = [
        dict(prompt="Read A.", private_gold={"typed_target": "ANSWER:A"}),
        dict(prompt="Read B.", private_gold={"typed_target": "ANSWER:B"}),
    ]
    m = build_x7_model("P-Ref+", "tiny", seed=13).to(device)
    o = torch.optim.AdamW(m.parameters(), lr=1e-4)
    sc = torch.amp.GradScaler("cuda", init_scale=128)

    def update():
        o.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            l = compute_x7_objective_losses(m, cases)["total_loss_t"]
        sc.scale(l).backward()
        sc.step(o)
        sc.update()

    with TemporaryDirectory() as td:
        folder = Path(td) / "probe"
        update()
        save_checkpoint(folder, m, o, sc, dict(spec="x7-admission", step=1))
        update()
        expected = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        expected_scale = sc.get_scale()
        restore(locate([Path(td)], "probe", "x7-admission"), m, o, sc, "x7-admission")
        update()
        if sc.get_scale() != expected_scale or any(
            not torch.equal(v, m.state_dict()[k].cpu()) for k, v in expected.items()
        ):
            raise ValueError(
                "FP16 subsequent update differs from uninterrupted control"
            )
    return True


def profile(output):
    if torch.cuda.device_count() != 2 or any(
        "T4" not in torch.cuda.get_device_name(i) for i in range(2)
    ):
        raise RuntimeError("Select dual T4 before profiling FULL.")
    torch.use_deterministic_algorithms(True)
    from .instrument import qualify

    write_json(Path(output) / "INSTRUMENT.json", qualify())
    parity = [verify_next_update(torch.device("cuda", i)) for i in range(2)]
    rows = []
    for i, (arch, scale) in enumerate(
        [(a, "S20") for a in X7_ARCHITECTURES] + [(a, "S50") for a in TOP]
    ):
        dev = torch.device("cuda", i % 2)
        torch.cuda.set_device(dev)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        m = build_x7_model(arch, scale, seed=23).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=0.0001)
        # Longest registered context, unequal prompts, distinct equal-length targets.
        cases = [
            dict(
                prompt="Evidence " + "X" * (608 - j * 30),
                pair_group_id="p",
                case_id=str(j),
                private_gold={"typed_target": "ANSWER:" + str(j)},
                pair_relation="decisive_flip",
            )
            for j in range(2)
        ]
        scaler = torch.amp.GradScaler("cuda", init_scale=128)
        torch.cuda.synchronize(dev)
        start = time.monotonic()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = compute_x7_objective_losses(
                m, cases, objective="pairmargin-v2", max_length=m.max_ctx
            )["total_loss_t"]
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(
            m.parameters(), 1.0, error_if_nonfinite=True
        )
        if not torch.isfinite(loss) or norm <= 0:
            raise RuntimeError(f"Admission gradient failure: {arch} {scale}")
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize(dev)
        elapsed = time.monotonic() - start
        active = sum(
            p.numel()
            for p in m.parameters()
            if p.grad is not None and p.grad.detach().count_nonzero().item()
        )
        m.eval()
        generated = m.generate_bytes_batch(["Evidence?"], max_new_bytes_list=[4])
        if len(generated) != 1:
            raise ValueError("Missing generated response")
        rows.append(
            dict(
                arch=arch,
                scale=scale,
                device=str(dev),
                seconds_per_profile_microbatch=elapsed,
                parameters=sum(p.numel() for p in m.parameters()),
                gradient_active_tensor_parameters=active,
                peak_allocated=torch.cuda.max_memory_allocated(dev),
                peak_reserved=torch.cuda.max_memory_reserved(dev),
            )
        )
        write_json(
            Path(output) / "T4_PROFILE.json", dict(status="IN_PROGRESS", rows=rows)
        )
        del m, opt, loss, scaler
        gc.collect()
    import subprocess

    source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    from .design import registry

    all_jobs = registry()
    times = {(r["arch"], r["scale"]): r["seconds_per_profile_microbatch"] for r in rows}
    estimate = sum(
        j.updates * 8 * times.get((j.arch, j.scale), times["Base", "S20"])
        for j in all_jobs
    )
    write_json(
        Path(output) / "T4_PROFILE.json",
        dict(
            status="PASS",
            illustrative_worker_hours=estimate / 3600,
            forecast_basis="Long padded pair-margin microbatch with Adam step times eight; excludes scientific evaluation. Use real rolling throughput before scheduling later sessions.",
            registered_attempted_updates=sum(j.updates for j in all_jobs),
            rows=rows,
            source=source,
            torch_version=torch.__version__,
            next_update_equal=parity,
        ),
    )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output")
    profile(p.parse_args().output)

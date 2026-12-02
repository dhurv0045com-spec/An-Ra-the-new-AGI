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

    if device.type == "cuda":
        torch.cuda.set_device(device)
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
            not torch.allclose(v, m.state_dict()[k].cpu(), atol=1e-6, rtol=1e-5)
            for k, v in expected.items()
        ):
            raise ValueError(
                "FP16 subsequent update differs from uninterrupted control"
            )
    return True


def profile(output, *, allow_cpu_skip=False):
    n_gpus = torch.cuda.device_count()
    from .instrument import qualify

    torch.use_deterministic_algorithms(True, warn_only=True)
    if n_gpus == 0:
        if allow_cpu_skip:
            write_json(Path(output) / "INSTRUMENT.json", qualify())
            write_json(
                Path(output) / "T4_PROFILE.json",
                dict(
                    status="SKIPPED_NO_CUDA",
                    gpu_count=0,
                    gpu_names=[],
                    rows=[],
                    torch_version=torch.__version__,
                ),
            )
            return []
        raise RuntimeError(
            "No CUDA GPU detected (cuda_device_count=0). In Kaggle Settings -> Accelerator, select 'GPU T4 x2' before profiling FULL."
        )

    write_json(Path(output) / "INSTRUMENT.json", qualify())
    parity = [verify_next_update(torch.device("cuda", i)) for i in range(n_gpus)]
    rows = []
    for i, (arch, scale) in enumerate(
        [(a, "S20") for a in X7_ARCHITECTURES] + [(a, "S50") for a in TOP]
    ):
        dev = torch.device("cuda", i % n_gpus)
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
        loss = None
        stepped = False
        for _attempt in range(3):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = compute_x7_objective_losses(
                    m, cases, objective="pairmargin-v2", max_length=m.max_ctx
                )["total_loss_t"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Admission loss failure: {arch} {scale}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(
                m.parameters(), 1.0, error_if_nonfinite=False
            )
            scaler.step(opt)
            scaler.update()
            if torch.isfinite(norm) and norm > 0:
                stepped = True
                break
        if not stepped:
            raise RuntimeError(f"Admission gradient failure: {arch} {scale}")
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
            gpu_count=n_gpus,
            gpu_names=[torch.cuda.get_device_name(i) for i in range(n_gpus)],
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
    p.add_argument("--allow-cpu-skip", action="store_true")
    args = p.parse_args()
    profile(args.output, allow_cpu_skip=args.allow_cpu_skip)

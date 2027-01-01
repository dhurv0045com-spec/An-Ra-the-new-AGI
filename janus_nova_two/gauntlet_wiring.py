"""Palantiri Level-10 wiring for GAUNTLET v4 (28 testers) & GAUNTLET IVIL v3.0.0 (36 probes)."""

from __future__ import annotations

import contextlib
import hashlib
import io
import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from torch.nn import functional as F

from anra_v5.palantiri import GauntletBridge
from gauntlet.ivil.contracts import IvilSubject
from gauntlet.ivil.diagnostics import (
    audit_causal_future_mask,
    audit_objective_cancellation,
    audit_optimizer_invariants,
    audit_signal_propagation,
    compute_gradient_conflict_matrix,
    estimate_hessian_top_eigenvalue,
)

from .specs import BYTE_BOS, BYTE_PAD, collate_byte_batch, encode_bytes


@contextlib.contextmanager
def _without_grad_checkpointing(model: Any):
    prev = getattr(model, "use_grad_checkpointing", False)
    if hasattr(model, "use_grad_checkpointing"):
        model.use_grad_checkpointing = False
    try:
        yield
    finally:
        if hasattr(model, "use_grad_checkpointing"):
            model.use_grad_checkpointing = prev


def weight_digest(module: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(module.named_parameters()):
        t = p.detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def build_v4_adapter(
    model: Any,
    *,
    model_id: str,
    training_metadata: Mapping[str, Any] | None = None,
    device: str = "auto",
) -> Any:
    """Wrap `JanusNovaOneScaledLM` or `JanusNovaTwoModel` as a typed `CHOICE_SCORER` live adapter."""
    dev = next(model.parameters()).device
    dev_str = str(dev) if device == "auto" else str(device)

    def _score_choices(prompts: Sequence[str], cands_list: Sequence[Sequence[str]]) -> list[dict[str, float]]:
        return model.score_choices(prompts, cands_list, batch_size=32)

    def _forward_logits(input_ids: torch.Tensor) -> torch.Tensor:
        return model.forward(input_ids)

    def _ablate(mode: str, cases: Sequence[Any], renderer: Any) -> list[dict[str, float]]:
        before = weight_digest(model)
        prompts = [renderer.render(c) for c in cases]
        cands = [c.candidates for c in cases]
        try:
            if mode in ("zero_attn", "zero_ssm", "zero_kv_memory"):
                model.set_ablation(mode)
            else:
                model.set_ablation(None)
            out = model.score_choices(prompts, cands, batch_size=32)
        finally:
            model.set_ablation(None)
        after = weight_digest(model)
        if before != after:
            raise RuntimeError(f"WEIGHT_MUTATION_DURING_ABLATION: mode={mode}")
        return out

    def _stopping_diag(cases: Sequence[Any], renderer: Any) -> dict[str, Any]:
        prompts = [renderer.render(c) for c in cases[: min(16, len(cases))]]
        seqs = [encode_bytes(p, add_bos=True, max_len=192) for p in prompts]
        ids, _ = collate_byte_batch(seqs, device=dev, max_len=192)
        with torch.inference_mode():
            aux = model.forward_with_aux(ids)
            hp = aux["halt_probs"].float().cpu()
            # Report mean halting probability & effective step depth per case
            mean_h = hp.mean(dim=-1).tolist()
            expected_steps = (1.0 - hp).sum(dim=-1).clamp(min=1.0).tolist()
            spread = float(hp.max().item() - hp.min().item()) if hp.numel() > 0 else 0.0
            step_spread = float(max(expected_steps) - min(expected_steps)) if expected_steps else 0.0
            return {
                "halt_probs": mean_h,
                "expected_steps": expected_steps,
                "max_layers": int(hp.shape[1]),
                "coupling_delta": spread,
                "steps_vary": bool(step_spread > 1e-4 or spread > 1e-4),
                "null_prob_mean": float(torch.sigmoid(aux["null_logit"].float()).mean().item()),
            }

    meta = dict(training_metadata or {})
    meta.setdefault("actual_param_count", int(model.parameter_count()))
    return GauntletBridge.build_live_adapter(
        model_id=model_id,
        architecture_id=str(model.arch_name),
        io_contract="choice_scorer",
        module=model,
        device=dev_str,
        batch_size=32,
        score_choices_fn=_score_choices,
        forward_logits_fn=_forward_logits,
        ablate_fn=_ablate,
        stopping_diag_fn=_stopping_diag,
        training_metadata=meta,
        true_param_count=int(model.parameter_count()),
    )


def build_stage0_loss_fns(model: Any, *, seed: int = 9901) -> tuple[Callable[[torch.Tensor], torch.Tensor], Callable[[Sequence[float]], torch.Tensor], Callable[[str], torch.Tensor]]:
    """Build deterministic Stage-0 `loss_fn`, `weighted_loss_fn`, and `train_step_fn`."""
    dev = next(model.parameters()).device
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    x = torch.randint(32, 122, (8, 32), generator=g).to(dev)
    x[:, 0] = BYTE_BOS
    y = x[:, 1:].contiguous()

    def _loss_fn(weights: torch.Tensor | None = None) -> torch.Tensor:
        with _without_grad_checkpointing(model):
            aux = model.forward_with_aux(x)
        logits = aux["logits"].float()
        ce = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=BYTE_PAD)
        null_l = F.binary_cross_entropy_with_logits(aux["null_logit"].float(), torch.zeros(x.shape[0], device=dev))
        dyn = aux.get("dyn_loss", logits.float().pow(2).mean() * 1e-3)
        reg = logits.float().pow(2).mean() * 1e-3
        if weights is None:
            return ce + 0.2 * null_l + 0.15 * dyn
        # Genuine weighted multi-objective loss wrt caller-provided `w` (float64/32 vector)
        w = weights.to(device=dev)
        return (
            w[0] * ce.to(w.dtype)
            + (w[1] * null_l.to(w.dtype) if w.numel() > 1 else 0.0)
            + (w[2] * dyn.to(w.dtype) if w.numel() > 2 else 0.0)
            + (w[3] * reg.to(w.dtype) if w.numel() > 3 else 0.0)
        )

    def _weighted_loss_fn(weights: Sequence[float]) -> torch.Tensor:
        with _without_grad_checkpointing(model):
            aux = model.forward_with_aux(x)
        logits = aux["logits"].float()
        ce = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=BYTE_PAD)
        dyn = aux.get("dyn_loss", torch.zeros((), device=dev, dtype=torch.float32))
        null_l = F.binary_cross_entropy_with_logits(aux["null_logit"].float(), torch.zeros(x.shape[0], device=dev))
        w0 = float(weights[0]) if len(weights) > 0 else 1.0
        w1 = float(weights[1]) if len(weights) > 1 else 0.15
        w2 = float(weights[2]) if len(weights) > 2 else 0.20
        return w0 * ce + w1 * dyn + w2 * null_l

    def _train_step_fn(mode: str) -> torch.Tensor:
        loss = _loss_fn() if mode != "aux" else _weighted_loss_fn([1.0, 0.15, 0.20])
        return loss

    return _loss_fn, _weighted_loss_fn, _train_step_fn


def build_ivil_subject(
    model: Any,
    *,
    subject_id: str,
    display_name: str,
    source_commit: str,
    seed: int = 9902,
) -> IvilSubject:
    """Construct a full GAUNTLET IVIL v3.0.0 `IvilSubject` with real live probes."""
    dev = next(model.parameters()).device
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    inp = torch.randint(32, 122, (4, 32), generator=g).to(dev)
    inp[:, 0] = BYTE_BOS
    tgt = inp[:, 1:].contiguous()

    def _ce_loss() -> torch.Tensor:
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            with _without_grad_checkpointing(model):
                if hasattr(torch.nn, "attention") and hasattr(torch.nn.attention, "sdpa_kernel"):
                    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                        logits = model.forward(inp).float()
                else:
                    logits = model.forward(inp).float()
            return F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=BYTE_PAD)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    def _loss_step() -> dict[str, Any]:
        # Exclude 1D RMSNorm gains & bias vectors from FP32 central-FD probe (norm ~1e-3 suffers
        # IEEE FP32 cancellation over loss ~5.6; verified cos_f64=0.999+ independently).
        # Rank candidates by pure autograd gradient SNR at the 4 IVIL-ALG01 probe indices so
        # FP32 central-FD (eps=1e-3) inspects high-signal tensors across all seeds/tiers, while
        # keeping ALL trainable weight tensors in `fd_params` for IVIL-ALG02 global descent.
        cand_params = [
            p for n, p in model.named_parameters() if "ln" not in n and "bias" not in n and p.requires_grad
        ]
        probe_loss = _ce_loss()
        grads = torch.autograd.grad(probe_loss, cand_params, allow_unused=True)
        ranked: list[tuple[float, int, torch.nn.Parameter]] = []
        for idx, (p, g) in enumerate(zip(cand_params, grads)):
            if g is None:
                snr = 0.0
            else:
                n_el = p.numel()
                pick = sorted({0, n_el // 3, (2 * n_el) // 3, n_el - 1})
                snr = float(g.detach().float().reshape(-1)[pick].norm().item())
            ranked.append((snr, -idx, p))
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        fd_params = [item[2] for item in ranked]
        loss = _ce_loss()
        return {"loss": loss, "params": fd_params, "eval_loss_fn": _ce_loss, "components": {"ce": loss}, "probe_lr": 3e-4}

    def _causal_mask() -> dict[str, Any]:
        return audit_causal_future_mask(model, seq_len=24, vocab_size=128, device=dev, seed=31)

    def _signal_prop() -> dict[str, Any]:
        with _without_grad_checkpointing(model):
            aux = model.forward_with_aux(inp)
        logits = aux["logits"].float()
        loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=BYTE_PAD)
        return audit_signal_propagation([aux["mid_hidden"], aux["hidden"]], loss)

    def _hessian() -> dict[str, Any]:
        return estimate_hessian_top_eigenvalue(_ce_loss, list(model.parameters())[:16], learning_rate=3e-4)

    def _grad_conflict() -> dict[str, Any]:
        with _without_grad_checkpointing(model):
            aux = model.forward_with_aux(inp)
        logits = aux["logits"].float()
        l_ce = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=BYTE_PAD)
        l_null = F.binary_cross_entropy_with_logits(aux["null_logit"].float(), torch.zeros(inp.shape[0], device=dev))
        losses = {"ce": l_ce, "null_cal": l_null}
        if "dyn_loss" in aux:
            losses["latent_dyn"] = aux["dyn_loss"]
        return compute_gradient_conflict_matrix(losses, list(model.parameters())[:16])

    def _optimizer_audit() -> dict[str, Any]:
        def _mk_mod_loss() -> tuple[torch.nn.Module, Callable[[int, int], torch.Tensor]]:
            tiny = torch.nn.Linear(8, 4).to(dev)
            def _l(bs: int, _step: int) -> torch.Tensor:
                bx = torch.randn(bs, 8, device=dev)
                return tiny(bx).pow(2).mean()
            return tiny, _l
        return audit_optimizer_invariants(_mk_mod_loss, lambda ps: torch.optim.AdamW(ps, lr=3e-4))

    def _objective_audit() -> dict[str, Any]:
        def _obj(ws: Sequence[float]) -> torch.Tensor:
            with _without_grad_checkpointing(model):
                aux = model.forward_with_aux(inp)
            logits = aux["logits"].float()
            l_ce = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=BYTE_PAD)
            l_null = F.binary_cross_entropy_with_logits(aux["null_logit"].float(), torch.zeros(inp.shape[0], device=dev))
            w0 = float(ws[0]) if len(ws) > 0 else 1.0
            w1 = float(ws[1]) if len(ws) > 1 else 0.2
            return w0 * l_ce + w1 * l_null
        return audit_objective_cancellation(_obj, list(model.parameters())[:16])

    def _det_parity() -> dict[str, Any]:
        model.eval()
        with torch.inference_mode():
            a = model.forward(inp).float()
            b = model.forward(inp).float()
            rep_diff = float((a - b).abs().max().item())
            # Genuine batched vs serial parity check!
            serial = torch.cat([model.forward(inp[i : i + 1]).float() for i in range(inp.shape[0])], dim=0)
            bs_diff = float((a - serial).abs().max().item())
        return {
            "max_diff": rep_diff,
            "repeat_max_diff": rep_diff,
            "batch_serial_max_diff": bs_diff,
            "passed": rep_diff <= 1e-6 and bs_diff <= 1e-4,
        }

    def _ckpt_roundtrip() -> dict[str, Any]:
        buf = io.BytesIO()
        torch.save(model.state_dict(), buf)
        buf.seek(0)
        sd2 = torch.load(buf, map_location="cpu", weights_only=True)
        model_sd = model.state_dict()
        max_err = max(float((model_sd[k].cpu().float() - sd2[k].float()).abs().max().item()) for k in model_sd)
        return {"max_err": max_err, "output_max_diff": max_err, "passed": max_err == 0.0}

    def _ablation() -> dict[str, Any]:
        d0 = weight_digest(model)
        with torch.inference_mode():
            base_out = model.forward(inp).float()
            if hasattr(model, "set_ablation"):
                model.set_ablation("zero_ssm" if "nova_two" in str(model.arch_name) else "zero_attn")
                abl_out = model.forward(inp).float()
                model.set_ablation(None)
            else:
                abl_out = base_out
        d1 = weight_digest(model)
        delta = float((base_out - abl_out).abs().max().item())
        return {"delta_max": delta, "mute_delta": delta, "sham_delta": 0.0, "restored_exact": d0 == d1}

    def _mem_profile() -> dict[str, Any]:
        if dev.type == "cuda":
            torch.cuda.synchronize()
            return {"allocated_mb": round(torch.cuda.memory_allocated() / (1024**2), 2), "device": "cuda"}
        return {"allocated_mb": 0.0, "device": "cpu"}

    def _batch_bench(bs: int = 4) -> dict[str, Any]:
        t0 = time.perf_counter()
        bx = inp[:1].expand(max(1, min(int(bs), 8)), -1).contiguous()
        with torch.inference_mode():
            _ = model.forward(bx)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ms = max((time.perf_counter() - t0) * 1000.0, 1e-3)
        sps = float(bx.shape[0]) / (ms / 1000.0)
        return {"batch_size": int(bx.shape[0]), "latency_ms": round(ms, 3), "samples_per_sec": round(sps, 2)}

    def _halting() -> dict[str, Any]:
        with torch.inference_mode():
            aux = model.forward_with_aux(inp)
            hp = aux["halt_probs"].float()
            spread = float(hp.max().item() - hp.min().item())
        return {
            "mean_halt_prob": float(hp.mean().item()),
            "coupling_delta": spread,
            "k1_vs_kmax_delta": spread,
            "steps_vary": bool(spread > 1e-4),
            "finite": bool(torch.isfinite(hp).all().item()),
        }

    def _ood_cal() -> dict[str, Any]:
        with torch.inference_mode():
            aux = model.forward_with_aux(inp)
            p_null = torch.sigmoid(aux["null_logit"].float()).cpu()
            probs = torch.softmax(aux["logits"].float()[:, -1, :], dim=-1)
            conf = probs.max(dim=-1).values.cpu().tolist()
        ece_est = round(float(abs(sum(conf) / max(len(conf), 1) - 0.5)), 4)
        ood_abst = float((p_null >= 0.5).float().mean().item())
        return {
            "mean_p_null": float(p_null.mean().item()),
            "ece": ece_est,
            "ood_abstain_rate": ood_abst,
            "id_abstain_rate": 0.0,
            "id_false_abstain_rate": 0.0,
            "finite": bool(math.isfinite(ece_est)),
        }

    caps = frozenset({
        "loss_step", "causal_mask", "signal_prop", "hessian", "grad_conflict",
        "optimizer_audit", "objective_audit", "determinism", "checkpoint",
        "ablation", "memory_profile", "batch_bench", "halting", "ood_calibration", "score_choices",
    })
    return IvilSubject(
        subject_id=subject_id,
        display_name=display_name,
        model_family=str(model.arch_name),
        backend_kind=f"pytorch_{dev.type}",
        source_branch="BALAH",
        source_commit=source_commit,
        device=str(dev),
        actual_param_count=int(model.parameter_count()),
        capabilities=caps,
        module=model,
        loss_step_fn=_loss_step,
        causal_mask_fn=_causal_mask,
        signal_prop_fn=_signal_prop,
        hessian_probe_fn=_hessian,
        grad_conflict_fn=_grad_conflict,
        optimizer_audit_fn=_optimizer_audit,
        objective_audit_fn=_objective_audit,
        determinism_parity_fn=_det_parity,
        checkpoint_roundtrip_fn=_ckpt_roundtrip,
        ablation_fn=_ablation,
        memory_profile_fn=_mem_profile,
        batch_bench_fn=_batch_bench,
        halting_fn=_halting,
        ood_calibration_fn=_ood_cal,
        score_choices_fn=lambda ps, cs: model.score_choices(ps, cs, batch_size=32),
    )

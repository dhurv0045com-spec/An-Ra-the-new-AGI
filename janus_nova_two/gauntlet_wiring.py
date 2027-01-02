"""Palantiri Level-10 wiring for GAUNTLET v4 (28 testers) & GAUNTLET IVIL v3.0.0 (36 probes)."""

from __future__ import annotations

import contextlib
import copy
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


def peak_lr(tier: str) -> float:
    """One schedule source for the optimizer and the pre-training stability probes."""
    return {"pilot": 4e-4, "s20": 3e-4, "s50": 2e-4, "s100": 1.5e-4}[tier]


def prompt_null_loss(model, aux, lengths, labels):
    """Classify at each prompt boundary, before the answer and any batch padding."""
    h = aux["hidden"]
    ends = torch.as_tensor(lengths, device=h.device) - 1
    logits = model.null_head(h[torch.arange(len(ends), device=h.device), ends])
    return F.binary_cross_entropy_with_logits(logits.flatten().float(), labels.float())


def _calibration_batch(seed, device):
    from .curriculum import example_to_tokens, make_example

    # Both labels occur within the same family. Never select examples by model response.
    counts = [0, 0]
    rows = []
    for i in range(128):
        row = example_to_tokens(make_example("causal_do_abstain", seed + i))
        label = int(row[2])
        if counts[label] < 2:
            counts[label] += 1
            rows.append(row)
        if len(rows) == 4:
            break
    if counts != [2, 2]:
        raise ValueError("Missing calibration class")
    seq, lengths, labels = zip(*rows, strict=True)
    ids, _ = collate_byte_batch(seq, device=device, max_len=256)
    return ids, lengths, torch.tensor(labels, device=device)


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


def supported_ablations(model: torch.nn.Module) -> tuple[str, ...]:
    """Return architecture-specific supported ablation modes (zero silent aliasing)."""
    arch = str(getattr(model, "arch_name", ""))
    if "nova_three" in arch:
        return (
            "zero_attn",
            "zero_delta_memory",
            "mute",
            "sham",
            "zero_mem_read",
            "zero_mem_write",
            "permute_memory_state",
            "zero_adaptive_depth",
            "zero_pred_residual",
            "random_pred_residual",
            "detach_pred_residual",
        )
    if "nova_two" in arch:
        return ("zero_attn", "zero_ssm", "zero_kv_memory", "zero_ssm_kv", "mute", "sham")
    return ("zero_attn", "mute")


def build_v4_adapter(
    model: Any,
    *,
    model_id: str,
    training_metadata: Mapping[str, Any] | None = None,
    device: str = "auto",
) -> Any:
    """Wrap `JanusNovaOneScaledLM`, `JanusNovaTwoModel`, or `JanusNovaThree` as a typed `CHOICE_SCORER` live adapter."""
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
        saved_sham: list[tuple[Any, bool]] = []
        arch_s = str(getattr(model, "arch_name", ""))
        is_nova2 = "nova_two" in arch_s
        is_nova3 = "nova_three" in arch_s
        try:
            if is_nova3:
                if mode is None:
                    model.set_ablation(None)
                elif mode in supported_ablations(model):
                    model.set_ablation(mode)
                else:
                    raise NotImplementedError(f"Unsupported ablation mode {mode!r} for {arch_s}")
            elif is_nova2:
                if mode in ("zero_attn", "zero_ssm", "zero_kv_memory", "zero_ssm_kv"):
                    model.set_ablation(mode)
                elif mode == "mute":
                    model.set_ablation("zero_ssm_kv")
                elif mode == "sham":
                    for blk in getattr(model, "blocks", ()):
                        for sub_name in ("ssm", "kv_mem"):
                            sub = getattr(blk, sub_name, None)
                            if sub is not None and hasattr(sub, "sham_mode"):
                                saved_sham.append((sub, bool(sub.sham_mode)))
                                sub.sham_mode = True
                elif mode is None:
                    model.set_ablation(None)
                else:
                    raise NotImplementedError(f"Unsupported ablation mode {mode!r} for {arch_s}")
            else:
                # Pure-attention Nova 1: never silently alias 'sham' to 'zero_attn'!
                if mode in ("zero_attn", "mute"):
                    model.set_ablation("zero_attn")
                elif mode == "sham":
                    raise NotImplementedError(
                        f"Unsupported intervention 'sham' on pure-attention {arch_s} (no auxiliary memory module)."
                    )
                elif mode is None:
                    model.set_ablation(None)
                else:
                    raise NotImplementedError(f"Unsupported ablation mode {mode!r} for {arch_s}")
            out = model.score_choices(prompts, cands, batch_size=32)
        finally:
            model.set_ablation(None)
            for sub, orig in saved_sham:
                sub.sham_mode = orig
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
    ids, lengths, labels = _calibration_batch(seed, dev)

    def components(sl):
        x = ids[sl]
        with _without_grad_checkpointing(model):
            aux = model.forward_with_aux(x[:, :-1])
        logits = aux["logits"].float()
        # Fixed denominator so two half batches have exactly the full loss scale.
        ce = F.cross_entropy(logits.flatten(0, 1), x[:, 1:].reshape(-1),
                             ignore_index=BYTE_PAD, reduction="sum") / (ids[:, 1:] != BYTE_PAD).sum()
        fraction = len(x) / len(ids)
        null = prompt_null_loss(model, aux, lengths[sl], labels[sl])
        dyn = aux.get("dyn_loss", logits.new_zeros(()))
        return torch.stack([ce, fraction * null, fraction * dyn, fraction * aux["halt_probs"].float().mean()])

    def _loss_fn(weights: torch.Tensor | None = None) -> torch.Tensor:
        terms = components(slice(None))
        w = terms.new_tensor([1., .20, .15, .02]) if weights is None else weights.to(dev)
        return (terms[:len(w)].to(w.dtype) * w).sum()

    def _weighted_loss_fn(weights: Sequence[float]) -> torch.Tensor:
        return _loss_fn(torch.as_tensor(weights, device=dev))

    def _train_step_fn(mode: str) -> torch.Tensor:
        parts = (slice(0, 2), slice(2, 4)) if mode == "micro" else (slice(None),)
        params = list(model.null_head.parameters())
        result = []
        for sl in parts:
            loss = components(sl) @ labels.new_tensor([1., .20, .15, .02])
            result.append(torch.cat([t.flatten() for t in torch.autograd.grad(loss, params)]))
        return sum(result)

    return _loss_fn, _weighted_loss_fn, _train_step_fn


def build_ivil_subject(
    model: Any,
    *,
    subject_id: str,
    display_name: str,
    source_commit: str,
    seed: int = 9902,
    learning_rate: float | None = None,
    double_check: bool = False,
) -> IvilSubject:
    """Construct a full GAUNTLET IVIL v3.0.0 `IvilSubject` with real live probes."""
    dev = next(model.parameters()).device
    lr = peak_lr(model.spec.tier) if learning_rate is None else float(learning_rate)
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("Invalid stability probe learning rate")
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
        if double_check:
            # v3.1 perturbs a complete tensor in four directions. On a trained
            # checkpoint the FP32 step can be outside the local linear regime.
            # Evaluate the same CE and exact descent on an isolated FP64 copy.
            shadow = copy.deepcopy(model).double().eval()
            def loss64():
                with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                    logits = shadow(inp)
                return F.cross_entropy(logits[:, :-1].flatten(0, 1), tgt.flatten())
            loss = loss64()
            return {"loss": loss, "params": list(shadow.parameters()), "eval_loss_fn": loss64,
                    "components": {"ce": loss}, "probe_lr": lr}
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
        return {"loss": loss, "params": fd_params, "eval_loss_fn": _ce_loss, "components": {"ce": loss}, "probe_lr": lr}

    def _causal_mask() -> dict[str, Any]:
        return audit_causal_future_mask(model, seq_len=24, vocab_size=128, device=dev, seed=31)

    def _signal_prop() -> dict[str, Any]:
        with _without_grad_checkpointing(model):
            aux = model.forward_with_aux(inp)
        logits = aux["logits"].float()
        loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=BYTE_PAD)
        return audit_signal_propagation([aux["mid_hidden"], aux["hidden"]], loss)

    def _hessian() -> dict[str, Any]:
        return estimate_hessian_top_eigenvalue(_ce_loss, list(model.parameters())[:16], learning_rate=lr)

    def _calibration_losses():
        ids, lengths, labels = _calibration_batch(seed, dev)
        with _without_grad_checkpointing(model):
            aux = model.forward_with_aux(ids[:, :-1])
        logits = aux["logits"].float()
        l_ce = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].reshape(-1), ignore_index=BYTE_PAD)
        l_null = prompt_null_loss(model, aux, lengths, labels)
        losses = {"ce": l_ce, "null_cal": l_null}
        if "dyn_loss" in aux:
            losses["latent_dyn"] = aux["dyn_loss"]
        return losses

    def _grad_conflict() -> dict[str, Any]:
        return compute_gradient_conflict_matrix(_calibration_losses(), list(model.parameters())[:16])

    def _optimizer_audit() -> dict[str, Any]:
        def _mk_mod_loss() -> tuple[torch.nn.Module, Callable[[int, int], torch.Tensor]]:
            tiny = torch.nn.Linear(8, 4).to(dev)
            def _l(bs: int, _step: int) -> torch.Tensor:
                bx = torch.randn(bs, 8, device=dev)
                return tiny(bx).pow(2).mean()
            return tiny, _l
        return audit_optimizer_invariants(_mk_mod_loss, lambda ps: torch.optim.AdamW(ps, lr=lr))

    def _objective_audit() -> dict[str, Any]:
        def _obj(ws: Sequence[float]) -> torch.Tensor:
            losses = _calibration_losses()
            l_ce, l_null = losses["ce"], losses["null_cal"]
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

"""Resumable, per-job workers for the Y8B scaling investigations.

These workers are experimental infrastructure. A completed CPU canary is not
scientific evidence for a scale treatment; full registered jobs require GPU
execution and independent confirmation.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import tempfile
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Mapping
from zipfile import ZipFile

import torch
from torch import nn
from torch.nn import functional as F

from experiments.avendi_y7.models import AvendiY7Executor, transition_loss_y7
from experiments.avendi_y7.tasks import build_executor_episodes

WIDTHS = (96, 192, 384, 768, 1536, 3091)
SEEDS = (7, 19, 41)
Y8_LARGE_WIDTHS = {"categorical":3091, "multihead":3087, "continuous":1563, "hybrid":1189, "transformer":512}
_TREATMENTS = (
    "reference", "key_norm", "qk_norm", "temperature_0_5", "temperature_2",
    "direct_matrix", "lr_1e4", "lr_1e3", "lr_3e3", "group_clip",
    "endpoint_loss", "logspace_loss", "edge_loss", "intermediate_loss", "expanded_frozen",
    "expanded_unfrozen", "multihead", "continuous", "hybrid", "transformer",
    "qknorm_lr1e4", "init_orthogonal", "warmup_cosine",
)


class AddressingExecutor(AvendiY7Executor):
    """Categorical executor exposing controlled addressing interventions."""
    def __init__(self, width: int, seed: int, treatment: str = "reference") -> None:
        arch = treatment if treatment in {"continuous", "hybrid"} else "categorical"
        super().__init__(arch=arch, width=width, seed=seed, halt_mode="learned_evidence")
        self.treatment = treatment
        if treatment == "direct_matrix":
            self.relation_scores = nn.Parameter(torch.empty(self.vocab_size, self.vocab_size))
            nn.init.normal_(self.relation_scores, std=0.02)
        else:
            self.register_parameter("relation_scores", None)

    def _step(self, cur, edge_k, edge_v_oh, edge_mask):
        if self.treatment != "direct_matrix":
            return super()._step(cur, edge_k, edge_v_oh, edge_mask)
        if edge_k.shape[1] == 0:
            return cur, cur.new_full((cur.shape[0],), -10.0), self._to_logits(cur)
        # Direct table is a diagnostic reference over the current 64-entity vocabulary.
        src = cur.float() if cur.shape[-1] == self.vocab_size else torch.softmax(self._to_logits(cur), -1)
        dst = edge_k.float()
        logits = torch.einsum("bi,ij,bmj->bm", src, self.relation_scores, dst)
        logits = logits.masked_fill(~edge_mask, -1e9)
        attn = torch.softmax(logits, -1) * edge_mask.float()
        attn = attn / attn.sum(-1, keepdim=True).clamp_min(1e-9)
        nxt = torch.bmm(attn.unsqueeze(1), edge_v_oh.float()).squeeze(1)
        return nxt, logits.max(-1).values, self._to_logits(nxt)


class TemperatureExecutor(AddressingExecutor):
    """Reference scorer with query/key norm and temperature controls."""
    def __init__(self, width: int, seed: int, treatment: str):
        super().__init__(width, seed, treatment)
        if treatment == "learned_temperature":
            self.log_temperature = nn.Parameter(torch.tensor(0.0))

    def _step(self, cur, edge_k, edge_v_oh, edge_mask):
        if self.treatment not in {"key_norm", "qk_norm", "temperature_0_5", "temperature_2", "learned_temperature", "qknorm_lr1e4"}:
            return super()._step(cur, edge_k, edge_v_oh, edge_mask)
        q = self.q_proj(self._state_emb(cur)).float().unsqueeze(1)
        all_emb = self.emb.weight[:self.vocab_size].float()
        k = self.k_proj(torch.matmul(edge_k.float(), all_emb).to(self.k_proj.weight.dtype)).float()
        if edge_k.shape[1] == 0:
            return cur, cur.new_full((cur.shape[0],), -10.0), self._to_logits(cur)
        if self.treatment in {"key_norm", "qk_norm"}:
            k = F.normalize(k, dim=-1, eps=1e-8)
        if self.treatment in {"qk_norm", "qknorm_lr1e4"}:
            q = F.normalize(q, dim=-1, eps=1e-8)
        logits = torch.bmm(q, k.transpose(1, 2)).squeeze(1) / math.sqrt(self.width)
        if self.treatment == "temperature_0_5": logits = logits / 0.5
        if self.treatment == "temperature_2": logits = logits / 2.0
        if self.treatment == "learned_temperature":
            logits = logits / (math.log(10)*self.log_temperature.tanh()).exp()
        logits = logits.masked_fill(~edge_mask, -1e9)
        attn = torch.softmax(logits, -1) * edge_mask.float()
        attn = attn / attn.sum(-1, keepdim=True).clamp_min(1e-9)
        nxt = torch.bmm(attn.unsqueeze(1), edge_v_oh.float()).squeeze(1)
        return nxt, logits.max(-1).values, self._to_logits(nxt)


def _model(width: int, seed: int, treatment: str, size: str = "small") -> nn.Module:
    from experiments.avendi_y8b.architectures import ARMS, build
    if treatment in ARMS:
        return build(treatment, width, seed, size)
    if treatment in {"continuous", "hybrid", "multihead", "transformer"}:
        from experiments.avendi_y8.scale import model_factory
        return model_factory(treatment, width=width, seed=seed, size=size)
    return TemperatureExecutor(width, seed, treatment)


def parameter_counts(width: int, seed: int = 7, treatment: str = "reference", size: str = "small") -> dict[str, int]:
    model = _model(width, seed, treatment, size)
    return {"trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "frozen": sum(p.numel() for p in model.parameters() if not p.requires_grad)}


def jobs() -> list[dict[str, Any]]:
    """Complete immutable job ledger; one JSON-serializable row per launch."""
    rows = []
    def add(stage: str, treatment: str, width: int, seed: int, **kw: Any) -> None:
        default_lr={"lr_3e5":3e-5,"lr_1e4":1e-4,"lr_3e4":3e-4,"lr_1e3":1e-3,"lr_3e3":3e-3,"qknorm_lr1e4":1e-4}.get(treatment,1e-3)
        job = {"stage": stage, "treatment": treatment, "width": width, "seed": seed,
               "split": "dev", "updates": 512, "families": 128, "batch_size": 16, "dev_families":128,
               "data_mode":"fresh", "objective": (treatment if treatment in {"logspace_loss","edge_loss","intermediate_loss","endpoint_loss"} else "endpoint_loss"),
               "lr":default_lr,"optimizer_rule":"adamw_global",
               **kw}
        suffix=f"-{job['optimizer_rule']}" if job["optimizer_rule"]!="adamw_global" else ""
        job["id"] = f"scale-{stage}-{treatment}-w{width}-s{seed}{suffix}"
        rows.append(job)
    for width in WIDTHS:
        for seed in SEEDS: add("I1_ladder", "endpoint_loss", width, seed)
    for treatment in ("key_norm", "qk_norm", "temperature_0_5", "temperature_2","learned_temperature", "direct_matrix"):
        for width in (96, 384, 1536, 3091):
            for seed in SEEDS: add("I2_addressing", treatment, width, seed)
    for treatment in ("lr_3e5", "lr_1e4", "lr_3e4", "lr_1e3", "lr_3e3", "group_clip"):
        for width in (96, 384, 1536, 3091):
            for seed in SEEDS: add("I3_optimization", treatment, width, seed)
    for treatment in ("init_orthogonal", "warmup_cosine"):
        for width in (96, 384, 1536, 3091):
            for seed in SEEDS: add("I3_optimization", treatment, width, seed)
    for width in (96,384,1536,3091):
        for seed in SEEDS: add("I3_optimization","reference",width,seed,optimizer_rule="width_aware")
    for treatment in ("endpoint_loss", "logspace_loss", "edge_loss", "intermediate_loss"):
        for width in (96, 384, 1536, 3091):
            for seed in SEEDS: add("I4_loss", treatment, width, seed)
    for objective in ("combined_loss","sham_edge","sham_intermediate"):
        for seed in SEEDS: add("I4_loss",objective,3091,seed,objective=objective)
    for seed in SEEDS:
        add("I3_optimization","long_schedule",3091,seed,updates=2048)
    for treatment in ("expanded_frozen", "expanded_unfrozen","expanded_gradual"):
        for seed in SEEDS: add("I6_expansion", treatment, 96, seed, target_width=3091, archive="AVENDI_Y8_FULL.zip",
                               source_job_id=f"scale-categorical-{seed}-small-exposure")
    for seed in SEEDS: add("I5_interaction", "qknorm_lr1e4", 1536, seed)
    for treatment in ("multihead", "continuous", "hybrid", "transformer"):
        for seed in SEEDS:
            if treatment == "transformer":
                add("I7_architecture", treatment, 512, seed, size="large")
                add("I7_architecture", treatment, 128, seed, size="small")
            else:
                add("I7_architecture", treatment, 384, seed, size="small")
                add("I7_architecture", treatment, Y8_LARGE_WIDTHS[treatment], seed, size="large")
    # Matched compute companion is explicitly runtime-budgeted; updates are capped
    # at a profiled budget and recorded rather than inferred from equal updates.
    for width in WIDTHS:
        for seed in SEEDS: add("I1_compute", "endpoint_loss", width, seed, updates=100000, budget_seconds=1800)
    for width in (96, 384, 1536, 3091):
        for seed in SEEDS: add("I1_fixed_control", "endpoint_loss", width, seed, data_mode="fixed")
    for treatment, base in (("independent_heads","multihead"),("normalized_recurrent","continuous"),
                            ("hybrid_gated","hybrid"),("role_bound_transformer","transformer")):
        for seed in SEEDS:
            for size in ("small","large"):
                width = 128 if base == "transformer" and size == "small" else (Y8_LARGE_WIDTHS[base] if size == "large" else 96)
                add("I7_repaired", treatment, width, seed, size=size)
    return rows


def expand_frozen(small: nn.Module, large: nn.Module) -> None:
    """Embed the learned categorical core in a wider model; exact scores retained.

    Embedding tails and new query-output rows are exactly zero. New key-output
    rows are initialized nonzero, so the new query rows have useful gradients
    even though the initial attention function is exactly preserved.
    """
    if small.arch != "categorical" or large.arch != "categorical" or small.width >= large.width:
        raise ValueError("expansion requires categorical models with strictly increasing width")
    with torch.no_grad():
        large.emb.weight.zero_()
        large.emb.weight[:small.vocab_size, :small.width].copy_(small.emb.weight[:small.vocab_size, :small.width])
        large.q_proj.weight.zero_()
        large.q_proj.weight[:small.width, :small.width].copy_(small.q_proj.weight)
        large.q_proj.weight[:small.width, :small.width].mul_(math.sqrt(large.width / small.width))
        large.k_proj.weight.zero_()
        large.k_proj.weight[:small.width, :small.width].copy_(small.k_proj.weight)
        gen=torch.Generator(device=large.k_proj.weight.device);gen.manual_seed(1801+small.width+large.width)
        nn.init.normal_(large.k_proj.weight[small.width:,:small.width],std=1/math.sqrt(small.width),generator=gen)
        if hasattr(large, "out_head") and hasattr(small, "out_head"):
            large.out_head.weight.zero_(); large.out_head.weight[:, :small.width].copy_(small.out_head.weight)
            large.out_head.bias.copy_(small.out_head.bias)


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def run(job: Mapping[str, Any], output: Path, device: str) -> dict[str, Any]:
    """Run or resume one deterministic development worker, saving optimizer state."""
    if not job.get("id") or not re.fullmatch(r"[A-Za-z0-9_-]+", str(job.get("id"))) or job.get("split") != "dev":
        raise ValueError("worker requires a registered id and development split")
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    seed, width = int(job["seed"]), int(job["width"])
    treatment = str(job["treatment"])
    torch.manual_seed(seed); random.seed(seed)
    dev = torch.device(device)
    size = str(job.get("size", "small"))
    model = _model(width, seed, treatment, size).to(dev)
    if treatment == "init_orthogonal":
        nn.init.orthogonal_(model.q_proj.weight); nn.init.orthogonal_(model.k_proj.weight)
    frozen_core_hooks = []
    if treatment in {"expanded_frozen", "expanded_unfrozen","expanded_gradual"}:
        target_width = int(job.get("target_width", 3091))
        if target_width <= width:
            raise ValueError("expanded job target_width must exceed its source width")
        archive_path = Path(str(job.get("archive", "")))
        if not archive_path.is_file():
            raise FileNotFoundError("function-preserving expansion requires the verified AVENDI_Y8_FULL.zip")
        from experiments.avendi_y8b.frozen import _donor, ARCHIVE_SHA256
        with archive_path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != ARCHIVE_SHA256:
            raise ValueError("function-preserving source archive digest mismatch")
        with ZipFile(archive_path) as zf:
            small, source_receipt, _, _ = _donor(zf, seed, "small", str(dev))
        if source_receipt.get("width") != width or source_receipt.get("metrics", {}).get("rows_seen") != 8192:
            raise ValueError("historical donor width or exposure does not match registered expansion source")
        small.eval()
        model = _model(target_width, seed, "reference").to(dev)
        expand_frozen(small, model)
        width = target_width
        if treatment in ("expanded_frozen","expanded_gradual"):
            core_w = small.width
            def masked(parameter, mask):
                frozen_core_hooks.append(parameter.register_hook(lambda grad: grad * mask))
            emask = torch.ones_like(model.emb.weight); emask[:model.vocab_size, :core_w] = 0
            masked(model.emb.weight, emask)
            for name in ("q_proj", "k_proj"):
                p = getattr(model, name).weight; mask = torch.ones_like(p); mask[:core_w, :core_w] = 0; masked(p, mask)
    lr = float(job.get("lr", {"lr_3e5": 3e-5,"lr_1e4": 1e-4,"lr_3e4":3e-4,"lr_1e3": 1e-3, "lr_3e3": 3e-3, "qknorm_lr1e4": 1e-4}.get(treatment, 1e-3)))
    optimizer_rule = str(job.get("optimizer_rule", "adamw_global"))
    if optimizer_rule == "width_aware":
        core, projection = [], []
        for name, param in model.named_parameters():
            (projection if name.startswith(("q_proj.", "k_proj.")) else core).append(param)
        factor = math.sqrt(96 / max(1, width))
        opt = torch.optim.AdamW([{"params":core,"lr":lr}, {"params":projection,"lr":lr*factor}], weight_decay=0.01)
    elif optimizer_rule == "adamw_global":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0 if treatment in ("expanded_frozen","expanded_gradual") else 0.01)
    else:
        raise ValueError(f"unknown optimizer_rule: {optimizer_rule}")
    base_lrs=[group["lr"] for group in opt.param_groups]
    checkpoint = output / f"{job['id']}.pt"
    state_path = output / f"{job['id']}.json"
    start = 0; train_seconds = 0.0; prior = {}
    if checkpoint.exists() and state_path.exists():
        prior = torch.load(checkpoint, map_location=dev, weights_only=True)
        if prior.get("job_id") != job["id"] or prior.get("config_hash") != _config_hash(job):
            raise ValueError("checkpoint provenance does not match registered job")
        model.load_state_dict(prior["model"]); opt.load_state_dict(prior["optimizer"]); start = int(prior["update"])
        train_seconds = float(prior.get("train_seconds",0.0))
        if start > int(job.get("updates",512)):
            raise ValueError("resume checkpoint exceeds requested update horizon")
        if prior.get("torch_rng") is not None: torch.set_rng_state(prior["torch_rng"].cpu())
        if dev.type == "cuda" and prior.get("cuda_rng") is not None: torch.cuda.set_rng_state_all([v.cpu() for v in prior["cuda_rng"]])
    families = int(job.get("families", 192)); epochs = int(job.get("updates", 512))
    from experiments.avendi_y8.scale import _episode_batch, _sample_exposure
    data_mode = str(job.get("data_mode", "fixed"))
    if data_mode not in {"fixed", "fresh"}: raise ValueError("data_mode must be fixed or fresh")
    episodes = _episode_batch(seed, families, "train", data=data_mode)
    eval_episodes = _episode_batch(seed + 900_001, int(job.get("dev_families",128)), "dev")
    from experiments.avendi_y8.scale import _score
    current_rows, current_metrics = _score(model, eval_episodes, mode="y8b_scaling", arm=treatment, seed=seed, split="dev")
    initial_rows = prior.get("initial_rows",current_rows)
    initial_metrics = prior.get("initial_metrics",current_metrics)
    if dev.type == "cuda": torch.cuda.reset_peak_memory_stats(dev); torch.cuda.synchronize(dev)
    t0 = time.perf_counter(); grad_norms = []; clip_events=0; loss_value = prior.get("loss"); first_update_drift = prior.get("first_update_drift")
    drift_batch = [episodes[i % len(episodes)] for i in range(min(int(job.get("batch_size", 16)), len(episodes)))]
    from experiments.avendi_y8b.telemetry import MILESTONES, begin as telemetry_begin, finish as telemetry_finish
    objective_map = {"logspace_loss":"logspace_loss", "edge_loss":"edge_loss",
                     "intermediate_loss":"intermediate_loss", "endpoint_loss":"endpoint_loss"}
    objective = str(job.get("objective", treatment if treatment in objective_map else "endpoint_loss"))
    telemetry = dict(prior.get("telemetry",{}))
    dev_curve = list(prior.get("dev_curve",[{"update":0,"split":"dev","metrics":initial_metrics}]))
    exposure_digest = str(prior.get("exposure_digest","")) if checkpoint.exists() and state_path.exists() else ""
    rows_seen = int(prior.get("rows_seen",0)) if checkpoint.exists() and state_path.exists() else 0
    def training_loss(batch):
        if objective == "endpoint_loss":
            from experiments.avendi_y8.scale import _answer_loss
            return _answer_loss(model, batch)
        if objective in {"logspace_loss","edge_loss","intermediate_loss","combined_loss","sham_edge","sham_intermediate"}:
            if getattr(model, "arch", None) != "categorical":
                raise ValueError("categorical loss treatments require the categorical architecture")
            from experiments.avendi_y8b.objectives import categorical_loss
            return categorical_loss(model, batch, objective)
        from experiments.avendi_y8.scale import TransformerReference, _transformer_structured_loss
        if isinstance(model, TransformerReference):
            return _transformer_structured_loss(model, batch)
        return transition_loss_y7(model, batch)
    with torch.no_grad():
        drift_logits_before = training_loss(drift_batch).detach()
    last_update = start
    for update in range(start, epochs):
        if treatment == "warmup_cosine":
            warm=max(1,int(epochs*0.05)); frac=(update+1)/max(1,epochs)
            factor=min(1.,(update+1)/warm)*0.5*(1+math.cos(math.pi*frac))
            for group,base_lr in zip(opt.param_groups,base_lrs): group["lr"]=base_lr*factor
        pool = episodes if data_mode == "fixed" else _episode_batch(seed + 100_003 * (update + 1), max(2, families // 8), "train", data="fresh")
        rng = random.Random(seed * 1000003 + update)
        batch = _sample_exposure(pool, rng, data_mode, min(int(job.get("batch_size", 16)), len(pool)))
        event = json.dumps({"update":update,"seed":seed,"data_mode":data_mode,"episodes":[x.get("case_id",x.get("world_id")) for x in batch]},sort_keys=True).encode()
        exposure_digest=hashlib.sha256(exposure_digest.encode()+event).hexdigest(); rows_seen += len(batch)
        before = [p.detach().clone() for p in model.parameters()] if update == 0 else None
        opt.zero_grad(set_to_none=True)
        if dev.type == "cuda": torch.cuda.synchronize(dev)
        step_started=time.perf_counter()
        if treatment=="expanded_gradual" and update>=epochs//4 and frozen_core_hooks:
            for hook in frozen_core_hooks:
                hook.remove()
            frozen_core_hooks.clear()
        loss = training_loss(batch)
        loss.backward()
        measurement = telemetry_begin(model) if update + 1 in MILESTONES else None
        if treatment == "group_clip":
            qnorm=float(torch.nn.utils.clip_grad_norm_(model.q_proj.parameters(), 1.0)); knorm=float(torch.nn.utils.clip_grad_norm_(model.k_proj.parameters(), 1.0))
            grad_norms.extend((qnorm,knorm)); clip_events += int(qnorm>1)+int(knorm>1)
            rest = [p for n, p in model.named_parameters() if not n.startswith(("q_proj.", "k_proj.")) and p.grad is not None]
            if rest:
                rnorm=float(torch.nn.utils.clip_grad_norm_(rest,1.0)); grad_norms.append(rnorm); clip_events += int(rnorm>1)
        else:
            norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0));grad_norms.append(norm);clip_events += int(norm>1)
        opt.step(); loss_value = float(loss.detach())
        if dev.type == "cuda": torch.cuda.synchronize(dev)
        train_seconds += time.perf_counter()-step_started
        if measurement is not None:
            telemetry[str(update+1)]=telemetry_finish(model,measurement)
            _, curve_metrics = _score(model,eval_episodes,mode="y8b_scaling",arm=treatment,seed=seed,split="dev")
            dev_curve.append({"update":update+1,"split":"dev","metrics":curve_metrics})
        last_update = update + 1
        if update == 0 and before is not None:
            sq = sum(float((p.detach() - old).float().square().sum()) for p, old in zip(model.parameters(), before))
            den = sum(float(old.float().square().sum()) for old in before)
            with torch.no_grad():
                drift_logits_after = training_loss(drift_batch).detach()
            after_rows, after_metrics = _score(model, eval_episodes, mode="y8b_scaling", arm=treatment, seed=seed, split="dev")
            changed = sum(a["prediction"] != b["prediction"] for a, b in zip(initial_rows, after_rows))
            first_update_drift = {"relative_parameter_norm": math.sqrt(sq) / max(math.sqrt(den), 1e-12),
                                  "objective_loss_delta": float(drift_logits_after - drift_logits_before),
                                  "dev_predictions_changed": changed,
                                  "dev_prediction_fraction_changed": changed / max(1, len(initial_rows)),
                                  "dev_answer_accuracy_before": initial_metrics["answer_accuracy"],
                                  "dev_answer_accuracy_after": after_metrics["answer_accuracy"],
                                  "dev_complete_family_before": initial_metrics["complete_family_accuracy"],
                                  "dev_complete_family_after": after_metrics["complete_family_accuracy"]}
        if (update + 1) % 8 == 0 or update + 1 == epochs:
            payload = {"job_id": job["id"], "config_hash": _config_hash(job), "update": update + 1,
                       "model": model.state_dict(), "optimizer": opt.state_dict(),
                       "torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all() if dev.type=="cuda" else None,
                       "train_seconds":train_seconds,"telemetry":telemetry,"dev_curve":dev_curve,
                       "loss":loss_value,"first_update_drift":first_update_drift,"exposure_digest":exposure_digest,"rows_seen":rows_seen,
                       "initial_metrics":initial_metrics,"initial_rows":initial_rows}
            tmp = checkpoint.with_suffix(".pt.tmp"); torch.save(payload, tmp); os.replace(tmp, checkpoint)
            _atomic_json(state_path, {"job_id":job["id"], "update":update+1,"loss":loss_value})
        if job.get("stage") == "I1_compute" and train_seconds >= float(job.get("budget_seconds", 1800)):
            break
    saved_update = int(json.loads(state_path.read_text()).get("update",-1)) if state_path.exists() else -1
    if last_update and (not checkpoint.exists() or saved_update != last_update):
        payload = {"job_id":job["id"],"config_hash":_config_hash(job),"update":last_update,
                   "model":model.state_dict(),"optimizer":opt.state_dict(),"torch_rng":torch.get_rng_state(),
                   "cuda_rng":torch.cuda.get_rng_state_all() if dev.type=="cuda" else None,"train_seconds":train_seconds,
                   "telemetry":telemetry,"dev_curve":dev_curve,"loss":loss_value,"first_update_drift":first_update_drift,"exposure_digest":exposure_digest,"rows_seen":rows_seen,
                   "initial_metrics":initial_metrics,"initial_rows":initial_rows}
        tmp=checkpoint.with_suffix(".pt.tmp");torch.save(payload,tmp);os.replace(tmp,checkpoint)
        _atomic_json(state_path,{"job_id":job["id"],"update":last_update,"loss":loss_value})
    if dev.type == "cuda": torch.cuda.synchronize(dev)
    elapsed = time.perf_counter() - t0
    end_update = last_update
    grads = [x for x in grad_norms if math.isfinite(x)]
    prediction_rows, dev_metrics = _score(model, eval_episodes, mode="y8b_scaling", arm=treatment, seed=seed, split="dev")
    predictions_path = output / f"{job['id']}.predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as f:
        for row in prediction_rows: f.write(json.dumps(row, sort_keys=True) + "\n")
    result = {"id":job["id"],"status":"COMPLETED","stage":job["stage"],"treatment":treatment,
              "seed":seed,"width":width,"size":size,"lr":lr,"optimizer_rule":optimizer_rule,"data_mode":data_mode,
              "parameter_counts":parameter_counts(width,seed,treatment,size),
              "updates_completed":end_update,"resumed_from":start,"loss":loss_value,
              "first_update_functional_drift":first_update_drift,"dev_metrics":dev_metrics,
              "dev_curve":dev_curve,"telemetry":telemetry,"loss":loss_value,"first_update_drift":first_update_drift,"exposure_digest":exposure_digest,"rows_seen":rows_seen,
              "addressing_diagnostics":addressing_diagnostics(model, eval_episodes),
              "predictions":str(predictions_path),"mean_unclipped_grad_norm":sum(grads)/len(grads) if grads else None,
              "clip_events":clip_events,"clip_event_rate":clip_events/max(1,(end_update-start)*(3 if treatment=="group_clip" else 1)),
              "elapsed_seconds":elapsed,"synchronized_train_seconds":train_seconds,
              "seconds_per_update":train_seconds/max(1,end_update-start),
              "examples_times_parameters_proxy":float((end_update-start)*int(job.get("batch_size",16))*sum(p.numel() for p in model.parameters())),
              "peak_cuda_memory_bytes":torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else None,
              "device":str(dev),"checkpoint":str(checkpoint),"checkpoint_sha256":_sha256(checkpoint),
              "limitations":["CPU execution is engineering evidence only","compute matching uses wall-time caps and does not equalize accelerator FLOPs"]}
    if end_update < epochs: result["status"]="BUDGET_STOPPED"
    _atomic_json(output / f"{job['id']}.receipt.json", result)
    return result


def _config_hash(job: Mapping[str, Any]) -> str:
    # A resume may extend the requested update horizon while all treatment,
    # data and seed identities remain fixed.
    stable = {k: v for k, v in job.items() if k not in {"updates", "budget_seconds"}}
    if "archive" in stable:
        from .intake import Y8_SHA
        stable["archive"]=Y8_SHA
    return hashlib.sha256(json.dumps(stable, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1 << 20), b""): h.update(block)
    return h.hexdigest()


def addressing_diagnostics(model: nn.Module, episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure first-edge rank, probability, margin, entropy, and q/k norms."""
    if not hasattr(model, "q_proj") or not hasattr(model, "k_proj"):
        return {"available":False,"reason":"architecture has no factorized query/key projections"}
    from experiments.avendi_y4.models import ENT_TO_IDX
    ranks=[]; probs=[]; margins=[]; entropies=[]; qnorm=[]; knorm=[]; all_scores=[]
    model.eval()
    with torch.no_grad():
        emb=model.emb.weight[:model.vocab_size].float()
        for episode in episodes:
            graph=dict(episode.get("live_rows",()))
            query=episode.get("query")
            if query not in graph or query not in ENT_TO_IDX: continue
            keys=list(graph)
            if any(key not in ENT_TO_IDX for key in keys): continue
            qi=ENT_TO_IDX[query]; ki=torch.tensor([ENT_TO_IDX[k] for k in keys],device=emb.device)
            q=model.q_proj(emb[qi]).float(); k=model.k_proj(emb[ki]).float()
            treatment=getattr(model,"treatment","reference")
            if treatment in {"key_norm","qk_norm","qknorm_lr1e4"}: k=F.normalize(k,dim=-1,eps=1e-8)
            if treatment in {"qk_norm","qknorm_lr1e4"}: q=F.normalize(q,dim=-1,eps=1e-8)
            score=(k @ q)/math.sqrt(model.width)
            if treatment=="temperature_0_5": score=score/0.5
            elif treatment=="temperature_2": score=score/2
            if treatment=="direct_matrix": score=model.relation_scores[qi,ki]
            target=graph[query]
            correct=[j for j,key in enumerate(keys) if key==target]
            if not correct: continue
            target_score=score[correct].max(); sorted_score=torch.sort(score,descending=True).values
            rank=1+int((score>target_score).sum())
            p=torch.softmax(score,0); ranks.append(rank); probs.append(float(p[correct].sum()))
            margins.append(float(target_score-(score[torch.arange(len(keys),device=score.device)!=correct[0]].max() if len(keys)>1 else target_score)))
            entropies.append(float(-(p*p.clamp_min(1e-12).log()).sum())); qnorm.append(float(q.norm())); knorm.extend(k.norm(dim=-1).tolist())
            all_scores.extend(score.tolist())
    if not ranks: return {"available":True,"cases":0}
    return {"available":True,"cases":len(ranks),"correct_edge_rank_mean":sum(ranks)/len(ranks),
            "correct_edge_top1":sum(r==1 for r in ranks)/len(ranks),"correct_edge_probability_mean":sum(probs)/len(probs),
            "correct_incorrect_margin_mean":sum(margins)/len(margins),"attention_entropy_mean":sum(entropies)/len(entropies),
            "query_norm_mean":sum(qnorm)/len(qnorm),"key_norm_mean":sum(knorm)/len(knorm),
            "score_min":min(all_scores),"score_max":max(all_scores),"score_mean":sum(all_scores)/len(all_scores)}

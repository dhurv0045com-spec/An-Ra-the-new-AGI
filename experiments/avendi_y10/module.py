"""Real SlotExecutor + Register World Palantiri plugin for Avendi Y10."""
from __future__ import annotations

import json
from typing import Any, Sequence

import torch
from torch.nn import functional as F

from anra_v5.palantiri import (
    ExperimentModule,
    GenericDatasetBundle,
    LogitsPolicy,
    StaticPromptKernel,
    UniversalObservation,
    canonical_graph_isomorphism_hash,
)
from . import PROGRAM, models, worlds


class SlotPolicy(LogitsPolicy):
    """ObservablePolicy bridging Palantiri text/JSON observations to SlotExecutor."""

    policy_id = "avendi-y10-slot-policy-v1"

    def reset_episode(self) -> None:
        return None

    def _forward_logits_and_hidden(self, obs_batch: Sequence[UniversalObservation]) -> tuple[torch.Tensor, torch.Tensor]:
        first_param = next(self.model.parameters(), None)
        dev = first_param.device if first_param is not None else torch.device("cpu")
        items = [json.loads(o.rendered_text.split("JSON:", 1)[1]) for o in obs_batch]
        batch = {
            "init": torch.tensor([it["init"] for it in items], dtype=torch.long, device=dev),
            "ops": torch.tensor([it["ops"] for it in items], dtype=torch.long, device=dev),
            "query": torch.tensor([it["query"] for it in items], dtype=torch.long, device=dev),
        }
        was_training = bool(self.model.training)
        self.model.eval()
        try:
            with torch.no_grad():
                out = self.model(batch)
                q = batch["query"].clamp(0, out["slots"].shape[2] - 1)
                h = out["slots"][:, -1].gather(1, q[:, None, None].expand(-1, 1, out["slots"].shape[-1])).squeeze(1)
        finally:
            self.model.train(was_training)
        return out["logits"].float(), h.float()


def factory(architecture: str, model_config: dict[str, Any], seed: int) -> models.SlotExecutor:
    width = int(model_config.get("width", 32 if model_config.get("cpu_canary", True) else models.WIDTH))
    arm = "dense" if architecture in ("treatment", "dense") else "endpoint"
    return models.SlotExecutor("register", int(seed), width=width, arm=arm)


def data(dataset_config: dict[str, Any], cpu_canary: bool) -> dict[str, Any]:
    seed = int(dataset_config.get("seed", 7))
    count = 1 if cpu_canary else int(dataset_config.get("families_per_split", 8))

    def _convert(split_name: str, offset: int) -> list[dict[str, Any]]:
        if split_name == "train":
            b = worlds.train_batch("register", 40000 + seed + offset, offset, batch_size=max(4, min(8, count * 4)), updates=8)
        else:
            mapped = "dev" if split_name == "eval" else split_name
            b = worlds.panel("register", 40000 + seed, mapped, 4 if mapped == "dev" else (8 if mapped == "confirm" else 24), count, offset=offset)
        rows = []
        n = int(b["y"].shape[0])
        for j in range(n):
            payload = {
                "init": [int(x) for x in b["init"][j].tolist()],
                "ops": [[int(c) for c in r] for r in b["ops"][j].tolist()],
                "query": int(b["query"][j].item()),
            }
            prompt = f"Y10_REG|split={split_name}|idx={j}|JSON:" + json.dumps(payload, separators=(",", ":"), sort_keys=True)
            edges = [[str(int(r[0])), f"{int(r[1])}_{int(r[2])}"] for r in payload["ops"]]
            rows.append(
                dict(
                    world_id=f"{split_name}-{offset}-{j}",
                    family=f"{split_name}-fam-{j // 6}",
                    family_id=f"{split_name}-fam-{j // 6}",
                    prompt=prompt,
                    answer=str(int(b["y"][j].item())),
                    canonical_family_key=canonical_graph_isomorphism_hash(edges) + f":{split_name}:{offset}:{j}",
                    init=payload["init"],
                    ops=payload["ops"],
                    query=payload["query"],
                    trace=[[int(c) for c in r] for r in b["trace"][j].tolist()],
                    y=int(b["y"][j].item()),
                )
            )
        return rows

    tr = _convert("train", 0)
    ev = _convert("eval", 1)
    mh = _convert("confirm", 2)
    pr = _convert("transfer", 3)
    return dict(
        train_data=GenericDatasetBundle(
            items=tuple(tr),
            dataset_name="avendi_y10_register",
            data_identity=f"y10-reg-{seed}-{int(bool(cpu_canary))}",
            manifest={"count": len(tr), "split": "train"},
        ),
        train_worlds=tr,
        eval_worlds=ev,
        multihop_worlds=mh,
        probe_train_worlds=pr,
    )


def objective(model: models.SlotExecutor, batch: Sequence[dict[str, Any]], recipe: Any) -> torch.Tensor:
    dev = next(model.parameters()).device
    tensor_batch = {
        "init": torch.tensor([b["init"] for b in batch], dtype=torch.long, device=dev),
        "ops": torch.tensor([b["ops"] for b in batch], dtype=torch.long, device=dev),
        "query": torch.tensor([b["query"] for b in batch], dtype=torch.long, device=dev),
        "trace": torch.tensor([b["trace"] for b in batch], dtype=torch.long, device=dev),
        "y": torch.tensor([b["y"] for b in batch], dtype=torch.long, device=dev),
    }
    arm = getattr(model, "arm", "dense")
    return models.loss(model, tensor_batch, arm=arm, step=0)


def register_planthir_backends() -> ExperimentModule:
    return ExperimentModule(
        backend_id="avendi_y10",
        backend_version="10.1",
        program=PROGRAM,
        architectures=("endpoint", "dense", "baseline", "treatment"),
        objectives=("ce",),
        model_factory=factory,
        dataset_factory=data,
        loss_fn=objective,
        kernel_factory=lambda: StaticPromptKernel(action_labels=("0", "1")),
        policy_factory=lambda m, spec, *, model_identity="avendi-y10-slot", mode="raw", copy_enabled_override=None: SlotPolicy(
            m,
            spec,
            model_identity=model_identity,
            mode=mode,
            copy_enabled_override=copy_enabled_override,
            action_labels=("0", "1"),
        ),
        action_labels=("0", "1"),
        default_dataset_config={"seed": 7, "families_per_split": 8},
        default_model_config={"width": 32, "cpu_canary": True},
        treatment_architecture="dense",
        treatment_model_config={"width": 32, "cpu_canary": True},
        extra_dataset_keys=("seed", "families_per_split"),
        extra_model_keys=("width", "cpu_canary"),
        supports_fp16=True,
    ).register()


MODULE = register_planthir_backends()

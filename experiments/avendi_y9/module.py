"""Palantiri Level-8 ExperimentModule plugin for Avendi V8-Y9."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from anra_v5.elendril.representation import UTF8
from anra_v5.palantiri import (
    ExperimentModule,
    GenericDatasetBundle,
    GenericTrainRecipe,
    SubgoalProbeSpec,
    amp_autocast_context,
    canonical_graph_isomorphism_hash,
)
from experiments.avendi_y7.tasks import build_executor_episodes
from experiments.avendi_y8.scale import _answer_loss
from .models import TemperatureExecutorV9


class Y9PluginExecutor(nn.Module):
    """Wraps TemperatureExecutorV9 cleanly for Palantiri StaticPromptKernel + BytePrompt replay."""

    def __init__(self, width: int = 32, seed: int = 7, treatment: str = "cosine") -> None:
        super().__init__()
        self.core = TemperatureExecutorV9(width=width, seed=seed, treatment=treatment)
        self.vocab_size = 260
        self.head = nn.Linear(64, self.vocab_size)
        self._ablate: str | None = None

    @contextmanager
    def ablate_mechanism(self, mode: str = "shuffle_address"):
        prev = self._ablate
        self._ablate = mode
        with self.core.ablate_mechanism(mode):
            try:
                yield
            finally:
                self._ablate = prev

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # Map byte prompt deterministically into entity logits via TemperatureExecutorV9 + head
        dev = input_ids.device
        with amp_autocast_context(dev, use_amp=False):
            idx = (input_ids[:, -1].clamp(min=0) % 64).long()
            cur = F.one_hot(idx, num_classes=64).float()
            ek = F.one_hot((idx + 1) % 64, num_classes=64).float().unsqueeze(1)
            ev = F.one_hot((idx + 2) % 64, num_classes=64).float().unsqueeze(1)
            em = torch.ones((input_ids.shape[0], 1), dtype=torch.bool, device=dev)
            _, _, ent_logits = self.core._step(cur, ek, ev, em)
            logits = self.head(ent_logits.float())
            return logits


def build_y9_model(architecture: str, model_config: Mapping[str, Any], seed: int) -> nn.Module:
    width = int(model_config.get("width", 32))
    treatment = "cosine" if architecture == "treatment" else "native"
    return Y9PluginExecutor(width=width, seed=seed, treatment=treatment)


def build_y9_dataset(dataset_config: Mapping[str, Any], cpu_canary: bool) -> dict[str, Any]:
    seed = int(dataset_config.get("seed", 7))
    n_train = 8 if cpu_canary else int(dataset_config.get("train_families", 32))
    n_eval = 4 if cpu_canary else int(dataset_config.get("eval_families", 16))

    def to_worlds(eps: list[dict[str, Any]], split: str, split_idx: int) -> list[dict[str, Any]]:
        worlds = []
        used_nodes_pool = [f"{chr(65 + i)}{j}" for i in range(8) for j in range(8)]
        for idx, ep in enumerate(eps):
            live_rows = [list(r) for r in ep.get("live_rows", ())]
            # Add split-specific unreachable distractor chain length so graphs across splits
            # are provably non-isomorphic under canonical_graph_isomorphism_hash.
            present = {a for a, _ in live_rows} | {b for _, b in live_rows}
            free = [sym for sym in used_nodes_pool if sym not in present]
            extra_len = split_idx + 1
            for k in range(min(extra_len, max(0, len(free) - 1))):
                live_rows.append([free[k], free[k + 1]])
            rows_txt = ";".join(f"{a}->{b}" for a, b in live_rows)
            prompt = f"SPLIT={split}|Q={ep['query']}|EDGES={rows_txt}|ANS="
            framed = UTF8.frame(prompt, str(ep["gold"]))
            worlds.append(
                {
                    "world_id": f"{split}_{idx}_{ep.get('case_id', idx)}",
                    "family": f"{split}_{ep.get('family_id', idx)}",
                    "family_id": f"{split}_{ep.get('family_id', idx)}",
                    "canonical_family_key": canonical_graph_isomorphism_hash(live_rows),
                    "prompt": prompt,
                    "answer": str(ep["gold"]),
                    "ids": framed.ids,
                    "loss_mask": framed.loss_mask,
                    "live_rows": live_rows,
                    "query": ep["query"],
                    "depth": int(ep.get("depth", 1)),
                }
            )
        return worlds

    train_w = to_worlds(build_executor_episodes(seed + 101, 2 if cpu_canary else n_train, "train", complete_only=True), "train", 0)
    eval_w = to_worlds(build_executor_episodes(seed + 202, 1 if cpu_canary else n_eval, "dev", complete_only=True), "dev", 1)
    mh_w = to_worlds(build_executor_episodes(seed + 303, 1 if cpu_canary else n_eval, "confirm", complete_only=True), "confirm", 2)
    probe_w = to_worlds(build_executor_episodes(seed + 404, 1 if cpu_canary else n_eval, "transfer", complete_only=True), "transfer", 3)

    bundle = GenericDatasetBundle(
        items=tuple(train_w),
        dataset_name="avendi_y9_structured",
        data_identity=f"y9-seed-{seed}-canary-{int(cpu_canary)}",
        manifest={"split": "train", "count": len(train_w), "canary": bool(cpu_canary)},
    )
    return {
        "train_data": bundle,
        "train_worlds": train_w,
        "eval_worlds": eval_w,
        "multihop_worlds": mh_w,
        "probe_train_worlds": probe_w,
    }


def y9_loss_fn(model: nn.Module, batch: Sequence[Mapping[str, Any]], recipe: GenericTrainRecipe) -> torch.Tensor:
    dev = next(model.parameters()).device
    max_len = max(len(item["ids"]) for item in batch)
    ids = torch.zeros((len(batch), max_len), dtype=torch.long, device=dev)
    targets = torch.zeros(len(batch), dtype=torch.long, device=dev)
    for i, item in enumerate(batch):
        seq = item["ids"]
        ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
        ans_bytes = UTF8.encode(str(item["answer"]))
        targets[i] = int(ans_bytes[0]) if ans_bytes else 0
    logits = model(ids)
    return F.cross_entropy(logits, targets)


def register_planthir_backends() -> ExperimentModule:
    return ExperimentModule(
        backend_id="avendi_y9",
        backend_version="1.0",
        program="Avendi-V8-Y9",
        architectures=("baseline", "treatment"),
        objectives=("ce",),
        model_factory=build_y9_model,
        dataset_factory=build_y9_dataset,
        loss_fn=y9_loss_fn,
        default_dataset_config={"seed": 7, "train_families": 32, "eval_families": 16},
        default_model_config={"width": 32},
        treatment_architecture="treatment",
        treatment_model_config={"width": 32},
        extra_model_keys=("width",),
        extra_dataset_keys=("seed", "train_families", "eval_families"),
        supports_fp16=True,
    ).register()


MODULE = register_planthir_backends()

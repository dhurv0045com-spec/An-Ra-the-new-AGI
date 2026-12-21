"""Gauntlet v4 bridge. Structured-only models have explicitly unsupported text coverage."""

import torch

from experiments.v94 import data_budget as db
from experiments.v95.world import make_episode, verify_private
from gauntlet.v4.io_contract import IOContract, LiveModelAdapter
from gauntlet.v4.runner import run_stage0_preflight, run_stage1_checkpoint
from gauntlet.v4.testers import V4_TESTER_SPECS, _na


def _dataset(job):
    if job["track"] != "program":
        return None
    rows = []
    for i in range(8):
        c = make_episode(int(job["seed"]) * 1000 + i, length=4)
        check = verify_private(c)
        oracle = check["possible_finals"][0] if check["identifiable"] else None
        rows.append(
            {
                "case_id": str(i),
                "parent_id": str(i),
                "view": "base",
                "facts": {"initial": c["initial"], "program": c["program"]},
                "gold": str(tuple(c["final"])),
                "oracle_expected": str(oracle),
            }
        )
    train = []
    for i in range(8):
        c = make_episode(int(job["seed"]) * 1000 + 100 + i, length=4, split="train")
        train.append(
            {
                "parent_id": "train-" + str(i),
                "facts": {"initial": c["initial"], "program": c["program"]},
            }
        )
    eval_rows = []
    for i in range(8):
        c = make_episode(int(job["seed"]) * 1000 + 200 + i, length=4, split="test")
        verification = verify_private(c)
        eval_rows.append(
            {
                "parent_id": "eval-" + str(i),
                "view": "base",
                "facts": {"initial": c["initial"], "program": c["program"]},
                "gold": str(tuple(c["final"])),
                "oracle_expected": str(verification["possible_finals"][0]),
            }
        )
    return {"rows": rows, "train": train, "eval": eval_rows}


def _adapter(model, job, device):
    track = job["track"]
    core = model.base.core if track == "retention" else model.core
    device = torch.device(device)

    class ByteCore(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, ids):
            pos, mask = db.packed_layout(torch.zeros_like(ids), torch_module=torch)
            return self.inner(ids, pos, mask)

    wrapped = ByteCore(core)
    wrapped.train(core.training)

    def forward(ids):
        return wrapped(ids)

    def score(prompts, choices):
        result = []
        for prompt, options in zip(prompts, choices, strict=True):
            scores = {}
            for choice in options:
                p = db.UTF8.encode(prompt)
                c = db.UTF8.encode(choice)
                if not c:
                    raise ValueError("Empty candidate")
                ids = torch.tensor([[db.UTF8.bos_id, *p, *c]], device=device)
                logp = forward(ids[:, :-1]).float().log_softmax(-1)
                token_ids = ids[:, 1:]
                values = logp.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)
                scores[choice] = float(values[0, len(p) :].mean().detach())
            result.append(scores)
        return result

    return LiveModelAdapter(
        model_id=job["id"],
        architecture_id=str(job["arm"]),
        module=wrapped,
        device=device,
        io_contract=IOContract(kind="choice_scorer"),
        score_choices_fn=score,
        forward_logits_fn=forward,
        batch_size=max(1, int(job["batch"])),
        training_metadata=dict(job),
    )


def preflight(model, job, device):
    adapter = None if job["track"] == "program" else _adapter(model, job, device)
    return run_stage0_preflight(adapter, dataset=_dataset(job), fail_fast=True)


def measure(model, job, device):
    if job["track"] != "program":
        return run_stage1_checkpoint(_adapter(model, job, device))
    # Runner still owns the report and accounting; every text-based tester is
    # explicitly unavailable because there is no compatible textual model API.
    adapter = LiveModelAdapter(
        model_id=job["id"],
        architecture_id=str(job["arm"]),
        module=model,
        device=device,
        io_contract=IOContract(kind="choice_scorer"),
        training_metadata=dict(job),
    )

    def unsupported(spec, ctx):
        return _na(
            spec,
            "Structured-only executor has no Gauntlet text interface; no score was generated.",
        )

    overrides = {
        spec.test_id: unsupported
        for spec, _ in V4_TESTER_SPECS
        if spec.stage == 1 and spec.test_id not in ("I01", "E01")
    }
    return run_stage1_checkpoint(adapter, tester_overrides=overrides)

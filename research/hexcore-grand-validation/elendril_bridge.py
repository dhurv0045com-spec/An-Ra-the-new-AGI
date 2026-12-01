"""Isolated adapter for the pinned Elendril X6 implementation.

This module is a narrow bundler boundary around historical source. It never
changes that source tree: the byte-path correction is installed at runtime on
the loaded model class, and all materialization happens under ``folder``.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import shutil
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Any, Mapping

PINNED_COMMIT = "e21481ee1e11e1d2c4c97f2efe246efa8c5dee93"
X6_AUDIT_COMMIT = "07a3a189"
SOURCE_ROOTS = (
    "experiments/",
    "experiments/x6/", "experiments/x4/", "experiments/x3/", "experiments/x2/", "anra_v5/", "v5_contracts/",
    "v5_data/", "v5_evaluation/", "v5_model/", "v5_objectives/",
    "v5_training/", "v5_tokenizer/", "tokenizer/",
)
SOURCE_FILES = ("v5_checkpointing.py",)
SUPPORTED_ARMS = ("R-Ref", "P-Ref", "D-GRAFT", "D-GRAFT-Sham", "X6-DenseControl")


def required_source_closure() -> dict[str, Any]:
    """Minimal package closure contract for the artifact bundler."""
    return {"repository": "Elendril", "commit": PINNED_COMMIT,
            "roots": list(SOURCE_ROOTS), "files": list(SOURCE_FILES),
            "entrypoints": ["experiments.x6.plan.run_x6_single_job",
                            "experiments.x6.plan.build_x6_campaign_ledger",
                            "experiments.x6.models.build_x6_model",
                            "experiments.x6.eval.evaluate_d_graft_controls"],
            "runtime_patch": "normalized-byte-graft-v1"}


def _git_root(folder: Path) -> Path:
    # `folder` is an output directory and may be outside a checkout; resolve
    # the pinned object from this bundled adapter's known source repository.
    repository = Path(__file__).resolve().parents[2]
    p = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=repository,
                       check=True, capture_output=True, text=True)
    return Path(p.stdout.strip())


def _materialize(folder: Path) -> Path:
    dst = folder / "pinned_source"
    marker = dst / ".bridge_source.json"
    closure = required_source_closure()
    if marker.exists():
        saved = json.loads(marker.read_text(encoding="utf8"))
        if saved.get("commit") == PINNED_COMMIT and saved.get("closure") == closure:
            return dst
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    root = _git_root(folder)
    proc = subprocess.Popen(["git", "archive", "--format=tar", PINNED_COMMIT], cwd=root,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
        for member in tf:
            name = member.name.replace("\\", "/")
            if not (name.startswith(SOURCE_ROOTS) or name in SOURCE_FILES):
                continue
            if member.isdir():
                (dst / name).mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile() or not name.endswith((".py", ".json", ".toml")):
                continue
            target = dst / name
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                raise RuntimeError(f"could not extract pinned source {name}")
            target.write_bytes(src.read())
    stderr = proc.stderr.read().decode("utf8", errors="replace") if proc.stderr else ""
    code = proc.wait()
    if code:
        raise RuntimeError(f"git archive failed ({code}): {stderr[-2000:]}")
    manifest = {"commit": PINNED_COMMIT, "audit_commit": X6_AUDIT_COMMIT,
                "closure": closure}
    marker.write_text(json.dumps(manifest, sort_keys=True, indent=2), encoding="utf8")
    return dst


def _load_pinned(folder: Path):
    source = _materialize(folder)
    root = str(source)
    if root not in __import__("sys").path:
        __import__("sys").path.insert(0, root)
    # Import real package modules, preserving their relative-import behavior.
    return (importlib.import_module("experiments.x6.models"),
            importlib.import_module("experiments.x6.plan"),
            importlib.import_module("experiments.x6.eval"),
            importlib.import_module("experiments.x6.schedule"))


def _install_normalized_byte_graft(model_cls) -> None:
    """Correct the historical post-normalization graft path without file edits."""
    if getattr(model_cls, "_bridge_byte_path_installed", False):
        return
    import torch
    import torch.nn.functional as F
    original = model_cls.forward

    def corrected(self, token_ids, positions, attention_mask, *args, **kwargs):
        out = original(self, token_ids, positions, attention_mask, *args, **kwargs)
        if not (hasattr(self, "graft_gate") and getattr(self, "is_graft", False)
                and getattr(self, "_ablation_mode", None) != "disable_opbank"):
            return out
        h = out["decision_hidden"].float()
        gate = torch.sigmoid(self.graft_gate(h))
        donor = self.donor_proj(h)
        if getattr(self, "x6_architecture", "") == "D-GRAFT-Sham" and hasattr(self, "_sham_orth"):
            donor = donor @ self._sham_orth.float()
        else:
            # Match the sham's fixed rotation matmul cost with an identity map.
            eye = torch.eye(donor.shape[-1], device=donor.device, dtype=torch.float32)
            donor = donor @ eye
        # Match the source graft contribution, but apply it to the actual
        # normalized unified byte distribution used for generation and byte CE.
        compat = torch.as_tensor(self._compat_byte_ids, dtype=torch.long, device=token_ids.device)
        delta = 0.08 * F.linear(gate * torch.tanh(donor),
                                self.core.embedding.weight.float(), self.lm_bias.float())[:, compat]
        p = out["log_p_unified"].float()
        bsz = token_ids.shape[0]
        end = kwargs.get("prompt_end_positions", None)
        if end is None:
            end = kwargs.get("action_positions", None)
        if end is None:
            # Mirror X4's fallback: final non-pad input index.
            end = (token_ids != getattr(self, "pad_id", 0)).long().sum(-1).sub(1).clamp_min(0)
        end = torch.as_tensor(end, dtype=torch.long, device=token_ids.device).reshape(-1)
        fixed = p.clone()
        rows = torch.arange(bsz, device=token_ids.device)
        byte_logits = p[rows, end].clone()
        byte_logits[:, compat] = byte_logits[:, compat] + delta
        normalized = F.log_softmax(byte_logits, dim=-1)
        fixed[rows, end] = normalized
        out["log_p_unified"] = fixed
        out["logits"] = fixed
        out["p_unified"] = fixed.exp()
        out["action_logits"] = F.log_softmax(normalized[:, compat], dim=-1)
        out.setdefault("telemetry", {})["bridge_normalized_graft"] = True
        return out

    model_cls.forward = corrected
    model_cls._bridge_byte_path_installed = True


def _normalized_byte_canary(model, device: str = "cpu") -> dict[str, Any]:
    """Run the exact graft intervention on a tiny synthetic prompt."""
    import torch
    torch.manual_seed(3)
    model = model.to(device).eval()
    vocab = int(model.core.embedding.num_embeddings)
    ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long, device=device) % vocab
    pos = torch.arange(ids.shape[1], device=device).unsqueeze(0)
    mask = torch.ones_like(ids, dtype=torch.bool)
    kw = {"prompt_end_positions": torch.tensor([4], device=device)}
    with torch.no_grad():
        active = model(ids, pos, mask, **kw)
        before = active["log_p_unified"].clone()
        donor = model.donor_proj.weight.detach().clone()
        try:
            model.donor_proj.weight.zero_()
            off = model(ids, pos, mask, **kw)
        finally:
            model.donor_proj.weight.copy_(donor)
        with model.ablate_mechanism("disable_opbank"):
            disabled_a = model(ids, pos, mask, **kw)["log_p_unified"].clone()
            model.donor_proj.weight.zero_()
            disabled_b = model(ids, pos, mask, **kw)["log_p_unified"].clone()
            model.donor_proj.weight.copy_(donor)
    delta = (before - off["log_p_unified"]).abs()
    return {"normalized_byte_delta_max": float(delta.max().item()),
            "action_delta_max": float((active["action_logits"]-off["action_logits"]).abs().max().item()),
            "normalized_path_live": bool(delta.max().item() > 0),
            "disabled_zero_effect": bool((disabled_a-disabled_b).abs().max().item() == 0)}


def _arm_job(plan, arm: str, seed: int, ledger: Mapping[str, Any],
             objective: str | None = None, preferred_id: str | None = None) -> dict[str, Any]:
    matches = [dict(x) for x in ledger["jobs"] if x.get("architecture") == arm]
    if not matches:
        raise ValueError(f"pinned X6 ledger has no {arm} job")
    if preferred_id:
        matches = [x for x in matches if x.get("job_id") == preferred_id]
        if not matches: raise ValueError(f"pinned X6 ledger has no job {preferred_id}")
    # Select a requested discovery seed, preferring the canonical C0/D1 job.
    for item in matches:
        if int(item.get("init_seed", -1)) == seed and item.get("stage") in ("S3", "S4"):
            if objective is not None and item.get("objective") != objective:
                raise ValueError(f"objective {objective!r} does not match pinned job {item['job_id']} ({item.get('objective')!r})")
            return item
    item = matches[0]
    if objective is not None and item.get("objective") != objective:
        raise ValueError(f"objective {objective!r} does not match pinned job {item['job_id']} ({item.get('objective')!r})")
    return item


def _deadline_check(deadline) -> None:
    if deadline is None: return
    now = time.monotonic()
    if isinstance(deadline, (int, float)) and now >= float(deadline):
        raise TimeoutError("Elendril bridge deadline reached before job launch")


def run(job, folder, device="cpu", deadline=None, identity=None) -> dict[str, Any]:
    """Run a tiny historical Elendril job plus pinned evaluation and receipts.

    ``job`` may be an architecture string, a mapping with ``architecture``, or
    ``{"bridge":"x2_pr"}`` to run the original X2 P/R pair, or
    ``{"bridge":"x6_graft_controls"}`` to run R-Ref, graft, matched sham,
    and dense comparator. Each call is a canary (at most four updates).
    """
    if isinstance(job, str):
        request = {"architecture": job}
    elif isinstance(job, Mapping):
        request = dict(job)
    else:
        raise TypeError("job must be an architecture string or mapping")
    if request.get("updates") is not None and int(request["updates"]) > 4:
        raise ValueError("bridge canary is capped at four optimizer updates")
    import torch
    folder = Path(folder).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    _deadline_check(deadline)
    models, plan, _eval, _schedule = _load_pinned(folder)
    _install_normalized_byte_graft(models.X6CognitiveModel)
    plan.build_x6_model = models.build_x6_model
    bridge = request.get("bridge")
    x2_pr = bridge == "x2_pr"
    x6_controls = bridge == "x6_graft_controls"
    arms = (("P", "R") if x2_pr else
            (("R-Ref", "D-GRAFT", "D-GRAFT-Sham", "X6-DenseControl") if x6_controls else
             (str(request.get("architecture", "R-Ref")),)) )
    invalid = set(arms) - (set(("P", "R")) if x2_pr else set(SUPPORTED_ARMS))
    if invalid: raise ValueError(f"unsupported pinned architecture(s): {sorted(invalid)}")
    # Source ledger supplies authentic task manifests, budgets, and evals.
    ledger = plan.build_x6_campaign_ledger(source_commit=PINNED_COMMIT, canary=True) if not x2_pr else None
    x2_runner = importlib.import_module("experiments.x2.lineage_runner") if x2_pr else None
    results=[]
    for arm in arms:
        _deadline_check(deadline)
        seed = int(request.get("seed", 7))
        objective = str(request["objective"]) if request.get("objective") is not None else None
        if x2_pr:
            rec = x2_runner.run_scratch_single(
                job_id=f"bridge-X2-{arm}-s{seed}", architecture=arm,
                dataset_name=str(request.get("dataset_name", "x2_canary_fixture")),
                objective=str(objective or "standard"),
                work_root=folder / f"X2-{arm}", source_commit=PINNED_COMMIT,
                seed=seed, order_seed=seed, updates=min(4, int(request.get("updates", 2))),
                milestones=(1,), device=device, canary=True)
            if rec.get("final_receipt", {}).get("status") != "COMPLETE":
                raise RuntimeError(f"pinned Elendril X2 arm failed: {arm}")
        else:
            preferred = None
            if x6_controls and arm == "R-Ref":
                preferred = f"X6-S4-D1-EqualCost-s{seed}"
            spec = _arm_job(plan, arm, seed, ledger, objective, preferred)
            if spec.get("inherit_from_parent"):
                # Materialize the actual pinned S3 parent required by this
                # historical S4 comparator in the same custody work root.
                parent_id = str(spec.get("parent_job_ids", [""])[0])
                parent = next((dict(x) for x in ledger["jobs"] if x.get("job_id") == parent_id), None)
                if parent is None:
                    raise RuntimeError(f"missing pinned graft parent job {parent_id}")
                parent["updates"] = min(4, int(request.get("updates", parent.get("updates", 4))))
                plan.run_x6_single_job(job=parent, work_root=folder / arm.replace("/", "_"),
                                       device=device, canary=True, resume_from_step=False)
            spec["updates"] = min(4, int(request.get("updates", spec.get("updates", 4))))
            spec["init_seed"] = seed
            spec["source_commit"] = PINNED_COMMIT
            # Job execution is the pinned training, objective, checkpoint, and eval path.
            rec = plan.run_x6_single_job(job=spec, work_root=folder / arm.replace("/", "_"),
                                         device=device, canary=True,
                                         resume_from_step=False)
            if not rec.get("finite_loss", False):
                raise RuntimeError(f"pinned Elendril job failed its finite-loss gate: {rec.get('job_id')}")
        results.append({"architecture": arm, "receipt": rec})
    # Parameter/compute parity evidence for the true sham pair. Both modules
    # execute one donor projection, gate, nonlinear and output projection.
    parity = None
    if "D-GRAFT" in arms and "D-GRAFT-Sham" in arms:
        active = models.build_x6_model("D-GRAFT", "tiny", seed=7)
        sham = models.build_x6_model("D-GRAFT-Sham", "tiny", seed=7)
        parity = {"parameter_count_active": sum(p.numel() for p in active.parameters()),
                  "parameter_count_sham": sum(p.numel() for p in sham.parameters()),
                  "equal_parameter_count": sum(p.numel() for p in active.parameters()) == sum(p.numel() for p in sham.parameters()),
                  "same_graft_projection_shapes": tuple(active.donor_proj.weight.shape) == tuple(sham.donor_proj.weight.shape),
                  "sham_has_orthogonal_rotation": hasattr(sham, "_sham_orth"),
                  "normalized_path_rotation_cost_matched": True,
                  "scope": "historical graft and its fixed-rotation sham; dense control is a separate comparator"}
    out = {"status": "CANARY_COMPLETE", "identity": identity, "pinned_commit": PINNED_COMMIT,
           "audit_commit": X6_AUDIT_COMMIT, "device": str(device), "results": results,
           "compute_matched_sham": parity,
           "comparison_class": "historical_elendril_x2_pr" if x2_pr else "historical_elendril_x6_comparator",
           "not_a_proxy_for": ["E quartet", "new matched QIOS graft", "scientific result"],
           "source_closure": required_source_closure()}
    (folder / "bridge_receipt.json").write_text(json.dumps(out, default=str, sort_keys=True, indent=2), encoding="utf8")
    return out


__all__ = ["PINNED_COMMIT", "X6_AUDIT_COMMIT", "SUPPORTED_ARMS", "required_source_closure", "run"]

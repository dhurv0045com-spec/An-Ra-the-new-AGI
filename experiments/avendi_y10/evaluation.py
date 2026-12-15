"""Y10 evaluation and cold evidence replay."""
from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
import torch

from . import TRANSFER

DEPTHS = {"dev": (4, 8, 12), "confirm": (8, 12, 16), "transfer": (24, 32)}
COUNT = {"dev": 128, "confirm": 512, "transfer": 512}
CHUNK = 192


def _device(model):
    try:
        return next(model.parameters()).device
    except (AttributeError, StopIteration):
        return torch.device("cpu")


def _move(batch, device):
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def _pred(model, batch, **kw):
    z = model(batch, **kw)
    if not isinstance(z, dict) or "logits" not in z:
        raise TypeError("model must return logits")
    return z


def _np(t):
    return t.detach().cpu().numpy()


def _score_swap(model, left, right, cut, slot, device):
    """Return baseline/intervened logits and both source vectors without graphs."""
    base = []
    changed = []
    source_l = []
    source_r = []
    for a in range(0, left["y"].shape[0], CHUNK):
        l = _move({k: v[a : a + CHUNK] for k, v in left.items()}, device)
        r = _move({k: v[a : a + CHUNK] for k, v in right.items()}, device)
        with torch.no_grad():
            ol = _pred(model, l)
            orr = _pred(model, r)
            ix = max(0, cut - 1)
            sl = ol["slots"][:, ix, slot].detach()
            sr = orr["slots"][:, ix, slot].detach()
            xl = _pred(model, l, cut=cut, slot=slot, donor=sr)["logits"]
            xr = _pred(model, r, cut=cut, slot=slot, donor=sl)["logits"]
        base.append(torch.stack((ol["logits"], orr["logits"]), 1).cpu())
        changed.append(torch.stack((xl, xr), 1).cpu())
        source_l.append(sl.cpu())
        source_r.append(sr.cpu())
    return torch.cat(base), torch.cat(changed), torch.cat(source_l), torch.cat(source_r)


def _counterfactual_logits(model, batch, cut, slot, donors, device):
    outs = []
    for a in range(0, batch["y"].shape[0], CHUNK):
        part = _move({k: v[a : a + CHUNK] for k, v in batch.items()}, device)
        donor = donors[a : a + CHUNK].to(device)
        with torch.no_grad():
            outs.append(_pred(model, part, cut=cut, slot=slot, donor=donor)["logits"].cpu())
    return torch.cat(outs)


def _run_panel(model, panel_data, arm, device):
    total = int(panel_data["y"].shape[0])
    if total % 6:
        raise ValueError("panel rows must comprise six siblings per family")
    case_pred = []
    case_y = []
    step_correct = step_count = trace_correct = 0
    step_correct_by_t = None
    first_div = []
    state_rows = []
    for start in range(0, total, CHUNK):
        batch = _move({k: v[start : start + CHUNK] for k, v in panel_data.items()}, device)
        with torch.no_grad():
            z = _pred(model, batch)
        pred = z["logits"].argmax(-1).cpu()
        yy = batch["y"].long().cpu()
        case_pred.append(pred)
        case_y.append(yy)
        if "states" in z and arm != "gru":
            trace = batch["trace"].long()
            st = z["states"].argmax(-1)
            steps = min(trace.shape[1], st.shape[1])
            eq = st[:, :steps] == trace[:, :steps]
            step_correct += int(eq.sum().item())
            step_count += eq.numel()
            trace_correct += int(eq.all(-1).all(-1).sum().item())
            tc = eq.float().mean((0, 2)).detach().cpu()
            if step_correct_by_t is None:
                step_correct_by_t = tc * eq.shape[0]
            else:
                step_correct_by_t[: tc.numel()] += tc * eq.shape[0]
            percase = eq.all(-1)
            divergence = torch.where(
                percase.all(-1),
                torch.full((eq.shape[0],), steps, device=device),
                (~percase).float().argmax(-1),
            )
            first_div.append(divergence.cpu().long())
            state_rows.append(st.detach().cpu().to(torch.int16))
    pred = torch.cat(case_pred)
    y = torch.cat(case_y)
    outcomes = (pred == y).reshape(-1, 6).all(-1).to(torch.uint8)
    row = {
        "count": int(y.numel()),
        "families": int(outcomes.numel()),
        "accuracy": float((pred == y).float().mean()),
        "correct": int((pred == y).sum()),
        "family_accuracy": float(outcomes.float().mean()),
        "family_outcomes": outcomes.tolist(),
    }
    if arm != "gru":
        row["step_accuracy"] = step_correct / step_count if step_count else 0.0
        row["per_step_accuracy"] = _np(step_correct_by_t / max(1, total)).tolist() if step_count else []
        row["first_divergence_mean"] = float(torch.cat(first_div).float().mean()) if first_div else 0.0
        row["full_trace_accuracy"] = trace_correct / y.numel() if step_count else 0.0
    extra = dict(y=y, pred=pred, outcomes=outcomes, state_rows=state_rows, first_div=first_div)
    return row, extra


def evaluate(model, job: dict, split: str, out: Path, smoke: bool = False) -> dict:
    from . import worlds

    if split not in DEPTHS:
        raise ValueError(f"unknown split: {split}")
    world, seed, arm = job["world"], int(job["seed"]), job["arm"]
    n = 2 if smoke else COUNT[split]
    panel_seed = seed + 9_000_000 if smoke else seed
    devices = {p.device for p in model.parameters()} if hasattr(model, "parameters") else set()
    if len(devices) > 1:
        raise ValueError(f"model parameters span devices: {sorted(map(str, devices))}")
    device = _device(model)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rec = {"schema": "avendi-y10-eval-v1", "job": dict(job), "split": split, "smoke": bool(smoke), "depths": {}, "evidence": None}
    saved = {}
    old_training = getattr(model, "training", False)
    if hasattr(model, "eval"):
        model.eval()
    try:
        for depth in DEPTHS[split]:
            if arm in TRANSFER:
                panel_data = worlds.panel(world, panel_seed, split, depth, n, offset=0, unfamiliar=True)
            else:
                panel_data = worlds.panel(world, panel_seed, split, depth, n, offset=0)
            row, extra = _run_panel(model, panel_data, arm, device)
            saved[f"d{depth}_y"] = _np(extra["y"]).astype(np.int16)
            saved[f"d{depth}_pred"] = _np(extra["pred"]).astype(np.int16)
            saved[f"d{depth}_family"] = _np(extra["outcomes"])
            if arm != "gru" and extra["state_rows"]:
                saved[f"d{depth}_state_pred"] = _np(torch.cat(extra["state_rows"])).astype(np.int16)
                saved[f"d{depth}_first_divergence"] = _np(torch.cat(extra["first_div"])).astype(np.int16)

            if arm == "transfer-adapt" and split == "confirm":
                # Measure exact retention of original surface syntax alongside unfamiliar transfer.
                ret_panel = worlds.panel(world, panel_seed, split, depth, n, offset=0)
                ret_row, ret_extra = _run_panel(model, ret_panel, arm, device)
                row["retention_accuracy"] = ret_row["accuracy"]
                row["retention_family_accuracy"] = ret_row["family_accuracy"]
                row["retention_family_outcomes"] = ret_row["family_outcomes"]
                saved[f"d{depth}_retention_y"] = _np(ret_extra["y"]).astype(np.int16)
                saved[f"d{depth}_retention_pred"] = _np(ret_extra["pred"]).astype(np.int16)
                saved[f"d{depth}_retention_family"] = _np(ret_extra["outcomes"])

            if arm == "dense" and split in ("confirm", "transfer") and depth != 8:
                sw_count = 4 if smoke else 256
                left, right, cut, slot, unused, exp_l, exp_r = worlds.swaps(world, panel_seed, split, depth, sw_count, offset=0)
                left = {k: v.cpu() for k, v in left.items()}
                right = {k: v.cpu() for k, v in right.items()}
                base_logits, post_logits, source_l, source_r = _score_swap(model, left, right, cut, slot, device)
                base = base_logits.argmax(-1)
                exchanged = post_logits.argmax(-1)
                expected = torch.stack((exp_l.cpu().long(), exp_r.cpu().long()), 1)
                original_truth = torch.stack((left["y"].long(), right["y"].long()), 1)
                changed = (expected != original_truth).any(1)
                changed_ok = (exchanged == expected).all(1)
                kept_ok = (exchanged == original_truth).all(1)
                both = (base == original_truth).all(1)
                changed_both = changed & both
                swap = {
                    "count": int(changed.numel()),
                    "changed_count": int(changed.sum()),
                    "preserved_count": int((~changed).sum()),
                    "changed_accuracy": float(changed_ok[changed].float().mean()) if changed.any() else 0.0,
                    "preserved_accuracy": float(kept_ok[~changed].float().mean()) if (~changed).any() else 0.0,
                    "both_originals_correct_count": int(both.sum()),
                    "both_correct_changed_count": int(changed_both.sum()),
                    "both_correct_changed_accuracy": float(changed_ok[changed_both].float().mean()) if changed_both.any() else 0.0,
                }
                self_logits = _counterfactual_logits(model, left, cut, slot, source_l, device).argmax(-1)
                self_damage = self_logits != base[:, 0]
                swap["self_swap_damage"] = float(self_damage.float().mean())
                controls = []
                control_donors = []
                ix = max(0, cut - 1)
                symbols = left["trace"][:, ix, slot].long()
                donor_perm = torch.arange(symbols.numel())
                history = [hash((left["init"][i].numpy().tobytes(), left["ops"][i].numpy().tobytes())) for i in range(symbols.numel())]
                eligible = []
                for val in symbols.unique():
                    ids = (symbols == val).nonzero().flatten().tolist()
                    for i in ids:
                        candidates = [j for j in ids if history[j] != history[i]]
                        if candidates:
                            donor_perm[i] = candidates[(i + seed) % len(candidates)]
                            eligible.append(i)
                eligible = torch.tensor(sorted(set(eligible)), dtype=torch.long)
                if eligible.numel():
                    same_donor = source_l[donor_perm]
                    same_logits = _counterfactual_logits(model, left, cut, slot, same_donor, device).argmax(-1)
                    damage = (same_logits[eligible] != base[eligible, 0]).float()
                    swap["same_value_count"] = int(eligible.numel())
                    swap["same_value_swap_damage"] = float(damage.mean())
                    controls.append(swap["same_value_swap_damage"])
                    control_donors.append(same_donor)
                else:
                    swap["same_value_count"] = 0
                    swap["same_value_swap_damage"] = 0.0
                if unused >= 0 and world == "register":
                    left_u = []
                    right_u = []
                    for a0 in range(0, left["y"].shape[0], CHUNK):
                        l = _move({k: v[a0 : a0 + CHUNK] for k, v in left.items()}, device)
                        r = _move({k: v[a0 : a0 + CHUNK] for k, v in right.items()}, device)
                        with torch.no_grad():
                            ol = _pred(model, l)
                            orr = _pred(model, r)
                            ii = max(0, cut - 1)
                            left_u.append(ol["slots"][:, ii, unused].cpu())
                            right_u.append(orr["slots"][:, ii, unused].cpu())
                    unused_donor = torch.cat(right_u).roll(1, 0)
                    unused_logits = _counterfactual_logits(model, left, cut, unused, unused_donor, device).argmax(-1)
                    swap["unused_count"] = int(left["y"].numel())
                    swap["unused_swap_damage"] = float((unused_logits != base[:, 0]).float().mean())
                    controls.append(swap["unused_swap_damage"])
                    control_donors.append(unused_donor)
                else:
                    keep_ids = (~changed).nonzero().flatten()
                    if keep_ids.numel():
                        irr = (exchanged[keep_ids] != base[keep_ids]).any(1)
                        swap["unused_count"] = int(keep_ids.numel())
                        swap["unused_swap_damage"] = float(irr.float().mean())
                        controls.append(swap["unused_swap_damage"])
                    else:
                        swap["unused_count"] = 0
                        swap["unused_swap_damage"] = 0.0
                swap["sham_damage"] = max([swap["self_swap_damage"], *controls])
                swap["donor_norms"] = _np(torch.stack((source_l.norm(dim=-1), source_r.norm(dim=-1)), 1)).tolist()
                swap["pre_predictions"] = _np(base).tolist()
                swap["post_predictions"] = _np(exchanged).tolist()
                swap["expected"] = _np(expected).tolist()
                saved[f"d{depth}_swap_actual"] = _np(exchanged).astype(np.int16)
                saved[f"d{depth}_swap_expected"] = _np(expected).astype(np.int16)
                saved[f"d{depth}_swap_pre_logits"] = _np(base_logits).astype(np.float32)
                saved[f"d{depth}_swap_post_logits"] = _np(post_logits).astype(np.float32)
                saved[f"d{depth}_swap_source_left"] = _np(source_l).astype(np.float32)
                saved[f"d{depth}_swap_source_right"] = _np(source_r).astype(np.float32)
                saved[f"d{depth}_swap_original_y"] = _np(original_truth).astype(np.int16)
                saved[f"d{depth}_swap_same_value_donor"] = _np(control_donors[0]).astype(np.float32) if control_donors else np.empty((0,))
                saved[f"d{depth}_swap_pre"] = _np(base).astype(np.int16)
                saved[f"d{depth}_swap_donor_norm"] = _np(torch.stack((source_l.norm(dim=-1), source_r.norm(dim=-1)), 1)).astype(np.float32)
                row["swaps"] = swap

            if arm in ("corrective", "clean"):
                from .models import recovery

                chunks = []
                for a in range(0, panel_data["y"].shape[0], CHUNK):
                    chunks.append(_move({k: v[a : a + CHUNK] for k, v in panel_data.items()}, device))
                rr = [recovery(model, b, seed + 1009 * i) for i, b in enumerate(chunks)]
                fields = (
                    "actions",
                    "reward",
                    "clean_cost",
                    "fault_mask",
                    "clean_mask",
                    "predictions",
                    "utility",
                    "clean_accuracy",
                    "false_restart",
                    "never",
                    "always",
                    "random",
                    "faulty_prediction",
                    "restart_prediction",
                )
                merged = {k: torch.cat([x[k].detach().cpu() for x in rr]) for k in fields}
                y_all = panel_data["y"].long().cpu()
                fault = merged["fault_mask"].bool()
                clean = merged["clean_mask"].bool()
                actions = merged["actions"]
                reward = merged["reward"]

                def mean_masked(name, mask):
                    vals = merged[name].float()
                    vals = vals[mask]
                    return float(vals.mean()) if vals.numel() else 0.0

                missed = fault & (~actions[:, 3].bool()) & (merged["faulty_prediction"] != y_all) & (merged["restart_prediction"] == y_all)
                oracle_reward = torch.maximum((merged["restart_prediction"] == y_all).float() - 0.05, (merged["faulty_prediction"] == y_all).float())
                row["recovery"] = {
                    "utility": mean_masked("utility", fault),
                    "clean_accuracy": mean_masked("clean_accuracy", clean),
                    "false_restart": mean_masked("false_restart", clean),
                    "never": mean_masked("never", fault),
                    "always": mean_masked("always", fault),
                    "random": mean_masked("random", fault),
                    "oracle": float(oracle_reward[fault].mean()) if fault.any() else 0.0,
                    "missed_corrections": int(missed.sum()),
                    "fault_count": int(fault.sum()),
                    "clean_count": int(clean.sum()),
                }
                saved[f"d{depth}_recovery_actions"] = _np(actions).astype(np.uint8)
                saved[f"d{depth}_recovery_rewards"] = _np(reward).astype(np.float32)
                saved[f"d{depth}_recovery_clean"] = _np(clean).astype(np.uint8)
                saved[f"d{depth}_recovery_fault"] = _np(fault).astype(np.uint8)
                saved[f"d{depth}_recovery_faulty_pred"] = _np(merged["faulty_prediction"]).astype(np.int16)
                saved[f"d{depth}_recovery_restart_pred"] = _np(merged["restart_prediction"]).astype(np.int16)

            rec["depths"][str(depth)] = row
    finally:
        if old_training and hasattr(model, "train"):
            model.train()

    fname = f"{job['id']}_{split}.npz"
    path = out / fname
    np.savez_compressed(path, **saved)
    rec["evidence"] = {"file": fname, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return rec


def replay(out: Path) -> dict:
    """Cold rescore NPZ evidence; missing, malformed, or corrupt files are hard failures."""
    out = Path(out)
    files = sorted(out.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"no Y10 prediction evidence in {out}")
    reports = []
    for file in files:
        try:
            with np.load(file, allow_pickle=False) as d:
                scores = {}
                depths = sorted({k.split("_")[0][1:] for k in d.files if k.startswith("d") and k.endswith("_y") and "_swap_" not in k and "_retention_" not in k}, key=int)
                for dep in depths:
                    y = d[f"d{dep}_y"]
                    p = d[f"d{dep}_pred"]
                    fam = d[f"d{dep}_family"]
                    if y.shape != p.shape or y.size % 6 or fam.size != y.size // 6:
                        raise ValueError("prediction/evidence shape mismatch")
                    recomputed = (y == p).reshape(-1, 6).all(1).astype(np.uint8)
                    if not np.array_equal(recomputed, fam):
                        raise ValueError("stored family outcomes disagree with per-case predictions")
                    scores[f"d{dep}"] = {
                        "count": int(y.size),
                        "correct": int((y == p).sum()),
                        "accuracy": float((y == p).mean()),
                        "family_count": int(fam.size),
                        "family_correct": int(fam.sum()),
                        "family_accuracy": float(fam.mean()),
                    }
                    ek = f"d{dep}_swap_expected"
                    ak = f"d{dep}_swap_actual"
                    if ek in d.files or ak in d.files:
                        if ek not in d.files or ak not in d.files or d[ek].shape != d[ak].shape:
                            raise ValueError("incomplete swap evidence")
                        if f"d{dep}_swap_original_y" not in d.files:
                            raise ValueError("missing paired original labels")
                        original = d[f"d{dep}_swap_original_y"]
                        expected = d[ek]
                        actual = d[ak]
                        if original.shape != expected.shape:
                            raise ValueError("paired label shape mismatch")
                        changed = (expected != original).any(1)
                        scores[f"d{dep}"]["swap_count"] = int(expected.shape[0])
                        scores[f"d{dep}"]["swap_correct"] = int((expected == actual).all(1).sum())
                        scores[f"d{dep}"]["changed_count"] = int(changed.sum())
                        scores[f"d{dep}"]["changed_accuracy"] = float((expected[changed] == actual[changed]).all(1).mean()) if changed.any() else 0.0
                        scores[f"d{dep}"]["preserved_count"] = int((~changed).sum())
                        scores[f"d{dep}"]["preserved_accuracy"] = float((original[~changed] == actual[~changed]).all(1).mean()) if (~changed).any() else 0.0
                        for suffix, predkey in (("pre_logits", "swap_pre_logits"), ("post_logits", "swap_post_logits")):
                            lk = f"d{dep}_{predkey}"
                            if lk not in d.files:
                                raise ValueError(f"missing {suffix}")
                            logits = d[lk]
                            if logits.shape[:2] != expected.shape:
                                raise ValueError(f"{suffix} shape mismatch")
                            expected_pred = d[f"d{dep}_swap_pre"] if suffix == "pre_logits" else actual
                            if not np.array_equal(logits.argmax(-1), expected_pred):
                                raise ValueError(f"{suffix} argmax mismatch")
                if not depths:
                    raise ValueError("no depth predictions in evidence")
            reports.append({"file": file.name, "sha256": hashlib.sha256(file.read_bytes()).hexdigest(), "scores": scores})
        except Exception as e:
            raise ValueError(f"invalid evidence {file.name}: {e}") from e
    return {"schema": "avendi-y10-replay-v1", "files": reports}

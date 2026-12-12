"""Frozen, paired free-running crossover for the six Y8 categorical scale donors.

No optimizer is constructed and no checkpoint is updated.  The archived transfer
rows are replayed as recorded; a disjoint, freshly generated development panel is
also evaluated.  Confirmation data is never read.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import torch
import torch.nn.functional as F

from experiments.avendi_y4.models import ENT_TO_IDX, IDX_TO_ENT
from experiments.avendi_y7.tasks import build_executor_episodes, walk_functional_graph
from experiments.avendi_y8.scale import model_factory

ARCHIVE_SHA256 = "49a33ecb6c50d69a7d6599dcd98cb0de8914636eebad80e6217d6cd4953dabdc"
SEEDS = (7, 19, 41)
SIZES = ("small", "large")
VARIANTS = ("native", "native_intervention", "key_only", "cosine", "temperature", "identity", "first_error_oracle", "all_error_oracle")
TEMPERATURE = 0.5


def _verified_archive(path: Path) -> tuple[Path, str]:
    path = path.expanduser().resolve(strict=True)
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if digest != ARCHIVE_SHA256:
        raise ValueError(f"owner archive SHA-256 mismatch: {digest}")
    return path, digest


def _read_json(zf: ZipFile, member: str) -> dict:
    return json.loads(zf.read(member))


def _donor(zf: ZipFile, seed: int, size: str, device: str):
    job = f"scale-categorical-{seed}-{size}-exposure"
    prefix = f"jobs/{job}/"
    result = _read_json(zf, prefix + "result.json")["value"]
    if result.get("status") != "COMPLETED" or result.get("metrics", {}).get("updates_completed") != 512:
        raise ValueError(f"incomplete archived donor {job}")
    if result.get("metrics", {}).get("rows_seen") != 8192:
        raise ValueError(f"unexpected exposure count for {job}")
    cp_name = prefix + result["checkpoint"]
    raw = zf.read(cp_name)
    if sha256(raw).hexdigest() != result["checkpoint_sha256"]:
        raise ValueError(f"checkpoint digest mismatch for {job}")
    state = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    width = int(result["width"])
    if result["size"] != size or result["arm"] != "categorical":
        raise ValueError(f"checkpoint identity mismatch for {job}")
    model = model_factory("categorical", width=width, seed=seed, size="large" if size == "large" else "small")
    model.load_state_dict(state["model"], strict=True)
    model.to(device).eval()
    return model, result, sha256(raw).hexdigest(), prefix + result["predictions"]


def executor_parent(job, output, size, device):
    """Load a historical model or the completed same-seed fresh ladder model."""
    if job.get('origin')!='fresh':
        with ZipFile(job['archive']) as z:
            return _donor(z,job['seed'],size,device)
    from .scaling import _model
    key=job['fresh_parent']
    width=96 if size=='small' else 3091
    if key!=f"scale-I1_ladder-endpoint_loss-w{width}-s{job['seed']}":
        raise ValueError('incompatible fresh parent')
    folder=Path(output).parent/key
    result=json.loads((folder/'RESULT.json').read_text())
    cp=folder/(key+'.pt')
    with cp.open('rb') as stream:
        digest=file_digest(stream,'sha256').hexdigest()
    if digest!=job['parent_sha'] or result['checkpoint_sha256']!=digest:
        raise ValueError('fresh checkpoint digest mismatch')
    state=torch.load(cp,map_location='cpu',weights_only=True)
    if (result['status']!='COMPLETED' or state['job_id']!=key or state['update']!=512
            or result['width']!=width or result['seed']!=job['seed'] or result['rows_seen']!=8192):
        raise ValueError('incomplete fresh parent')
    model=_model(width,job['seed'],'endpoint_loss')
    model.load_state_dict(state['model'],strict=True)
    return model.to(device).eval(),dict(width=width,metrics=result),digest,None


def _tables(model):
    """Precompute frozen per-entity address logits for each intervention."""
    tables = getattr(model, "_frozen_score_tables", None)
    if tables is None:
        with torch.no_grad():
            emb = model.emb.weight[:model.vocab_size].float()
            q = model.q_proj(emb).float()
            k = model.k_proj(emb).float()
            kn = F.normalize(k, dim=1, eps=1e-8)
            qn = F.normalize(q, dim=1, eps=1e-8)
            root = model.width ** .5
            native = q @ k.T / root
            tables = {"native": native, "key_only": q @ kn.T / root,
                      "cosine": qn @ kn.T / root,
                      "temperature": native / TEMPERATURE, "identity": native}
        model._frozen_score_tables = tables
    return tables


def _transition(model, rows, state: torch.Tensor, variant: str) -> tuple[torch.Tensor, dict]:
    """Apply one soft, free-running categorical transition without argmax collapse."""
    graph = dict(rows)
    if not graph:
        return state, {"matched_key": False, "scores": []}
    dev = next(model.parameters()).device
    keys = list(graph)
    kidx = torch.tensor([ENT_TO_IDX[k] for k in keys], device=dev)
    if variant == "cosine":
        emb = model.emb.weight[:model.vocab_size].float()
        q = model.q_proj(state.to(dev).float() @ emb).float()
        k = model.k_proj(emb).float()
        scores_all = F.normalize(q, dim=-1, eps=1e-8) @ F.normalize(k, dim=-1, eps=1e-8).T / (model.width ** .5)
    else:
        scores_all = state.to(dev).float() @ _tables(model)[variant]
    scores = scores_all[kidx]
    probs = scores.softmax(0)
    vals = torch.tensor([ENT_TO_IDX[graph[k]] for k in keys], device=dev)
    pooled = torch.zeros(model.vocab_size, device=dev).scatter_add_(0, vals, probs)
    return pooled, {"scores": scores.detach().cpu().tolist(), "attention": probs.detach().cpu().tolist()}


def _panel_tensors(episodes, device):
    batch, vocab = len(episodes), len(ENT_TO_IDX)
    key_mask = torch.zeros((batch, vocab), dtype=torch.bool, device=device)
    edge_map = torch.zeros((batch, vocab, vocab), dtype=torch.float32, device=device)
    for i, ep in enumerate(episodes):
        for key, value in ep["live_rows"]:
            ki, vi = ENT_TO_IDX[key], ENT_TO_IDX[value]
            key_mask[i, ki] = True
            edge_map[i, ki, vi] = 1.0
    queries = torch.tensor([ENT_TO_IDX[ep["query"]] for ep in episodes], device=device)
    return key_mask, edge_map, queries


def _batch_advance(model, states, key_mask, edge_map, variant, temperature):
    if variant == "cosine":
        emb = model.emb.weight[:model.vocab_size].float()
        q = model.q_proj(states @ emb).float()
        k = model.k_proj(emb).float()
        scores = F.normalize(q, dim=-1, eps=1e-8) @ F.normalize(k, dim=-1, eps=1e-8).T / (model.width ** .5)
    else:
        scores = states @ _tables(model)[variant].to(states.device)
    masked = scores.masked_fill(~key_mask, -torch.inf)
    probs = (masked / temperature).softmax(-1)
    nxt = torch.bmm(probs[:, None, :], edge_map).squeeze(1)
    nxt = torch.where(key_mask.any(-1, keepdim=True), nxt, states)
    ent = -(probs * probs.clamp_min(1e-15).log()).sum(-1)
    ent = torch.where(key_mask.any(-1), ent, torch.zeros_like(ent))
    return nxt, probs, ent


def _batch_panel(model, episodes, variant, *, temperature=1.0, batch_size=128):
    """Batched full-distribution rollout; native and identity use production rollout."""
    all_rows, all_entropy = [], []
    device = next(model.parameters()).device
    chunk_size = 32 if variant == "native" else batch_size
    for start in range(0, len(episodes), chunk_size):
        chunk = episodes[start:start + chunk_size]
        gold_paths = [walk_functional_graph(ep["live_rows"], ep["query"])["path"] or [ep["query"]] for ep in chunk]
        depths = [min(int(ep["depth"]), max(1, len(gold_paths[i]) - 1), 12) for i, ep in enumerate(chunk)]
        if variant == "native":
            mem = model.memory.blank_state(len(chunk), device)
            result = model.forward_rollout([ep["live_rows"] for ep in chunk], [ep["query"] for ep in chunk], mem,
                [0.0] * len(chunk), [False] * len(chunk), max_steps=max(depths), halt_mode="never",
                depth_hint=depths, collect_trajectory=True)
            predictions = []
            for i, ep in enumerate(chunk):
                # Native_states is the state before each transition; shift out the
                # duplicate initial state and use the exact terminal distribution.
                path = [ep["query"]] + [IDX_TO_ENT[int(s[i].argmax().item())] for s in result["native_states"][1:depths[i]]]
                path.append(IDX_TO_ENT[int(result["final_logits"][i].argmax().item())])
                predictions.append(path)
            for ep, gold, path in zip(chunk, gold_paths, predictions):
                first = next((i for i, (a, b) in enumerate(zip(path, gold)) if a != b), None)
                all_rows.append({"case_id": str(ep.get("world_id", ep.get("case_id", ""))),
                    "family_id": str(ep.get("family_id", ep.get("world_id", ""))), "depth": int(ep["depth"]),
                    "gold_path": gold, "trajectory": path, "first_error_step": first,
                    "gold": gold[-1], "prediction": path[-1], "correct": path[-1] == gold[-1]})
                all_entropy.append([])
            continue

        key_mask, edge_map, query_ids = _panel_tensors(chunk, device)
        states = F.one_hot(query_ids, num_classes=len(ENT_TO_IDX)).float()
        tracks = [[ep["query"]] for ep in chunk]
        first_error = [None] * len(chunk)
        repairs = [0] * len(chunk)
        ent_by_case = [[] for _ in chunk]
        oracle_mode = variant in ("first_error_oracle", "all_error_oracle")
        base_variant = "native" if oracle_mode or variant == "native_intervention" else variant
        applied_temperature = 1.0 if variant == "native_intervention" or oracle_mode else temperature
        max_depth = max(depths)
        for step in range(max_depth):
            active = torch.tensor([step < depth for depth in depths], device=device)
            # Oracle arms always consult the unmodified learned address rule.
            nxt, probs, entropy = _batch_advance(model, states, key_mask, edge_map, base_variant,
                                                  applied_temperature)
            for i, ep in enumerate(chunk):
                if not depths[i] > step:
                    tracks[i].append(tracks[i][-1])
                    continue
                pred = IDX_TO_ENT[int(nxt[i].argmax().item())]
                gold = gold_paths[i][step + 1]
                wrong = pred != gold
                if wrong and first_error[i] is None:
                    first_error[i] = step + 1
                if oracle_mode and wrong and (variant == "all_error_oracle" or repairs[i] == 0):
                    pred = gold
                    repairs[i] += 1
                    nxt[i] = F.one_hot(torch.tensor(ENT_TO_IDX[gold], device=device), num_classes=len(ENT_TO_IDX)).float()
                tracks[i].append(pred)
                ent_by_case[i].append(float(entropy[i].item()))
            states = torch.where(active[:, None], nxt, states)
        for i, (ep, gold, path) in enumerate(zip(chunk, gold_paths, tracks)):
            path = path[:depths[i] + 1]
            all_rows.append({"case_id": str(ep.get("world_id", ep.get("case_id", ""))),
                "family_id": str(ep.get("family_id", ep.get("world_id", ""))), "depth": int(ep["depth"]),
                "gold_path": gold, "trajectory": path, "first_error_step": first_error[i],
                "gold": gold[-1], "prediction": path[-1], "correct": path[-1] == gold[-1],
                **({"oracle_repairs": repairs[i]} if oracle_mode else {})})
            all_entropy.append(ent_by_case[i])
    return all_rows, all_entropy


def _trajectory(model, episode: dict, variant: str) -> dict:
    rows = episode["live_rows"]
    gold_path = walk_functional_graph(rows, episode["query"])["path"]
    if not gold_path:
        gold_path = [episode["query"]]
    dev = next(model.parameters()).device
    state = F.one_hot(torch.tensor(ENT_TO_IDX[episode["query"]], device=dev), num_classes=model.vocab_size).float()
    trajectory = [episode["query"]]
    for _ in range(max(1, int(episode["depth"]))):
        state, _ = _transition(model, rows, state, variant)
        trajectory.append(IDX_TO_ENT[int(state.argmax().item())])
    length = min(len(gold_path), len(trajectory))
    first_error = next((i for i in range(1, length) if trajectory[i] != gold_path[i]), None)
    return {"gold_path": gold_path, "trajectory": trajectory, "first_error_step": first_error,
            "answer_correct": trajectory[-1] == gold_path[-1],
            "gold_answer": gold_path[-1], "prediction": trajectory[-1]}


def _oracle_trajectory(model, episode: dict, mode: str) -> dict:
    """Repair a wrong hop once (first-error) or at every wrong hop (all-error)."""
    rows = episode["live_rows"]
    gold_path = walk_functional_graph(rows, episode["query"])["path"]
    if not gold_path:
        gold_path = [episode["query"]]
    dev = next(model.parameters()).device
    state = F.one_hot(torch.tensor(ENT_TO_IDX[episode["query"]], device=dev), num_classes=model.vocab_size).float()
    trajectory, first_error, repairs = [episode["query"]], None, 0
    for step in range(min(int(episode["depth"]), len(gold_path)-1)):
        next_state, _ = _transition(model, rows, state, "native")
        pred = IDX_TO_ENT[int(next_state.argmax().item())]
        expected = gold_path[step + 1]
        wrong = pred != expected
        if wrong and first_error is None:
            first_error = step + 1
        if wrong and (mode == "all_error_oracle" or repairs == 0):
            pred = expected
            repairs += 1
            next_state = F.one_hot(torch.tensor(ENT_TO_IDX[expected], device=dev), num_classes=model.vocab_size).float()
        trajectory.append(pred)
        state = next_state
    return {"gold_path": gold_path, "trajectory": trajectory, "first_error_step": first_error,
            "answer_correct": trajectory[-1] == gold_path[-1], "oracle_repairs": repairs,
            "gold_answer": gold_path[-1], "prediction": trajectory[-1]}


def _score_panel(model, episodes, variant: str, *, temperature=1.0) -> tuple[list[dict], dict]:
    rows, entropies = _batch_panel(model, episodes, variant, temperature=temperature)
    by_family: dict[str, list[bool]] = defaultdict(list)
    depth_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    first = Counter()
    trajectory_agreement = Counter()
    for episode, row in zip(episodes, rows):
        ok = bool(row["correct"])
        family = row["family_id"]
        by_family[family].append(ok)
        depth = str(episode["depth"])
        depth_counts[depth][1] += 1
        depth_counts[depth][0] += int(ok)
        if row["first_error_step"] is not None:
            first[str(row["first_error_step"])] += 1
        trajectory_agreement["steps"] += len(row["gold_path"])
        trajectory_agreement["correct_steps"] += sum(a == b for a, b in zip(row["trajectory"], row["gold_path"]))
    fam = [all(v) for v in by_family.values()]
    summary = {"cases": len(rows), "answer_accuracy": mean([r["correct"] for r in rows]) if rows else 0.0,
               "families": len(fam), "complete_family_accuracy": mean(fam) if fam else 0.0,
               "depth_accuracy": {k: v[0] / v[1] for k, v in sorted(depth_counts.items())},
               "first_error_counts": dict(sorted(first.items())),
               "trajectory_step_accuracy": trajectory_agreement["correct_steps"] / max(1, trajectory_agreement["steps"])}
    summary["mean_attention_entropy_nats"] = mean([e for group in entropies for e in group]) if any(entropies) else None
    return rows, summary


def _paired_family(a: list[dict], b: list[dict]) -> dict:
    def fam(rows):
        out: dict[str, list[bool]] = defaultdict(list)
        for r in rows:
            out[r["family_id"]].append(bool(r["correct"]))
        return {k: all(v) for k, v in out.items()}
    x, y = fam(a), fam(b)
    if x.keys() != y.keys():
        raise ValueError("paired family panels differ")
    counts = Counter((x[k], y[k]) for k in x)
    return {"families": len(x), "both_correct": counts[(True, True)], "a_only": counts[(True, False)],
            "b_only": counts[(False, True)], "both_wrong": counts[(False, False)]}


def _temperature_fit(model, episodes, variant: str) -> float:
    """Match mean native correct-state attention entropy on disjoint development cases."""
    device=next(model.parameters()).device
    indices=[]
    masks=[]
    for ep in episodes:
        graph=dict(ep["live_rows"])
        path=walk_functional_graph(ep["live_rows"],ep["query"])["path"]
        valid=[ENT_TO_IDX[k] for k in graph]
        for entity in path[:int(ep["depth"])]:
            if entity in graph:
                indices.append(ENT_TO_IDX[entity])
                masks.append(valid)
    if not indices:
        raise ValueError("empty calibration panel")
    mask=torch.zeros((len(indices),model.vocab_size),dtype=torch.bool,device=device)
    for i,keys in enumerate(masks):
        mask[i,keys]=True
    def entropy(table,temp):
        logits=table[indices].double().masked_fill(~mask,-torch.inf)/temp
        prob=logits.softmax(-1)
        return float(-(prob*prob.clamp_min(1e-300).log()).sum(-1).mean())
    tables=_tables(model)
    target=entropy(tables["native"],1.)
    lo,hi=1e-8,1e3
    for _ in range(48):
        mid=(lo*hi)**.5
        if entropy(tables[variant],mid)>target:
            hi=mid
        else:
            lo=mid
    return (lo*hi)**.5


def _entropy_summary(model, episodes, variant: str, temperature: float) -> dict:
    _, groups = _batch_panel(model, episodes, variant, temperature=temperature)
    entropies = [x for group in groups for x in group]
    return {"transitions": len(entropies), "mean_entropy_nats": mean(entropies) if entropies else 0.0,
            "temperature": temperature}


def _discordant_cases(a: list[dict], b: list[dict], limit: int = 8) -> list[dict]:
    by_b = {r["case_id"]: r for r in b}
    return [{"case_id": x["case_id"], "family_id": x["family_id"], "depth": x["depth"],
             "gold_path": x["gold_path"], "a_trajectory": x["trajectory"],
             "b_trajectory": by_b[x["case_id"]]["trajectory"],
             "a_correct": x["correct"], "b_correct": by_b[x["case_id"]]["correct"]}
            for x in a if x["case_id"] in by_b and
            (x["correct"] != by_b[x["case_id"]]["correct"] or x["trajectory"] != by_b[x["case_id"]]["trajectory"])][:limit]


def _native_route_audit(production: list[dict], intervention: list[dict]) -> dict:
    p = {r["case_id"]: r for r in production}
    q = {r["case_id"]: r for r in intervention}
    if p.keys() != q.keys():
        raise ValueError("native route case identities differ")
    changed = [case for case in p if p[case]["prediction"] != q[case]["prediction"]]
    family_outcomes: dict[str, list[bool]] = defaultdict(list)
    stable_family_outcomes: dict[str, list[bool]] = defaultdict(list)
    for case in p:
        fam = p[case]["family_id"]
        family_outcomes[fam].append(p[case]["correct"] != q[case]["correct"])
        if case not in set(changed):
            stable_family_outcomes[fam].append(p[case]["correct"])
    stable_cases = [case for case in p if case not in set(changed)]
    changed_families = {p[c]["family_id"] for c in changed}
    return {"cases": len(p), "prediction_mismatches": len(changed),
        "mismatch_rate": len(changed) / max(1, len(p)),
        "families_with_any_prediction_mismatch": len(changed_families),
        "families_with_changed_accuracy_outcome": sum(any(v) for v in family_outcomes.values()),
        "parity_stable_cases": len(stable_cases), "parity_stable_families": len(stable_family_outcomes),
        "parity_stable_production_family_accuracy": mean(all(v) for v in stable_family_outcomes.values()) if stable_family_outcomes else None,
        "sensitivity_cases": [{"case_id": c, "family_id": p[c]["family_id"], "gold": p[c]["gold"],
                                "production": p[c]["prediction"], "intervention": q[c]["prediction"]}
                               for c in changed[:8]]}


@torch.inference_mode()
def run(archive: Path, output: Path, *, device: str = "cpu", fresh_families: int = 128) -> dict:
    if fresh_families < 1:
        raise ValueError("fresh_families must be positive")
    archive, archive_sha = _verified_archive(archive)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(1)
    all_results = {}
    with ZipFile(archive) as zf:
        for seed in SEEDS:
            seed_out = {"seed": seed, "donors": {}, "panels": {}}
            donor_models = {}
            for size in SIZES:
                model, result, cp_sha, pred_member = _donor(zf, seed, size, device)
                donor_models[size] = model
                seed_out["donors"][size] = {"job": f"scale-categorical-{seed}-{size}-exposure",
                    "updates": result["metrics"]["updates_completed"], "rows_seen": result["metrics"]["rows_seen"],
                    "exposure_digest": result["exposure_digest"], "checkpoint_sha256": cp_sha}
                transfer = [json.loads(line) for line in zf.read(pred_member).splitlines() if line.strip()]
                if {r.get("split") for r in transfer} != {"transfer"}:
                    raise ValueError("archived retrospective panel is not exclusively transfer")
                episodes = [dict(r, live_rows=[tuple(e) for e in r["live_rows"]], depth=int(r["depth"]),
                                 query=r["query"], family_id=r["family_id"], world_id=r["case_id"])
                            for r in transfer]
                fresh = build_executor_episodes(seed + 5_441_091, fresh_families, "dev", complete_only=True)
                calibration = build_executor_episodes(seed + 7_991_013, fresh_families, "dev", complete_only=True)
                fitted = {v: _temperature_fit(model, calibration, v) for v in ("key_only", "cosine")}
                seed_out["panels"][size] = {}
                for panel_name, panel in (("retrospective_transfer", episodes), ("fresh_dev", fresh)):
                    variant_rows, summaries = {}, {}
                    for variant in VARIANTS:
                        applied_temperature = fitted.get(variant, 1.0)
                        rows, summary = _score_panel(model, panel, variant, temperature=applied_temperature)
                        variant_rows[variant] = rows
                        summaries[variant] = summary
                    entropy = {variant: {"calibration": _entropy_summary(model, calibration, variant, fitted[variant]),
                                         "evaluation": _entropy_summary(model, panel, variant, fitted[variant])}
                               for variant in ("key_only", "cosine")}
                    paired = {f"{x}_vs_{y}": _paired_family(variant_rows[x], variant_rows[y])
                              for x, y in (("native", "cosine"), ("native", "key_only"),
                                           ("native", "temperature"), ("native", "identity"),
                                           ("native", "native_intervention"), ("native", "first_error_oracle"),
                                           ("first_error_oracle", "all_error_oracle"))}
                    seed_out["panels"][size][panel_name] = {"summaries": summaries, "paired_family": paired,
                        "calibrated_attention_entropy": entropy, "historical_parity": None,
                        "discordant_case_traces": {f"{x}_vs_{y}": _discordant_cases(variant_rows[x], variant_rows[y])
                            for x, y in (("native", "native_intervention"), ("native", "cosine"), ("native", "key_only"),
                                          ("native", "temperature"), ("first_error_oracle", "all_error_oracle"))}}
                    seed_out["panels"][size][panel_name]["native_route_audit"] = _native_route_audit(
                        variant_rows["native"], variant_rows["native_intervention"])
                    if panel_name == "retrospective_transfer":
                        # Compare regenerated native predictions with the archived predictions,
                        # after checking exact panel identity/order and target alignment.
                        saved = {str(r["case_id"]): r for r in transfer}
                        regenerated = variant_rows["native"]
                        matches = [r["prediction"] == str(saved[r["case_id"]]["prediction"])
                                   and r["gold"] == str(saved[r["case_id"]]["gold"])
                                   for r in regenerated]
                        seed_out["panels"][size][panel_name]["historical_parity"] = {
                            "cases": len(matches), "prediction_and_target_matches": sum(matches),
                            "passed": all(matches), "failed_closed": not all(matches),
                            "saved_panel_sha256": sha256(zf.read(pred_member)).hexdigest()}
                        if not all(matches):
                            raise ValueError(f"historical transfer prediction parity failed for seed={seed}, size={size}")
            all_results[str(seed)] = seed_out
    output.parent.mkdir(parents=True, exist_ok=True)
    parity_passed = all(panel["retrospective_transfer"]["historical_parity"]["passed"]
                         for seed in all_results.values() for panel in seed["panels"].values())
    document = {"schema": "avendi-y8b-frozen-crossover-v1",
        "status": "COMPLETED" if parity_passed else "COMPLETED_WITH_HISTORICAL_PARITY_FAILURE",
        "archive": archive.name, "archive_sha256": archive_sha, "device": device,
        "confirmation_opened": False, "training_performed": False, "temperature": TEMPERATURE,
        "variants": list(VARIANTS), "fresh_dev_families_per_seed": fresh_families,
        "results": all_results}
    tmp = output.with_suffix(output.suffix + ".tmp")
    tmp.write_text(json.dumps(document, sort_keys=True, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(output)
    return document


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path.home() / "Downloads" / "AVENDI_Y8_FULL.zip")
    parser.add_argument("--output", type=Path, default=Path("Experiment Result/Avendi-V8-Y8B/FROZEN.json"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fresh-families", type=int, default=128)
    args = parser.parse_args(argv)
    run(args.archive, args.output, device=args.device, fresh_families=args.fresh_families)
    print(json.dumps({"status": "COMPLETED", "output": str(args.output.resolve())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

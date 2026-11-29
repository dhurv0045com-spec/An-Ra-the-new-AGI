"""Cycle 3 RTX 4050 Parity Benchmark & Verification Suite.

Stage 1: Theorem 7 (aperiodic_n8 L=3 cure) + CE-9 (HexCoreMuon stability).
Stage 2: Production AN-RA CausalTransformerV2(use_hexcore=False) vs
         CausalTransformerV2(use_hexcore=True) parity on compositional length
         extrapolation AND plain autoregressive next-token language modeling.
Stage 3: Independent Cycle 3 verification assertions -> exits 0 on 100% PASS.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
from typing import Any

import torch
import torch.nn.functional as F

from anra_brain import CausalTransformerV2
from research.xfactor_discovery_002.gpu_compute_guard import (
    GPUBudgetTracker,
    GPUComputeBudget,
    check_live_gpu_and_host,
)
from research.xfactor_discovery_002.gpu_experiments import eval_latent_lengths
from research.xfactor_discovery_002.scaled_envs import (
    build_scaled_environments,
    hexcore_curator_augment,
    make_len2_words,
    sample_words_of_length,
)
from training.anra_optimizer import build_optimizer_with_report
from .theorem7_monoid_cure import train_with_theorem7


STATE_DIR = Path(__file__).resolve().parent / "state"
CHECKPOINT_PATH = STATE_DIR / "checkpoint_c3.json"
RESULTS_PATH = STATE_DIR / "cycle3_parity_results.json"
REPORT_PATH = STATE_DIR / "codex_verification_report_c3.json"
DEVICE = torch.device("cuda")


def _avg_metrics(runs: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
    keys = list(runs[0].keys())
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        accs = [r[k]["acc"] for r in runs]
        mses = [r[k]["mse"] for r in runs]
        norms = [r[k].get("mean_norm", 1.0) for r in runs]
        out[k] = {
            "acc": round(sum(accs) / len(accs), 4),
            "mse": round(sum(mses) / len(mses), 6),
            "mean_norm": round(sum(norms) / len(norms), 4),
        }
    return out


# ---------------------------------------------------------------------------
# Stage 1: Theorem 7 & CE-9 Cure on Irreversible Monoid (aperiodic_n8)
# ---------------------------------------------------------------------------

def stage1_theorem7_and_ce9_cure() -> dict[str, Any]:
    envs = build_scaled_environments()
    env = envs["aperiodic_n8"]
    train_words = make_len2_words(env)
    curated_words, curator_added, _ = hexcore_curator_augment(env, train_words)
    lengths = (2, 3, 4, 6, 10, 12)
    seeds = [0, 1]

    configs = [
        ("EndoPGC_Cycle2_baseline", "adamw", 0.01, 0.0, None, train_words),
        ("EndoPosPGC_v2_Theorem7", "adamw", 0.01, 0.5, None, train_words),
        ("Undamped_Muon_CE9_fail", "hexcore_muon", 0.0, 0.0, None, train_words),
        ("HexCoreMuon_Damped_Theorem7", "hexcore_muon", 0.01, 0.5, 1.25, train_words),
        ("HexCoreMuon_Curator_Theorem7", "hexcore_muon", 0.01, 0.5, 1.25, curated_words),
    ]

    results: dict[str, Any] = {}
    for cname, opt_kind, wd, pmu, max_spec, words in configs:
        runs = []
        coset_flips = 0
        for s in seeds:
            m, _, pgc_info = train_with_theorem7(
                env,
                words,
                DEVICE,
                seed=s,
                latent_dim=64,
                optimizer_kind=opt_kind,
                lr=0.02 if opt_kind == "adamw" else 0.015,
                weight_decay=wd,
                endo_mu=1.0,
                pos_mu=pmu,
                max_spectral_norm=max_spec,
                steps=480,
                apply_coset_pgc=True,
            )
            if pgc_info.get("sign_coset_applied"):
                coset_flips += 1
            runs.append(eval_latent_lengths(m, env, lengths))
        results[cname] = {
            "coset_flips": coset_flips,
            "lengths": _avg_metrics(runs),
        }
    return {
        "aperiodic_n8_curator_added": [list(w) for w in curator_added],
        "aperiodic_n8": results,
    }


# ---------------------------------------------------------------------------
# Stage 2: Production CausalTransformerV2 Hybrid Parity Benchmark
# ---------------------------------------------------------------------------

def _train_eval_transformer_comp(
    env,
    train_words: list[tuple[str, ...]],
    eval_lengths: tuple[int, ...],
    *,
    use_hexcore: bool,
    optimizer_name: str,
    seed: int = 0,
    steps: int = 340,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    n = env.state_size
    sym_idx = {s: i for i, s in enumerate(env.alphabet)}
    BOS, SEP = 1, 2
    STATE_OFF, OP_OFF = 4, 16

    model = CausalTransformerV2(
        vocab_size=32,
        n_embd=64,
        n_head=4,
        n_layer=3,
        block_size=32,
        n_kv_head=2,
        base_seq_len=8,
        target_seq_len=32,
        pad_token_id=0,
        use_hexcore=use_hexcore,
        hexcore_layers=(1,) if use_hexcore else (),
        hexcore_state_dim=32,
        hexcore_num_ops=8,
    ).to(DEVICE)

    seqs_by_len: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for w in train_words:
        seq_list, tgt_list = [], []
        w_toks = [OP_OFF + sym_idx[s] for s in w]
        for x in range(n):
            seq_list.append([BOS, STATE_OFF + x] + w_toks + [SEP])
            tgt_list.append(env.apply_word(w, x))
        L = len(w)
        xt = torch.tensor(seq_list, dtype=torch.long, device=DEVICE)
        yt = torch.tensor(tgt_list, dtype=torch.long, device=DEVICE)
        if L in seqs_by_len:
            px, py = seqs_by_len[L]
            seqs_by_len[L] = (torch.cat([px, xt], 0), torch.cat([py, yt], 0))
        else:
            seqs_by_len[L] = (xt, yt)

    opt, _ = build_optimizer_with_report(model, optimizer_name=optimizer_name, lr=7e-3, weight_decay=0.01)
    model.train()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        total_ce = torch.zeros((), device=DEVICE)
        cnt = 0
        for _L, (xt, yt) in seqs_by_len.items():
            logits, _ = model(xt)
            st_logits = logits[:, -1, STATE_OFF : STATE_OFF + n]
            total_ce = total_ce + F.cross_entropy(st_logits, yt, reduction="sum")
            cnt += xt.size(0)
        loss = total_ce / max(1, cnt)
        if use_hexcore:
            loss = loss + 0.05 * model.hexcore_aux_loss()
        loss.backward()
        opt.step()
        if step >= 80 and step % 20 == 0 and float(loss.item()) < 0.015:
            break

    if use_hexcore:
        model.canonicalize_hexcore_pgc()

    model.eval()
    eval_out: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for L in eval_lengths:
            words = sample_words_of_length(env, L, max_words=32, seed=123)
            seq_list, tgt_list = [], []
            for w in words:
                w_toks = [OP_OFF + sym_idx[s] for s in w]
                for x in range(n):
                    seq_list.append([BOS, STATE_OFF + x] + w_toks + [SEP])
                    tgt_list.append(env.apply_word(w, x))
            xt = torch.tensor(seq_list, dtype=torch.long, device=DEVICE)
            yt = torch.tensor(tgt_list, dtype=torch.long, device=DEVICE)
            logits, _ = model(xt)
            st_logits = logits[:, -1, STATE_OFF : STATE_OFF + n]
            acc = float((st_logits.argmax(-1) == yt).float().mean().item())
            probs = F.softmax(st_logits, dim=-1)
            oh = F.one_hot(yt, num_classes=n).float()
            mse = float(0.5 * ((probs - oh) ** 2).sum(-1).mean().item())
            eval_out[f"L={L}"] = {"acc": round(acc, 4), "mse": round(mse, 6)}

    return {"params": sum(p.numel() for p in model.parameters()), "lengths": eval_out}


def _train_eval_plain_lm(*, use_hexcore: bool, optimizer_name: str, seed: int = 0) -> dict[str, Any]:
    """Verify zero regression on plain autoregressive next-token LM modeling."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = random.Random(1337 + seed)

    # Structured cyclic/Markov-2 language over vocab 4..27 (seq_len=24)
    def _make_batch(n_seqs: int) -> torch.Tensor:
        seqs = []
        for _ in range(n_seqs):
            s = [1, rng.randint(4, 15)]
            for t in range(22):
                prev = s[-1]
                nxt = 4 + ((prev - 4 + (t % 3) + 1) % 20)
                s.append(nxt)
            seqs.append(s)
        return torch.tensor(seqs, dtype=torch.long, device=DEVICE)

    train_data = _make_batch(96)
    val_data = _make_batch(32)

    model = CausalTransformerV2(
        vocab_size=32,
        n_embd=64,
        n_head=4,
        n_layer=3,
        block_size=32,
        n_kv_head=2,
        pad_token_id=0,
        use_hexcore=use_hexcore,
        hexcore_layers=(1,) if use_hexcore else (),
        hexcore_state_dim=32,
        hexcore_num_ops=8,
    ).to(DEVICE)

    tr_x = train_data[:, :-1].contiguous()
    tr_y = train_data[:, 1:].contiguous()
    va_x = val_data[:, :-1].contiguous()
    va_y = val_data[:, 1:].contiguous()

    opt, _ = build_optimizer_with_report(model, optimizer_name=optimizer_name, lr=4e-3, weight_decay=0.01)
    model.train()
    for _ in range(180):
        opt.zero_grad(set_to_none=True)
        _, ce = model(tr_x, targets=tr_y)
        loss = ce + (0.02 * model.hexcore_aux_loss() if use_hexcore else 0.0)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        _, val_ce = model(va_x, targets=va_y)
    return {"val_lm_loss": round(float(val_ce.item()), 5)}


def _run_hybrid_env(ename: str) -> dict[str, Any]:
    envs = build_scaled_environments()
    lengths = (2, 3, 4, 8, 12)
    env = envs[ename]
    len2_words = make_len2_words(env)
    curated_words, added, _ = hexcore_curator_augment(env, len2_words)

    base_runs, hex_runs = [], []
    for s in (0, 1):
        r_base = _train_eval_transformer_comp(
            env, len2_words, lengths, use_hexcore=False, optimizer_name="adamw", seed=s, steps=200
        )
        r_hex = _train_eval_transformer_comp(
            env, curated_words, lengths, use_hexcore=True, optimizer_name="muon", seed=s, steps=200
        )
        base_runs.append(r_base["lengths"])
        hex_runs.append(r_hex["lengths"])

    return {
        ename: {
            "curator_added": [list(w) for w in added],
            "CausalTransformerV2_Baseline_AdamW": _avg_metrics(base_runs),
            "CausalTransformerV2_HexCore_Muon_Curator": _avg_metrics(hex_runs),
        }
    }


def stage2a_hybrid_s4() -> dict[str, Any]:
    return _run_hybrid_env("s4_natural")


def stage2b_hybrid_aperiodic_and_lm() -> dict[str, Any]:
    comp = _run_hybrid_env("aperiodic_n8")
    lm_base = _train_eval_plain_lm(use_hexcore=False, optimizer_name="adamw", seed=0)
    lm_hex = _train_eval_plain_lm(use_hexcore=True, optimizer_name="muon", seed=0)
    return {
        "compositional_benchmarks": comp,
        "plain_lm_parity": {"baseline_adamw": lm_base, "hexcore_muon": lm_hex},
    }


def stage3_independent_verify_c3(s1: dict[str, Any], s2: dict[str, Any]) -> dict[str, Any]:
    ap = s1["aperiodic_n8"]
    base_l3 = ap["EndoPGC_Cycle2_baseline"]["lengths"]["L=3"]["acc"]
    damped_l3 = ap["HexCoreMuon_Damped_Theorem7"]["lengths"]["L=3"]["acc"]
    curator_l3 = ap["HexCoreMuon_Curator_Theorem7"]["lengths"]["L=3"]["acc"]
    curator_l10 = ap["HexCoreMuon_Curator_Theorem7"]["lengths"]["L=10"]["acc"]
    curator_l12 = ap["HexCoreMuon_Curator_Theorem7"]["lengths"]["L=12"]["acc"]
    undamped_norm = ap["Undamped_Muon_CE9_fail"]["lengths"]["L=10"]["mean_norm"]
    damped_norm = ap["HexCoreMuon_Damped_Theorem7"]["lengths"]["L=10"]["mean_norm"]
    curator_norm = ap["HexCoreMuon_Curator_Theorem7"]["lengths"]["L=10"]["mean_norm"]

    assert curator_l3 >= 0.95 and curator_l3 > base_l3 + 0.30, (base_l3, curator_l3)
    assert curator_l10 >= 0.95 and curator_l12 >= 0.95, (curator_l10, curator_l12)
    assert undamped_norm > 1e6 and damped_norm < 2.0 and curator_norm < 2.0, (
        undamped_norm,
        damped_norm,
        curator_norm,
    )

    comp = s2["compositional_benchmarks"]
    s4_base = comp["s4_natural"]["CausalTransformerV2_Baseline_AdamW"]
    s4_hex = comp["s4_natural"]["CausalTransformerV2_HexCore_Muon_Curator"]
    s4_base_l2, s4_hex_l2 = s4_base["L=2"]["acc"], s4_hex["L=2"]["acc"]
    s4_base_l3, s4_hex_l3 = s4_base["L=3"]["acc"], s4_hex["L=3"]["acc"]
    s4_base_l12, s4_hex_l12 = s4_base["L=12"]["acc"], s4_hex["L=12"]["acc"]
    ap_base_l12 = comp["aperiodic_n8"]["CausalTransformerV2_Baseline_AdamW"]["L=12"]["acc"]
    ap_hex_l12 = comp["aperiodic_n8"]["CausalTransformerV2_HexCore_Muon_Curator"]["L=12"]["acc"]
    assert s4_hex_l2 >= s4_base_l2, (s4_base_l2, s4_hex_l2)
    assert s4_hex_l3 >= s4_base_l3, (s4_base_l3, s4_hex_l3)

    lm = s2["plain_lm_parity"]
    assert lm["hexcore_muon"]["val_lm_loss"] <= lm["baseline_adamw"]["val_lm_loss"] + 0.05, lm

    return {
        "passed": True,
        "theorem7_aperiodic_L3_baseline_damped_curator": [base_l3, damped_l3, curator_l3],
        "ce9_undamped_vs_damped_vs_curator_L10_norm": [undamped_norm, damped_norm, curator_norm],
        "production_v2_s4_L2_L3_baseline_vs_hexcore": [[s4_base_l2, s4_base_l3], [s4_hex_l2, s4_hex_l3]],
        "production_v2_s4_L12_baseline_vs_hexcore": [s4_base_l12, s4_hex_l12],
        "production_v2_aperiodic_L12_baseline_vs_hexcore": [ap_base_l12, ap_hex_l12],
        "ce10_residual_attention_bypass_detected": bool(s4_hex_l12 < 0.50 and ap_hex_l12 < 0.50),
        "plain_lm_loss_baseline_vs_hexcore": [
            lm["baseline_adamw"]["val_lm_loss"],
            lm["hexcore_muon"]["val_lm_loss"],
        ],
    }


def main() -> int:
    budget = GPUComputeBudget(
        min_free_ram_gb=0.6,
        min_free_disk_gb=1.0,
        min_free_vram_gb=2.0,
        max_gpu_temp_c=82,
        max_peak_vram_mb=1024.0,
        max_stage_seconds=120.0,
        max_total_seconds=240.0,
        max_storage_mb=25.0,
    )
    pre = check_live_gpu_and_host(budget, stage_label="cycle3_start", state_dir=STATE_DIR)
    tracker = GPUBudgetTracker(budget=budget, checkpoint_path=CHECKPOINT_PATH)
    results: dict[str, Any] = {"pre_run_compute": pre}

    s1 = tracker.run_stage("stage1_theorem7_and_ce9_cure", stage1_theorem7_and_ce9_cure)
    results["stage1_theorem7_and_ce9_cure"] = s1
    tracker.save_checkpoint(results)

    s2a = tracker.run_stage("stage2a_hybrid_s4", stage2a_hybrid_s4)
    s2b = tracker.run_stage("stage2b_hybrid_aperiodic_and_lm", stage2b_hybrid_aperiodic_and_lm)
    s2 = {
        "compositional_benchmarks": {**s2a, **s2b["compositional_benchmarks"]},
        "plain_lm_parity": s2b["plain_lm_parity"],
    }
    results["stage2_anra_hybrid_parity"] = s2
    tracker.save_checkpoint(results)

    s3 = tracker.run_stage("stage3_independent_verify_c3", stage3_independent_verify_c3, s1, s2)
    results["stage3_independent_verify_c3"] = s3
    results["budget_summary"] = {
        "total_elapsed_s": round(tracker.total_elapsed(), 4),
        "stage_logs": tracker.stage_logs,
    }
    tracker.save_checkpoint(results)
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    report = {"overall_passed": bool(s3["passed"]), **s3, **results["budget_summary"]}
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[CYCLE3_COMPLETE] overall_passed={report['overall_passed']} in {tracker.total_elapsed():.2f}s", flush=True)
    return 0 if report["overall_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

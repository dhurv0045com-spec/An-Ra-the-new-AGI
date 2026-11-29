"""Cycle 2 RTX 4050 GPU Experiment Suite (AN-RA X-Factor 002 — Revised with Theorem 6).

Runs 5 bounded GPU experiments under live compute/VRAM/thermal guards:
  Exp 1: 4-step causal ladder (LatentOpNet vs NaivePGC vs EndoOnly vs EndoPGC, L=2 -> L=20)
  Exp 2: Direct AN-RA CausalTransformerV2 vs LatentOpNet vs HexCore-EndoPGC
  Exp 3: Optimizer coupling (AdamW vs Newton-Schulz Muon +/- EndoPGC)
  Exp 4: Data axis (HEXCORE-Curator minimal algebraic augmentation)
  Exp 5: Adversarial stress tests (CE-7 centralizer, CE-8 noise, CE-9 Muon reversal)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from anra_brain import CausalTransformerV2
from research.xfactor_discovery_001.environments import TransformationSystem
from .gpu_compute_guard import GPUBudgetTracker, GPUComputeBudget, check_live_gpu_and_host
from .hexcore_pgc import (
    HexCoreOperatorLayer,
    LatentOpNet,
    NewtonSchulzMuon,
    canonicalize_pgc,
    dual_conservation_loss,
    endomorphic_closure_loss,
    subspace_leakage_norm,
)
from .scaled_envs import (
    build_scaled_environments,
    hexcore_curator_augment,
    make_len2_words,
    sample_words_of_length,
    words_to_tensor_obs,
)


STATE_DIR = Path(__file__).resolve().parent / "state"
CHECKPOINT_PATH = STATE_DIR / "checkpoint_c2.json"
RESULTS_PATH = STATE_DIR / "cycle2_results.json"
DEVICE = torch.device("cuda")


def train_latent_model(
    env: TransformationSystem,
    train_words: list[tuple[str, ...]],
    *,
    seed: int = 0,
    latent_dim: int = 64,
    optimizer_name: str = "adamw",
    lr: float = 0.02,
    weight_decay: float = 0.01,
    dual_cons_mu: float = 0.0,
    endo_mu: float = 0.0,
    steps: int = 600,
    target_noise: float = 0.0,
) -> tuple[LatentOpNet, dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]], float]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = LatentOpNet(
        state_size=env.state_size,
        alphabet_size=len(env.alphabet),
        latent_dim=latent_dim,
        fixed_ed=False,
    ).to(DEVICE)

    obs_by_len = words_to_tensor_obs(env, train_words, DEVICE)

    noisy_obs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for L, (xs, ws, ys) in obs_by_len.items():
        tgt = F.one_hot(ys, num_classes=env.state_size).float()
        if target_noise > 0.0:
            tgt = tgt + torch.randn_like(tgt) * target_noise
        noisy_obs[L] = (xs, ws, ys, tgt)

    if optimizer_name == "adamw":
        opt: torch.optim.Optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
    elif optimizer_name == "muon":
        opt = NewtonSchulzMuon(
            model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay
        )
    else:
        raise ValueError(f"Unknown optimizer_name={optimizer_name!r}")

    final_loss = 0.0
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=DEVICE)
        total_n = 0
        for _L, (xs, ws, _ys, tgt) in noisy_obs.items():
            preds = model.forward_word_batch(xs, ws)
            total_loss = total_loss + 0.5 * ((preds - tgt) ** 2).sum()
            total_n += xs.size(0)
        mse_loss = total_loss / max(1, total_n)
        loss = mse_loss
        if endo_mu > 0.0:
            loss = loss + endo_mu * endomorphic_closure_loss(model)
        if dual_cons_mu > 0.0:
            loss = loss + dual_cons_mu * dual_conservation_loss(model)
        loss.backward()
        opt.step()
        final_loss = float(mse_loss.item())
        if step >= 320 and step % 40 == 0 and target_noise == 0.0 and float(loss.item()) < 1e-5:
            break

    return model, obs_by_len, final_loss


@torch.no_grad()
def eval_latent_lengths(
    model: LatentOpNet,
    env: TransformationSystem,
    lengths: tuple[int, ...],
    max_words: int = 36,
) -> dict[str, dict[str, float]]:
    model.eval()
    out: dict[str, dict[str, float]] = {}
    for L in lengths:
        words = sample_words_of_length(env, L, max_words=max_words, seed=123)
        obs = words_to_tensor_obs(env, words, DEVICE)
        mse, acc, norm = model.forward_obs_by_len(obs)
        out[f"L={L}"] = {
            "acc": round(acc, 4),
            "mse": round(float(mse.item()), 6),
            "mean_norm": round(norm, 4),
        }
    return out


def train_and_eval_anra_transformer(
    env: TransformationSystem,
    train_words: list[tuple[str, ...]],
    eval_lengths: tuple[int, ...],
    *,
    seed: int = 0,
    steps: int = 400,
    lr: float = 4e-3,
) -> dict[str, Any]:
    """Train tiny AN-RA CausalTransformerV2 on state-tracking sequences on RTX 4050."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    n = env.state_size
    sym_idx = {s: i for i, s in enumerate(env.alphabet)}
    BOS, SEP = 1, 2
    STATE_OFF = 4
    OP_OFF = 16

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
    ).to(DEVICE)

    seqs_by_len: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for w in train_words:
        seq_list = []
        tgt_list = []
        w_toks = [OP_OFF + sym_idx[s] for s in w]
        for x in range(n):
            y = env.apply_word(w, x)
            seq_list.append([BOS, STATE_OFF + x] + w_toks + [SEP])
            tgt_list.append(y)
        L = len(w)
        x_t = torch.tensor(seq_list, dtype=torch.long, device=DEVICE)
        y_t = torch.tensor(tgt_list, dtype=torch.long, device=DEVICE)
        if L in seqs_by_len:
            px, py = seqs_by_len[L]
            seqs_by_len[L] = (torch.cat([px, x_t], dim=0), torch.cat([py, y_t], dim=0))
        else:
            seqs_by_len[L] = (x_t, y_t)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=DEVICE)
        total_cnt = 0
        for _L, (x_t, y_t) in seqs_by_len.items():
            logits, _ = model(x_t)
            state_logits = logits[:, -1, STATE_OFF : STATE_OFF + n]
            total_loss = total_loss + F.cross_entropy(state_logits, y_t, reduction="sum")
            total_cnt += x_t.size(0)
        avg_loss = total_loss / max(1, total_cnt)
        avg_loss.backward()
        opt.step()
        if step >= 180 and step % 40 == 0 and float(avg_loss.item()) < 0.008:
            break

    model.eval()
    eval_out: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for L in eval_lengths:
            words = sample_words_of_length(env, L, max_words=36, seed=123)
            seq_list = []
            tgt_list = []
            for w in words:
                w_toks = [OP_OFF + sym_idx[s] for s in w]
                for x in range(n):
                    seq_list.append([BOS, STATE_OFF + x] + w_toks + [SEP])
                    tgt_list.append(env.apply_word(w, x))
            x_t = torch.tensor(seq_list, dtype=torch.long, device=DEVICE)
            y_t = torch.tensor(tgt_list, dtype=torch.long, device=DEVICE)
            logits, _ = model(x_t)
            state_logits = logits[:, -1, STATE_OFF : STATE_OFF + n]
            preds = state_logits.argmax(dim=-1)
            acc = float((preds == y_t).float().mean().item())
            probs = F.softmax(state_logits, dim=-1)
            tgt_oh = F.one_hot(y_t, num_classes=n).float()
            mse = float(0.5 * ((probs - tgt_oh) ** 2).sum(dim=-1).mean().item())
            eval_out[f"L={L}"] = {"acc": round(acc, 4), "mse": round(mse, 6)}

    return {"params": sum(p.numel() for p in model.parameters()), "lengths": eval_out}


def _avg_length_metrics(runs: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
    keys = list(runs[0].keys())
    agg: dict[str, dict[str, float]] = {}
    for k in keys:
        accs = [r[k]["acc"] for r in runs]
        mses = [r[k]["mse"] for r in runs]
        norms = [r[k].get("mean_norm", 1.0) for r in runs]
        agg[k] = {
            "acc": round(sum(accs) / len(accs), 4),
            "mse": round(sum(mses) / len(mses), 6),
            "mean_norm": round(sum(norms) / len(norms), 4),
        }
    return agg


# ---------------------------------------------------------------------------
# Experiment 1: 4-Step Causal Ladder (Theorem 6 + Theorem 5 = EndoPGC)
# ---------------------------------------------------------------------------

def exp1_pgc_length_extrapolation() -> dict[str, Any]:
    envs = build_scaled_environments()
    lengths = (2, 3, 4, 6, 8, 12, 16, 20)
    seeds = [0, 1, 2]
    out: dict[str, Any] = {}

    for ename in ("s4_natural", "s5_natural"):
        env = envs[ename]
        train_words = make_len2_words(env)
        raw_runs, naive_pgc_runs, endo_only_runs, endo_pgc_runs = [], [], [], []
        leak_raw, leak_endo = [], []
        hh_triggers = 0
        kappa_endo_samples = []

        for s in seeds:
            m_raw, obs, _ = train_latent_model(
                env, train_words, seed=s, latent_dim=64, optimizer_name="adamw", weight_decay=0.01, endo_mu=0.0, steps=600
            )
            leak_raw.append(subspace_leakage_norm(m_raw))
            raw_runs.append(eval_latent_lengths(m_raw, env, lengths))
            canonicalize_pgc(m_raw, obs)
            naive_pgc_runs.append(eval_latent_lengths(m_raw, env, lengths))

            m_endo, obs_e, _ = train_latent_model(
                env, train_words, seed=s, latent_dim=64, optimizer_name="adamw", weight_decay=0.01, endo_mu=1.0, steps=650
            )
            leak_endo.append(subspace_leakage_norm(m_endo))
            endo_only_runs.append(eval_latent_lengths(m_endo, env, lengths))
            pgc_info = canonicalize_pgc(m_endo, obs_e)
            if pgc_info.get("householder_applied"):
                hh_triggers += 1
            kappa_endo_samples.append(pgc_info.get("kappas"))
            endo_pgc_runs.append(eval_latent_lengths(m_endo, env, lengths))

        out[ename] = {
            "seeds": len(seeds),
            "raw_mean_DE_err": round(sum(t[0] for t in leak_raw) / len(leak_raw), 4),
            "raw_mean_subspace_leak": round(sum(t[1] for t in leak_raw) / len(leak_raw), 4),
            "endo_mean_DE_err": round(sum(t[0] for t in leak_endo) / len(leak_endo), 5),
            "endo_mean_subspace_leak": round(sum(t[1] for t in leak_endo) / len(leak_endo), 5),
            "endo_householder_triggers": hh_triggers,
            "endo_kappas_seed0": kappa_endo_samples[0],
            "LatentOpNet_AdamW": _avg_length_metrics(raw_runs),
            "Naive_PGC_no_Endo": _avg_length_metrics(naive_pgc_runs),
            "HexCore_EndoOnly_prePGC": _avg_length_metrics(endo_only_runs),
            "HexCore_EndoPGC": _avg_length_metrics(endo_pgc_runs),
        }

    env_s4 = envs["s4_natural"]
    layer = HexCoreOperatorLayer(state_size=4, num_ops=3, latent_dim=64).to(DEVICE)
    x_oh = F.one_hot(torch.arange(4, device=DEVICE), num_classes=4).float()
    op_p = F.one_hot(torch.tensor([[0, 1], [1, 2], [2, 0], [0, 0]], device=DEVICE), num_classes=3).float()
    y_out = layer(x_oh, op_p)
    e_loss = layer.endomorphic_loss()
    obs_s4 = words_to_tensor_obs(env_s4, make_len2_words(env_s4), DEVICE)
    layer_pgc = layer.canonicalize_pgc(obs_s4)
    out["anra_hexcore_layer_smoke"] = {
        "output_shape": list(y_out.shape),
        "endo_loss": round(float(e_loss.item()), 4),
        "pgc_applied": layer_pgc["applied"],
    }
    return out


# ---------------------------------------------------------------------------
# Experiment 2: Direct AN-RA CausalTransformerV2 Head-to-Head
# ---------------------------------------------------------------------------

def _run_anra_benchmark_subset(env_names: tuple[str, ...]) -> dict[str, Any]:
    envs = build_scaled_environments()
    lengths = (2, 3, 4, 6, 8, 12)
    seeds = [0, 1]
    out: dict[str, Any] = {}

    for ename in env_names:
        env = envs[ename]
        len2_words = make_len2_words(env)
        aug_words, added, _ = hexcore_curator_augment(env, len2_words)

        tf_len2_runs, tf_aug_runs = [], []
        raw_runs, endo_pgc_runs = [], []
        tf_params = 0

        for s in seeds:
            tf1 = train_and_eval_anra_transformer(env, len2_words, lengths, seed=s, steps=320, lr=6e-3)
            tf_params = tf1["params"]
            tf_len2_runs.append(tf1["lengths"])

            if s == 0:
                tf2 = train_and_eval_anra_transformer(env, aug_words, lengths, seed=s, steps=320, lr=6e-3)
                tf_aug_runs.append(tf2["lengths"])

            m_raw, _, _ = train_latent_model(
                env, len2_words, seed=s, latent_dim=64, weight_decay=0.01, endo_mu=0.0, steps=450
            )
            raw_runs.append(eval_latent_lengths(m_raw, env, lengths))

            m_ep, obs_ep, _ = train_latent_model(
                env, len2_words, seed=s, latent_dim=64, weight_decay=0.01, endo_mu=1.0, steps=500
            )
            canonicalize_pgc(m_ep, obs_ep)
            endo_pgc_runs.append(eval_latent_lengths(m_ep, env, lengths))

        out[ename] = {
            "transformer_params": tf_params,
            "curator_added_words": [list(w) for w in added],
            "CausalTransformerV2_len2": _avg_length_metrics(tf_len2_runs),
            "CausalTransformerV2_curator": _avg_length_metrics(tf_aug_runs),
            "LatentOpNet_AdamW": _avg_length_metrics(raw_runs),
            "HexCore_EndoPGC": _avg_length_metrics(endo_pgc_runs),
        }
    return out


def exp2a_tf_s4() -> dict[str, Any]:
    return _run_anra_benchmark_subset(("s4_natural",))


def exp2b_tf_s5() -> dict[str, Any]:
    return _run_anra_benchmark_subset(("s5_natural",))


def exp2c_tf_aperiodic() -> dict[str, Any]:
    return _run_anra_benchmark_subset(("aperiodic_n8",))


# ---------------------------------------------------------------------------
# Experiment 3: Optimizer Coupling (AdamW vs Newton-Schulz Muon +/- EndoPGC)
# ---------------------------------------------------------------------------

def exp3_optimizer_coupling() -> dict[str, Any]:
    envs = build_scaled_environments()
    lengths = (2, 3, 6, 10)
    seeds = [0, 1]
    configs = [
        ("AdamW_wd0", "adamw", 0.02, 0.0, 0.0, False),
        ("AdamW_wd0.01", "adamw", 0.02, 0.01, 0.0, False),
        ("AdamW_EndoPGC", "adamw", 0.02, 0.01, 1.0, True),
        ("Muon_wd0", "muon", 0.015, 0.0, 0.0, False),
        ("Muon_EndoPGC", "muon", 0.015, 0.0, 1.0, True),
    ]
    out: dict[str, Any] = {}

    for ename, sab in (("s5_natural", False), ("aperiodic_n8", False), ("mixed_n8", True)):
        env = envs[ename]
        train_words = make_len2_words(env, sabotage=sab)
        env_res: dict[str, Any] = {}

        for cname, opt_name, lr, wd, emu, use_pgc in configs:
            runs = []
            min_sv_a = []
            for s in seeds:
                m, obs, _ = train_latent_model(
                    env,
                    train_words,
                    seed=s,
                    latent_dim=64,
                    optimizer_name=opt_name,
                    lr=lr,
                    weight_decay=wd,
                    endo_mu=emu,
                    steps=500,
                )
                if use_pgc:
                    canonicalize_pgc(m, obs)
                runs.append(eval_latent_lengths(m, env, lengths))
                with torch.no_grad():
                    eff0 = m.D @ m.M[0] @ m.E
                    sv0 = torch.linalg.svdvals(eff0)
                    min_sv_a.append(float(sv0[-1].item()))
            env_res[cname] = {
                "lengths": _avg_length_metrics(runs),
                "mean_eff_op0_min_sv": round(sum(min_sv_a) / len(min_sv_a), 5),
            }
        out[ename] = env_res
    return out


# ---------------------------------------------------------------------------
# Experiment 4: Data Axis (HEXCORE-Curator Minimal Augmentation)
# ---------------------------------------------------------------------------

def exp4_curator_data_axis() -> dict[str, Any]:
    envs = build_scaled_environments()
    lengths = (2, 3, 4, 8, 12)
    seeds = [0, 1]
    out: dict[str, Any] = {}

    for ename, sab in (("c4_cycle", False), ("s4_natural", False), ("mixed_n8", True)):
        env = envs[ename]
        base_words = make_len2_words(env, sabotage=sab)
        aug_words, added, c_diag = hexcore_curator_augment(env, base_words)

        base_raw, base_ep, aug_raw, aug_ep = [], [], [], []
        for s in seeds:
            m0, _, _ = train_latent_model(env, base_words, seed=s, latent_dim=64, weight_decay=0.01, endo_mu=0.0, steps=550)
            base_raw.append(eval_latent_lengths(m0, env, lengths))
            m0e, obs0e, _ = train_latent_model(env, base_words, seed=s, latent_dim=64, weight_decay=0.01, endo_mu=1.0, steps=600)
            canonicalize_pgc(m0e, obs0e)
            base_ep.append(eval_latent_lengths(m0e, env, lengths))

            m1, _, _ = train_latent_model(env, aug_words, seed=s, latent_dim=64, weight_decay=0.01, endo_mu=0.0, steps=550)
            aug_raw.append(eval_latent_lengths(m1, env, lengths))
            m1e, obs1e, _ = train_latent_model(env, aug_words, seed=s, latent_dim=64, weight_decay=0.01, endo_mu=1.0, steps=600)
            canonicalize_pgc(m1e, obs1e)
            aug_ep.append(eval_latent_lengths(m1e, env, lengths))

        out[ename] = {
            "base_word_count": len(base_words),
            "curator_added": [list(w) for w in added],
            "curator_diag": c_diag,
            "base_LatentOpNet": _avg_length_metrics(base_raw),
            "base_HexCore_EndoPGC": _avg_length_metrics(base_ep),
            "curator_LatentOpNet": _avg_length_metrics(aug_raw),
            "curator_HexCore_EndoPGC": _avg_length_metrics(aug_ep),
        }
    return out


# ---------------------------------------------------------------------------
# Experiment 5: Adversarial Stress Tests (CE-7, CE-8, CE-9)
# ---------------------------------------------------------------------------

def exp5_adversarial_stress_tests(exp3_results: dict[str, Any]) -> dict[str, Any]:
    envs = build_scaled_environments()

    # CE-7: EndoPGC alone still cannot resolve c4_cycle centralizer without Curator
    c4 = envs["c4_cycle"]
    c4_len2 = make_len2_words(c4)
    c4_aug, c4_added, _ = hexcore_curator_augment(c4, c4_len2)
    c4_ep_len3, c4_cur_len12 = [], []
    for s in range(4):
        m0, obs0, _ = train_latent_model(c4, c4_len2, seed=s, latent_dim=64, weight_decay=0.01, endo_mu=1.0, steps=600)
        canonicalize_pgc(m0, obs0)
        c4_ep_len3.append(eval_latent_lengths(m0, c4, (3,))["L=3"]["acc"])

        m1, obs1, _ = train_latent_model(c4, c4_aug, seed=s, latent_dim=64, weight_decay=0.01, endo_mu=1.0, steps=600)
        canonicalize_pgc(m1, obs1)
        c4_cur_len12.append(eval_latent_lengths(m1, c4, (12,))["L=12"]["acc"])

    ce7 = {
        "id": "CE-7",
        "title": "EndoPGC Centralizer Invariance Boundary (Requires Curator)",
        "c4_endopgc_len3_per_seed": c4_ep_len3,
        "c4_endopgc_len3_mean": round(sum(c4_ep_len3) / len(c4_ep_len3), 4),
        "c4_curator_added": [list(w) for w in c4_added],
        "c4_curator_endopgc_len12_per_seed": c4_cur_len12,
        "c4_curator_endopgc_len12_mean": round(sum(c4_cur_len12) / len(c4_cur_len12), 4),
    }

    # CE-8: Target Noise Breakdown Sweep on s4_natural (d=64, L=2 -> 16)
    s4 = envs["s4_natural"]
    s4_len2 = make_len2_words(s4)
    noise_sweep = []
    for sigma in (0.0, 0.02, 0.05, 0.10):
        ep_l16, epd_l16 = [], []
        for s in (0, 1):
            m_p, obs_p, _ = train_latent_model(
                s4, s4_len2, seed=s, latent_dim=64, weight_decay=0.01, endo_mu=1.0, steps=500, target_noise=sigma
            )
            canonicalize_pgc(m_p, obs_p)
            ep_l16.append(eval_latent_lengths(m_p, s4, (2, 16)))

            m_d, obs_d, _ = train_latent_model(
                s4, s4_len2, seed=s, latent_dim=64, weight_decay=0.01, endo_mu=1.0, dual_cons_mu=0.1, steps=500, target_noise=sigma
            )
            canonicalize_pgc(m_d, obs_d)
            epd_l16.append(eval_latent_lengths(m_d, s4, (2, 16)))
        noise_sweep.append(
            {
                "sigma": sigma,
                "EndoPGC": _avg_length_metrics(ep_l16),
                "EndoDualCons_PGC": _avg_length_metrics(epd_l16),
            }
        )

    ce8 = {
        "id": "CE-8",
        "title": "Overparameterized (d=64) Noise Amplification Sweep (L=16)",
        "sweep": noise_sweep,
    }

    ce9 = {
        "id": "CE-9",
        "title": "Newton-Schulz Muon vs AdamW Reversible/Irreversible Comparison (L=10)",
        "s5_AdamW_EndoPGC_L10": exp3_results["s5_natural"]["AdamW_EndoPGC"]["lengths"]["L=10"],
        "s5_Muon_EndoPGC_L10": exp3_results["s5_natural"]["Muon_EndoPGC"]["lengths"]["L=10"],
        "aperiodic_AdamW_EndoPGC_L10": exp3_results["aperiodic_n8"]["AdamW_EndoPGC"]["lengths"]["L=10"],
        "aperiodic_Muon_EndoPGC_L10": exp3_results["aperiodic_n8"]["Muon_EndoPGC"]["lengths"]["L=10"],
        "mixed_AdamW_EndoPGC_L10": exp3_results["mixed_n8"]["AdamW_EndoPGC"]["lengths"]["L=10"],
        "mixed_Muon_EndoPGC_L10": exp3_results["mixed_n8"]["Muon_EndoPGC"]["lengths"]["L=10"],
    }

    return {"CE-7": ce7, "CE-8": ce8, "CE-9": ce9}


def main() -> None:
    budget = GPUComputeBudget(
        min_free_ram_gb=1.0,
        min_free_disk_gb=1.0,
        min_free_vram_gb=2.0,
        max_gpu_temp_c=82,
        max_peak_vram_mb=1024.0,
        max_stage_seconds=90.0,
        max_total_seconds=300.0,
        max_storage_mb=25.0,
    )
    pre = check_live_gpu_and_host(budget, stage_label="cycle2_start", state_dir=STATE_DIR)
    tracker = GPUBudgetTracker(budget=budget, checkpoint_path=CHECKPOINT_PATH)

    results: dict[str, Any] = {"pre_run_compute": pre}

    e1 = tracker.run_stage("exp1_pgc_length_extrapolation", exp1_pgc_length_extrapolation)
    results["exp1_pgc_length_extrapolation"] = e1
    tracker.save_checkpoint(results)

    e2a = tracker.run_stage("exp2a_tf_s4", exp2a_tf_s4)
    e2b = tracker.run_stage("exp2b_tf_s5", exp2b_tf_s5)
    e2c = tracker.run_stage("exp2c_tf_aperiodic", exp2c_tf_aperiodic)
    results["exp2_anra_transformer_benchmark"] = {**e2a, **e2b, **e2c}
    tracker.save_checkpoint(results)

    e3 = tracker.run_stage("exp3_optimizer_coupling", exp3_optimizer_coupling)
    results["exp3_optimizer_coupling"] = e3
    tracker.save_checkpoint(results)

    e4 = tracker.run_stage("exp4_curator_data_axis", exp4_curator_data_axis)
    results["exp4_curator_data_axis"] = e4
    tracker.save_checkpoint(results)

    e5 = tracker.run_stage("exp5_adversarial_stress_tests", exp5_adversarial_stress_tests, e3)
    results["exp5_adversarial_stress_tests"] = e5

    results["budget_summary"] = {
        "total_elapsed_s": round(tracker.total_elapsed(), 4),
        "stage_logs": tracker.stage_logs,
    }
    tracker.save_checkpoint(results)
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[CYCLE2_COMPLETE] Saved results to {RESULTS_PATH} in {tracker.total_elapsed():.2f}s", flush=True)


if __name__ == "__main__":
    main()

# BALAH / JANUS NOVA — Architecture Reference & Model Card

**Updated:** 2027-01-02 | **Branch:** `BALAH`

## 1. Active Models & Lineage Status

| Model | Module | Pilot Params | `S20` Spec Params | Trained `S20`? | Status |
| --- | --- | ---: | ---: | :---: | --- |
| **`JanusNovaTwoModel` (`Nova 2`)** | `janus_nova_two/nova2_model.py` | `732,809` | `~20.2M` | Historical ref (`BALAH_JANUS_NOVA12_RESUME.zip`) | **Primary raw-byte baseline** (`11.1%` CF on untouched `DIA-102` `LOCKED_TEST` with `E_pairwise_cf_ranking`) |
| **`JanusNovaThree` (`v2.1`)** | `janus_nova_three/nova3_model.py` | `866,073` | `20,948,523` | **No** (construction verified only) | Hardened baseline (`prefix_diff=0.0`, `pad_diff=0.0`, `ALG07=5.118`, `Stage0 10/10`) |
| **`JanusNovaThreeV3` (`v3`)** | `janus_nova_three/nova3_v3.py` | `911,389` | `22,413,495` | **No** (construction verified only) | Experimental `+CausalEntityStateBinder` (`+2.2pp` `LOCKED_TEST` CF over `v2`, behind `nova2_pairwise_cf`) |
| **`EffectBoundEntityReader` (`EBER`)** | `janus_nova_three/dia104_entities.py` | `< 0.2M` | N/A | N/A | Standalone raw-byte entity discovery prototype (`+51%` rel. CF from `L_change + L_inv`) |
| **`LevelB2SharpBindingV2`** | `janus_nova_three/dia104_entities.py` | `< 0.1M` | N/A | N/A | Supplied-boundary reference (`4/5` seeds `76.8–83.9%`, `json 81.2–90.6%`) |
| **`CausalBeliefWorldModel`** | `janus_nova_three/world_model_v2.py` | `< 0.1M` | N/A | N/A | Standalone `JanusWorldV2` belief-state dynamics & EIG planner |

## 2. Learned vs Supplied Structure

- **Raw-byte LMs (`Nova 1/2/3 v2.1/3 v3`):** *Supplied:* UTF-8 tokenization (`0..255`), RoPE attention, DeltaNet recurrence / `CausalEntityStateBinder` algebraic structure, candidate-ranking objective. *Learned:* all token embeddings, attention/memory/binding projections, dynamics predictors, halting gate, epistemic head.
- **`LevelB2SharpBindingV2`:** *Supplied:* parsed record boundaries `(key, val, time)` and multi-hop transition equation. *Learned:* multi-scale span encoder, cosine threshold, temperature, emission/terminal heads.
- **`CausalBeliefWorldModel`:** *Supplied:* 14-D structured observation vector, discrete action IDs, aleatoric noise mask (`dim 12`). *Learned:* `H=4` action-conditioned transition/reward hypotheses and feasibility classifier.

## 3. External Checkpoints (Kept Outside Git)

Under `C:\Users\ankit\Downloads\An-Ra-the-new-AGI-1\JanusNova3-Work\`:
- `nova3_pilot_best.pt` — `JanusNovaThree v0` (`DIA-95`, retired benchmark)
- `nova3_v1_pilot_best.pt` — `JanusNovaThree v1` (`DIA-98`, retired benchmark)
- `nova3_v2_pilot_best.pt` — `JanusNovaThree v2` (`DIA-99`, `866,073` params)
- **`nova3_v3_pilot_best.pt`** — `JanusNovaThreeV3` (`DIA-104`, `911,389` params, `sha256: 120a36a6b1f17b409c293ee35a2563177bf2011fd7d7360192ae309bfd1b9e17`, selected strictly on `VALIDATION`)
- **`causal_belief_wm_v2.pt`** — `CausalBeliefWorldModel` (`DIA-105`, `n_hyp=4`, `d_latent=64`)

## 4. Reproduction Commands

```powershell
# Inspect trained Nova3 v2.1 checkpoint (FP32 or FP16)
python -B tools/nova3_inspector.py --ckpt "C:\Users\ankit\Downloads\An-Ra-the-new-AGI-1\JanusNova3-Work\nova3_v2_pilot_best.pt" --prompt "TASK:causal_do_abstain`nFACTS:confounder=blocked; do_budget=2; do_X_diff_Y=0.85`nQUERY:Causal effect X->Y?`nCANDIDATES:A | B | ABSTAIN`nOUTPUT:" --candidates "A,B,ABSTAIN"

# Run standalone closed-loop JanusWorldV2 belief-WM demo (authentic telemetry only)
python -B tools/janus_demo.py --family unseen_combo_v2 --seed 105999
python -B tools/janus_demo.py --family unseen_combo_v2 --seed 105999 --impossible

# Rebuild hardened offline Kaggle 2xT4 notebook (`nova3-resume-v2`)
python -B tools/build_nova3_notebook.py --source-commit <COMMIT_SHA>
```

## 5. Known Limitations

- **NOT AGI.** All current trained `Nova 3` artifacts are compact pilot models (`< 1M` params) on synthetic/structured environments.
- Raw-byte relational binding on strictly disjoint `DIA-102` `LOCKED_TEST` remains weak (`11.1%` CF max) despite `2.64×` supervision gains.
- No unified single end-to-end checkpoint combines raw-byte parsing, memory, causal discovery, and closed-loop planning yet.

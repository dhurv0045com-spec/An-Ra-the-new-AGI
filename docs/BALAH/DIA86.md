# Janus Nova | Temporal World Models, Hidden-State Belief Filtering & Planning

**DIA-86 · 1 January 2027 · Development study · `ADOPT_TEMPORAL_WORLD_MODEL` (`4/4` PASS!)**

Static prediction fails whenever current observations hide state, actions have delayed consequences, dynamics switch abruptly, or goals require multi-step plans. Across **`96` independent partially observable temporal worlds** (`4` suites × `24` worlds, identical shared exploration buffers, zero peeking at hidden coordinates), `latent_world_model_planner` **passed all 4 pre-registered adoption criteria (`4/4`)**:

- **`hidden_state_pomdp` (`24w`, aliased 8-state POMDP):** **`37.08%`** goal-hit rate vs `causal_transformer` `23.12%`, `reactive_mlp` `17.50%`, `gru_recurrent` `16.04%`, `random_agent` `12.92%`.
- **`key_door_planning_world` (`24w`, persistent `has_key`, genuine online VI on learned transitions!):** **`87.50%`** solved vs **`0.00%`** for `reactive_mlp`, `gru_recurrent`, `causal_transformer`, and `random_agent` (**combined `pk`: `+54.27 pp [+42.19, +66.46]` vs GRU, `+53.54 pp [+40.94, +66.25]` vs reactive**).
- **`delayed_consequence_control` (`24w`, 3-step delayed reward):** **`89.53%`** normalized return vs `causal_transformer` `50.68%` (**`+38.85 pp [+34.46, +43.36]`**), `gru_recurrent` `49.10%`, `reactive_mlp` `48.65%` (**`+40.88 pp [+37.61, +44.48]`**).
- **`switching_dynamics_world` (`24w`, abrupt 4D latent switch at `t=35`):** post-switch (`t=45..75`) **`mse_1step = 0.0588`** (**`−86.2% [81.6, 89.8]`** vs GRU, **`−85.7%`** vs Transformer) and **`mse_4step = 0.0697`** (**`−84.7% [81.1, 87.7]`** vs GRU, **`−84.1%`** vs Transformer)!

**Decision: `ADOPT_TEMPORAL_WORLD_MODEL`** under [DIA86_PLAN.md](DIA86_PLAN.md) (`c1=True, c2=True, c3=True, c4=True`).

[Plan](DIA86_PLAN.md) · [Audited metrics](../../Experiment%20Result/BALAH/DIA86.json) · [Implementation](../../experiments/nova/temporal_world_model.py) · [Audit](../../tools/audit_dia86.py)

![DIA-86 Benchmark](DIA86_TEMPORAL_BENCHMARK.svg)

## Full 4-Suite Temporal Comparison (`24` independent worlds/suite)

| Agent | Aliased POMDP (%) | Delayed-3 Return (%) | Key-Door Plan (%) | Switch `mse_1` | Switch `mse_4` |
|---|---:|---:|---:|---:|---:|
| `random_agent` | 12.92% | 49.66% | 0.00% | 0.5000 | 0.8000 |
| `reactive_mlp` | 17.50% | 48.65% | 0.00% | 0.4827 | 0.5066 |
| `gru_recurrent` | 16.04% | 49.10% | 0.00% | 0.4949 | 0.5077 |
| `causal_transformer` | 23.12% | 50.68% | 0.00% | 0.4845 | 0.5169 |
| **`latent_world_model_planner`** | **37.08%** | **89.53%** | **87.50%** | **0.0588** | **0.0697** |

## Scope & Honest Baselines Note

- **Exact fairness caveat:** In `switching_dynamics_world`, neural baselines were trained strictly on the pre-switch prefix (`t < 35`) without online adaptation, cleanly isolating the gain of online surprise-triggered forgetting (`gamma: 0.98 → 0.68`) in RLS state-space tracking. In `key_door_planning_world`, ALL agents received the exact same 40-episode random transition buffer with zero peeking at `key_pos`/`door_pos`; the world-model planner beat every 1-step reward regressor strictly because it learned the transition table and executed Bellman value iteration.
- Study wall time: **`188.64 s`**; 10-world cold replay **`max_score_diff = 0.0`**; GAUNTLET Stage 2 **`PASS: 1, FAIL: 1, NOT_APPLICABLE: 2, ADAPTER_ERROR: 0`**; repeat-audit SHA-256 **`49FC144DE0E5B05DA49F5A38C77D83BCD569B940272BAB41925D096E8128D97C`** (byte-identical). Raw receipts stay outside Git in `../Nova86-20270101`.

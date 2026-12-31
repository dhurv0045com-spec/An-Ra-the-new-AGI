# DIA-86 Pre-Registered Plan: Temporal Intelligence, Hidden State & Predictive World Models

**Status:** Pre-registered before any DIA-86 evaluation worlds are generated (`2027-01-01`, `BALAH / Janus Nova`).  
**Unmodified prior modules:** `bma.py`, `hbma.py`, `hbma_v2.py`, `meta_hbma.py`, `continual_hbma.py`, `continual_hbma_v2.py`, `neuro_bma.py`, `calibrated_wide.py`, `neural_audit.py`, `active_falsifier.py`, `rep_discovery.py`, `compositional_lib.py`, `causal_scm.py`, `lifelong_memory.py`.

## Scientific Question

Static Boolean prediction cannot solve environments where the current observation omits hidden state, actions have delayed consequences, dynamics switch abruptly, or goals require multi-step planning.

**Can an explicit latent predictive world model + hidden-state belief filter + multi-step planner (discrete Dirichlet/belief POMDP planner + continuous surprise-forgetting RLS state-space model) outperform reactive MLPs, GRUs, and causal Transformers across partially observable temporal control, delayed rewards, switching dynamics, and multi-step key-door planning?**

## 4 Temporal Environments (`24` independent worlds each = `96` worlds, fresh disjoint seeds `986000000+`)

| Environment | Seed Base | Design |
|---|---|---|
| `hidden_state_pomdp` | `986000000` | `8` hidden states, `4` actions, aliased `4`-symbol obs (`2` hidden states per symbol!), `5%` slip, goal reward `+1`. `40` learn steps + `20` eval steps. |
| `delayed_consequence_control` | `986200000` | Action `a_t in {0, 1}` yields target-match reward **`3` steps later (`t+3`)** with finite energy (`0..5`). `40` steps normalized return. |
| `switching_dynamics_world` | `986400000` | Continuous 4D latent `z_{t+1} = tanh(A z_t + B a_t) + noise`, partial 2D obs `o_t = C z_t` (`80` steps). **Abrupt dynamics switch at `t = 35`!** Post-switch (`t = 45..75`) 1-step & 4-step rollout MSE. |
| `key_door_planning_world` | `986600000` | `8`-pos corridor with persistent `has_key`, locked goal door, `4` actions (`left, right, pickup, unlock`). Requires `4+` step plan within `20` steps! |

## 5 Matched Temporal Architectures

1. `random_agent`: Uniform random actions (floor).
2. `reactive_mlp`: Memoryless `o_t -> a_t / o_{t+1}` MLP trained online.
3. `gru_recurrent`: PyTorch GRU over history window `H = 16`.
4. `causal_transformer`: 2-layer causal Transformer over history window `H = 16`.
5. **`latent_world_model_planner` (Primary nominated candidate):**
   - Discrete (`pomdp`, `delayed`, `key_door`): Online Bayesian transition/reward model + hidden-state belief tracker (`(pos, has_key)` / delayed action queue / aliased state memory) + multi-step value-iteration / lookahead rollout planner (`H = 4..8`!).
   - Continuous (`switching_dynamics_world`): Online Recursive Least-Squares (RLS) linear-in-state-and-action world model over `[o_t, o_{t-1}, a_t]` with **epistemic surprise forgetting** (drops forgetting factor `gamma: 0.98 -> 0.68` whenever 1-step innovation error exceeds `3×` running median error!).

## Pre-Registered Adoption Criteria (`4/4` Required)

Verdict is **`ADOPT_TEMPORAL_WORLD_MODEL`** iff all 4 pass; otherwise **`HOLD`**.

1. **`c1_pomdp_and_planning_dominance`:** On `hidden_state_pomdp` + `key_door_planning_world` combined (`48w`), `latent_world_model_planner` beats `reactive_mlp` (`lower 95% CI > +20.0 pp`) AND beats `gru_recurrent` (`lower 95% CI > +5.0 pp`).
2. **`c2_delayed_consequence_return`:** On `delayed_consequence_control` (`24w`), beats `reactive_mlp` (`lower 95% CI > +15.0 pp`) AND beats `causal_transformer` (`lower 95% CI > +3.0 pp`).
3. **`c3_switching_dynamics_recovery`:** On `switching_dynamics_world` (`24w`), post-switch (`t = 45..75`) 1-step AND 4-step rollout MSE reduced by `>= 15.0%` (`lower 95% CI > 15%`) vs both `gru_recurrent` and `causal_transformer`.
4. **`c4_integrity_and_gauntlet`:** 9-world cold replay `< 1e-4`, GAUNTLET Stage 2 `0 ADAPTER_ERROR`, byte-identical `DIA86.json` SHA-256.

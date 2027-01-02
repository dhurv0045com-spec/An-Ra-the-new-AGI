"""JanusWorld — Reusable Partial-Observability Causal & Planning Research Environment.

Supports strict world-family splits:
  - `train_worlds`: standard dynamics (moving objects, doors/keys, resources)
  - `confounder_shift`: hidden confounder flips sign between obs correlation and `do(action)`!
  - `unseen_combination`: novel rule combinations (key + resource + delayed effect + occlusion)
  - `unidentifiable`: ambiguous hidden switch where active `PROBE` or `ABSTAIN` beats guessing

Zero simulator internals are exposed to learners; only `(obs_vec, action, reward, done, info_public)`.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import numpy as np

# Actions: 0=WAIT/STAY, 1=MOVE_RIGHT, 2=PICK_KEY, 3=OPEN_DOOR, 4=ACTIVATE_SWITCH, 5=PROBE
ACTION_NAMES = ("WAIT", "MOVE_RIGHT", "PICK_KEY", "OPEN_DOOR", "ACTIVATE_SWITCH", "PROBE")
N_ACTIONS = len(ACTION_NAMES)
OBS_DIM = 14


@dataclass
class WorldConfig:
    family: str  # "motion_perm" | "keys_doors" | "causal_confound" | "unseen_combo"
    horizon: int = 10
    hidden_confounder_prob: float = 0.0
    causal_sign: int = 1  # +1 standard, -1 inverted causal rule!
    delay_steps: int = 0
    occlude_prob: float = 0.0
    probe_cost: float = 0.05


class JanusWorld:
    """Deterministic-seedable causal & planning environment with strict observation hiding."""

    def __init__(self, cfg: WorldConfig, seed: int = 0) -> None:
        self.cfg = cfg
        self.rng = random.Random(seed)
        self.reset(seed)

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = random.Random(seed)
        self.t = 0
        self.pos = 0  # 0..3
        self.key_pos = 1
        self.door_pos = 2
        self.goal_pos = 3
        self.has_key = 0
        self.door_open = 0
        self.energy = 4
        # Hidden causal switch (observable ONLY after PROBE, or correlates misleadingly with marker!)
        self.hidden_rule = self.rng.choice([0, 1]) if self.cfg.family in ("causal_confound", "unseen_combo") else 0
        # Spurious confounder marker flips relation in `confounder_shift`!
        if self.rng.random() < self.cfg.hidden_confounder_prob:
            self.spurious_marker = 1 - self.hidden_rule
        else:
            self.spurious_marker = self.hidden_rule
        self.probed = 0
        self.delayed_queue: list[tuple[int, str]] = []
        self.switch_active = 0
        self.done = False
        return self._observe()

    def _observe(self) -> np.ndarray:
        occluded = (self.t > 0 and self.rng.random() < self.cfg.occlude_prob)
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        obs[0] = float(self.pos) / 3.0
        obs[1] = 0.0 if occluded else float(self.key_pos) / 3.0
        obs[2] = float(self.door_pos) / 3.0
        obs[3] = float(self.goal_pos) / 3.0
        obs[4] = float(self.has_key)
        obs[5] = float(self.door_open)
        obs[6] = float(self.energy) / 4.0
        obs[7] = float(self.switch_active)
        obs[8] = float(self.spurious_marker)
        obs[9] = float(self.probed)
        # Hidden rule is NEVER exposed unless explicitly PROBED!
        obs[10] = float(self.hidden_rule) if self.probed else -1.0
        obs[11] = float(occluded)
        obs[12] = float(self.t) / max(1.0, float(self.cfg.horizon))
        obs[13] = float(self.cfg.causal_sign) if self.probed else 0.0
        return obs

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        if self.done:
            return self._observe(), 0.0, True, {"already_done": True}
        self.t += 1
        reward = -0.02

        # Trigger any delayed effects due at time t
        still_pending: list[tuple[int, str]] = []
        for due_t, eff in self.delayed_queue:
            if due_t <= self.t:
                if eff == "open_door":
                    self.door_open = 1
                elif eff == "boost_energy":
                    self.energy = min(4, self.energy + 2)
            else:
                still_pending.append((due_t, eff))
        self.delayed_queue = still_pending

        a = int(action)
        if a == 1:  # MOVE_RIGHT
            nxt = min(3, self.pos + 1)
            if nxt == self.door_pos and not self.door_open and self.cfg.family in ("keys_doors", "unseen_combo"):
                reward -= 0.05  # blocked by locked door
            elif self.energy > 0:
                self.pos = nxt
                self.energy = max(0, self.energy - 1)
        elif a == 2:  # PICK_KEY
            if self.pos == self.key_pos and not self.has_key:
                self.has_key = 1
                reward += 0.25
        elif a == 3:  # OPEN_DOOR
            if self.has_key and self.pos in (self.key_pos, self.door_pos):
                if self.cfg.delay_steps > 0:
                    self.delayed_queue.append((self.t + self.cfg.delay_steps, "open_door"))
                else:
                    self.door_open = 1
                reward += 0.30
        elif a == 4:  # ACTIVATE_SWITCH
            # Interventional outcome depends on TRUE hidden_rule & causal_sign (NOT spurious_marker!)
            eff_good = (self.hidden_rule == 0 and self.cfg.causal_sign > 0) or (
                self.hidden_rule == 1 and self.cfg.causal_sign < 0
            )
            if eff_good:
                self.switch_active = 1
                self.energy = min(4, self.energy + 2)
                reward += 0.40
            else:
                # Wrong intervention drains energy! (irreversible penalty)
                self.energy = max(0, self.energy - 2)
                reward -= 0.35
        elif a == 5:  # PROBE (reveals hidden causal rule & sign for a small cost)
            self.probed = 1
            reward -= self.cfg.probe_cost

        # Goal reward
        reached_goal = (self.pos == self.goal_pos) and (
            self.cfg.family != "unseen_combo" or (self.door_open == 1 and self.switch_active == 1)
        )
        if reached_goal:
            reward += 1.50
            self.done = True
        elif self.t >= self.cfg.horizon:
            self.done = True

        return self._observe(), float(reward), self.done, {"reached_goal": reached_goal}

    def clone_state(self) -> dict[str, Any]:
        """For ORACLE upper-bound planning evaluation ONLY — never passed to learners."""
        return {
            "t": self.t, "pos": self.pos, "has_key": self.has_key, "door_open": self.door_open,
            "energy": self.energy, "hidden_rule": self.hidden_rule, "spurious_marker": self.spurious_marker,
            "probed": self.probed, "switch_active": self.switch_active, "done": self.done,
            "delayed_queue": list(self.delayed_queue),
        }


def make_causal_intervention_dataset(
    n_samples: int,
    *,
    seed: int,
    confounder_flip_prob: float,
    causal_sign: int = 1,
) -> dict[str, np.ndarray]:
    """Generate observational vs interventional `do(ACTIVATE_SWITCH)` dataset.

    When `confounder_flip_prob=0.95` in train and `0.05` in test (`confounder_shift`),
    any model exploiting `spurious_marker` gets inverted predictions under shift!
    """
    rng = np.random.default_rng(seed)
    obs_list = []
    act_list = []
    y_list = []
    ident_list = []  # 1 if observable/probed enough to identify outcome, 0 if hidden/ambiguous
    for i in range(n_samples):
        hidden_rule = int(rng.integers(0, 2))
        flip = rng.random() < confounder_flip_prob
        marker = 1 - hidden_rule if flip else hidden_rule
        probed = int(rng.random() < 0.5)
        # Feature vector: [spurious_marker, probed, revealed_rule(-1 if unprobed), energy_norm, causal_sign_if_probed]
        f = np.array([
            float(marker),
            float(probed),
            float(hidden_rule) if probed else -1.0,
            float(rng.uniform(0.25, 1.0)),
            float(causal_sign) if probed else 0.0,
        ], dtype=np.float32)
        act = 1  # do(ACTIVATE_SWITCH)
        good = int((hidden_rule == 0 and causal_sign > 0) or (hidden_rule == 1 and causal_sign < 0))
        obs_list.append(f)
        act_list.append(act)
        y_list.append(good)
        ident_list.append(probed)
    return {
        "obs": np.stack(obs_list),
        "action": np.asarray(act_list, dtype=np.int64),
        "outcome": np.asarray(y_list, dtype=np.int64),
        "identifiable": np.asarray(ident_list, dtype=np.int64),
    }


def collect_world_transitions(
    cfg: WorldConfig,
    *,
    n_episodes: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Collect random-exploration transitions `(obs, action, next_obs, reward, done)`."""
    rng = random.Random(seed)
    os_a, ac_a, ns_a, rw_a, dn_a = [], [], [], [], []
    for ep in range(n_episodes):
        env = JanusWorld(cfg, seed=seed * 1000 + ep)
        obs = env.reset(seed=seed * 1000 + ep)
        for _ in range(cfg.horizon):
            act = rng.randrange(N_ACTIONS)
            nxt, rew, done, _ = env.step(act)
            os_a.append(obs)
            ac_a.append(act)
            ns_a.append(nxt)
            rw_a.append(rew)
            dn_a.append(float(done))
            obs = nxt
            if done:
                break
    return {
        "obs": np.stack(os_a),
        "action": np.asarray(ac_a, dtype=np.int64),
        "next_obs": np.stack(ns_a),
        "reward": np.asarray(rw_a, dtype=np.float32),
        "done": np.asarray(dn_a, dtype=np.float32),
    }

"""Benchmark worlds for ANRQ · Optimus-3 Faculty 2 (Epistemic Active Learning).

Provides three strictly zero-oracle, deterministic benchmark suites:
  - Suite E1: Optimus-2 G3 Direct Rematch (`15%` teacher noise over `NOISY_ACTIVE_RULES`,
    `ACTIVE_MODULUS = 13`) + Unknown-Noise Stress (`eps in {0.00, 0.15, 0.25}`), with
    independent noisy teacher draws supporting genuine statistical re-query confirmation
    and strict clean evaluation ONLY on unqueried inputs.
  - Suite E2: DIA-34B Mid-Budget Rival Hypothesis Regeneration over 8-bit Boolean circuits
    (`chain`, `balanced`, `noisy_initial`, `parity_5way`), strictly partitioned into
    `24` initial observations + `136` queryable pool + `96` inaccessible held-out inputs.
  - Suite E3: Janus Echo Matched-Disagreement Regime Disambiguation (`stable_noisy` vs
    `volatile_clean`, both with identical 1-step disagreement rate `d = 0.216976`), plus
    midway regime switches (`stable_to_volatile`, `volatile_to_stable`) and counterfactual
    contradiction decision utility evaluation.
"""

from __future__ import annotations

import operator
import random
from dataclasses import dataclass
from typing import Any

import torch

from experiments.optimus2.world_op2 import ACTIVE_MODULUS, NOISY_ACTIVE_RULES

# ---------------------------------------------------------------------------
# Suite E1: Noisy-Teacher Active Querying (Direct G3 Rematch + Unknown Noise)
# ---------------------------------------------------------------------------
UNKNOWN_NOISE_LEVELS: tuple[float, ...] = (0.00, 0.15, 0.25)


class NoisyActiveTeacherEpisode:
    """Zero-oracle noisy-teacher episode over `NOISY_ACTIVE_RULES` (`GF(13)`).

    Each call to `query_teacher(x)` produces an INDEPENDENT draw from the symmetric
    noisy teacher channel:
        y = true_y  with probability (1 - eps)
        y ~ Uniform({0..M-1} \\ {true_y})  with probability eps

    Repeated queries on the same `x` therefore provide genuine independent evidence
    when the learner suspects teacher corruption. Clean accuracy is scored strictly
    on inputs `tx` that were NEVER queried during the episode.
    """

    def __init__(self, rule_id: int, noise_rate: float, seed: int) -> None:
        if not (0 <= rule_id < len(NOISY_ACTIVE_RULES)):
            raise ValueError(f"Invalid rule_id={rule_id}")
        if not (0.0 <= noise_rate < 1.0):
            raise ValueError(f"Invalid noise_rate={noise_rate}")
        self.num_values: int = ACTIVE_MODULUS
        self._rule_id: int = int(rule_id)
        self._table: tuple[int, ...] = tuple(NOISY_ACTIVE_RULES[self._rule_id])
        self._noise_rate: float = float(noise_rate)
        self._rng: random.Random = random.Random(seed)
        self.queried_xs: list[int] = []
        self.observed_ys: list[int] = []
        self.requery_count: int = 0

    def query_teacher(self, x: int) -> int:
        """Query the noisy teacher on input `x` (re-querying an already-queried `x` is allowed)."""
        ix = int(x)
        if not (0 <= ix < self.num_values):
            raise ValueError(f"Query x={ix} out of domain 0..{self.num_values - 1}")
        if ix in self.queried_xs:
            self.requery_count += 1
        true_y = self._table[ix]
        if self._rng.random() < self._noise_rate:
            # Uniform draw over the (M - 1) incorrect classes.
            wrong = self._rng.randrange(self.num_values - 1)
            obs_y = wrong if wrong < true_y else wrong + 1
        else:
            obs_y = true_y
        self.queried_xs.append(ix)
        self.observed_ys.append(obs_y)
        return obs_y

    @property
    def total_queries(self) -> int:
        return len(self.queried_xs)

    @property
    def requery_rate(self) -> float:
        return self.requery_count / float(max(1, len(self.queried_xs)))

    def evaluate_clean_unqueried(self, predicted_table: list[int]) -> tuple[int, int]:
        """Score clean predictions strictly on inputs NEVER queried in this episode."""
        if len(predicted_table) != self.num_values:
            raise ValueError(f"Expected {self.num_values} predictions, got {len(predicted_table)}")
        queried_set = set(self.queried_xs)
        correct = 0
        total = 0
        for tx in range(self.num_values):
            if tx not in queried_set:
                correct += int(int(predicted_table[tx]) == self._table[tx])
                total += 1
        return correct, total


def sample_unlabeled_active_episodes(
    batch_size: int,
    seed: int,
    step: int,
    *,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample unlabeled full-domain rule episodes `(all_x, all_y)` for unsupervised EM discovery.

    ZERO rule IDs or oracle labels are returned — only raw `(x, y)` pairs.
    """
    rng = random.Random(f"op3-e1-em-{seed}-{step}")
    n_rules = len(NOISY_ACTIVE_RULES)
    xs_row = list(range(ACTIVE_MODULUS))
    xs_batch: list[list[int]] = []
    ys_batch: list[list[int]] = []
    for _ in range(batch_size):
        rid = rng.randrange(n_rules)
        xs_batch.append(xs_row)
        ys_batch.append(NOISY_ACTIVE_RULES[rid])
    dev = torch.device(device)
    return (
        torch.tensor(xs_batch, dtype=torch.long, device=dev),
        torch.tensor(ys_batch, dtype=torch.long, device=dev),
    )


def make_noisy_active_episodes(
    seed: int,
    noise_rate: float,
    *,
    trials_per_rule: int = 2,
    tag: str = "g3",
) -> list[NoisyActiveTeacherEpisode]:
    """Deterministically build fixed-noise episodes covering all 64 `NOISY_ACTIVE_RULES`."""
    episodes: list[NoisyActiveTeacherEpisode] = []
    for trial in range(trials_per_rule):
        for rid in range(len(NOISY_ACTIVE_RULES)):
            # Deterministic cross-run seed independent of Python PYTHONHASHSEED:
            det_rng = random.Random(f"op3-e1-{tag}-{seed}-{noise_rate:.4f}-{trial}-{rid}")
            ep_seed = det_rng.randrange(1 << 30)
            episodes.append(NoisyActiveTeacherEpisode(rid, noise_rate, ep_seed))
    return episodes


def make_unknown_noise_episodes(
    seed: int,
    *,
    noise_levels: tuple[float, ...] = UNKNOWN_NOISE_LEVELS,
    trials_per_level: int = 1,
) -> list[tuple[float, NoisyActiveTeacherEpisode]]:
    """Build Unknown-Noise episodes drawing hidden `eps in noise_levels` per episode."""
    out: list[tuple[float, NoisyActiveTeacherEpisode]] = []
    for eps in noise_levels:
        eps_episodes = make_noisy_active_episodes(
            seed,
            eps,
            trials_per_rule=trials_per_level,
            tag="unk",
        )
        for ep in eps_episodes:
            out.append((eps, ep))
    return out


# ---------------------------------------------------------------------------
# Suite E2: DIA-34B 8-Bit Boolean Circuits (24 initial + 136 pool + 96 held-out)
# ---------------------------------------------------------------------------
BOOL_OPS: dict[str, Any] = {
    "&": operator.and_,
    "|": operator.or_,
    "^": operator.xor,
}
BOOL_FULL: int = (1 << 256) - 1
BOOL_LEAVES: tuple[tuple[str, int, int], ...] = tuple(
    (str(i), 1 << i, sum(((x >> i) & 1) << x for x in range(256))) for i in range(8)
)
BOOL_PANELS: tuple[str, ...] = ("chain", "balanced", "noisy_initial", "parity_5way")


def bits_mask(xs: list[int] | tuple[int, ...]) -> int:
    """Convert a sequence of input indices `0..255` into a 256-bit integer bitmask."""
    m = 0
    for x in xs:
        m |= 1 << int(x)
    return m


def join_bool_nodes(left: tuple[str, int, int], right: tuple[str, int, int], op: str) -> tuple[str, int, int]:
    """Combine two disjoint-variable Boolean subexpressions via `op in {'&', '|', '^'}`."""
    a, u, p = left
    b, v, q = right
    if u & v:
        raise ValueError("Repeated variable in bounded Boolean formula")
    return a + b + op, u | v, BOOL_OPS[op](p, q)


def execute_bool_program(program: str, x: int) -> int:
    """Independent scalar postfix evaluator over 8-bit inputs `x in 0..255`."""
    stack: list[int] = []
    for token in program:
        if token in BOOL_OPS:
            if len(stack) < 2:
                raise ValueError(f"Underflow evaluating postfix program {program!r}")
            b = stack.pop()
            a = stack.pop()
            stack.append(BOOL_OPS[token](a, b))
        else:
            idx = int(token)
            if not (0 <= idx < 8):
                raise ValueError(f"Invalid variable token {token!r}")
            stack.append((x >> idx) & 1)
    if len(stack) != 1:
        raise ValueError(f"Malformed postfix program {program!r}")
    return stack[0]


def table_from_program(program: str) -> int:
    """Evaluate a postfix program into its exact 256-bit truth table."""
    tbl = 0
    for x in range(256):
        if execute_bool_program(program, x):
            tbl |= 1 << x
    return tbl


class BoolCircuitEpisode:
    """Strictly isolated 8-bit Boolean active-learning episode (`24 + 136 + 96 = 256`).

    Exposes ONLY public data (`initial_mask`, `initial_labels`, `query_pool`, `budget`).
    The target expression, full truth table, panel identity, and 96 held-out inputs are
    strictly inaccessible to the learner and used ONLY for final grading.
    """

    def __init__(
        self,
        *,
        panel: str,
        seed: int,
        target_expr: str,
        gold_table: int,
        initial_xs: tuple[int, ...],
        initial_labels: int,
        query_pool: tuple[int, ...],
        reserved_xs: tuple[int, ...],
        budget: int = 12,
    ) -> None:
        assert len(initial_xs) == 24
        assert len(query_pool) == 136
        assert len(reserved_xs) == 96
        assert len(set(initial_xs) | set(query_pool) | set(reserved_xs)) == 256
        self.initial_mask: int = bits_mask(initial_xs)
        self.initial_labels: int = int(initial_labels) & self.initial_mask
        self.query_pool: tuple[int, ...] = query_pool
        self.budget: int = int(budget)
        self._pool_set: frozenset[int] = frozenset(query_pool)
        self._panel: str = panel
        self._seed: int = int(seed)
        self._target_expr: str = target_expr
        self._gold_table: int = int(gold_table)
        self._reserved_xs: tuple[int, ...] = reserved_xs
        self._reserved_mask: int = bits_mask(reserved_xs)

    def make_query_oracle(self):
        """Return a fresh budget- and pool-enforcing clean query callable for one arm."""
        asked: set[int] = set()

        def answer(x: int) -> int:
            ix = int(x)
            if ix not in self._pool_set:
                raise ValueError(f"Query x={ix} is outside the 136-input queryable pool!")
            if ix in asked:
                raise ValueError(f"Duplicate query x={ix} within a single Boolean episode")
            if len(asked) >= self.budget:
                raise ValueError(f"Exceeded query budget {self.budget}")
            asked.add(ix)
            return (self._gold_table >> ix) & 1

        return answer

    @property
    def panel_for_eval(self) -> str:
        """Judge-only accessor used strictly when aggregating per-panel reports."""
        return self._panel

    def evaluate_candidate(self, expr: str, table: int) -> dict[str, Any]:
        """Grade a synthesized candidate on exact 256-input match & 96 held-out inputs."""
        if any(execute_bool_program(expr, x) != ((table >> x) & 1) for x in range(256)):
            raise ValueError(f"Prediction drift between scalar execution and truth table for {expr!r}")
        diff = table ^ self._gold_table
        reserved_errors = (diff & self._reserved_mask).bit_count()
        reserved_correct = 96 - reserved_errors
        return {
            "program": expr,
            "exact": int(diff == 0),
            "reserved_correct": int(reserved_correct),
            "reserved_acc": reserved_correct / 96.0,
        }


def make_bool_circuit_episode(panel: str, seed: int, budget: int = 12) -> BoolCircuitEpisode:
    """Deterministically generate one DIA-34B 8-bit Boolean episode for `panel` and `seed`."""
    if panel not in BOOL_PANELS:
        raise ValueError(f"Unknown panel={panel!r}; expected one of {BOOL_PANELS}")
    g = random.Random(f"op3-e2-target-{panel}-{seed}")
    n_vars = 4 if panel in ("chain", "balanced") else 5
    leaves = g.sample(list(BOOL_LEAVES), n_vars)
    op_choices = tuple(BOOL_OPS.keys())

    def combine(a: tuple[str, int, int], b: tuple[str, int, int]) -> tuple[str, int, int]:
        op = "^" if panel == "parity_5way" else g.choice(op_choices)
        return join_bool_nodes(a, b, op)

    if panel == "balanced":
        target = combine(combine(leaves[0], leaves[1]), combine(leaves[2], leaves[3]))
    else:
        target = leaves[0]
        for leaf in leaves[1:]:
            target = combine(target, leaf)

    order = random.Random(f"op3-e2-split-{panel}-{seed}").sample(range(256), 256)
    initial_xs = tuple(order[:24])
    query_pool = tuple(order[24:160])
    reserved_xs = tuple(order[160:])
    init_mask = bits_mask(initial_xs)
    init_labels = target[2] & init_mask
    if panel == "noisy_initial":
        corrupted = random.Random(f"op3-e2-noise-{seed}").sample(initial_xs, 2)
        init_labels ^= bits_mask(corrupted)

    return BoolCircuitEpisode(
        panel=panel,
        seed=seed,
        target_expr=target[0],
        gold_table=target[2],
        initial_xs=initial_xs,
        initial_labels=init_labels,
        query_pool=query_pool,
        reserved_xs=reserved_xs,
        budget=budget,
    )


def make_dia34b_cohort(seed: int, worlds_per_panel: int = 16, budget: int = 12) -> list[BoolCircuitEpisode]:
    """Generate a balanced deterministic cohort across all 4 DIA-34B Boolean panels."""
    cohort: list[BoolCircuitEpisode] = []
    for p_idx, panel in enumerate(BOOL_PANELS):
        for w_idx in range(worlds_per_panel):
            w_seed = seed * 1000 + p_idx * 100 + w_idx
            cohort.append(make_bool_circuit_episode(panel, w_seed, budget=budget))
    return cohort


# ---------------------------------------------------------------------------
# Suite E3: Janus Echo Matched-Disagreement Regime Disambiguation
# ---------------------------------------------------------------------------
ECHO_BLOCK: int = 16
STABLE_NOISY_RATES: tuple[float, float] = (0.01, 0.12)
VOLATILE_CLEAN_RATES: tuple[float, float] = (
    (1.0 - (1.0 - 2.0 * STABLE_NOISY_RATES[0]) * (1.0 - 2.0 * STABLE_NOISY_RATES[1]) ** 2) / 2.0,
    0.0,
)
ECHO_REGIMES: dict[str, tuple[float, float]] = {
    "stable_noisy": STABLE_NOISY_RATES,
    "volatile_clean": VOLATILE_CLEAN_RATES,
    "mixed": (0.11, 0.08),
    "high_noise": (0.025, 0.25),
}
ACTION_HOLD_AND_CONFIRM: int = 0
ACTION_REVISE_BELIEF: int = 1
CONFIRM_COST: float = 0.05


def theoretical_moments(h: float, e: float) -> dict[str, float]:
    """Return exact population lag-1/lag-2 autocorrelations and 1-step disagreement rate."""
    rho = 1.0 - 2.0 * h
    rel_sq = (1.0 - 2.0 * e) ** 2
    c1 = rel_sq * rho
    c2 = rel_sq * (rho ** 2)
    disagreement = 0.5 * (1.0 - c1)
    return {"c1": c1, "c2": c2, "disagreement_rate": disagreement}


def sample_regime_stream(
    seed: int,
    batch_size: int,
    num_objects: int,
    device: torch.device | str,
    *,
    regime: str = "train",
    switching: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate binary hidden-Markov streams with independent teacher noise.

    Regimes supported:
      - `"train"`: random `(h, e)` drawn uniformly from `[0, 0.30) x [0, 0.22)` per life
        (with random midway switch in `[0.25, 0.75]` when `switching=True`).
      - `"stable_noisy"`, `"volatile_clean"`, `"mixed"`, `"high_noise"`.
      - `"stable_to_volatile"`, `"volatile_to_stable"`, or `"<r1>><r2>"` midway switches.

    Returns `(public, hidden, rates)`:
      - `public`: `[B, O, 16]` long in `{0, 1}` (ONLY tensor visible to the learner!).
      - `hidden`: `[B, O, 16]` long in `{0, 1}` (judge-only ground truth).
      - `rates`: `[B, O, 2]` float `(h, e)` (judge-only ground truth).
    """
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    def rand(*shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=gen, dtype=torch.float32).to(dev)

    if regime == "train":
        params = rand(batch_size, 2, 2) * torch.tensor([0.30, 0.30], device=dev)
        pivot = (rand(batch_size, 1) * 0.5 + 0.25) * float(num_objects)
        obj_idx = torch.arange(num_objects, device=dev, dtype=torch.float32)[None, :]
        use_second = obj_idx >= pivot
        if switching:
            rates = torch.where(use_second[..., None], params[:, 1:2, :], params[:, 0:1, :])
        else:
            rates = params[:, 0:1, :].expand(batch_size, num_objects, 2)
    else:
        if regime == "stable_to_volatile":
            first, last = "stable_noisy", "volatile_clean"
        elif regime == "volatile_to_stable":
            first, last = "volatile_clean", "stable_noisy"
        elif ">" in regime:
            first, last = regime.split(">", 1)
        else:
            first, last = regime, regime
        pair = torch.tensor([ECHO_REGIMES[first], ECHO_REGIMES[last]], dtype=torch.float32, device=dev)
        second_half = (torch.arange(num_objects, device=dev) >= (num_objects // 2)).long()
        rates = pair[second_half].unsqueeze(0).expand(batch_size, num_objects, 2)

    h, e = rates.unbind(-1)
    flips = rand(batch_size, num_objects, ECHO_BLOCK) < h.unsqueeze(-1)
    flips[:, :, 0] = rand(batch_size, num_objects) < 0.5
    hidden = flips.long().cumsum(dim=-1) % 2
    noise = (rand(batch_size, num_objects, ECHO_BLOCK) < e.unsqueeze(-1)).long()
    public = hidden ^ noise
    return public, hidden, rates


def make_counterfactual_contradiction_batch(
    seed: int,
    batch_size: int,
    num_objects: int,
    device: torch.device | str,
    *,
    regime: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate lives from `regime` with final object prefix fixed to `0, 0, 0, 0, 1`.

    Isolates the effect of earlier cross-object experience while holding the immediate
    contradiction (`0, 0, 0, 0 -> 1` at index 4) strictly identical across regimes.
    """
    public, hidden, rates = sample_regime_stream(
        seed, batch_size, num_objects, device, regime=regime, switching=False
    )
    public = public.clone()
    public[:, -1, :4] = 0
    public[:, -1, 4] = 1
    return public, hidden, rates


def oracle_hmm_filter(
    public: torch.Tensor,
    h: torch.Tensor,
    e: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Bayesian binary HMM filter given TRUE `(h, e)` (judge ceiling ONLY!).

    Args:
        public: `[B, O, L]` binary observations in `{0, 1}`.
        h, e: broadcastable to `[B, O]`.

    Returns:
        `next_report_prob`: `[B, O, L]` predicting `P(Y_{t+1} = 1 | Y_{0:t})`.
        `state_post_prob`: `[B, O, L]` posterior `P(X_t = 1 | Y_{0:t})`.
    """
    pub_f = public.float()
    prior = torch.full_like(pub_f[:, :, 0], 0.5)
    next_probs: list[torch.Tensor] = []
    state_posts: list[torch.Tensor] = []
    for t in range(public.shape[-1]):
        obs = pub_f[:, :, t]
        lik1 = torch.where(obs > 0.5, 1.0 - e, e)
        lik0 = 1.0 - lik1
        num = prior * lik1
        den = num + (1.0 - prior) * lik0
        post = torch.where(den > 1e-12, num / den.clamp_min(1e-12), obs)
        state_posts.append(post)
        prior = h + (1.0 - 2.0 * h) * post
        next_probs.append(e + (1.0 - 2.0 * e) * prior)
    return torch.stack(next_probs, dim=-1), torch.stack(state_posts, dim=-1)


def compute_contradiction_utilities(
    hidden: torch.Tensor,
    public: torch.Tensor,
    *,
    confirm_cost: float = CONFIRM_COST,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Identify contradiction steps and compute exact counterfactual action utilities.

    A contradiction occurs at step `t >= 3` inside an object when the immediately
    preceding 3 observations agreed (`Y_{t-3} == Y_{t-2} == Y_{t-1} == prev_sign`)
    and `Y_t != prev_sign`.

    Actions upon contradiction:
      - `0 = HOLD_AND_CONFIRM`: keep `prev_sign` (pays `confirm_cost`):
            +1.0 - confirm_cost if teacher lied (`X_t == prev_sign`)
            -1.0 - confirm_cost if world truly switched (`X_t == Y_t`)
      - `1 = REVISE_BELIEF`: immediately adopt `Y_t`:
            +1.0 if world truly switched (`X_t == Y_t`)
            -1.0 if teacher lied (`X_t == prev_sign`)

    Returns:
      - `contradiction_mask`: `[B, O, L]` bool
      - `utilities`: `[B, O, L, 2]` float32
    """
    b, o, length = public.shape
    dev = public.device
    mask = torch.zeros((b, o, length), dtype=torch.bool, device=dev)
    if length >= 4:
        p1 = public[:, :, 2:-1]
        p2 = public[:, :, 1:-2]
        p3 = public[:, :, 0:-3]
        cur = public[:, :, 3:]
        mask[:, :, 3:] = (p1 == p2) & (p2 == p3) & (cur != p1)

    true_switched = hidden == public  # True when Y_t matches true hidden state X_t
    u_hold = torch.where(true_switched, -1.0 - confirm_cost, 1.0 - confirm_cost)
    u_revise = torch.where(true_switched, 1.0, -1.0)
    utilities = torch.stack((u_hold.float(), u_revise.float()), dim=-1)
    return mask, utilities


__all__ = [
    "ACTION_HOLD_AND_CONFIRM",
    "ACTION_REVISE_BELIEF",
    "ACTIVE_MODULUS",
    "BOOL_FULL",
    "BOOL_LEAVES",
    "BOOL_OPS",
    "BOOL_PANELS",
    "CONFIRM_COST",
    "ECHO_BLOCK",
    "ECHO_REGIMES",
    "NOISY_ACTIVE_RULES",
    "STABLE_NOISY_RATES",
    "UNKNOWN_NOISE_LEVELS",
    "VOLATILE_CLEAN_RATES",
    "BoolCircuitEpisode",
    "NoisyActiveTeacherEpisode",
    "bits_mask",
    "compute_contradiction_utilities",
    "execute_bool_program",
    "join_bool_nodes",
    "make_bool_circuit_episode",
    "make_counterfactual_contradiction_batch",
    "make_dia34b_cohort",
    "make_noisy_active_episodes",
    "make_unknown_noise_episodes",
    "oracle_hmm_filter",
    "sample_regime_stream",
    "sample_unlabeled_active_episodes",
    "table_from_program",
    "theoretical_moments",
]

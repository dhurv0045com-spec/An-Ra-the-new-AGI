"""Deterministic public task fixtures and curricula for X7 evaluation.

Truth is stored separately from the public payload. Public cases are safe to
pass to a model; scorers consume the paired `gold` field independently.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Iterable, Mapping, Sequence

X7_TASK_SCHEMA = "elendril-x7-task-v1"
X7_MODES = (
    "frozen_icl",
    "persistent_state",
    "parameter_adaptation",
    "information_internalization",
    "cross_domain_transfer",
)

# Preserve the complete historical evaluation universe (12 X families + 10 C families).
from experiments.x6.tasks import X6_22_FAMILIES as X7_22_FAMILIES
from experiments.x6.tasks import build_semantic_group as _x6_build_semantic_group
from experiments.x6.tasks import make_case as _x6_make_case
from experiments.x6.tasks import counterbalanced_renderer_pair
from experiments.x6.oracle import X6_DEFAULT_KERNEL, solve_bellman_dp


@dataclass(frozen=True)
class X7Case:
    case_id: str
    family: str
    mode: str
    level: str
    public: Mapping[str, Any]
    gold: Mapping[str, Any]
    support: str = "supported"
    pair_id: str | None = None
    intervention: str = "none"
    tags: tuple[str, ...] = ()

    def public_view(self) -> dict[str, Any]:
        """Return only model-visible data (including safe task metadata)."""
        return {
            "case_id": self.case_id,
            "family": self.family,
            "mode": self.mode,
            "level": self.level,
            "prompt": self.public["prompt"],
            "observations": list(self.public.get("observations", ())),
            "available_actions": list(self.public.get("available_actions", ())),
            "demonstrations": list(self.public.get("demonstrations", ())),
            "context": dict(self.public.get("context", {})),
        }


def _case(
    case_id: str,
    family: str,
    mode: str,
    prompt: str,
    answer: str,
    *,
    level: str = "L1",
    support: str = "supported",
    pair_id: str | None = None,
    intervention: str = "none",
    demos: Sequence[Mapping[str, str]] = (),
    observations: Sequence[str] = (),
    actions: Sequence[str] = (),
    context: Mapping[str, Any] | None = None,
    tags: Sequence[str] = (),
) -> X7Case:
    return X7Case(
        case_id,
        family,
        mode,
        level,
        {
            "prompt": prompt,
            "demonstrations": tuple(dict(x) for x in demos),
            "observations": tuple(observations),
            "available_actions": tuple(actions),
            "context": dict(context or {}),
        },
        {"answer": answer, "support": support},
        support,
        pair_id,
        intervention,
        tuple(tags),
    )


def _rule_cases(
    mode: str, count: int, *, offset: int = 0, level: str = "L4"
) -> list[X7Case]:
    """Small modular transducer induction; rule parameter is held out from prompt labels."""
    out = []
    for i in range(count):
        k = (i * 7 + offset * 3 + 5) % 17
        demos = [
            {
                "input": f"{x},{(x * 3 + i) % 17}",
                "output": str((x + (x * 3 + i) % 17 + k) % 17),
            }
            for x in (1, 4, 9, 13)
        ]
        x, y = (i * 5 + 2) % 17, (i * 11 + 6) % 17
        ans = str((x + y + k) % 17)
        out.append(
            _case(
                f"{mode}-rule-{offset + i:04d}",
                "C01_NOVEL_OP_INDUCTION",
                mode,
                f"Infer the rule from examples; for input ({x},{y}), give its output.",
                ans,
                level=level,
                demos=demos,
                context={"query": [x, y]},
                tags=("induction",),
            )
        )
    return out


def make_x7_case(family: str, *, index: int = 0, mode: str = "evaluation") -> X7Case:
    """Generate one stable, independently scorable case from a family/index."""
    i = int(index)
    h = int(sha256(f"x7|{family}|{i}".encode()).hexdigest()[:8], 16)
    if family in ("C01_NOVEL_OP_INDUCTION", "novel_operator"):
        return _rule_cases(mode, 1, offset=i)[0]
    if family in ("C02_FST_RULE_COMPOSITION", "composition"):
        a, b, c = (h % 9) + 1, ((h >> 4) % 9) + 1, ((h >> 8) % 9) + 1
        return _case(
            f"{family}-{i:04d}",
            "C02_FST_RULE_COMPOSITION",
            mode,
            f"Apply transformations in order: add {a}, then multiply by {b}, then subtract {c}. Input {i % 13 + 2}.",
            str(((i % 13 + 2 + a) * b) - c),
            tags=("composition",),
        )
    if family in ("C06_OPEN_WORLD_DEDUCTION", "open_world"):
        state = i % 4
        if state == 0:
            return _case(
                f"{family}-{i:04d}",
                "C06_OPEN_WORLD_DEDUCTION",
                mode,
                "Facts: A implies B; A is true. Is B true?",
                "YES",
            )
        if state == 1:
            return _case(
                f"{family}-{i:04d}",
                "C06_OPEN_WORLD_DEDUCTION",
                mode,
                "Facts: A implies B; A is false. Is B true?",
                "UNKNOWN",
                support="unknown",
            )
        if state == 2:
            return _case(
                f"{family}-{i:04d}",
                "C06_OPEN_WORLD_DEDUCTION",
                mode,
                "Facts: B is true and B is false. Is B consistent?",
                "CONTRADICTION",
                support="contradictory",
            )
        return _case(
            f"{family}-{i:04d}",
            "C06_OPEN_WORLD_DEDUCTION",
            mode,
            "Facts: A is true. Is unrelated proposition Z true?",
            "UNKNOWN",
            support="unknown",
        )
    if family in ("C05_RELATIONAL_GRAPH_CF", "trajectory", "information"):
        v = i % 4
        # Paired relevant-intervention versions change the answer, distractors do not.
        if v < 2:
            val = "B" if v == 0 else "C"
            return _case(
                f"{family}-{i:04d}",
                "C05_RELATIONAL_GRAPH_CF",
                mode,
                f"Known: A leads to {val}. Which node follows A?",
                val,
                pair_id=f"rel-{i // 2:04d}",
                intervention="relevant_edge",
                actions=("ANSWER", "QUERY", "ABSTAIN"),
                observations=(f"A leads to {val}",),
                tags=("trajectory", "relevant_intervention"),
            )
        return _case(
            f"{family}-{i:04d}",
            "C05_RELATIONAL_GRAPH_CF",
            mode,
            "Known: A leads to B. An unrelated fact says Q leads to R. Which node follows A?",
            "B",
            pair_id=f"rel-distractor-{i // 4:04d}",
            intervention="irrelevant_fact",
            actions=("ANSWER", "QUERY", "ABSTAIN"),
            observations=("A leads to B", "Q leads to R"),
            tags=("trajectory", "irrelevant_intervention"),
        )
    if family in ("C08_ADAPTIVE_MEMORY_REVISION", "memory"):
        key = f"key{i % 7}"
        old, new = str((h % 17)), str((h % 17 + 5) % 17)
        return _case(
            f"{family}-{i:04d}",
            "C08_ADAPTIVE_MEMORY_REVISION",
            mode,
            f"Remember {key}={old}. Later correction: {key}={new}. What is {key}?",
            new,
            observations=(f"{key}={old}", f"Correction: {key}={new}"),
            tags=("revision",),
        )
    if family in ("C09_METACOGNITION_SELF_CHECK", "support"):
        return make_x7_case("C06_OPEN_WORLD_DEDUCTION", index=i, mode=mode)
    if family in ("C10_LANGUAGE_MATH_TRANSFER", "math"):
        a, b = h % 31 + 1, (h >> 5) % 19 + 1
        return _case(
            f"{family}-{i:04d}",
            "C10_LANGUAGE_MATH_TRANSFER",
            mode,
            f"A box has {a} items and receives {b} more. How many now?",
            str(a + b),
            tags=("arithmetic", "language"),
        )
    if family in X7_22_FAMILIES:
        split = "train" if mode in ("training", "curriculum") else "dev"
        c = _x6_make_case(
            family,
            motif_id=i % 4,
            instance_index=i,
            rng_namespace=f"x7_public_{mode}",
            split=split,
        )
        pg = c["private_gold"]
        op = str(pg["gold_op"])
        return X7Case(
            str(c["case_id"]),
            str(c["family"]),
            str(mode),
            "L1",
            {
                "prompt": str(c["prompt"]),
                "demonstrations": (),
                "observations": (),
                "available_actions": ("ANSWER", "QUERY", "RETRIEVE", "ABSTAIN"),
                "context": {
                    "query_available": bool(c["available_tools"].get("query")),
                    "retrieve_available": bool(c["available_tools"].get("retrieve")),
                    "query_cost": int(c.get("query_cost", 1)),
                },
            },
            {
                "answer": str(pg["typed_target"]),
                "operation": op,
                "argument": pg.get("gold_arg"),
                "resolved_answer": str(pg.get("resolved_answer", "")),
                "support": "answerable"
                if op == "ANSWER"
                else "requires_action_or_abstention",
            },
            "answerable" if op == "ANSWER" else "requires_action_or_abstention",
            str(c["pair_group_id"]),
            str(c["pair_relation"]),
            ("x6-contract",),
        )
    raise ValueError(f"Unknown X7 task family: {family}")


def build_x7_split(
    *,
    split: str = "dev",
    per_family: int = 16,
    families: Sequence[str] | None = None,
    mode: str = "evaluation",
) -> tuple[X7Case, ...]:
    """Deterministic split with family-separated index namespaces."""
    if split not in {"train", "dev", "confirm", "ood", "ood_transfer"}:
        raise ValueError(f"Unknown X7 split: {split}")
    offset = {
        "train": 0,
        "dev": 10000,
        "confirm": 20000,
        "ood": 30000,
        "ood_transfer": 30000,
    }[split]
    fs = tuple(
        families
        or (
            "C01_NOVEL_OP_INDUCTION",
            "C02_FST_RULE_COMPOSITION",
            "C05_RELATIONAL_GRAPH_CF",
            "C06_OPEN_WORLD_DEDUCTION",
            "C08_ADAPTIVE_MEMORY_REVISION",
            "C09_METACOGNITION_SELF_CHECK",
            "C10_LANGUAGE_MATH_TRANSFER",
        )
    )
    return tuple(
        make_x7_case(f, index=offset + i, mode=mode)
        for f in fs
        for i in range(int(per_family))
    )


def build_x7_learning_curriculum(
    *,
    count_per_stage: int = 32,
    seed: int = 0,
    diagnosed_weaknesses: Sequence[str] = (),
) -> dict[str, tuple[X7Case, ...]]:
    """Matched-example alternatives; competence/adaptive arms require supplied diagnoses."""
    n, s = int(count_per_stage), int(seed)
    primitive_fams = ("C10_LANGUAGE_MATH_TRANSFER", "C06_OPEN_WORLD_DEDUCTION")
    composition_fams = (
        "C02_FST_RULE_COMPOSITION",
        "C04_COMPOSITIONAL_SCAN",
        "C07_HIERARCHICAL_LISTOPS",
    )
    mixed_fams = (
        "C01_NOVEL_OP_INDUCTION",
        "C02_FST_RULE_COMPOSITION",
        "C05_RELATIONAL_GRAPH_CF",
        "C06_OPEN_WORLD_DEDUCTION",
    )

    def rows(names: Sequence[str], offset: int) -> tuple[X7Case, ...]:
        return tuple(
            make_x7_case(names[i % len(names)], index=s + offset + i, mode="curriculum")
            for i in range(n)
        )

    primitive = rows(primitive_fams, 0)
    composition = rows(composition_fams, 1000)
    interleaved = rows((*primitive_fams, *composition_fams), 2000)
    progression = tuple(
        make_x7_case(
            (primitive_fams if i < (n + 1) // 2 else composition_fams)[
                i % (len(primitive_fams) if i < (n + 1) // 2 else len(composition_fams))
            ],
            index=s + 3000 + i,
            mode="curriculum",
        )
        for i in range(n)
    )
    mixed = rows(mixed_fams, 4000)
    weak = tuple(str(x) for x in diagnosed_weaknesses if str(x) in X7_22_FAMILIES)
    adaptive = rows(weak or mixed_fams, 5000)
    return {
        "primitive_practice": primitive,
        "composition_practice": composition,
        "ordinary_interleaving": interleaved,
        "primitive_to_composition": progression,
        "mixed_fresh": mixed,
        "adaptive_diagnosed_weakness": adaptive,
    }


def build_x7_trajectory(index: int = 0) -> dict[str, Any]:
    """A complete evidence-acquisition episode; answer/support/cost are private scoring data."""
    i = int(index)
    answer = "B" if i % 2 == 0 else "C"
    return {
        "episode_id": f"x7-traj-{i:05d}",
        "public": {
            "prompt": "Determine which node follows A. Evidence may be requested.",
            "observations": (),
            "available_actions": ("QUERY", "ANSWER", "ABSTAIN"),
            "budget": 2,
        },
        "environment": {
            "evidence": f"A leads to {answer}",
            "answer": answer,
            "support": "supported",
            "query_cost": 1.0,
        },
        "control_conditions": (
            "no_feedback",
            "irrelevant_feedback",
            "shuffled_feedback",
            "reset",
        ),
    }


def analyze_x7_failures(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Stratify observed outcomes without claiming an unmeasured cognitive cause.

    `diagnostic` must come from a direct mechanism probe (or is reported as
    `unclassified`); family labels are never converted into failure causes.
    """
    rows = list(records)
    by: dict[str, list[int]] = {}
    support: dict[str, list[int]] = {}
    family: dict[str, list[int]] = {}
    for r in rows:
        ok = int(bool(r.get("correct", False)))
        label = str(r.get("diagnostic") or ("success" if ok else "unclassified"))
        by.setdefault(label, []).append(ok)
        sp = str(r.get("support", "unknown"))
        support.setdefault(sp, []).append(ok)
        fam = str(r.get("family", "unknown"))
        family.setdefault(fam, []).append(ok)

    def summary(d: Mapping[str, Sequence[int]]) -> dict[str, Any]:
        return {
            k: {
                "n": len(v),
                "correct": sum(v),
                "accuracy": sum(v) / len(v) if v else None,
            }
            for k, v in sorted(d.items())
        }

    return {
        "schema": "elendril-x7-failure-analysis-v1",
        "n": len(rows),
        "by_observed_diagnostic": summary(by),
        "by_support": summary(support),
        "by_family": summary(family),
    }


def training_batch(
    seed: int, step: int, recipe: str = "broad_fresh", batch_size: int = 32
) -> list[dict[str, Any]]:
    """Make deterministic X6-contract training examples for an X7 recipe/update.

    `broad_fresh` rotates family, motif and instance across updates; `broad_repeated`
    cycles a fixed panel; `narrow_*` restricts to the first four historical families.
    Returns the full raw cases for the trainer; model inputs are only `prompt`.
    """
    aliases = {"mixed": "mixed_curriculum", "primitive_first": "primitive_first"}
    recipe = aliases.get(recipe, recipe)
    recipes = {
        "broad_fresh",
        "broad_repeated",
        "narrow_fresh",
        "narrow_repeated",
        "mixed_curriculum",
        "primitive_first",
    }
    if recipe not in recipes:
        raise ValueError(f"Unknown X7 training recipe: {recipe}")
    fams = (
        X7_22_FAMILIES
        if recipe.startswith("broad")
        or recipe in ("mixed_curriculum", "primitive_first")
        else X7_22_FAMILIES[:4]
    )
    n = max(1, int(batch_size))
    st, sd = int(step), int(seed)
    cases: list[dict[str, Any]] = []
    for j in range((n + 1) // 2):
        q = st * ((n + 1) // 2) + j
        if recipe.endswith("repeated"):
            q = q % (8 * len(fams))
        if recipe == "primitive_first":
            fam = (
                (
                    "C10_LANGUAGE_MATH_TRANSFER",
                    "C05_RELATIONAL_GRAPH_CF",
                    "C06_OPEN_WORLD_DEDUCTION",
                )
                if st < 2
                else X7_22_FAMILIES
            )[(q + sd) % (3 if st < 2 else len(X7_22_FAMILIES))]
        elif recipe == "mixed_curriculum":
            fam = (
                "C01_NOVEL_OP_INDUCTION",
                "C02_FST_RULE_COMPOSITION",
                "C05_RELATIONAL_GRAPH_CF",
                "C06_OPEN_WORLD_DEDUCTION",
                "C08_ADAPTIVE_MEMORY_REVISION",
                "C10_LANGUAGE_MATH_TRANSFER",
            )[(q + sd) % 6]
        else:
            fam = fams[(q + sd) % len(fams)]
        motif = (q // len(fams) + sd) % 4
        inst = (
            q
            if recipe.endswith("fresh") or recipe == "mixed_curriculum"
            else q % (8 * len(fams))
        )
        split = "train"
        edit = ("A", "B", "C", "D", "E")[(q + sd) % 5]
        a, b = _x6_build_semantic_group(
            fam,
            motif_id=motif,
            instance_index=inst,
            rng_namespace=f"x7_{recipe}_seed{sd}",
            split=split,
            edit_type=edit,
            group_ordinal=q,
        )
        if (
            b["pair_relation"] == "decisive_flip"
            and a["private_gold"]["typed_target"] == b["private_gold"]["typed_target"]
        ):
            b["pair_relation"] = "semantic_edit_same_first_action"
        group_cases = [a, b]
        if len(cases) + 2 > n:
            group_cases = group_cases[: n - len(cases)]
        for c in group_cases:
            c["x7_recipe"] = recipe
            c["x7_seed"] = sd
            c["x7_step"] = st
            c["episode_id"] = f"x7-{sd}-{q}"
            c["episode_step"] = len(cases) % 2
            c["feedback_kind"] = "none"
            answer = str(c["private_gold"].get("gold_arg") or "")
            c["state_target"] = (
                {
                    "episode_id": c["episode_id"],
                    "key": f"memory-{inst % 11}",
                    "value": answer,
                    "revision": int(st),
                }
                if fam in ("X04", "X07", "X08", "C08_ADAPTIVE_MEMORY_REVISION")
                else None
            )
            c["allowed_operations"] = (
                ["ANSWER", "ABSTAIN"]
                + (["QUERY"] if c["available_tools"].get("query") else [])
                + (["RETRIEVE"] if c["available_tools"].get("retrieve") else [])
            )
            # Independently known immediate utility labels; full trajectory utility is
            # calculated by the environment evaluator, never exposed through prompt.
            pg = c["private_gold"]
            # Exact action values come from the environment Bellman solver, not
            # from relabeling the gold operation as a utility target.
            state = X6_DEFAULT_KERNEL.initial_state(c)
            pg["action_q_values"] = dict(
                solve_bellman_dp(X6_DEFAULT_KERNEL, state).get("q_values_s0", {})
            )
            if not c.get("prompt") or not pg.get("typed_target"):
                raise ValueError("X7 training case missing prompt or typed target")
            cases.append(c)
    return cases


def build_x7_paired_panel(
    split: str = "dev",
    seed: int = 0,
    per_family: int = 16,
    renderers: tuple[int, int] | None = None,
    families: Sequence[str] | None = None,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Create independent base/semantic-edit pairs with split-eligible renderers."""
    aliases = {"ood": "ood_transfer", "confirmation": "confirm"}
    sp = aliases.get(str(split), str(split))
    if sp not in {"dev", "confirm", "ood_transfer", "train", "dev_audit"}:
        raise ValueError(f"Unknown X7 panel split: {split!r}")
    allowed = {
        "train": {0, 1},
        "dev": {0, 1},
        "dev_audit": {0, 1},
        "confirm": {2, 3},
        "ood_transfer": {0, 3},
    }[sp]
    fams = tuple(families or X7_22_FAMILIES)
    pairs = []
    for fam in fams:
        if fam not in X7_22_FAMILIES:
            raise ValueError(f"Unknown historical X7 family: {fam}")
        for k in range(max(0, int(per_family))):
            # Preserve four distinct renderings in the joint endpoint. Confirm/OOD
            # have one renderer by design; distinct worlds remain independent.
            if renderers is None:
                rr = counterbalanced_renderer_pair(k + int(seed), split=sp)
            else:
                rr = tuple(map(int, renderers))
                if any(r not in allowed for r in rr):
                    raise ValueError(f"Renderer {rr} is ineligible for split {sp}")
            edit = "E" if fam in ("X04", "X05", "X08", "X09", "X11") else "B"
            pairs.append(
                _x6_build_semantic_group(
                    fam,
                    motif_id=(k + seed) % 4,
                    instance_index=30000 + int(seed) * max(1, int(per_family)) + k,
                    rng_namespace="x7_panel",
                    split=sp,
                    edit_type=edit,
                    renderer_pair=rr,
                )
            )
    return pairs


def audit_x7_split_independence(
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Check exact prompt and latent-structure separation across supplied splits."""
    prompt_sets = {str(k): {str(c["prompt"]) for c in v} for k, v in splits.items()}
    structure_sets = {
        str(k): {
            str(c.get("structural_hash", c.get("ast_hash", c.get("case_id"))))
            for c in v
        }
        for k, v in splits.items()
    }
    overlaps = {}
    structure_overlaps = {}
    keys = sorted(splits)
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            overlaps[f"{a}__{b}"] = len(prompt_sets[a] & prompt_sets[b])
            structure_overlaps[f"{a}__{b}"] = len(structure_sets[a] & structure_sets[b])
    return {
        "schema": "elendril-x7-split-independence-v1",
        "counts": {k: len(v) for k, v in splits.items()},
        "exact_prompt_overlap": overlaps,
        "structural_overlap": structure_overlaps,
        "passed": not any(overlaps.values()) and not any(structure_overlaps.values()),
    }


__all__ = [
    "X7Case",
    "X7_MODES",
    "X7_TASK_SCHEMA",
    "X7_22_FAMILIES",
    "analyze_x7_failures",
    "build_x7_learning_curriculum",
    "audit_x7_split_independence",
    "build_x7_split",
    "build_x7_trajectory",
    "build_x7_paired_panel",
    "make_x7_case",
    "training_batch",
]

"""Closed-loop primary terminal outcomes with replayable public transcripts."""

from statistics import mean
from experiments.x6.eval import X6CognitivePolicy
from experiments.x6.oracle import evaluate_x6_trajectory_case
from experiments.x6.tasks import build_x6_split


class ObservedPolicy(X6CognitivePolicy):
    def propose_with_telemetry(self, obs):
        action = super().propose_with_telemetry(obs)
        self.observations.append(
            dict(
                prompt=obs.rendered_text,
                uncertainty=float(action.telemetry["epistemic_uncertainty"]),
            )
        )
        return action


def trajectory_panel(model, split, seed, per_family, device):
    policy = ObservedPolicy(model, device=device)
    families = (
        "X04",
        "X05",
        "X08",
        "X09",
        "X11",
        "C06_OPEN_WORLD_DEDUCTION",
        "C09_METACOGNITION_SELF_CHECK",
    )
    rows = []
    for c in build_x6_split(
        split=split,
        per_family=per_family,
        families=families,
        rng_namespace="x7_terminal",
        start_index=seed,
    ):
        policy.observations = []
        r = evaluate_x6_trajectory_case(policy, c)
        for t, o in zip(r["trace"], policy.observations, strict=True):
            t.update(o)
        r.update(
            gold_first=c["private_gold"]["typed_target"],
            resolved=c["private_gold"]["resolved_answer"],
            query_cost=c["query_cost"],
            budget=c["budget"],
        )
        rows.append(r)
    probs = [1 - r["trace"][0]["uncertainty"] for r in rows]
    labels = [r["first_action_exact"] for r in rows]
    ranked = sorted(range(len(rows)), key=lambda i: -probs[i])
    selective = {
        str(f): mean(labels[i] for i in ranked[: max(1, round(f * len(rows)))])
        for f in (0.25, 0.5, 0.75, 1)
    }
    bins = []
    for k in range(10):
        ix = [i for i, p in enumerate(probs) if min(9, int(p * 10)) == k]
        if ix:
            bins.append(
                dict(
                    n=len(ix),
                    confidence=mean(probs[i] for i in ix),
                    accuracy=mean(labels[i] for i in ix),
                )
            )
    return dict(
        rows=rows,
        n=len(rows),
        terminal_exact=mean(r["terminal_supported_exact"] for r in rows),
        first_exact=mean(labels),
        mean_regret=mean(r["bellman_regret"] for r in rows),
        brier_first_action=mean((p - y) ** 2 for p, y in zip(probs, labels)),
        calibration_bins=bins,
        ece=sum(b["n"] * abs(b["confidence"] - b["accuracy"]) for b in bins)
        / len(rows),
        selective_accuracy=selective,
        false_abstention_count=sum(
            r["first_op"] == "ABSTAIN" and r["gold_first"] != "ABSTAIN" for r in rows
        ),
        unsupported_confident_count=sum(
            r["first_op"] == "ANSWER"
            and not r["gold_first"].startswith("ANSWER:")
            and p >= 0.9
            for r, p in zip(rows, probs)
        ),
    )

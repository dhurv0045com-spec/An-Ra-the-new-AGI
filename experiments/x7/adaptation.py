"""Frozen, episode-aligned memory and post-tool retention with blind queries."""

from statistics import mean

from experiments.x6.eval import X6CognitivePolicy, evaluate_x6_trajectory_case
from experiments.x6.tasks import make_case
from .stimuli import special_batch
from .analysis import raw_exact


def decode(model, prompt, target):
    g = model.generate_bytes_batch(
        [prompt], max_new_bytes_list=[32], use_persistent_state=True
    )[0]
    return dict(
        prompt=prompt,
        text=g["text"],
        expected=target,
        exact=raw_exact(g["text"], target),
    )


def memory_panel(model, seed, n):
    rows = []
    for i in range(n):
        e = special_batch(seed, i, "episodes", 4)
        other = special_batch(seed + 999, i, "episodes", 4)
        for name, updates in dict(
            correct=[e[0], e[1]],
            no_feedback=[e[0]],
            reset=[],
            irrelevant=[e[0], other[1]],
            reversed=[e[1], e[0]],
        ).items():
            model.reset_episode()
            for update in updates:
                model.update_persistent_state(update["prompt"])
            answers = [
                decode(model, c["prompt"], c["private_gold"]["typed_target"])
                for c in e[2:]
            ]
            rows.append(
                dict(
                    episode=i,
                    condition=name,
                    feedback=[r["prompt"] for r in updates],
                    revised=answers[0],
                    sibling=answers[1],
                )
            )
    model.reset_episode()
    return dict(n=n, rows=rows)


def internalization_panel(model, device, seed, n):
    class Capture(X6CognitivePolicy):
        def propose_with_telemetry(self, obs):
            self.seen.append(obs.rendered_text)
            return super().propose_with_telemetry(obs)

    policy = Capture(model, device=device)
    rows = []
    for i in range(n):
        c = make_case(
            "X05",
            motif_id=i % 4,
            instance_index=seed + i,
            split="dev",
            rng_namespace="x7_blind_tool",
        )
        policy.seen = []
        tr = evaluate_x6_trajectory_case(policy, c)
        acquired = len(policy.seen) > 1 and tr["trace"][0]["action_op"] in (
            "QUERY",
            "RETRIEVE",
        )
        expected = "ANSWER:" + str(c["private_gold"]["resolved_answer"])
        prompt = "Report the value obtained in the preceding lookup."
        row = dict(
            id=c["case_id"],
            trace=tr,
            observations=policy.seen.copy(),
            acquired=acquired,
            replies={},
        )
        for control, obs in (
            ("reset", None),
            ("irrelevant", "The unrelated item is Z."),
            ("acquired", policy.seen[-1] if acquired else None),
        ):
            model.reset_episode()
            if control == "acquired" and not acquired:
                continue
            if obs:
                model.update_persistent_state(obs)
            row["replies"][control] = decode(model, prompt, expected)
        rows.append(row)
    model.reset_episode()
    return dict(
        n=n,
        n_acquired=sum(r["acquired"] for r in rows),
        rows=rows,
        unconditional_retained=mean(
            r["replies"].get("acquired", {}).get("exact", False) for r in rows
        ),
    )

"""Suite E: Xavier 6 closed-loop live goal-directed missions + save/reload roundtrip."""

import json
import sys
from pathlib import Path
from random import Random

import numpy as np
import torch

from .xavier6 import Xavier6
from .xavier6_neural import sensor_drifted
from .xavier6_trial import make_familiar_law, make_unfamiliar_law


def run_live_missions(x6_ckpt, out_path):
    rows = []
    for seed in range(7701, 7704):
        agent = Xavier6.load(x6_ckpt, "cuda")
        agent.tracker.neural_steps = 160
        valid = agent.learner.memory.answers >= 0
        old_v = agent.learner.memory.views[valid].clone()
        old_y = agent.learner.memory.answers[valid].long().clone()
        gp = torch.Generator().manual_seed(9200 + seed)
        pil_y = torch.randint(256, (512,), generator=gp)
        pil_v = sensor_drifted(pil_y, gp, "pilot")
        agent.set_anchors(torch.cat([old_v, pil_v]), torch.cat([old_y, pil_y]))

        orig_worlds = {k: v.table().clone() for k, v in agent.worlds.items()}
        orig_mem = agent.learner.memory.predict(agent.learner.memory.views).clone()

        rng = Random(seed)
        gen = torch.Generator().manual_seed(seed + 10)
        fam = make_familiar_law(seed, 0)
        unfam = make_unfamiliar_law("xor_parity", seed)
        state = [rng.randrange(256)]

        def make_step(law):
            def _step(a):
                if rng.random() >= 0.03:
                    state[0] = int(law[state[0], a])
                return state[0]
            return _step

        def obs_fn(regime):
            def _obs(st):
                return sensor_drifted(torch.tensor([st]), gen, regime)[0]
            return _obs

        agent.observe(obs_fn("moderate")(state[0]))

        # Phase 1: Explore familiar world under moderate noise + execute 3-milestone mission
        for _ in range(380):
            a = agent.explore_action()
            agent.observe(obs_fn("moderate")(make_step(fam)(a)), a, online_learn=True)
        goals_fam = [rng.randrange(256) for _ in range(3)]
        m_fam = agent.execute_goal_mission(
            make_step(fam), obs_fn("moderate"), goals_fam, max_steps=40, online_learn=True
        )

        # Phase 2: Switch to UNFAMILIAR xor_parity rule under UNSEEN gain_crosstalk drift!
        for _ in range(520):
            a = agent.explore_action()
            agent.observe(obs_fn("gain_crosstalk")(make_step(unfam)(a)), a, online_learn=True)
        goals_unfam = [rng.randrange(256) for _ in range(3)]
        m_unfam = agent.execute_goal_mission(
            make_step(unfam), obs_fn("gain_crosstalk"), goals_unfam, max_steps=40, online_learn=True
        )

        # Phase 3: Return to familiar world under moderate noise + verify recall + mission
        for _ in range(180):
            a = agent.explore_action()
            agent.observe(obs_fn("moderate")(make_step(fam)(a)), a, online_learn=True)
        goals_ret = [rng.randrange(256) for _ in range(3)]
        m_ret = agent.execute_goal_mission(
            make_step(fam), obs_fn("moderate"), goals_ret, max_steps=40, online_learn=True
        )

        # Save/reload roundtrip parity check on seed 7701
        roundtrip_ok = None
        if seed == 7701:
            tmp_path = out_path.parent / "_tmp_x6_roundtrip.pt"
            agent.save(tmp_path)
            fresh = Xavier6.load(tmp_path, "cuda")
            assert np.array_equal(fresh.tracker.table, agent.tracker.table)
            assert fresh.tracker.history == agent.tracker.history
            assert all(torch.equal(fresh.worlds[k].table(), v) for k, v in orig_worlds.items())
            assert torch.equal(orig_mem, fresh.learner.memory.predict(fresh.learner.memory.views))
            probe_x = sensor_drifted(torch.arange(64), torch.Generator().manual_seed(42), "pilot")
            assert torch.equal(agent.read(probe_x)[0], fresh.read(probe_x)[0])
            fresh.unified.close()
            tmp_path.unlink(missing_ok=True)
            roundtrip_ok = True

        rows.append({
            "seed": seed,
            "mission_familiar": m_fam,
            "mission_unfamiliar_drift": m_unfam,
            "mission_return": m_ret,
            "schemas_stored": len(agent.tracker.schemas),
            "neural_acquisitions": agent.tracker.neural_acquisitions,
            "online_stats": dict(agent.unified.online_stats),
            "pseudo_accepted": agent.online_pseudo_accepted,
            "pseudo_rejected_world": agent.online_pseudo_rejected_world,
            "roundtrip_verified": roundtrip_ok,
        })
        agent.unified.close()

    summary = {
        "missions_familiar": f"{sum(r['mission_familiar']['completed'] for r in rows)}/{len(rows)}",
        "missions_unfamiliar_drift": f"{sum(r['mission_unfamiliar_drift']['completed'] for r in rows)}/{len(rows)}",
        "missions_return": f"{sum(r['mission_return']['completed'] for r in rows)}/{len(rows)}",
        "total_milestones": f"{sum(r['mission_familiar']['milestones_hit'] + r['mission_unfamiliar_drift']['milestones_hit'] + r['mission_return']['milestones_hit'] for r in rows)}/{9 * len(rows)}",
        "mean_schemas": round(sum(r["schemas_stored"] for r in rows) / len(rows), 2),
        "total_neural_acqs": sum(r["neural_acquisitions"] for r in rows),
        "total_online_updates": sum(r["online_stats"]["updates"] for r in rows),
        "total_consolidations": sum(r["online_stats"]["consolidations"] for r in rows),
        "total_rollbacks": sum(r["online_stats"]["rollbacks"] for r in rows),
        "roundtrip_verified": any(r["roundtrip_verified"] for r in rows),
    }
    out = {"summary": summary, "rows": rows}
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print("[Suite E]", json.dumps(summary, indent=2), flush=True)
    return out


if __name__ == "__main__":
    run_live_missions(Path(sys.argv[1]), Path(sys.argv[2]))

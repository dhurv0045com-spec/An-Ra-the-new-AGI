"""DIA-84 study runner: Causal SCMs, costed `do()` interventions, counterfactuals & transfer.

All raw receipts stay outside Git in `<out_dir>`.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter_ns
from typing import Any

from experiments.nova.causal_scm import CAUSAL_LEARNERS, BinarySCM, fit_and_eval_causal


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir", type=Path)
    args = ap.parse_args()
    folder = args.out_dir / "envs"
    folder.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter_ns()

    specs = (
        ("confounded_spurious", 48, 981000000, 32),
        ("mediator_chain", 48, 981500000, 32),
        ("collider_and_multi_cause", 48, 982000000, 32),
        ("unidentifiable_obs_only", 36, 982500000, 0),
    )
    for kind, count, sbase, b_int in specs:
        print(f"[DIA-84] Running {kind} ({count}w, B_int={b_int})...", flush=True)
        with gzip.open(folder / f"{kind}.jsonl.gz", "wt", encoding="utf-8") as f:
            for rep in range(count):
                sid = sbase + rep
                scm = BinarySCM(sid, kind, d=12)
                x_obs, y_obs = scm.sample_obs(128)
                arms = {
                    lrn: fit_and_eval_causal(lrn, scm, x_obs, y_obs, b_int=b_int, seed=sid + 17)
                    for lrn in CAUSAL_LEARNERS
                }
                f.write(json.dumps({"sid": sid, "kind": kind, "arms": arms}) + "\n")

    # causal_transfer_stream (36 pairs SCM_A -> SCM_B sharing causal parent index!)
    print("[DIA-84] Running causal_transfer_stream (36 pairs)...", flush=True)
    with gzip.open(folder / "causal_transfer_stream.jsonl.gz", "wt", encoding="utf-8") as f:
        for rep in range(36):
            sid = 983000000 + rep
            scm_a = BinarySCM(sid, "confounded_spurious", d=12)
            xa, ya = scm_a.sample_obs(128)
            ra = fit_and_eval_causal("causal_eig_scm", scm_a, xa, ya, b_int=32, seed=sid + 1)
            learned_p = set(ra.get("pred_parents", []))

            # SCM_B keeps SAME observed parent index as SCM_A (partial causal invariant transfer!)
            scm_b = BinarySCM(sid + 100000, "mediator_chain", d=12)
            # Align perm[1] of scm_b to scm_a's true observed parent without leaking to learner
            target_obs = scm_a.perm[0]
            cur_obs = scm_b.perm[1]
            if target_obs != cur_obs:
                ti = scm_b.inv_perm[target_obs]
                scm_b.perm[1], scm_b.perm[ti] = target_obs, cur_obs
                scm_b.inv_perm = {o: l_i for l_i, o in enumerate(scm_b.perm)}
                scm_b.true_parents_obs = frozenset({scm_b.perm[1]})

            xb, yb = scm_b.sample_obs(128)
            r_no_tr = fit_and_eval_causal("causal_eig_scm", scm_b, xb, yb, b_int=20, seed=sid + 5)
            r_tr = fit_and_eval_causal("causal_eig_scm", scm_b, xb, yb, b_int=20, seed=sid + 5, prior_parent_boost=learned_p)
            f.write(json.dumps({
                "sid": sid,
                "arms": {"no_transfer": r_no_tr, "with_transfer": r_tr},
            }) + "\n")

    wall = round((perf_counter_ns() - t0) / 1e9, 2)
    _save_json(args.out_dir / "timing.json", {"wall_s": wall})
    print(f"[DIA-84] Finished all 5 causal suites in {wall:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

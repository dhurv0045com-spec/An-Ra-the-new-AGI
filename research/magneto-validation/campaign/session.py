"""Deterministic paired sweep ordering and wall-clock worker supervision."""
import collections
import json
import math
import statistics
import time


def ordered_waves(jobs, contrasts, lanes=2):
    """Return waves of up to lanes jobs, interleaving blocks and seeds."""
    if lanes < 1:
        raise ValueError("lanes must be positive")
    adjacency = collections.defaultdict(set)
    for c in contrasts:
        a, b = c["treatment_arm"], c["control_arm"]
        adjacency[a].add(b)
        adjacency[b].add(a)
    groups = collections.defaultdict(list)
    for j in jobs:
        groups[j["block_id"], j["init_seed"]].append(j)
    streams = []
    for key in sorted(groups, key=lambda k: (k[1], k[0])):
        remaining = {j["arm_id"]: j for j in groups[key]}
        ordered = []
        previous = None
        while remaining:
            arm = min(remaining, key=lambda a: (
                0 if previous in adjacency[a] else 1,
                -len(adjacency[a] & remaining.keys()), a))
            ordered.append(remaining.pop(arm))
            previous = arm
        streams.append(collections.deque(ordered))
    # Keep each block and seed represented early. Adjacent jobs within a
    # stream share a contrast whenever the contrast graph permits it.
    sequence = []
    while any(streams):
        for stream in streams:
            for _ in range(min(lanes, len(stream))):
                sequence.append(stream.popleft())
    return [sequence[i:i+lanes] for i in range(0, len(sequence), lanes)]


def _progress(root, total, started):
    durations = []
    for path in root.glob("*/result.json"):
        try:
            rec = json.loads(path.read_bytes())
            elapsed = float(rec.get("wall_seconds", rec["seconds"]))
            if math.isfinite(elapsed) and elapsed > 0:
                durations.append(elapsed)
        except (ValueError, KeyError, OSError, TypeError):
            continue
    return len(durations), durations


def supervise(workers, stop_at, hard_deadline, root, total=192, interval=30):
    """Monitor subprocesses until completion, stop boundary, or watchdog."""
    started = time.time()
    last_report = 0
    while any(p.poll() is None for p in workers):
        now = time.time()
        if (root/'STOP.json').is_file() or any(p.poll() not in (None,0) for p in workers):
            print('Worker failed. Stopping peers and preserving complete checkpoints.',flush=True)
            break
        if now >= hard_deadline:
            break
        if now >= stop_at:
            # Workers may finish their current job during the grace interval.
            pass
        if now - last_report >= interval or last_report == 0:
            count, durations = _progress(root, total, started)
            mean = statistics.mean(durations) if durations else None
            live = sum(p.poll() is None for p in workers)
            eta = round(max(0, total-count)*mean/max(1, live)/60, 1) if mean else None
            print(f"Campaign {count}/{total} complete | {live} workers | "
                  f"mean job {round(mean, 1) if mean else '?'} s | "
                  f"estimated remaining {eta if eta is not None else '?'} min | "
                  f"stop in {max(0, (stop_at-now)/60):.1f} min", flush=True)
            last_report = now
        time.sleep(max(0.01, min(1, hard_deadline-now)))
    for p in workers:
        if p.poll() is None:
            p.terminate()
    for p in workers:
        try:
            p.wait(timeout=5)
        except Exception:
            p.kill()
            p.wait()
    return [p.returncode for p in workers]

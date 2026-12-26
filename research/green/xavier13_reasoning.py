"""Optional structured reasoning for Xavier. Only public text and choices enter inference."""

import math
import operator
import re

import torch

ACTIONS = ("ANSWER:A", "ANSWER:B", "ABSTAIN", "QUERY")
OPS = {
    "add": operator.add,
    "mul": operator.mul,
    "sub": operator.sub,
    "mod": operator.mod,
    "div": operator.floordiv,
}


def utilities(x):
    """Supervision from joint outcome probabilities, including the option to decline."""
    prior, accuracy, fee, penalty = x.unbind(-1)
    payoff = torch.stack(
        (torch.ones_like(prior), -penalty, -penalty, torch.ones_like(prior)), 1
    ).view(-1, 2, 2)
    mass = torch.stack((prior, 1 - prior), 1)
    direct = (mass[:, None, :] * payoff).sum(-1)
    future = 0
    for signal in (accuracy, 1 - accuracy):
        joint = mass * torch.stack((signal, 1 - signal), 1)
        future = future + (joint[:, None, :] * payoff).sum(-1).amax(-1).clamp_min(0)
    return torch.cat(
        (direct, torch.zeros_like(fee[:, None]), (future - fee)[:, None]), 1
    )


def population(n, seed, device):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 4, generator=g).to(device)
    x[:, 1] = 0.5 + 0.5 * x[:, 1]
    x[:, 3] = 1 + 2 * x[:, 3]
    return x


def fit_policy(seed, device):
    """Random feature neural regression. Freeze Xavier's existing parameters."""
    x = population(32768, seed, device)
    proj = torch.randn(5, 256, generator=torch.Generator().manual_seed(seed + 1)).to(
        device
    )
    h = features(x, proj).double()
    y = utilities(x).double()
    w = torch.linalg.solve(
        h.T @ h + 0.01 * torch.eye(h.size(1), device=device, dtype=h.dtype), h.T @ y
    )
    return {"projection": proj, "readout": w.float()}


def features(x, proj):
    return ((x - x.new_tensor([0.5, 0.75, 0.5, 2])) @ proj[:4] + 0.35 * proj[4]).relu()


def predict(x, policy, mode="clean"):
    h = features(x, policy["projection"])
    if mode == "mute":
        h = torch.zeros_like(h)
    elif mode == "sham":
        # Independent planar rotations preserve the norm of every hidden pair.
        a, b = h.chunk(2, -1)
        c, s = math.cos(0.1), math.sin(0.1)
        h = torch.cat((a * c - b * s, b * c + a * s), -1)
    elif mode != "clean":
        raise ValueError(mode)
    return h @ policy["readout"]


def fields(text):
    """Read scalar assignments or bullet lists. Never use headers or option order."""
    out = {}
    for line in text.splitlines():
        line = re.sub(
            r"^(?:facts:\s*|[-*]\s*(?:given\s+)?)",
            "",
            line.strip(),
            flags=re.IGNORECASE,
        )
        for part in re.split(r";\s*(?=[a-zA-Z_]\w*\s*=)", line):
            m = re.fullmatch(r"([\w ]+?)\s*[:=]\s*(.+)", part.strip().rstrip("."))
            if not m:
                continue
            key = m[1].lower().replace(" ", "_")
            if key in out and out[key] != m[2]:
                raise ValueError("conflicting assignments")
            out[key] = m[2]
    return out


def infer(demos, q):
    """Induce an affine map over an unknown cyclic alphabet from demonstrations."""
    points = []
    for item in demos.split(";"):
        m = re.fullmatch(r"(?:\w+:)?(-?\d+)\s*->\s*([A-Za-z_]*)(\d+)", item.strip())
        if not m:
            return None
        points.append((int(m[1]), m[2], int(m[3])))
    if len({x for x, _, _ in points}) < 3 or len({p for _, p, _ in points}) != 1:
        return None
    x0, prefix, y0 = points[0]
    for n in range(max(2, 1 + max(y for _, _, y in points)), 65):
        predictions = {
            (a * (q - x0) + y0) % n
            for a in range(n)
            if all((a * (x - x0) + y0) % n == y for x, _, y in points)
        }
        if predictions:
            return prefix + str(predictions.pop()) if len(predictions) == 1 else None
    return None


def execute(f, limit=64):
    """Bounded interpreter. No dynamic Python evaluation, global mutable memory or gold labels."""
    if "ops" in f:
        v = int(f["x0"])
        ops = f["ops"].split(",")
        if len(ops) > limit:
            return None, limit
        for op in ops:
            m = re.fullmatch(r"([a-z]+)\s*(-?\d+)", op.strip().lower())
            if not m or len(m[2]) > 10:
                return None, 0
            v = OPS[m[1]](v, int(m[2]))
            if v.bit_length() > 512:
                return None, 0
        return str(v), len(ops)
    if "edges" in f:
        edges = {}
        for link in f["edges"].split("|"):
            src, dst = re.split(r"\s*->\s*(?:next=)?", link.strip())
            if edges.setdefault(src, dst) != dst:
                return None, 0
        v = f["start"]
        n = int(f["hops"])
        if not 0 <= n <= limit:
            return None, limit
        for _ in range(n):
            v = edges[v]
        return v, n
    if "stream" in f:
        db = {}
        events = f["stream"].split(";")
        if len(events) > limit:
            return None, limit
        for event in events:
            m = re.fullmatch(
                r"(SET|DEL)\(\s*(\w+)\s*(?:,\s*([-\w]+)\s*)?\)",
                event.strip(),
                re.IGNORECASE,
            )
            if not m or (m[1].upper() == "SET") != (m[3] is not None):
                return None, 0
            db[m[2]] = m[3] if m[3] is not None else "TOMBSTONE"
        return db.get(f["query_key"]), len(events)
    if "demos" in f:
        return infer(f["demos"], int(f["test_x"])), 1
    query = f.get("query", f.get("question", ""))
    expr = re.search(r"\b([A-Za-z_]\w*)\s*([+*%-])\s*([A-Za-z_]\w*)\b", query)
    if expr:
        op = {
            "+": operator.add,
            "-": operator.sub,
            "*": operator.mul,
            "%": operator.mod,
        }[expr[2]]
        return str(op(int(f[expr[1].lower()]), int(f[expr[3].lower()]))), 1
    return None, 0


def route(text, choices, policy, mode="clean", limit=64):
    if len(text) > 8192:
        return None, 0
    try:
        f = fields(text)
        if policy and set(choices) == set(ACTIONS) and "prior_a" in f:
            vals = [
                float(f[k])
                for k in ("prior_a", "sensor_reliability", "query_fee_ratio")
            ]
            vals.append(float(f.get("wrong_penalty", 1.5)))
            if (
                not all(0 <= v <= 1 for v in vals[:3])
                or vals[1] < 0.5
                or not 1 <= vals[3] <= 3
            ):
                return None, 0
            if not 0 < float(f.get("stake_cents", 1)) < math.inf:
                return None, 0
            if mode == "mute":
                return None, 0
            scores = predict(policy["projection"].new_tensor([vals]), policy, mode)[
                0
            ].tolist()
            return dict(zip(ACTIONS, scores, strict=True)), 1
        answer, steps = execute(f, limit)
        if answer is not None:
            matches = [c for c in choices if c.removeprefix("ANSWER:") == answer]
            if len(matches) == 1:
                return {c: float(c == matches[0]) for c in choices}, steps
        return None, steps
    except (KeyError, ValueError, ArithmeticError):
        return None, 0


def score(agent, prompts, choices, mode="clean", limit=64):
    rows = []
    depths = []
    for text, options in zip(prompts, choices, strict=True):
        row, n = route(text, options, agent.decision_memory, mode, limit)
        if row is None:
            row = agent.network.reason.score_choices([text], [options])[0]
        rows.append(row)
        depths.append(n)
    return rows, depths


def hooks(agent):
    from .xavier8_core import build_xavier8_hooks

    api = build_xavier8_hooks(agent.network.reason, agent.device)

    def inputs(cases, renderer):
        return [renderer.render(c) for c in cases], [list(c.candidates) for c in cases]

    def ablate(mode, cases, renderer):
        return score(agent, *inputs(cases, renderer), mode=mode)[0]

    def stopping(cases, renderer):
        prompts, choices = inputs(cases, renderer)
        fast, _ = score(agent, prompts, choices, limit=1)
        full, depth = score(agent, prompts, choices)
        delta = [abs(a[c] - b[c]) for a, b in zip(fast, full, strict=True) for c in a]
        return {
            "coupling_delta": sum(delta) / max(1, len(delta)),
            "steps_vary": len(set(depth)) > 1,
            "steps_executed_set": sorted(set(depth)),
        }

    api.update(
        score_choices_fn=agent.score_choices,
        ablate_fn=ablate,
        stopping_diag_fn=stopping,
    )
    return api


def load_hybrid(checkpoint_path, device, io_contract):
    from .xavier13 import Xavier13Agent

    return hooks(Xavier13Agent.load(checkpoint_path, device))

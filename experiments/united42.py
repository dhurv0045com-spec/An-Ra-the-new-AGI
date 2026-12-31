"""Matched, frozen United transfer tests. IDs identify the motivating studies."""

import itertools
import random

import torch

from experiments import dia19_study, dia24, dia26, dia33, dia35, milestone3
from experiments.dia import world_dia
from experiments.dia03.arena import meter, value
from experiments.dia03.scholar_study import prefix
from experiments.dia03.transfer import lock, suffix
from experiments.janus_unified.lessons import episode, teach


def bits(x):
    return ((torch.as_tensor(x)[..., None] >> torch.arange(8)) & 1).float()


def predict(model, h, q):
    device = next(model.parameters()).device
    return model(h.to(device), q.to(device))[0].cpu()


def history(x, y):
    if x.shape != y.shape or x.shape[1] > 7:
        raise ValueError("invalid demonstration count")
    h = x.new_zeros(len(x), 13, 20)
    idx = [0, 1, 2, 3, 10, 11, 12][: x.shape[1]]
    h[:, idx, :8] = x * 2 - 1
    h[:, idx, 8:16] = y * 2 - 1
    h[:, idx, 17] = 1
    return h


def record(title, arms, target, **extra):
    out = {}
    for key, v in arms.items():
        if v.shape != target.shape or not torch.isfinite(v).all():
            raise ValueError(key)
        hit = (v > 0.5) == target.bool()
        if hit.ndim == 3:
            hit = hit.all(-1)
        out[key] = {
            "correct": int(hit.sum()),
            "n": hit.numel(),
            "perfect": int(hit.all(-1).sum()),
            "histories": len(hit),
            "per_history": hit.sum(-1).tolist(),
        }
    return dict(title=title, scores=out, **extra)


def finite_bank():
    machines = [f(j, k) for j in range(2, 7) for k in (0, 1) for f in (meter, lock)]
    machines.extend(
        f("".join(p))
        for j in range(2, 5)
        for p in itertools.product("rs", repeat=j)
        for f in (prefix, suffix)
    )
    return torch.tensor(
        [
            [
                int(value(m, "".join(m["alphabet"][(v >> k) & 1] for k in range(8))))
                for m in machines
            ]
            for v in range(256)
        ]
    ).float()


def early(model, base):
    out = {}
    for i in (1, 2):
        if i == 1:
            tables = torch.tensor(
                [world_dia.SKILL_TABLES[k] for k in world_dia.STAGE4_IDS]
            )
            train = list(range(7))
            test = list(range(18, 23))
        else:
            tables = torch.tensor(world_dia.build_active_query_world())
            train = [0, 1]
            test = list(range(5, 10))

        def query(indices, tables=tables, test=test):
            h = history(
                bits(indices).expand(len(tables), -1, -1), bits(tables[:, indices])
            )
            return predict(model, h, bits(test).expand(len(tables), -1, -1) * 2 - 1)

        arms = {
            "direct": query(train),
            "alternate": query(list(range(10, 10 + len(train)))),
        }
        # A public rule bank supplies candidate answers. Weight each candidate
        # by the fit to paid observations, without using test labels.
        bank = torch.tensor(list(world_dia.SKILL_TABLES.values())) if i == 1 else tables
        distance = (tables[:, None, train] != bank[None, :, train]).sum(-1)
        shortlist = distance.argsort(dim=1, stable=True)[:, :8]
        ranked = bank[shortlist]

        def encode(indices, ranked=ranked):
            return bits(ranked[:, :, indices]).permute(0, 3, 2, 1).flatten(0, 1)

        features = torch.cat([encode(train), encode(test)], 1)
        target = bits(tables[:, train]).transpose(1, 2).flatten(0, 1)
        arms["bank"] = (
            read_binary(model, features, target)
            .reshape(len(tables), 8, -1)
            .transpose(1, 2)
        )
        arms["lookup"] = bits(ranked[:, 0, test])
        out[i] = record(
            "Unseen GF(23) inputs" if i == 1 else "Diagnostic vs passive inputs",
            arms,
            bits(tables[:, test]),
        )
    for i in range(3, 7):
        rows = []
        for j in range(32):
            rng = random.Random(base + 100 * i + j)
            pat = "".join(rng.choices("rs", k=2 + j % 3))
            machine = {
                3: meter(2 + j % 5, j % 2),
                4: lock(2 + j % 5, j % 2),
                5: suffix(pat),
                6: prefix(pat),
            }[i]
            order = rng.sample(range(256), 256)
            words = [
                "".join(machine["alphabet"][(v >> k) & 1] for k in range(8))
                for v in order
            ]
            y = [int(value(machine, w)) for w in words]
            if i == 6:
                old = suffix(pat)
                y[:4] = [int(value(old, w)) for w in words[:4]]
            rows.append((order, y))
        x, y = map(torch.tensor, zip(*rows))
        out[i] = binary(
            model,
            ["Meter", "Exact lock", "Suffix", "Suffix to prefix"][i - 3],
            bits(x),
            y.float(),
        )
        # The same small finite-state library is shared by all four studies.
        bank = finite_bank()
        different = (bank[x[:, :7]] != y[:, :7, None]).sum(1)
        chosen = different.argsort(dim=1, stable=True)[:, :4]
        top = bank[x[..., None], chosen[:, None, :]]
        hybrid = read_binary(model, torch.cat((top, 1 - top), -1), y[:, :7].float())
        out[i]["scores"].update(
            record("", {"bank": hybrid, "vote": top[:, 7:].mean(-1)}, y[:, 7:])[
                "scores"
            ]
        )
    return out


def binary(model, title, x, y):
    support = y[:, :7]
    p = read_binary(model, x, support)
    majority = support.mean(1, keepdim=True).expand_as(p)
    return record(
        title,
        {"direct": p, "majority": majority},
        y[:, 7:],
        positive=int(y[:, 7:].sum()),
    )


def read_binary(model, x, support):
    n = support.shape[1]
    y = support[..., None].expand(-1, -1, 4)
    h = history(x[:, :n], torch.cat([y, 1 - y], -1))
    p = predict(model, h, x[:, n:] * 2 - 1)
    return (p[:, :, :4].mean(-1) + 1 - p[:, :, 4:].mean(-1)) / 2


def separate(pool):
    # Count pairs of source columns that three demonstrations distinguish.
    triples = torch.combinations(torch.arange(pool.size(1)), 3)
    code = (pool[:, triples] * torch.tensor([1, 2, 4])[None, None, :, None]).sum(2)
    collisions = (code[..., None] == code.unsqueeze(-2)).sum((-1, -2))
    return triples[collisions.argmin(1)]


def buy(model, h, x, y, mode):
    h = h.clone()
    n = len(h)
    rows = torch.arange(n)
    used = torch.zeros(x.shape[:2], dtype=torch.bool)
    planned = separate(x) if mode == "separate" else None
    picks = []
    for t in range(3):
        if mode == "uncertain":
            p = predict(model, h, x)
            idx = (p * (1 - p)).sum(-1).masked_fill(used, -1).argmax(-1)
        elif mode == "fixed":
            idx = torch.full((n,), t)
        else:
            idx = planned[:, t]
        if used[rows, idx].any():
            raise ValueError("repurchase")
        used[rows, idx] = True
        picks.append(idx)
        teach(h, t, x[rows, idx], y[rows, idx])
    return h, torch.stack(picks, 1)


def consistent_suffix(h):
    """Keep all evidence unless the paid examples rule out a common permutation."""

    # A permutation exists iff the multisets of column signatures agree.
    def feasible(count):
        rows = h[:, -count:, :16]
        sig = (rows * (2 ** torch.arange(count))[None, :, None]).sum(1)
        return (sig[:, :8].sort(1).values == sig[:, 8:].sort(1).values).all(-1)

    reset = ~feasible(3) & feasible(1)
    keep_two = feasible(2)
    result = h.clone()
    result[reset, :11] = 0
    result[reset & ~keep_two, 11] = 0
    return result, reset


def switch_teacher(y, gold, key):
    # A new permutation independent of the old output ordering.
    g = torch.Generator().manual_seed(key + 30000)
    perm = torch.rand(len(y), 8, generator=g).argsort(-1)
    return tuple(t.gather(2, perm[:, None, :].expand_as(t)) for t in (y, gold))


def preserve_count(p, q):
    """Decode under the known permutation invariant, independent of answers."""
    rank = p.argsort(dim=-1, descending=True, stable=True).argsort(-1)
    return (rank < (q > 0).sum(-1, keepdim=True)).float()


def credible_change(h, flag):
    """An individual count violation is evidence against a pure rule switch."""
    paid = h[:, 10:]
    return flag & (paid[:, :, :8].sum(-1) == paid[:, :, 8:16].sum(-1)).all(-1)


def refresh(h, pool, replies, indices, flag):
    """After an inconsistency, buy two new examples. Never revisit an input."""
    rows = flag.nonzero().flatten()
    h1, h2 = h.clone(), h.clone()
    used = torch.zeros(pool.shape[:2], dtype=torch.bool)
    used.scatter_(1, indices, True)
    remaining = torch.arange(pool.size(1)).expand_as(used)[~used].reshape(len(h), -1)
    pairs = torch.combinations(torch.arange(remaining.size(1)), 2)
    options = remaining[rows][:, pairs]
    a, b = pool[rows[:, None, None], options].unbind(2)
    sig = h[rows, -1, None, :8] + 2 * a + 4 * b
    collisions = (sig[..., None] == sig.unsqueeze(-2)).sum((-1, -2))
    best = options[torch.arange(len(rows)), collisions.argmin(1)]
    for state, choice in ((h1, best), (h2, options[:, 0])):
        state[rows, :10] = 0
        state[rows, 10] = h[rows, 12]
        state[rows, 11:, :8] = pool[rows[:, None], choice]
        state[rows, 11:, 8:16] = replies[rows[:, None], choice]
    return h1, h2


def words(model, base, *, rotation=False):
    out = {}
    cases = {
        7: ("stay", "Stable rearrangement"),
        8: ("switch", "Changed mapping, fixed width"),
        9: ("two", "Two rules"),
        10: ("third", "Third rule"),
        11: ("rare", "Singleton return"),
        12: ("alternating", "Recurring rules"),
        13: ("rare", "Positive replies only"),
        14: ("rare", "All replies"),
        15: ("stay", "Switch before last purchase"),
        16: ("third", "Active selection"),
        17: ("independent", "Independent history"),
        18: ("two", "Switch before second purchase"),
        32: ("rare", "30% noisy demonstrations"),
    }
    for i, (panel, title) in cases.items():
        key = base + (14 if i == 13 else i)
        h, x, y, q, gold = episode(key, 128, panel)
        if i in (7, 8, 9, 10, 11, 12):
            h[:, 4:10] = 0
        if i == 13:
            h[:, 4:10] *= h[:, 4:10, 18:19] > 0
        if i in (15, 18):
            # Switch the rule on a fixed turn, regardless of the purchase policy. Earlier feedback
            # belongs to the old task. The new rule is an independent permutation.
            if rotation:
                switched, gold = y.roll(1, -1), gold.roll(1, -1)
            else:
                switched, gold = switch_teacher(y, gold, key)
        arms = {}
        details = {}
        for mode in ("fixed", "uncertain", "separate"):
            labels = y
            if i in (15, 18):
                # Shift only the replies delivered on/after the change.
                received = h.clone()
                used = torch.zeros(x.shape[:2], dtype=torch.bool)
                rows = torch.arange(len(h))
                choices = []
                plan = separate(x)
                for t in range(3):
                    if mode == "uncertain":
                        p = predict(model, received, x)
                        idx = (p * (1 - p)).sum(-1).masked_fill(used, -1).argmax(-1)
                    else:
                        idx = (
                            plan[:, t]
                            if mode == "separate"
                            else torch.full((len(h),), t)
                        )
                    used[rows, idx] = True
                    reply = y[rows, idx]
                    teach(
                        received,
                        t,
                        x[rows, idx],
                        switched[rows, idx] if t >= (2 if i == 15 else 1) else reply,
                    )
                    choices.append(idx)
                indices = torch.stack(choices, 1)
            else:
                if i == 32:
                    mask = (
                        torch.rand(
                            y.shape, generator=torch.Generator().manual_seed(key + 900)
                        )
                        < 0.3
                    )
                    labels = torch.where(mask, -y, y)
                received, indices = buy(model, h, x, labels, mode)
            pred = predict(model, received, q)
            arms[mode] = pred
            if mode == "uncertain":
                trimmed, flag = consistent_suffix(received)
                details["resets"] = int(flag.sum())
                arms["suffix"] = predict(model, trimmed, q)
                arms["count"] = preserve_count(pred, q)
                arms["suffix_count"] = preserve_count(arms["suffix"], q)
                post = switched if i in (15, 18) else labels
                active, fixed = refresh(received, x, post, indices, flag)
                details["extra_purchases"] = 2 * int(flag.sum())
                arms["refresh"] = predict(model, active, q)
                arms["refresh_fixed"] = predict(model, fixed, q)
                trusted = credible_change(received, flag)
                details["guarded_purchases"] = 2 * int(trusted.sum())
                # The two paid arms above acquire the same pair when trusted.
                # No answer from a skipped purchase can enter the guarded policy.
                for source, key_name in (
                    ("refresh", "guarded"),
                    ("refresh_fixed", "guarded_fixed"),
                ):
                    guarded = torch.where(trusted[:, None, None], arms[source], pred)
                    arms[key_name] = preserve_count(guarded, q)
                last = received.clone()
                last[:, :12] = 0
                arms["last"] = predict(model, last, q)
                confidence = torch.maximum(pred, 1 - pred).prod(-1)
                accept = confidence >= 0.8
                wrong = ~((pred > 0.5) == gold.bool()).all(-1)
                details.update(
                    accepted=int(accept.sum()),
                    wrong_accepted=int((accept & wrong).sum()),
                    brier=float((pred - gold).square().mean()),
                )
            details[mode] = indices.tolist()
        out[i] = record(title, arms, gold, details=details)
    return out


def wiring(model, base):
    x, y = [], []
    for i in range(64):
        edges, actual, root, replies = dia19_study.world(
            dia19_study.BLOCKS[i % 4], base + i
        )
        # A restricted 8-root public feature bank and five unseen interventions.
        for node in range(10):
            actions = [0, 1, 5, 6, 7, 8, 9]
            x.append(
                [
                    [(dia19_study.simulate(edges, r, a) >> node) & 1 for r in range(8)]
                    for a in actions
                ]
            )
            y.append(
                [
                    (
                        (replies[a] if a < 2 else dia19_study.simulate(actual, root, a))
                        >> node
                    )
                    & 1
                    for a in actions
                ]
            )
    x, y = torch.tensor(x).float(), torch.tensor(y).float()
    p = read_binary(model, x, y[:, :2])

    def pack(v):
        return v.reshape(64, 10, 5).transpose(1, 2)

    err = (x[:, :2] != y[:, :2, None]).sum(1)
    selected = err.argsort(dim=1, stable=True)[:, :4]
    top = x.gather(-1, selected[:, None].expand(-1, 7, -1))
    balanced = read_binary(model, torch.cat([top, 1 - top], -1), y[:, :2])
    return record(
        "Causal intervention masks",
        {
            "direct": pack(p),
            "balanced": pack(balanced),
            "vote": pack(x[:, 2:].mean(-1)),
        },
        pack(y[:, 2:]),
    )


def temporal(model, block):
    def delegate(h, q):
        return (predict(model, h, q),)

    specs = {
        20: ("permutation", "janus", "history"),
        21: ("fanout", "hundred", "birth"),
        22: ("fanout", "lookahead", "greedy"),
        23: ("reversal", "override", "equal"),
        24: ("gradual", "adaptive", "cold"),
        25: ("periodic", "periodic", "cold"),
        26: ("variable", "cautious", "periodic"),
        27: ("broken", "fallback", "periodic"),
        28: ("long", "template", "cold"),
        29: ("offset", "compact", "template"),
        30: ("change", "renew", "compact"),
        31: ("missing", "renew", "compact"),
    }
    rows = {
        i: {"title": f"{p} / {a} vs {b}", "scores": {}}
        for i, (p, a, b) in specs.items()
    }
    raw = []
    for k in range(4):
        j = 400 + block * 10 + k
        r1 = milestone3.lifetime(delegate, j, False)
        r2 = dia24.lifetime(delegate, j, False, reset=True)
        r3 = dia26.lifetime(
            delegate, j, False, compact=True, renewal=True, sweep_id=5 + 4 * block
        )
        raw.append((r1, r2, r3))
        for i, (panel, a, b) in specs.items():
            row = (r1 if i < 24 else r2 if i < 26 else r3)["panels"][panel]
            for arm in (a, b):
                if i == 22:
                    c, n = row["plan"][arm], 16 * 8
                elif i < 26:
                    c = row["scores"][arm][1]["correct"]
                    n = 16 * 8 if i < 24 else 32 * 8
                else:
                    seq = row["scores"][arm][1]["trajectory"]
                    if i in (30, 31):
                        seq = seq[32:]
                    c, n = sum(seq), len(seq) * 8
                r = rows[i]["scores"].setdefault(
                    arm, {"correct": 0, "n": 0, "per_history": []}
                )
                r["correct"] += c
                r["n"] += n
                r["per_history"].append(c)
    return rows, raw


def library():
    x = bits(torch.arange(256)).bool()
    features = [x]
    for width in range(2, 7):
        cols = x[:, torch.combinations(torch.arange(8), width)]
        features.extend((cols.all(-1), cols.any(-1), cols.sum(-1) % 2 == 1))
    return torch.cat(features, 1).float()


def candidates(bank, order, y):
    # Select functions using the seven purchased labels only.
    pred = bank[order[:, :7]]
    errors = (pred != y[..., None]).sum(1)
    chosen = errors.argsort(dim=1, stable=True)[:, :4]
    q = bank[order[..., None], chosen[:, None, :]]
    return torch.cat([q, 1 - q], -1)


def boolean_worlds(i, base, n=64):
    orders, truth = [], []
    for j in range(n):
        seed = base + 1000 * i + j
        rng = random.Random(seed)
        if i < 35:
            _, t, _, _ = dia33.world("balanced" if i == 33 else "parity", seed)
        elif i == 35:
            t = dia35.make_target("stress", rng)[-1][2]
        else:
            leaves = rng.sample(dia33.LEAVES, 6 if i == 36 else 5)
            node = leaves[0]
            for leaf in leaves[1:]:
                node = dia33.join(node, leaf, rng.choice(tuple(dia33.OPS)))
            t = node[2]
        order = rng.sample(range(256), 256)
        orders.append(order)
        truth.append([(t >> v) & 1 for v in order])
    return torch.tensor(orders), torch.tensor(truth).float()


def audits(x, support):
    # Leave each label out before measuring surprise.
    idx = torch.tensor([[j for j in range(7) if j != k] for k in range(7)])
    sim = (x[:, :7, None] == x[:, None, :7]).float().mean(-1)
    scores = []
    for k, other in enumerate(idx):
        weights = (sim[:, k, other] * 5).softmax(-1)
        pred = (weights * support[:, other]).sum(-1)
        scores.append((pred - support[:, k]).abs())
    return torch.stack(scores, 1).argmax(1)


def logic(model, base):
    bank = library()
    out = {}
    for i, title in enumerate(
        [
            "Balanced",
            "Parity",
            "Mixed operators",
            "Six inputs",
            "Active coverage",
            "Late error",
            "Echoed errors",
            "Early and late errors",
            "Source change",
            "Intermittent sources",
        ],
        33,
    ):
        order, truth = boolean_worlds(i, base)
        n = len(order)
        rows = torch.arange(n)
        g = torch.Generator().manual_seed(base + i)
        if i == 37:
            # Four labels followed by three input-only choices from a fresh pool.
            idx = separate(bits(order[:, 4:12]) * 2 - 1) + 4
            pos = torch.arange(256).expand(n, -1).clone()
            pos[rows[:, None], idx] = -1
            perm = torch.cat(
                [pos[:, :4], idx, pos[:, 4:][pos[:, 4:] >= 0].view(n, -1)], 1
            )
            order, truth = order.gather(1, perm), truth.gather(1, perm)
        x = bits(order)
        support = truth[:, :7].clone()
        if i in (38, 39, 40):
            support[:, 5] = 1 - support[:, 5]
        if i == 39:
            support[:, 6] = 1 - support[:, 6]
        if i == 40:
            support[::2, 1] = 1 - support[::2, 1]
        if i == 41:
            source = torch.randint(2, (n,), generator=g)
            bad = (rows >= n // 2) == source.bool()
            support[bad, 5] = 1 - support[bad, 5]
        if i == 42:
            source = torch.rand(n, generator=g) < 0.75
            bad = (source ^ (rows >= n // 2)) & (torch.rand(n, generator=g) < 0.6)
            pos = torch.randint(7, (n,), generator=g)
            support[bad, pos[bad]] = 1 - support[bad, pos[bad]]
        features = candidates(bank, order, support)
        arms = {
            "direct": read_binary(model, x, support),
            "hybrid": read_binary(model, features, support),
            "vote": features[:, 7:, :4].mean(-1),
        }
        extra = {}
        if i == 42:
            choices = {
                "random": torch.randint(7, (n,), generator=g),
                "target": audits(x, support),
            }
            extra.update(faults=int(bad.sum()), source_a=int(source.sum()))
            errors = torch.rand(n, generator=g) < 0.25
            for condition, obs in [("stable", truth[:, :7]), ("intermittent", support)]:
                arms[condition] = read_binary(model, candidates(bank, order, obs), obs)
                for method, idx in choices.items():
                    if condition == "stable" and method == "target":
                        idx = audits(x, obs)
                    for rate in (0, 25):
                        tag = f"{condition}_{method}_{rate}"
                        corrected = obs.clone()
                        right = truth[rows, idx]
                        reply = torch.where(errors, 1 - right, right) if rate else right
                        corrected[rows, idx] = reply
                        arms[tag] = read_binary(
                            model, candidates(bank, order, corrected), corrected
                        )
                        extra[tag] = {
                            "checks": n,
                            "false": int(
                                (
                                    (reply != obs[rows, idx])
                                    & (obs[rows, idx] == right)
                                ).sum()
                            ),
                            "fixed": int(
                                ((reply == right) & (obs[rows, idx] != right)).sum()
                            ),
                        }
        out[i] = record(title, arms, truth[:, 7:], audit=extra)
    return out


def screen(model, block):
    base = 930000000 + block * 1000000
    out = early(model, base)
    out.update(words(model, base, rotation=block == 0))
    out[19] = wiring(model, base)
    times, raw = temporal(model, block)
    out.update(times)
    out.update(logic(model, base))
    if set(out) != set(range(1, 43)):
        raise RuntimeError("missing study")
    return {"studies": out, "lifetimes": raw}

"""Public inference and question choice. The teacher lives in dia16_study."""

import numpy as np

from experiments.dia03.active import Forecast, observe
from experiments.dia03.active_study import require
from experiments.dia13 import mappings
from experiments.dia14_15 import condition, encode

ARMS = (
    "filter",
    "last",
    "fast",
    "size",
    "equal",
    "rerank",
    "entropy",
    "detect",
    "value",
)


def word(i):
    return format(i, "08b").translate(str.maketrans("01", "rs"))


def table(words, orders):
    bits = (np.array([encode(x) for x in words])[:, None] >> np.arange(7, -1, -1)) & 1
    return np.packbits(bits.astype("uint8")[:, orders], axis=-1).squeeze(-1)


def mask(values, reply):
    positive = next((q for q, r in reply.items() if r == "1"), None)
    if positive:
        return values == encode(positive)
    return ~np.isin(values, [encode(q) for q in reply if q])


def normalize(x):
    total = x.sum()
    return x / total if total else x


def entropy(p):
    p = p[p > 0]
    return -float(p @ np.log2(p))


class Belief:
    def __init__(self, prior, prefix):
        require(len(prior) == 4 and len(prefix) == 2, "invalid prefix")
        self.forecast = Forecast(prior)
        self.prefix = prefix
        self.memory = prior
        for x, reply in prefix:
            self.memory = observe(self.memory, x, reply, "within")
        groups = {}
        orders = []
        for ids, rows in self.forecast.groups.items():
            start = len(orders)
            orders.extend(order for order, _ in mappings(rows))
            groups[ids] = slice(start, len(orders))
        self.orders = np.array(orders, dtype=np.uint8)
        self.prior = np.zeros(len(orders))
        for ids, s in groups.items():
            self.prior[s] = self.forecast.weights[ids] / (s.stop - s.start)
        self.prior = normalize(self.prior)
        a, b = table([x for x, _ in prefix], self.orders)
        first = mask(a, prefix[0][1])
        second = mask(b, prefix[1][1])
        self.prefix_masks = [first, second]
        both = first & second
        likelihood = {g: (first[s].mean(), both[s].mean()) for g, s in groups.items()}
        self.post = {}
        for mode in ("size", "equal"):
            continuing = np.zeros(len(orders))
            late = np.zeros(len(orders))
            for mass, split in self.forecast.beam:
                for g in split:
                    prior_g = len(g) / 4 if mode == "size" else 1 / len(split)
                    s = groups[g]
                    unit = mass * prior_g / (s.stop - s.start)
                    continuing[s] += unit * (1 if len(split) == 1 else 0.5) * both[s]
                    for old in split:
                        if old == g:
                            continue
                        # Same prior on the original group, uniform transition
                        # to another group when the mapping changes.
                        factor = (
                            mass
                            * 0.25
                            * (len(old) / 4 if mode == "size" else 1 / len(split))
                        )
                        factor /= (len(split) - 1) * (s.stop - s.start)
                        continuing[s] += factor * likelihood[old][0] * second[s]
                        late[s] += factor * likelihood[old][1]
            self.post[mode] = continuing + late
        self.late = late
        self.continuing = continuing

    def choices(self, pool, frozen):
        require(
            len(pool) == 10 and len(set(pool)) == 10 and frozen[0] in pool,
            "pool mismatch",
        )
        pred = table(pool, self.orders)
        w = normalize(self.post["equal"])
        if not w.any():
            w = self.prior
        scores = []
        for x, col in zip(pool, pred, strict=True):
            hist = np.bincount(col, weights=w, minlength=256)
            candidates = [i for i in range(1, 255) if i.bit_count() == x.count("s")]
            best = sorted(candidates, key=lambda i: -round(float(hist[i]), 12))[:6]
            lookup = np.full(256, 6)
            lookup[best] = np.arange(6)
            outcome = lookup[col]
            reply_entropy = entropy(np.bincount(outcome, weights=w))
            # P(reply) entropy minus expected entropy given switch status.
            mi = reply_entropy
            total = self.post["equal"].sum()
            for branch in (self.continuing, self.late):
                if branch.sum():
                    mi -= (
                        branch.sum()
                        / total
                        * entropy(np.bincount(outcome, weights=normalize(branch)))
                    )
            # Sum joint answer and reply masses at the best answer per reply.
            value = 0.0
            for target in pred:
                joint = np.bincount(
                    256 * outcome + target, weights=w, minlength=7 * 256
                ).reshape(7, 256)
                value += joint.max(axis=1).sum() / len(pool)
            scores.append(
                {
                    "choice": [x, [word(i) for i in best]],
                    "entropy": reply_entropy,
                    "detect": mi,
                    "value": value,
                }
            )
        choices = {"rerank": scores[pool.index(frozen[0])]["choice"]}
        for mode in ("entropy", "detect", "value"):
            choices[mode] = max(scores, key=lambda item: round(item[mode], 12))[
                "choice"
            ]
        return choices, scores

    def weights(self, x, reply):
        observe(self.memory, x, reply, "within")
        end = mask(table([x], self.orders)[0], reply)
        allowed = np.array([*self.prefix_masks, end])
        reference = condition(self.prior, allowed, allowed)[0]
        fast = self.prior
        for row in allowed:
            fast = normalize((0.5 * fast + 0.5 * self.prior) * row)
        return {
            "filter": reference["filter"],
            "last": reference["last"],
            "fast": fast,
            "size": self.post["size"] * end,
            "equal": self.post["equal"] * end,
        }

    def rank(self, weights, queries, order_table, ties):
        if not weights.any():
            return [r[0] for r in ties]
        result = []
        for col, rank in zip(order_table, ties, strict=True):
            p = normalize(np.bincount(col, weights=weights, minlength=256))
            result.append(max(rank, key=lambda q: round(float(p[encode(q)]), 12)))
        return result

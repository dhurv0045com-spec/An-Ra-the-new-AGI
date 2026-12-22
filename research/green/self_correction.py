"""CPU evidence checks and exact-view exceptions for protected neural memory."""

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .consolidate import ElasticMemory
else:
    from consolidate import ElasticMemory


class CorrectingMemory(nn.Module):
    """Own an ElasticMemory. Use predict for passive recall and check for active recall."""

    def __init__(self, bank):
        super().__init__()
        if type(bank) is not ElasticMemory:
            raise TypeError("requires ElasticMemory")
        self.bank = bank
        self.register_buffer("views", torch.empty(0, 16))
        self.register_buffer("answers", torch.empty(0, dtype=torch.int16))

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in self.state_dict().values())

    @classmethod
    def restore(cls, net, state, threshold=0.79):
        raw = {k[5:]: v for k, v in state.items() if k.startswith("bank.")}
        count = len(state["answers"])
        if count:
            slots = (ElasticMemory.LIMIT - 3856 - count * 66) // 51
            if slots < 1 or len(raw["keys"]) != slots or int(raw["cursor"][0]) > slots:
                raise ValueError("invalid correction allocation")
            missing = ElasticMemory.MAX_ROUTES - slots
            for name in ("keys", "refs", "codes"):
                pad = (0, 0, 0, missing) if name == "keys" else (0, missing)
                raw[name] = F.pad(raw[name], pad, value=-1 if name == "refs" else 0)
        obj = cls(ElasticMemory.restore(net, raw, threshold))
        if count:
            obj._resize(slots)
            obj.views = torch.empty(count, 16)
            obj.answers = torch.empty(count, dtype=torch.int16)
        obj.load_state_dict(state)
        if (
            not torch.isfinite(obj.views).all()
            or (obj.answers < -1).any()
            or (obj.answers > 255).any()
            or len(obj.views.unique(dim=0)) != count
        ):
            raise ValueError("invalid correction data")
        return obj

    def _resize(self, slots):
        for name in ("keys", "refs", "codes"):
            setattr(self.bank, name, getattr(self.bank, name)[:slots].clone())
        self.bank.MAX_ROUTES = slots

    def _find(self, x):
        return (self.views == x).all(1).nonzero().flatten()

    @torch.no_grad()
    def predict(self, x):
        out = self.bank.predict(x)
        for i, view in enumerate(x):
            match = self._find(view)
            if len(match):
                code = int(self.answers[match[0]])
                out[i] = -1 if code < 0 else (code >> torch.tensor([6, 4, 2, 0])) & 3
        return out

    def _remember(self, x, rule):
        # Each exact observation costs 64 bytes plus a signed two-byte code.
        slots = (self.bank.LIMIT - 3856 - 66 * (len(self.views) + 1)) // 51
        if slots < int(self.bank.cursor[0]):
            return False
        if not self.bank.merged:
            self.bank.consolidate()
        if self.bank.hypotheses.numel():
            self.bank._expand()
        self._resize(slots)
        self.views = torch.cat((self.views, x))
        code = rule @ torch.tensor([64, 16, 4, 1])
        self.answers = torch.cat((self.answers, code.short().reshape(1)))
        assert self.nbytes() <= self.bank.LIMIT
        return True

    @torch.no_grad()
    def inspect_view(self, view):
        """Return a risk ranking and the most informative first state to check."""
        x = view.reshape(1, 16)
        z = self.bank.encode(x)
        match = self._find(x)
        if len(match):
            return (3.0 if self.answers[match[0]] < 0 else 0.0), 0
        scores = self.bank.route_scores(z)[0]
        idx = (
            ((scores >= self.bank.threshold) & (self.bank.refs >= 0))
            .nonzero()
            .flatten()
        )
        if not len(idx):
            return 2.0, 0
        rules = self.bank.rule_table()[self.bank.refs[idx].long()].unique(dim=0)
        freq = F.one_hot(rules, 4).float().mean(0)
        entropy = -torch.special.xlogy(freq, freq).sum(1)
        return float(len(rules) > 1) + 1 - float(scores[idx[0]]), int(entropy.argmax())

    @torch.no_grad()
    def audit_hits(self, views, ask, budget):
        """Spend a shared clean-query budget on risky answered views.
        ask(row, state) receives a batch position and a state, never a context ID.
        """
        if not isinstance(budget, int) or budget < 0:
            raise ValueError("invalid batch budget")
        hits = (self.predict(views)[:, 0] >= 0).nonzero().flatten().tolist()
        ranked = sorted(
            hits, key=lambda i: self.inspect_view(views[i])[0], reverse=True
        )
        results = {}
        for i in ranked[: budget // 4]:
            results[i] = self.check(views[i], lambda state, i=i: ask(i, state))
        return results

    @torch.no_grad()
    def check(self, view, ask, budget=4, noise=0.0, confidence=0.999):
        """Audit even a confident hit. Return (rule or None, status, query count).

        Assume independent symmetric evidence noise. Noisy results are session-only.
        A clean contradictory observation quarantines a previously verified exception.
        """
        if (
            not isinstance(budget, int)
            or budget < 0
            or not 0 <= noise < 0.75
            or not 0.5 < confidence <= 1
            or view.dtype != torch.float32
        ):
            raise ValueError("invalid evidence settings or view type")
        x = view.reshape(1, 16)
        previous = self.predict(x)[0]
        _, first = self.inspect_view(x)
        weights = torch.full((4, 4), 0.25, dtype=torch.float64)
        contradicted = False
        q = 0
        while q < budget:
            state = (
                first
                if not q
                else int((-torch.special.xlogy(weights, weights)).sum(1).argmax())
            )
            y = ask(state)
            if y not in range(4):
                raise ValueError("bad evidence")
            q += 1
            if previous[state] >= 0 and previous[state] != y:
                contradicted = True
            weights[state] *= torch.where(
                torch.arange(4) == int(y), 1 - noise, noise / 3
            ).double()
            weights[state] /= weights[state].sum()
            if weights.max(1).values.prod() >= confidence:
                break
        if weights.max(1).values.prod() < confidence:
            return (
                None,
                "contradiction" if contradicted and not noise else "uncertain",
                q,
            )
        rule = weights.argmax(1)
        if torch.equal(rule, previous):
            if not noise and not len(self._find(x)) and not self._remember(x, rule):
                return rule, "verified_unpinned", q
            return rule, "verified", q
        if noise:
            return rule, "provisional", q
        match = self._find(x)
        if len(match):
            self.answers[match[0]] = -1
            return rule, "ambiguous", q
        if previous[0] < 0:
            action, _, _ = self.bank._store(self.bank.encode(x), rule, q, False)
            if action in ("grow", "reuse"):
                self._remember(x, rule)
            return rule, action, q
        return rule, "corrected" if self._remember(x, rule) else "temporary", q

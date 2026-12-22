"""Read-only generalization from verified sensor observations."""

import torch

if __package__:
    from .self_correction import CorrectingMemory
else:
    from self_correction import CorrectingMemory


class TransferMemory(CorrectingMemory):
    """Reuse a correction checkpoint without allocating any new persistent tensors."""

    @torch.no_grad()
    def _proposals(self, x, support=2, minimum=0.80, margin=0.0):
        """Rank by weakest supporting similarity and veto conflicting neighbors."""
        base = self.predict(x)
        offers = []
        if len(self.views) < support:
            return base, offers
        z = self.bank.encode(x)
        scores = z @ self.bank.encode(self.views).T
        anchor = self.bank.route_scores(z).masked_fill(self.bank.refs < 0, -2).amax(1)
        for i, row in enumerate(scores):
            # Preserve exact pins, quarantines, misses and original route anchors.
            if base[i, 0] < 0 or anchor[i] >= 0.99999 or len(self._find(x[i])):
                continue
            values, ids = row.topk(support)
            code = self.answers[ids[0]]
            if code < 0 or values[-1] < minimum or (self.answers[ids] != code).any():
                continue
            other = row[self.answers != code]
            gap = values[-1] - (other.max() if len(other) else -1)
            if gap <= margin:
                continue
            rule = (int(code) >> torch.tensor([6, 4, 2, 0])) & 3
            different = (rule != base[i]).nonzero().flatten()
            if len(different):
                offers.append((float(gap), i, rule, int(different[0])))
        offers.sort(key=lambda t: -t[0])
        return base, offers

    @torch.no_grad()
    def transfer(self, x, ask=None, budget=0, *, fallback=True):
        """Return predictions and a trace. ask(row, state) must supply clean evidence.

        No budget leaves the original answers intact. One question can disprove
        the old rule but cannot certify a whole new rule. Never persist a proposal.
        """
        if type(budget) is not int or budget < 0 or (budget and not callable(ask)):
            raise ValueError("expected nonnegative budget and clean evidence callback")
        if not budget:
            return self.predict(x), {}
        out, offers = self._proposals(x)
        if fallback and len(offers) < budget:
            used = {t[1] for t in offers}
            _, singles = self._proposals(x, support=1)
            offers.extend(t for t in singles if t[1] not in used)
        trace = {}
        for _, i, rule, state in offers[:budget]:
            y = ask(i, state)
            if y not in range(4):
                raise ValueError("bad evidence")
            accepted = int(rule[state]) == y
            if accepted:
                out[i] = rule
            trace[i] = (state, accepted)
        return out, trace

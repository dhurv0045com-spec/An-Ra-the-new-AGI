"""Lossless on four-state transition outputs. CPU, protected oldest-match routing."""

import torch
from torch.nn import functional as F

if __package__:
    from .neural_memory import NeuralMemory
else:
    from neural_memory import NeuralMemory


class ConsolidatingMemory(NeuralMemory):
    LIMIT = 14336
    CAPACITY = 45

    def __init__(self, net, threshold=0.79):
        super().__init__(net, 22, 12, threshold, "protected", True)
        self.register_buffer("codes", torch.empty(0, dtype=torch.uint8))
        if self.nbytes() > self.LIMIT:
            raise ValueError("encoder exceeds memory budget")

    @property
    def merged(self):
        return self.codes.numel() != 0

    def route_limit(self):
        return self.CAPACITY

    def key_table(self):
        return F.pad(self.keys, (0, 4)) if self.merged else self.keys

    def route_scores(self, z):
        # Preserve the original 22-wide GEMM shape even at threshold boundaries.
        if not self.merged:
            return super().route_scores(z)
        padded = F.pad(self.key_table(), (0, 0, 0, (-len(self.keys)) % 22))
        return torch.cat([z @ chunk.T for chunk in padded.split(22)], 1)[
            :, : len(self.keys)
        ]

    def rule_table(self):
        if not self.merged:
            return super().rule_table()
        basis = super().rule_table()[0]
        return self.candidates()[self.codes.long()][:, basis]

    def _layout(self):
        self.hidden = torch.zeros(1, 4, 8, dtype=torch.int8)
        self.output = torch.zeros(1, 8, 4, dtype=torch.int8)
        self.refs = torch.full((self.CAPACITY,), -1, dtype=torch.int8)
        self.keys = torch.zeros(self.CAPACITY, 12)
        self.codes = torch.zeros(self.CAPACITY, dtype=torch.uint8)

    @classmethod
    def restore(cls, net, state, threshold=0.79):
        """Load either a compact protected checkpoint or this class's state_dict."""
        m = cls(net, threshold)
        state = dict(state)
        state.setdefault("codes", torch.empty(0, dtype=torch.uint8))
        if state["codes"].numel():
            m._layout()
            if state["codes"].numel() > m.CAPACITY and isinstance(m, ElasticMemory):
                m._expand()
        m.load_state_dict(state, strict=True)
        s, k = map(int, m.cursor)
        if not 0 <= k <= s <= len(m.keys) or k > (len(m.codes) if m.merged else 12):
            raise ValueError("invalid checkpoint sizes")
        if set(m.refs[:s].tolist()) != set(range(k)) or (m.refs[s:] != -1).any():
            raise ValueError("invalid checkpoint references")
        return m

    @torch.no_grad()
    def _compile(self, rules):
        # Each input has one column of outputs across all skills. Equal columns
        # can share a latent state. A later skill may split such an equivalence.
        signatures, latent = torch.unique(rules.T, dim=0, return_inverse=True)
        w, v = self.train_skill(latent)
        maps = F.pad(signatures.T, (0, 4 - len(signatures)))
        codes = (maps @ torch.tensor([64, 16, 4, 1])).to(torch.uint8)
        actual = ((w.float() / 32).tanh() @ (v.float() / 32)).argmax(1)
        if not torch.equal(self.candidates()[codes.long()][:, actual], rules):
            raise RuntimeError("unsafe consolidation")
        return w, v, codes

    @torch.no_grad()
    def consolidate(self):
        """Reclaim physical slots after validating all prior state transitions."""
        s, k = map(int, self.cursor)
        if self.merged or not k:
            return False
        if self.keys[:, 12:].count_nonzero():
            raise ValueError("nonzero key padding")
        rules = super().rule_table()[:k]
        w, v, codes = self._compile(rules)
        keys = self.keys[:s, :12].clone()
        refs = self.refs[:s].clone()
        self._layout()
        self.hidden[0].copy_(w)
        self.output[0].copy_(v)
        self.codes[:k].copy_(codes)
        self.keys[:s].copy_(keys)
        self.refs[:s].copy_(refs)
        return True

    @torch.no_grad()
    def _store(self, z, labels, q, rejected):
        s, k = map(int, self.cursor)
        if s == self.route_limit():
            return "route_full", q, rejected
        if not self.merged:
            if s < len(self.keys):
                result = super()._store(z, labels, q, rejected)
                if result[0] != "skill_full":
                    return result
            self.consolidate()
        if s == len(self.keys):
            self._expand()
        rules = self.rule_table()[:k]
        matches = (rules == labels).all(1).nonzero().flatten()
        if len(matches):
            index = int(matches[0])
            action = "reuse"
        else:
            index = k
            combined = torch.cat((rules, labels[None]))
            basis = super().rule_table()[0]
            mapping = torch.zeros(4, dtype=torch.long)
            for i in range(4):
                mapping[basis[i]] = labels[i]
            if torch.equal(mapping[basis], labels):
                self.codes[k] = (mapping @ torch.tensor([64, 16, 4, 1])).to(torch.uint8)
            else:
                w, v, codes = self._compile(combined)
                self.hidden[0].copy_(w)
                self.output[0].copy_(v)
                self.codes[: k + 1].copy_(codes)
            self.cursor[1] += 1
            action = "grow"
        self.keys[s].copy_(z[0, :12])
        self.refs[s] = index
        self.cursor[0] += 1
        return action, q, rejected


class ElasticMemory(ConsolidatingMemory):
    # Rebuild a deterministic table only when the second expansion is needed.
    MAX_ROUTES = 205

    def route_limit(self):
        return self.MAX_ROUTES

    def candidates(self):
        if self.hypotheses.numel():
            return self.hypotheses
        return (torch.arange(256)[:, None] >> torch.tensor([6, 4, 2, 0])) & 3

    def rule_table(self):
        if self.hypotheses.numel():
            return super().rule_table()
        # Decode only the stored output maps during inference.
        basis = NeuralMemory.rule_table(self)[0]
        return (self.codes.long()[:, None] >> (6 - 2 * basis)) & 3

    def _expand(self):
        if not self.merged or len(self.keys) != self.CAPACITY:
            raise RuntimeError("invalid expansion")
        extra = self.MAX_ROUTES - len(self.keys)
        self.hypotheses = torch.empty(0, dtype=torch.long)
        self.refs = F.pad(self.refs.short(), (0, extra), value=-1)
        self.keys = F.pad(self.keys, (0, 0, 0, extra))
        self.codes = F.pad(self.codes, (0, extra))
        assert self.nbytes() <= self.LIMIT

"""Extended Xavier memory with an independent fixed ceiling for verified views."""

import torch
from torch.nn import functional as F

from .consolidate import ElasticMemory
from .source_trust import SourceTrustMemory


class XavierMemory(SourceTrustMemory):
    MAX_PINS = 4096
    MAX_BYTES = 14336 + 66 * MAX_PINS

    def _remember(self, x, rule):
        if len(self.views) >= self.MAX_PINS:
            return False
        self.views = torch.cat((self.views, x))
        code = rule @ torch.tensor([64, 16, 4, 1])
        self.answers = torch.cat((self.answers, code.short().reshape(1)))
        return True

    def check(self, view, ask, budget=4, noise=0.0, confidence=0.999):
        rule, status, q = super().check(view, ask, budget, noise, confidence)
        if (
            status == "route_full"
            and not noise
            and self._remember(view.reshape(1, 16), rule)
        ):
            status = "archived"
        return rule, status, q

    @classmethod
    def restore(cls, net, state, threshold=0.79):
        # Older correction checkpoints traded unused route slots for pins.
        # Restore those slots before loading the compact bank.
        raw = dict(state)
        views = raw.pop("views")
        answers = raw.pop("answers")
        count = len(answers)
        if (
            count > cls.MAX_PINS
            or views.shape != (count, 16)
            or answers.shape != (count,)
            or views.dtype != torch.float32
            or answers.dtype != torch.int16
            or not torch.isfinite(views).all()
            or (answers < -1).any()
            or (answers > 255).any()
            or len(views.unique(dim=0)) != count
        ):
            raise ValueError("invalid Xavier archive")
        if not raw["bank.hypotheses"].numel():
            missing = ElasticMemory.MAX_ROUTES - len(raw["bank.keys"])
            if missing < 0:
                raise ValueError("oversized bank")
            for name in ("keys", "refs", "codes"):
                key = "bank." + name
                pad = (0, 0, 0, missing) if name == "keys" else (0, missing)
                raw[key] = F.pad(raw[key], pad, value=-1 if name == "refs" else 0)
        raw["views"] = views[:0]
        raw["answers"] = answers[:0]
        base = SourceTrustMemory.restore(net, raw, threshold)
        obj = cls(base.bank)
        obj.history.copy_(base.history)
        obj.views = views.clone()
        obj.answers = answers.clone()
        return obj

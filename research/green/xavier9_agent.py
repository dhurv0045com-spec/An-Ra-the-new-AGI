"""Xavier 9 agent with the Xavier 7 planner, tracker and optional online learning."""

from operator import index

import torch

from .xavier7 import Xavier7
from .xavier9 import Xavier9Core, load_xavier9


class Xavier9(Xavier7):
    FORMAT = "xavier-9"
    CORE = Xavier9Core
    CALIBRATE_AFTER_READ = True

    @classmethod
    def from_core_checkpoint(cls, path, device="cpu"):
        core = load_xavier9(path, device, None)["module"]
        return cls(core=core, device=device)

    def observe_online(self, view, action=None, *, adapt_mode="frozen", **kwargs):
        """Default to sensor adaptation alone. Reject invalid input before updating."""
        if (action is None) != (self.tracker.previous is None):
            raise ValueError("only the initial frame must omit the action")
        if action is not None and index(action) not in range(8):
            raise ValueError("expected action 0..7")
        if view.numel() != 16 or not torch.isfinite(view).all():
            raise ValueError("expected a finite 16-channel observation")
        return super().observe_online(view, action, adapt_mode=adapt_mode, **kwargs)

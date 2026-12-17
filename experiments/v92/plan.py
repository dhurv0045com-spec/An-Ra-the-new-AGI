"""Immutable public screening registry. No outcome-dependent allocation."""

from dataclasses import asdict, dataclass

from gauntlet.contracts import canonical_sha256

from . import decision, memory, operators, thinking

SEEDS = (421, 463, 509)
TASKS = {
    "decision": decision,
    "memory": memory,
    "operators": operators,
    "thinking": thinking,
}
BATCH = {"decision": 4, "operators": 32, "memory": 32, "thinking": 64}
# Use each trained controller for all four allocations. Never count policies as separate fits.
SCHEDULE = (
    ("operators", "finite", operators.ARMS, 1024, 0.03),
    ("memory", "S9", memory.ARMS, 1024, 0.001),
    ("thinking", "sensor", ("adaptive",), 1024, 0.002),
    ("decision", "S9", decision.ARMS, 1024, 0.0001),
    ("decision", "S20", decision.ARMS, 2560, 0.0001),
)


@dataclass(frozen=True)
class Job:
    track: str
    scale: str
    arm: str
    seed: int
    updates: int
    lr: float

    @property
    def id(self):
        return f"{self.track}-{self.scale}-{self.arm}-{self.seed}"

    @property
    def optimizer(self):
        return "muon_v3" if self.arm == "bound_muon" else "adamw"


JOBS = tuple(
    Job(t, scale, arm, seed, count, lr)
    for t, scale, arms, count, lr in SCHEDULE
    for seed in SEEDS
    for arm in arms
)
BY_ID = {j.id: j for j in JOBS}
PROTOCOL = canonical_sha256(
    {
        "version": "9.2-dev-1",
        "batch": BATCH,
        "seeds": SEEDS,
        "jobs": [asdict(j) for j in JOBS],
        "microbatches": 2,
        "precision": "fp32",
        "weight_decay": 0.01,
        "clip": 1.0,
        "phase_boundary": 512,
        "checkpoint_stride": 128,
    }
)

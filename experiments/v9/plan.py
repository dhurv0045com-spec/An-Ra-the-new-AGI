"""Preregistered 70 + 40 factorial design. No fitted-model selection."""
from dataclasses import asdict, dataclass
from itertools import product

from anra_v5.palantiri import SessionJob
from gauntlet.contracts import canonical_sha256

SEEDS = (41, 73, 109, 151, 197)
LEGACY = ("old", "remove", "detach")


@dataclass(frozen=True)
class Job:
    stage: str
    mode: str
    schedule: str
    seed: int
    paired: bool = False

    @property
    def scale(self):
        return "S9" if self.stage == "A" else "S20"

    @property
    def signature(self):
        return f"{self.stage}-{self.mode}-{self.schedule}-{'pair' if self.paired else 'ce'}"

    @property
    def id(self):
        return f"{self.signature}-{self.seed}"

    @property
    def nominee(self):
        return self.schedule == "S1" and self.mode in ("full", "free")

    def session(self, remaining):
        return SessionJob(self.id, self.mode, self.seed, self.seed, remaining,
                          session=self.stage, extra={**asdict(self), "profile_group": self.scale})


JOBS = tuple(Job("A", mode, schedule, seed) for seed, schedule, mode in
             product(SEEDS, ("S0", "S1"), (*LEGACY, "raw", "free", "full", "cents"))) + tuple(
    Job("B", mode, schedule, seed, pair) for seed, schedule, mode, pair in
    product(SEEDS, ("fixed", "variable"), ("free", "full"), (False, True)))
BY_ID = {j.id: j for j in JOBS}
UPDATES = 384
PROTOCOL = canonical_sha256(dict(jobs=[asdict(j) for j in JOBS], updates=UPDATES,
                                 batch=16, micro=8, lr=1e-4, weight_decay=.01, version=1))

PARTS = ("A1", "A2", "B1", "B2")


def part(job):
    if job.stage == "A":
        return "A1" if job.schedule == "S0" else "A2"
    return "B1" if job.schedule == "fixed" else "B2"


def scope(name):
    return [j for j in JOBS if part(j) == name]

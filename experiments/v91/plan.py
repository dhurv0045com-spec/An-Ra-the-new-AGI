"""Ordered, outcome-independent cohorts. Additional compute buys paired replications."""

from dataclasses import asdict, dataclass
from itertools import product

from anra_v5.palantiri import SessionJob
from gauntlet.contracts import canonical_sha256

SEEDS = (223, 251, 277, 307, 347)
BRIDGE = ("random", "matched", "fixed", "full")
RICH = (
    "raw",
    "matched",
    "full",
    "cents",
    "paired",
    "scale",
    "permuted",
    "fixed",
    "byte_value",
    "numeric",
    "sham",
    "value",
)
PRIMARY = ("value", "numeric")
BLOCKS = ("bridge", "core", "rep1", "rep2", "rep3")
CURVE = (96, 192, 384, 768, 1536, 2560, 4096, 6144, 8192)


@dataclass(frozen=True)
class Job:
    block: str
    mode: str
    seed: int
    updates: int

    @property
    def scale(self):
        return "S9" if self.block == "bridge" else "S20"

    @property
    def id(self):
        return f"{self.block}-{self.mode}-{self.seed}"

    @property
    def nominee(self):
        return self.block == "core" and self.mode in (*PRIMARY, "byte_value", "sham", "full")

    def session(self, remaining):
        return SessionJob(
            self.id,
            self.mode,
            self.seed,
            self.seed,
            remaining,
            session=self.block,
            extra={**asdict(self), "profile_group": self.scale},
        )


def cohort(block, modes, seeds, updates):
    return tuple(Job(block, m, s, updates) for s, m in product(seeds, modes))


CORE = cohort("bridge", BRIDGE, SEEDS, 1536) + cohort("core", RICH, SEEDS, 2560)
EXTRA = tuple(
    j for i in range(1, 4) for j in cohort(f"rep{i}", PRIMARY, [s + 1000 * i for s in SEEDS], 8192)
)
JOBS = CORE + EXTRA
BY_ID = {j.id: j for j in JOBS}
REQUIRED = {j.id for j in CORE}
NOMINEES = tuple(j for j in CORE if j.nominee)
PROTOCOL = canonical_sha256(
    {
        "jobs": [asdict(j) for j in JOBS],
        "curve": CURVE,
        "confirm": [j.id for j in NOMINEES],
        "primary": PRIMARY,
        "batch": 16,
        "micro": 8,
        "version": "9.1",
        "lr": 1e-4,
        "weight_decay": 0.01,
        "seconds": 36000,
        "reserve": 1500,
        "pairs_per_family": 192,
    }
)

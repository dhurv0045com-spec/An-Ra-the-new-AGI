"""Public registry. Selection fixed from V9.2 S20 regret before observing V9.3."""

from dataclasses import asdict, dataclass

from gauntlet.contracts import canonical_sha256

from .parents import HASHES

SEEDS = (601, 617, 643)
OLD = dict(zip(SEEDS, (421, 463, 509), strict=True))
TOP = ("value", "raw", "byte_value")
FROZEN = ("split_value", "numeric", "value", "raw")
TRANSFER = (
    "catalyst",
    "hidden",
    "direct",
    "prefix",
    "mispaired",
    "histogram",
    "replay",
    "reset",
    "weights_only",
    "donor",
    "donor_sham",
)
BATCH = {"mix": 4, "transfer": 16, "calibration": 0}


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
    def parents(self):
        if self.track == "mix" or self.scale == "tiny":
            return {}
        old = OLD[self.seed]
        base = self.arm if self.track == "calibration" else "value"
        names = [f"decision-S20-{base}-{old}"]
        if self.arm in ("donor", "donor_sham"):
            names.append(f"operators-finite-bound_prefix-{old}")
        return {k: HASHES[k] for k in names}


def factorial(arms):
    return tuple(k + suffix for k in arms for suffix in ("", "_combo"))


SCHEDULE = (
    ("calibration", "S20", FROZEN, 0, 0.0),
    ("transfer", "S20", TRANSFER, 1536, 0.0001),
    ("mix", "S20", factorial((*TOP, "numeric")), 2560, 0.0001),
    ("mix", "S50", factorial(TOP), 2560, 0.0001),
)
JOBS = tuple(
    Job(t, s, a, seed, n, lr)
    for t, s, arms, n, lr in SCHEDULE
    for seed in SEEDS
    for a in arms
)
BY_ID = {j.id: j for j in JOBS}
PROTOCOL = canonical_sha256(
    {
        "version": "9.3-1",
        "jobs": [asdict(j) for j in JOBS],
        "parents": HASHES,
        "batch": BATCH,
        "microbatches": 2,
        "adamw_decay": 0.01,
        "clip": 1.0,
        "precision": "fp32",
        "stride": 128,
        "composition_depth_counts": [11, 45, 128, 128, 128],
        "old": {str(k): v for k, v in OLD.items()},
    }
)

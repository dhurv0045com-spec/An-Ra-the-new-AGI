"""Each volume has independent archive lineage, no cross-volume resume."""

import os
from dataclasses import asdict, dataclass

from gauntlet.contracts import canonical_sha256

from . import memory, operators, parents

SEEDS = (701, 727, 751)
OLD = dict(zip(SEEDS, (601, 617, 643), strict=True))
BATCH = {"frozen": 0, "op": 16, "mix": 4, "memory": 32, "budget": 8}
VOLUME = os.getenv("V94_VOLUME", "core")


@dataclass(frozen=True)
class Job:
    track: str
    scale: str
    arm: str
    seed: int
    updates: int
    lr: float = 0.0001
    optimizer: str = "adamw"

    @property
    def id(self):
        return f"{self.track}-{self.scale}-{self.arm}-{self.seed}"

    @property
    def parents(self):
        if self.scale == "tiny":
            return {}
        if self.track == "frozen":
            key = f"mix-{self.scale}-{self.arm}-{OLD[self.seed]}"
        elif self.track == "op" and self.arm not in ("scratch", "random_frozen"):
            key = f"mix-{self.scale}-byte_value_combo-{OLD[self.seed]}"
        else:
            return {}
        return {key: parents.HASHES[key]}

    @property
    def variant(self):
        return "combo" if self.arm in ("low", "high", "muon") else self.arm

    @property
    def probes(self):
        if self.track == "op":
            b = self.updates // 2
            return [
                b + i
                for i in (0, 1, 4, 16, 32, 64, 128, 192, 384)
                if b + i < self.updates
            ]
        if self.track == "mix":
            return [x for x in (2560, 5120) if x < self.updates]
        if self.track == "budget":
            return [x for x in (2560, 8192, 30518, 61036, 91553) if x < self.updates]
        return []


CORE = (
    "terminal",
    "terminal_dense",
    "shared",
    "dense",
    "sham",
    "gru",
    "slots",
    "rotated",
    "histogram",
    "final_vector",
    "reverse",
    "terminal_reverse",
    "exchange",
    "direct",
    "hidden",
    "reconstruct",
    "wrong",
)
REST = tuple(a for a in operators.ARMS if a not in CORE)


def jobs(volume):
    if volume == "core":
        for seed in SEEDS:
            for scale in ("S20", "S50"):
                for key in sorted(parents.HASHES):
                    if key.startswith("mix-" + scale + "-") and key.endswith(
                        "-" + str(OLD[seed])
                    ):
                        yield Job("frozen", scale, key.split("-")[2], seed, 0, 0.0)
        for seed in SEEDS:
            for arm in CORE:
                yield Job("op", "S20", arm, seed, 1536)
    elif volume == "retention":
        for seed in SEEDS:
            for arm in REST:
                yield Job("op", "S20", arm, seed, 1536)
            for arm in memory.ARMS:
                yield Job("memory", "small", arm, seed, 1024)
        for seed in SEEDS:
            for arm in (
                "terminal_dense",
                "dense",
                "primitive",
                "protected",
                "staged",
                "shuffled",
            ):
                yield Job("op", "S50", arm, seed, 1536)
    elif volume == "scale":
        for scale in ("S20", "S50"):
            for seed in SEEDS:
                for arm in ("base", "balance", "digits", "combo", "muon"):
                    yield Job(
                        "mix",
                        scale,
                        arm,
                        seed,
                        8192 if arm == "combo" else 2560,
                        optimizer="muon_v3" if arm == "muon" else "adamw",
                    )
    elif volume == "geometry":
        for seed in SEEDS:
            for arm in ("low", "high", "cosine", "init"):
                yield Job(
                    "mix",
                    "S50",
                    arm,
                    seed,
                    5120,
                    {"low": 3e-5, "high": 3e-4}.get(arm, 1e-4),
                )
    elif volume == "billion":
        for opt in ("adamw", "muon_v3"):
            yield Job("budget", "S50", opt, 701, 122071, optimizer=opt)
    else:
        raise ValueError(volume)


VOLUMES = ("core", "retention", "scale", "geometry", "billion")
JOBS = tuple(jobs(VOLUME))
BY_ID = {j.id: j for j in JOBS}
PROTOCOL = canonical_sha256(
    {
        "version": "94a",
        "volume": VOLUME,
        "jobs": [asdict(j) for j in JOBS],
        "parents": parents.HASHES,
        "batch": BATCH,
        "micro": 2,
    }
)

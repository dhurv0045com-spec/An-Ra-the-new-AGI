"""Each volume is an immutable, resumable unit. Replication and scale require evidence."""

from . import donors, retention

VOLUMES = ("discovery", "donors", "retention", "byte", "replication", "scale")
DISCOVERY = (
    "hybrid",
    "shared",
    "registers",
    "unstructured",
    "dependency",
    "hybrid_first",
    "hybrid_random",
    "hybrid_fixed",
    "raw_content",
    "raw_relative",
    "raw_sham",
    "raw_fixed",
    "demo_pointer",
    "demo_pointer_sham",
    "demo_pool",
    "demo_pair",
    "demo_center",
    "demo_kernel",
    "demo_unpaired",
    "demo_shuffled",
    "demo_kernel_first",
    "demo_kernel_random",
    "demo_direct",
)
REPEAT = (
    "hybrid",
    "registers",
    "dependency",
    "hybrid_first",
    "hybrid_random",
    "raw_content",
    "raw_relative",
    "raw_sham",
    "demo_pointer",
    "demo_pointer_sham",
    "demo_pool",
    "demo_pair",
    "demo_center",
    "demo_kernel",
    "demo_direct",
)
SCALE = ("demo_center", "demo_pair", "raw_content", "raw_relative")
SEEDS = (701, 727, 751, 773, 797)


def registry(volume, tiny=False):
    if volume not in VOLUMES:
        raise ValueError(volume)
    track = {"donors": "donor", "retention": "retention", "byte": "byte"}.get(
        volume, "program"
    )
    arms = {
        "discovery": DISCOVERY,
        "donors": donors.variants(),
        "retention": retention.variants(),
        "byte": ("combo_low", "combo_base", "balance_low", "digits_low"),
        "replication": REPEAT,
        "scale": SCALE,
    }[volume]
    seeds = (
        (601, 617, 643)
        if track == "retention"
        else (7, 19, 41)
        if track == "donor"
        else SEEDS[: 5 if volume == "replication" else 3]
    )
    scale = {
        "discovery": "S9",
        "donors": "S9",
        "retention": "S20",
        "byte": "S20",
        "replication": "S20",
        "scale": "S50",
    }[volume]
    jobs = {}
    for seed in seeds:
        for arm in arms:
            key = f"{volume}-{arm}-{seed}"
            steps = {"program": 2048, "retention": 2048, "byte": 8192, "donor": 384}[
                track
            ]
            jobs[key] = {
                "id": key,
                "volume": volume,
                "track": track,
                "arm": arm,
                "seed": seed,
                "updates": 4 if tiny else steps,
                "batch": 2
                if tiny
                else {"program": 16, "retention": 8, "byte": 4, "donor": 8}[track],
                "tiny": tiny,
                "scale": "tiny" if tiny else scale,
            }
    return jobs

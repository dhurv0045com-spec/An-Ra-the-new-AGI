"""Render the packaged design guide without launching an experiment."""

from hashlib import sha256
from importlib.resources import files


def design_guide(focus=()):
    raw = files(__package__).joinpath("EXPERIMENT_DESIGN.md").read_bytes()
    _, *sections = raw.decode("utf-8").split("\n## ")
    catalog, checks = {}, {}
    for section in sections:
        title, _, body = section.partition("\n")
        key, description = title.split(" | ", 1)
        if key in catalog or not body.strip():
            raise ValueError(f"Invalid design section {key}")
        catalog[key] = description
        checks[key] = body.strip()
    selected = list(dict.fromkeys(["core", *focus]))
    unknown = set(selected) - catalog.keys()
    if unknown:
        raise ValueError(
            f"Unknown design focus {sorted(unknown)}. Choose from {list(catalog)}"
        )
    return {
        "guide": "anra_v5/planthir/EXPERIMENT_DESIGN.md",
        "sha256": sha256(raw).hexdigest(),
        "available": catalog,
        "selected": {key: checks[key] for key in selected},
        "status": "GUIDANCE_ONLY",
    }

"""Reproducible offline source selection for the Nova Kaggle notebook."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GATES = (
    "brief --focus core measurement",
    "design --focus core measurement delivery",
    "doctor",
    "shield",
    "scientific-shield",
    "level9-shield",
    "level10-shield",
    "check-ivil-subject --self-check",
    "--help",
    "selfcheck",
    "calibrate-v4",
    "calibrate-ivil",
)


def boot(out):
    import sys

    out.mkdir(parents=True, exist_ok=True)
    for i, cmd in enumerate(GATES):
        log = out / f"{cmd.split()[0]}.log"
        module = "anra_v5.palantiri" if i < 8 else "gauntlet"
        with log.open("w", encoding="utf8") as f:
            run = subprocess.run(
                [sys.executable, "-m", module, *cmd.split()],
                stdout=f,
                stderr=subprocess.STDOUT,
                timeout=420,
                check=False,
                cwd=ROOT,
            )
        if run.returncode:
            raise RuntimeError(
                f"{cmd} failed\n"
                + log.read_text(encoding="utf8", errors="replace")[-1300:]
            )
        print("Passed", cmd, flush=True)


def files():
    paths = set()
    for folder in (
        "anra_v5",
        "gauntlet",
        "research/planthir",
        "experiments/nova",
        "experiments/meridian",
        "experiments/echo",
        "experiments/janus_unified",
        "elendril",
        *[p.name for p in ROOT.glob("v5_*") if p.is_dir()],
    ):
        paths.update(
            p
            for p in (ROOT / folder).rglob("*")
            if p.is_file()
            and p.suffix
            in {".py", ".json", ".yaml", ".toml", ".md", ".jsonl", ".txt", ".csv"}
            and "__pycache__" not in p.parts
        )
    for pattern in [
        "v5*.py",
        "*agent*.md",
        "*AGENT*.md",
        "*AGENTS*.md",
        "pyproject.toml",
        "tools/*nova*.py",
        "tools/run_united42.py",
        "tools/elendril_v6_export.py",
        "tests/test_nova*.py",
        "docs/BALAH/*NOVA*.md",
        "Experiment Result/BALAH/NOVA*.json",
    ]:
        paths.update(ROOT.glob(pattern))
    data = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in sorted(paths)}
    data.update({"experiments/__init__.py": b"", "tools/__init__.py": b""})
    return data


def materialize(dst):
    content = files()
    for k, v in content.items():
        p = dst / k
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_bytes(v)
    print(len(content), sum(map(len, content.values())))


if __name__ == "__main__":
    import sys

    materialize(Path(sys.argv[1]))

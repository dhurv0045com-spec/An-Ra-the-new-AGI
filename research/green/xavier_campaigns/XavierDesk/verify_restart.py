"""Test disk-backed recall across separate worker processes on public demo files."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path


def child(folder, phase):
    from discovery_job import Discovery
    from tool_registry import BASE
    from tool_search import Skills

    item = dict(
        file=str(BASE / "Sample" / "products.csv"),
        column="Product",
        pairs=[
            ("  Moon BASE  ", "moon-base"),
            ("Rain Day", "rain-day"),
            ("  MARS 7 ", "mars-7"),
        ],
    )
    jobs = [
        item,
        dict(item, pairs=[("Cool Space", "COOL SPACE"), ("Hi", "HI")]),
        dict(item, pairs=[("AbC7", "7CbA"), ("Mark", "kraM")]),
    ]
    job = Discovery(None, jobs[phase % 3], folder)
    if phase < 3:
        assert not job.reused
        job.run(job.token)
    else:
        assert job.reused
        assert len(Skills(folder / "Reports" / "Skills").read()) == 3
        assert job.answers[0] == "moon-base" and job.answers[-1] == "orbit-test"
    print(
        json.dumps(
            dict(step=phase, recipe=job.path, reused=job.reused, probes=job.probes)
        )
    )


if __name__ == "__main__":
    if len(sys.argv) == 3:
        child(Path(sys.argv[1]), int(sys.argv[2]))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            data = []
            for phase in range(4):
                rec = subprocess.check_output(
                    [
                        sys.executable,
                        "-B",
                        str(Path(__file__).resolve()),
                        tmp,
                        str(phase),
                    ],
                    text=True,
                )
                data.append(json.loads(rec))
                print(data[-1], flush=True)
            Path(__file__).with_name("discovery_restart.json").write_text(
                json.dumps(data, indent=2)
            )

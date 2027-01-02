"""Strict, read-only loader for the ten Janus Nova v2 RESUME checkpoints."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import torch

from janus_nova_two.campaign import CURRICULUM_VERSION, _build_job_plan, _build_model

ARCHIVE = Path(__file__).resolve().parents[3] / "BALAH_JANUS_NOVA12_RESUME.zip"
SOURCE = "95cca694f6ea53576ce6a59a1049e0006d30f2c5"
SHA = "41ab92e1e88aee534044fa5135c757e18b9bca4dbde6aa7b6fcb1ecced492015"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


class Campaign:
    def __init__(self, path=ARCHIVE):
        self.path = Path(path)
        check(
            file_hash(self.path) == SHA, "Expected the January deep v2 RESUME archive"
        )
        with ZipFile(path) as z:
            self.status = json.loads(z.read("FINAL_STATUS.json"))
            self.jobs = {}
            jobs = _build_job_plan("full", "s20_s50_s100")
            check(
                self.status["source_commit"] == SOURCE and len(z.namelist()) == 21,
                "archive version",
            )
            for j, s in zip(jobs, self.status["jobs"], strict=True):
                key = j["job_id"]
                rec = json.loads(z.read(f"jobs/{key}/DONE.json"))
                check(all(rec[k] == v for k, v in s.items()), key)
                check(
                    all(
                        j[k] == rec[k]
                        for k in ("arch", "tier", "sham", "seed", "job_id")
                    ),
                    key,
                )
                check(
                    rec["curriculum_version"] == CURRICULUM_VERSION
                    and rec["stage0_passed"]
                    and rec["stage0_counts"]["PASS"] == 10,
                    key,
                )
                check(
                    rec["successful_updates"] == j["p1_steps"] + j["p2_steps"]
                    and rec["training_metadata"]["effective_batch_size"]
                    == j["bs"] * j["grad_accum"],
                    key,
                )
                self.jobs[key] = rec

    def load(self, key, device="cpu"):
        rec = self.jobs[key]
        with ZipFile(self.path) as z:
            name = f"jobs/{key}/{key}_fp16.pt"
            check(z.getinfo(name).file_size == rec["checkpoint_bytes"], key)
            with io.BytesIO(z.read(name)) as f:
                state = torch.load(f, weights_only=True, map_location="cpu")
        model = _build_model(
            rec["tier"], rec["arch"], sham_mode=rec["sham"], device=torch.device("cpu")
        )
        check(
            state["spec"] == model.spec.to_dict()
            and all(state[k] == rec[k] for k in ("tier", "arch", "sham")),
            key,
        )
        sd = state["state_dict"]
        check(torch.equal(sd["lm_head.weight"], sd["embed.weight"]), "untied weights")
        check(
            all(
                t.dtype == torch.float16
                and all(
                    torch.isfinite(chunk).all() for chunk in t.flatten().split(1048576)
                )
                for t in sd.values()
            ),
            "invalid weight",
        )
        model.load_state_dict(sd, strict=True)
        check(model.parameter_count() == rec["param_count"], key)
        return model.eval().to(device)

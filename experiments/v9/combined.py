"""One V9 invocation, one shared deadline, one rolling pair of verified archives."""
import json
import os
from pathlib import Path
import time
from zipfile import ZipFile

from anra_v5.palantiri import write_json_safe

from .delivery import previous, restore
from .plan import BY_ID, PARTS, PROTOCOL, scope
from .train import load

FULL = "ELENDRIL_V9_FULL.zip"


def locate(inputs, dest, explicit=None):
    if explicit:
        path = Path(explicit)
        if not path.is_file() or path.name != FULL:
            raise ValueError(f"RESUME_INPUT must point to {FULL}")
        return path
    if (dest/FULL).is_file():
        return dest/FULL
    matches = sorted(inputs.rglob(FULL))
    if len(matches) > 1:
        raise ValueError("Multiple V9 recovery files. Set RESUME_INPUT to the newest verified FULL.")
    if not matches and (any(inputs.rglob("ELENDRIL_V9*_FULL.zip"))
                        or any(inputs.rglob("ELENDRIL_V9*_ANALYSIS.zip"))):
        raise ValueError(f"Expected {FULL} from the combined notebook. Refusing a silent restart.")
    return matches[0] if matches else None


def start(root, source, dest, inputs, tiny):
    cursor = root/"ACTIVE_STAGE.json"
    if not root.exists():
        archive = locate(inputs, dest, os.environ.get("PLANTHIR_RESUME_INPUT"))
        if archive:
            print("Verifying combined recovery", archive, flush=True)
            with ZipFile(archive) as z:
                if z.getinfo("INDEX.json").file_size > 2<<20:
                    raise ValueError("Oversized stage index")
                part = json.loads(z.read("INDEX.json"))["part"]
            if part not in PARTS:
                raise ValueError("Unrecognized recovery stage")
            restore(archive, root, part, source, tiny, combined=True)
            if load(cursor)["part"] != part:
                raise ValueError("Inconsistent recovery cursor")
            index = load(root/"INDEX.json")
            if index["stage_complete"] and part != PARTS[-1]:
                return PARTS.index(part)+1
        else:
            return 0
    state = load(cursor)
    if state["source"] != source or state["protocol"] != PROTOCOL or state["tiny"] != tiny:
        raise ValueError("Incompatible live campaign")
    return PARTS.index(state["part"])


def sequence(source, root, dest, inputs, deadline, run_stage, *, tiny=False):
    dest.mkdir(parents=True, exist_ok=True)
    offset = start(root, source, dest, inputs, tiny)
    for part in PARTS[offset:]:
        print(f"V9 {part} • {len(scope(part))} registered fits", flush=True)
        cursor = dict(source=source, protocol=PROTOCOL, part=part, tiny=tiny)
        write_json_safe(root/"ACTIVE_STAGE.json", cursor)
        write_json_safe(dest/"RUN_STATE.json", dict(cursor, status="RUNNING", deadline=deadline))
        result = run_stage(part, source, root, dest, inputs, deadline, combined=True)
        if (not result["delivery_verified"] or not result["combined"] or result["part"] != part
                or result["source"] != source or result["protocol"] != PROTOCOL
                or result["tiny"] != tiny or load(dest/"FINAL_STATUS.json") != result):
            raise ValueError("Unverified stage transition")
        expected = previous(part) | {j.id for j in scope(part)}
        if result["stage_complete"] and (set(result["completed"]) != expected or result["failures"]):
            raise ValueError("Stage completion disagrees with expected cohort")
        if result["status"] == "COMPLETE" and (part != "B2" or set(result["completed"]) != set(BY_ID)
                or not result["stage_complete"] or result["pending_confirmation"]):
            raise ValueError("Premature campaign completion")
        write_json_safe(dest/"RUN_STATE.json", dict(cursor, status=result["status"],
                        stage_complete=result["stage_complete"], completed=len(result["completed"])))
        if not result["stage_complete"] or part == "B2" or time.time() >= deadline:
            print("Study status", result["status"], "at", part, flush=True)
            return result
        print("Verified stage", part, "advancing automatically", flush=True)

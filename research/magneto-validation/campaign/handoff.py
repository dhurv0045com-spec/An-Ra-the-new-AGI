"""Export a portable Gauntlet v4 handoff for the representative X6 graft."""
import base64
import hashlib
import io
from pathlib import Path
import tempfile
import zipfile


def create(folder, j, device, source, smoke):
    if j["block_id"] != "X6" or j["architecture"] != "graft" or j["init_seed"] != 7:
        return None
    from anra_v5.planthir.gauntlet_bridge import GauntletBridge
    from gauntlet.v4 import IOContract
    import x6vend

    folder = Path(folder)
    runtime = Path(x6vend.__file__).resolve().parent
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(runtime.rglob("*.py")):
            z.writestr("x6vend/" + path.relative_to(runtime).as_posix(), path.read_bytes())
        z.writestr("magneto_historical_graft.py",
                   Path(__file__).with_name("historical_graft.py").read_bytes())
    blob = memory.getvalue()
    template = Path(__file__).with_name("x6_handoff_loader.py").read_text(encoding="utf8")
    template = template.replace('PAYLOAD = ""', 'PAYLOAD = ' + repr(base64.b85encode(blob).decode()))
    template = template.replace('PAYLOAD_SHA256 = ""',
                                'PAYLOAD_SHA256 = ' + repr(hashlib.sha256(blob).hexdigest()))
    with tempfile.TemporaryDirectory(prefix="magneto_handoff_") as tmp:
        loader = Path(tmp) / "magneto_x6_portable.py"
        loader.write_text(template, encoding="utf8")
        return GauntletBridge.export_v4_handoff_bundle(
            folder / "GAUNTLET_X6_HANDOFF.zip", model_id=j["job_id"],
            architecture_id="X6-graft", source_commit_sha=source,
            checkpoint_path=folder / "weights.pt", io_contract=IOContract(kind="byte_lm", max_new_tokens=40),
            loader_entrypoint="magneto_x6_portable:load_for_gauntlet",
            init_kwargs=dict(scale="tiny" if smoke else j["scale"], seed=j["init_seed"]),
            training_metadata=dict(device=str(device), smoke=bool(smoke), attempted_updates=4 if smoke else j["updates"]),
            snapshot_files=[loader], as_zip=True)

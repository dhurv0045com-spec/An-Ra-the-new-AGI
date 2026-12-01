"""Import the two audited acquisition leaves, without executing anything from the supplied archive."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

ARCHIVE = "0db2807617852f1346e27a6fcb1ffc8ca9f837f2167dc348f863c7bebc8028f9"
PILOT = {
    "G-rope-S3-7-1007":"b6d97cb6f841a2e04de11b99f9e588e76076d6917dbb63cadebd5ef1221faa86",
    "G-qios-S3-7-1007":"175b3dace7051c5918a63a976c84cd5ea46d7d578c7826c49c673b9949ec78f0",
}

def import_pilot(path,evidence):
    nested = "hexcore_results/delivery/HEXCORE_FULL.zip"
    with tempfile.TemporaryDirectory() as tmp:
        full=Path(tmp)/"bundle"
        with zipfile.ZipFile(path) as outer:
            if nested in outer.namelist():
                if outer.getinfo(nested).file_size!=73477215:
                    raise ValueError("different pilot archive")
                with outer.open(nested) as src,full.open("wb") as dst:
                    shutil.copyfileobj(src,dst)
            else:
                full=Path(path)
        if hashlib.sha256(full.read_bytes()).hexdigest()!=ARCHIVE:
            raise ValueError("pilot digest mismatch")
        with zipfile.ZipFile(full) as bundle:
            for job,sha in PILOT.items():
                target=Path(evidence)/job
                target.mkdir(parents=True,exist_ok=True)
                data=bundle.read(job+"/"+sha+".pt")
                if hashlib.sha256(data).hexdigest()!=sha: raise ValueError("invalid pilot leaf")
                temp=target/"pilot.tmp"
                temp.write_bytes(data)
                temp.replace(target/"pilot.pt")
                (target/"pilot.json").write_text(json.dumps({"job":job,"sha256":sha,"updates":1024,"archive_sha256":ARCHIVE,"source_commit":"79eb890d8fafb1cd48acb730f6fd680fbba0fdd8"}),encoding="utf-8")


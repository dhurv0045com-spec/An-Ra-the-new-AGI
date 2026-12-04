"""Extract both supplied ZIPs without executing their contents and catalog every file."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


def digest_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extract(source, destination, label, catalog):
    destination.mkdir(parents=True, exist_ok=True)
    total = 0
    files = {}
    with ZipFile(source) as archive:
        for member in archive.infolist():
            parts = PurePosixPath(member.filename).parts
            if (not parts or member.filename.startswith(("/", "\\")) or
                    "\\" in member.filename or ":" in member.filename or ".." in parts):
                raise ValueError(member.filename)
            path = destination.joinpath(*parts)
            if member.is_dir():
                path.mkdir(parents=True, exist_ok=True)
                continue
            if member.filename in files:
                raise ValueError("Duplicate file " + member.filename)
            path.parent.mkdir(parents=True, exist_ok=True)
            checksum = hashlib.sha256()
            with archive.open(member) as incoming, path.open("wb") as outgoing:
                while block := incoming.read(4 << 20):
                    checksum.update(block)
                    outgoing.write(block)
            length = path.stat().st_size
            assert length == member.file_size
            files[member.filename] = checksum.hexdigest()
            catalog.writerow([label, member.filename, length, checksum.hexdigest()])
            total += length
    result = dict(archive=source.name, archive_sha256=digest_file(source), bytes=source.stat().st_size,
                  entries=len(archive.infolist()), files=len(files), extracted_bytes=total)
    if label == "campaign":
        manifest = json.loads((destination/"BUNDLE_MANIFEST.json").read_text())
        for entry in manifest["files"]:
            assert files[entry["name"]] == entry["sha256"]
            assert (destination/entry["name"]).stat().st_size == entry["byte_size"]
        sums = (destination/"SHA256SUMS").read_text().splitlines()
        for line in sums:
            sha, name = line.split(maxsplit=1)
            assert files[name.strip().lstrip("*")] == sha
        result.update(manifest_verified=len(manifest["files"]), sums_verified=len(sums))
    else:
        src = next(destination.rglob("SOURCE_MANIFEST.json"))
        manifest = json.loads(src.read_text())
        for name, item in manifest["files"].items():
            assert files[(src.parent/name).relative_to(destination).as_posix()] == item["sha256"]
        result.update(source_objects_verified=len(manifest["files"]), source_commit=manifest["implementation"])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "followup", "destination", "report"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.report.mkdir(parents=True, exist_ok=True)
    with (args.report/"file_inventory.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("archive","member","bytes","sha256"))
        results = [extract(getattr(args, label), args.destination/label, label, writer)
                   for label in ("campaign", "followup")]
    (args.report/"integrity.json").write_text(json.dumps(results, indent=2)+"\n")

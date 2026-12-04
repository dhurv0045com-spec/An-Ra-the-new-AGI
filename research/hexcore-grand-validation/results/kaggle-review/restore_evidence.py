"""Check or restore all portable scientific evidence against the original ZIP member hashes."""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
import tarfile
from pathlib import Path


def validate(source, output=None):
    with (source/"file_inventory.csv").open() as f:
        inventory = {(r["archive"],r["member"]):r for r in csv.DictReader(f)}
    seen=set()
    def check(label, member, chunks):
        key=(label,member)
        expected=inventory[key]
        if key in seen:
            raise ValueError("Duplicate "+member)
        seen.add(key)
        dest=None
        if output:
            path=(output/label/member).resolve()
            if (output/label).resolve() not in path.parents:
                raise ValueError(member)
            path.parent.mkdir(parents=True,exist_ok=True)
            dest=path.open("wb")
        digest=hashlib.sha256()
        size=0
        try:
            for chunk in chunks:
                digest.update(chunk)
                size+=len(chunk)
                if dest:dest.write(chunk)
        finally:
            if dest:dest.close()
        if digest.hexdigest()!=expected["sha256"] or size!=int(expected["bytes"]):
            raise ValueError("File differs from supplied archive: "+member)
    evidence=source/"evidence"
    for row in json.loads((evidence/"index.json").read_text()):
        pack=evidence/row["pack"]
        with pack.open("rb") as file:
            if hashlib.file_digest(file,"sha256").hexdigest()!=row["sha256"]:
                raise ValueError(pack)
        with tarfile.open(pack,"r|xz") as tar:
            for file in tar:
                stream=tar.extractfile(file)
                check(pack.name.split("_")[0],file.name,iter(lambda:stream.read(1<<20),b""))
    pred=evidence/"predictions"
    for row in json.loads((pred/"map.json").read_text()):
        with gzip.open(pred/row["heads"],"rb") as h, gzip.open(pred/row["answers"],"rb") as a:
            def lines():
                for head,tail in itertools.zip_longest(h,a):
                    if head is None or tail is None:raise ValueError("Prediction row count mismatch")
                    yield head[:-1]+b","+tail
            check(row["archive"],row["member"],lines())
    expected={k for k in inventory if not k[1].endswith((".bin",".pt",".pyc")) and
              (k[0]=="campaign" or "/hexcore_followup/" in k[1] or k[1].endswith("/SOURCE_MANIFEST.json"))}
    assert expected==seen, (len(expected),len(seen))
    print(f"Verified {len(seen)} scientific evidence files byte for byte.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path)
    validate(Path(__file__).resolve().parent,p.parse_args().output)

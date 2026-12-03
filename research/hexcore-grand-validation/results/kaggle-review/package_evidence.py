"""Package original scientific evidence by archive and experiment group for Git transport."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import gzip
import tempfile
import json
from pathlib import Path
import tarfile


def split_predictions(path, target):
    # Identical worlds and labels are repeated across arms. Split at the final
    # comma without parsing or serializing JSON, preserving the original bytes.
    prefix_hash = hashlib.sha256()
    tails = bytearray()
    with tempfile.NamedTemporaryFile(dir=target, delete=False) as tmp:
        temp_path = Path(tmp.name)
        with gzip.GzipFile(filename="",mode="wb",fileobj=tmp,mtime=0,compresslevel=4) as stream, path.open("rb") as rows:
            for row in rows:
                head, tail = row.rsplit(b",",1)
                if not head.startswith(b"[") or not tail.endswith(b"]\n") or not tail[:-2].isdigit():
                    raise ValueError(f"Unexpected native prediction format in {path}")
                line = head+b"\n"
                prefix_hash.update(line)
                stream.write(line)
                tails.extend(tail)
    head_name = prefix_hash.hexdigest()+".heads.gz"
    if (target/head_name).exists():
        temp_path.unlink()
    else:
        temp_path.replace(target/head_name)
    tail_name = hashlib.sha256(tails).hexdigest()+".answers.gz"
    if not (target/tail_name).exists():
        (target/tail_name).write_bytes(gzip.compress(tails, compresslevel=9,mtime=0))
    return head_name,tail_name


def run(root,out):
    packs=defaultdict(list)
    predictions=[]
    columns=out/"predictions"
    columns.mkdir(parents=True,exist_ok=True)
    for label in ("campaign","followup"):
        src=root/label
        for path in sorted(src.rglob("*")):
            if not path.is_file() or path.suffix in (".bin",".pt",".pyc"):
                continue
            rel=path.relative_to(src).as_posix()
            if label=="followup":
                if "/hexcore_followup/" not in rel:
                    if not rel.endswith("/SOURCE_MANIFEST.json"):
                        continue
                    name="source_manifest"
                else:
                    rest=rel.split("/hexcore_followup/",1)[1].split("/")
                    name=rest[1] if rest[0]=="development" and len(rest)>2 else "summary"
            else:
                name=rel.split("/")[0] if "/" in rel else "summary"
            if name[1:2]=="-":
                seg=name.split("-")
                name=seg[0]+("_"+seg[-3] if seg[0]=="S" else "")
            if path.name.endswith("predictions.jsonl") and (name.startswith(("G","R","S","F","O"))):
                head,tail = split_predictions(path, columns)
                predictions.append(dict(archive=label,member=rel,heads=head,answers=tail))
            else:
                packs[label+"_"+name].append((path,rel))
    (columns/"map.json").write_text(json.dumps(predictions,indent=2)+"\n")
    out.mkdir(exist_ok=True)
    def pack(item):
        name,entries=item
        target=out/(name+".tar.xz")
        with tarfile.open(target,"w:xz",preset=1) as t:
            for path,rel in entries:
                info=tarfile.TarInfo(rel)
                info.size=path.stat().st_size
                with path.open("rb") as f:
                    t.addfile(info,f)
        with target.open("rb") as f:
            sha=hashlib.file_digest(f,"sha256").hexdigest()
        return dict(pack=target.name,files=len(entries),bytes=target.stat().st_size,sha256=sha)
    with ThreadPoolExecutor(max_workers=4) as pool:
        index=list(pool.map(pack,sorted(packs.items())))
    (out/"index.json").write_text(json.dumps(index,indent=2)+"\n")
    print(len(index),sum(r["files"] for r in index),sum(r["bytes"] for r in index),max(r["bytes"] for r in index))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("extracted",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.extracted,a.out)

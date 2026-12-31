"""Read a chosen local folder and publish new files only in the app's output folder."""

import hashlib
import json
import os
import re
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


def unsafe(p):
    s = p.lstat()
    return p.is_symlink() or bool(
        getattr(s, "st_file_attributes", 0) & (0x400 | 0x1000 | 0x40000 | 0x400000)
    )


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def group(p):
    ext = p.suffix.lower()
    for kind, extensions in (
        ("Images", ".jpeg .jpg .webp .png .gif .bmp .heic"),
        ("Documents", ".txt .pdf .docx .md .pptx .doc"),
        ("Tables", ".csv .xlsx .tsv"),
        ("Archives", ".zip .7z .tar .gz"),
        ("Audio", ".mp3 .wav .m4a"),
        ("Video", ".webm .mp4 .mov"),
    ):
        if ext in extensions.split():
            return kind
    return "Other"


def scan(root, hashes):
    rows = []
    skipped = size = 0
    if unsafe(root) or not root.is_dir():
        raise ValueError("Choose a local folder.")
    with os.scandir(root) as it:
        for entry in it:
            p = Path(entry.path)
            if (
                unsafe(p)
                or not entry.is_file(follow_symlinks=False)
                or p.name.startswith(".")
                or getattr(p.lstat(), "st_file_attributes", 0) & 6
            ):
                skipped += 1
                continue
            info = p.stat()
            size += info.st_size
            if len(rows) >= 500 or (hashes and size > 128 * 1024**2):
                raise ValueError(
                    "Choose a smaller folder. Limit 500 files, 128 MiB for hashing or copying."
                )
            rows.append(
                dict(
                    name=p.name,
                    group=group(p),
                    bytes=info.st_size,
                    modified=info.st_mtime_ns,
                    sha256=digest(p) if hashes else None,
                )
            )
    return sorted(rows, key=lambda x: x["name"]), skipped


def intent(q):
    q = q.lower().replace("’", "'")
    if re.search(
        r"\b(no|not|never|don't|dont|cannot|can't|stop|cancel|remove|delete|move|rename|overwrite|erase|upload|send|email|instead|except|exclude|only|skip)\b",
        q,
    ):
        return None
    if re.search(
        r"\b(duplicates?|dupes?|identical files|repeated files|same content)\b", q
    ):
        return "duplicates"
    if re.search(
        r"\b(organize|organise|sort|group|categorize|arrange|tidy)\b", q
    ) and re.search(
        r"\b(copies|type|files|extension|folder|documents|photos|images)\b", q
    ):
        return "copies"
    if re.search(
        r"\b(inventory|list (?:all |the |my )*files|file list|what(?:'s| is) in (?:this|the|my) folder|summarize (?:this|the|my) folder|how many files)\b",
        q,
    ):
        return "inventory"
    return None


class Workspace:
    def __init__(self, output):
        self.output = Path(output)
        self.root = None
        self.pending = None

    def choose(self, folder):
        p = Path(folder)
        if not p.is_dir() or unsafe(p):
            raise ValueError("Choose a regular local folder.")
        self.root = p.resolve()
        self.pending = None
        return f"Selected {self.root}. Ask me to list files, find duplicates or organize copies by type. I check the top level only."

    def plan(self, kind):
        self.pending = None
        if not self.root:
            return "Choose a folder with the Folder button first."
        rows, skipped = scan(self.root, kind != "inventory")
        groups = defaultdict(list)
        for r in rows:
            if r["sha256"]:
                groups[r["sha256"]].append(r["name"])
        duplicates = [names for names in groups.values() if len(names) > 1]
        counts = Counter(r["group"] for r in rows)
        preview = (
            f"I found {len(rows)} top-level files. Skipped {skipped} folders or excluded items. "
            + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
        )
        if kind == "duplicates":
            preview += (
                f"\n{len(duplicates)} identical groups. "
                + " | ".join(", ".join(x) for x in duplicates)[:500]
            )
        if not rows:
            return preview
        action = "save a JSON inventory"
        if kind == "duplicates":
            action = "save a JSON duplicate report"
        if kind == "copies":
            action = "copy all listed files into type folders and verify each copy"
        self.pending = dict(
            root=str(self.root),
            kind=kind,
            files=rows,
            skipped=skipped,
            duplicates=duplicates,
            action=action,
        )
        return preview + "\nClick Review to " + action + ". Originals stay in place."

    def execute(self, plan):
        if plan is not self.pending or plan is None:
            raise ValueError("Preview the task again.")
        self.pending = None
        kind = plan["kind"]
        items = plan["files"]
        if str(self.root) != plan["root"] or scan(self.root, kind != "inventory") != (
            items,
            plan["skipped"],
        ):
            raise ValueError("The folder changed. Check a fresh preview.")
        self.output.mkdir(exist_ok=True, parents=True)
        if unsafe(self.output):
            raise ValueError("Choose a regular output directory.")
        out = Path(
            tempfile.mkdtemp(
                prefix=datetime.now().strftime("Task-%Y%m%d-%H%M%S-"), dir=self.output
            )
        )
        if kind == "copies":
            for row in items:
                source = self.root / row["name"]
                dest = out / row["group"] / source.name
                dest.parent.mkdir(exist_ok=True)
                if unsafe(source) or unsafe(dest.parent):
                    raise ValueError("File or destination changed.")
                with source.open("rb") as a, dest.open("xb") as b:
                    b.write(a.read(row["bytes"] + 1))
                if digest(dest) != row["sha256"]:
                    raise ValueError("Copy verification failed.")
        path = out / "inventory.json"
        with path.open("x", encoding="utf8") as f:
            json.dump(plan, f, indent=2)
        if json.loads(path.read_text(encoding="utf8")) != plan:
            raise ValueError("Report verification failed.")
        return out

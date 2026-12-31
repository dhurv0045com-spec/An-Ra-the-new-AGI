"""Autonomous example-driven skill induction, followed by a verified file workflow."""

import csv
import hashlib
import io
import json
import secrets
import tempfile
from pathlib import Path

from joint_tasks import checked_json, safe_csv
from tool_registry import BASE, Registry
from tool_search import Search, Skills, choose
from workspace import unsafe


def targets(brain, goal, reg):
    """Ground a natural request in the discovered catalog, never in executable prose."""
    import torch

    if not goal or len(goal) > 260:
        raise ValueError("Describe one column change, or provide explicit examples.")

    # Give the language model handles, never file contents.
    cards = {
        key.split(".", 1)[1]: key
        for key in reg.tools
        if key.startswith("wasm.") or key.startswith("arrow.utf8")
    }
    if len(cards) != len(
        [k for k in reg.tools if k.startswith(("wasm.", "arrow.utf8"))]
    ):
        raise ValueError("Ambiguous plugin name. Supply examples instead.")
    catalog = json.dumps(list(cards))
    prompt = [
        {
            "role": "system",
            "content": "You are a function selector. Choose tool names ONLY from this list: "
            + catalog
            + ". Return only a JSON array of exact function names in order. Return [] if unsupported. Use utf8_trim_whitespace for trimming spaces on both sides. Never add an extra operation.",
        },
        {
            "role": "user",
            "content": "Select functions to reverse text and then lowercase.",
        },
        {"role": "assistant", "content": '["utf8_reverse","utf8_lower"]'},
        {"role": "user", "content": "Select functions for: " + goal},
    ]
    ids = brain.tok.apply_chat_template(
        prompt, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to("cuda")
    with torch.inference_mode():
        out = brain.net.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            do_sample=False,
            max_new_tokens=90,
            pad_token_id=brain.tok.eos_token_id,
        )
    raw = brain.tok.decode(out[0, ids.shape[-1] :], skip_special_tokens=True).strip()
    try:
        seq = json.loads(raw[raw.index("[") : raw.rindex("]") + 1])
    except ValueError:
        seq = None
    if (
        not isinstance(seq, list)
        or not 1 <= len(seq) <= 5
        or any(type(k) is not str or k not in cards for k in seq)
    ):
        raise ValueError(
            "I could not ground this request in the available tools. Give before and after examples."
        )
    names = tuple(cards[k] for k in seq)
    sample = (
        "  Red Fox  ",
        "MixED_Case7",
        "  cool Blue",
        "ABC xyz  ",
        "hi.#7_α ",
        "a/b-01",
        " x  y ",
        "ÅÉz3@+",
    )
    return list(zip(sample, reg.apply(names, sample))), names


def load_csv(src):
    if unsafe(src) or not src.is_file() or src.suffix.lower() != ".csv":
        raise ValueError("Choose a local CSV file.")
    with src.open("rb") as f:
        blob = f.read(2_000_001)
    if len(blob) > 2_000_000:
        raise ValueError("CSV exceeds 2 MB.")
    rows = []
    for row in csv.reader(
        io.StringIO(blob.decode("utf-8-sig"), newline=""), strict=True
    ):
        if (
            len(rows) > 2000
            or not 1 <= len(row) <= 100
            or (rows and len(row) != len(rows[0]))
        ):
            raise ValueError(
                "Use a rectangular UTF-8 CSV up to 2,000 data rows and 100 columns."
            )
        rows.append(row)
    if len(rows) < 2 or len(set(rows[0])) != len(rows[0]):
        raise ValueError("Expected unique column names and data rows.")
    return rows, hashlib.sha256(blob).hexdigest()


class Discovery:
    def __init__(self, brain, item, base=BASE, plugins=None):
        self.brain = brain
        self.src = Path(item["file"])
        self.output = Path(base) / "Reports" / "Learned"
        self.memory = Skills(Path(base) / "Reports" / "Skills")
        self.plugins = Path(plugins) if plugins else BASE / "Toolbox"
        self.header = item["column"]
        self.rows, self.stamp = load_csv(self.src)
        if self.header not in self.rows[0]:
            raise ValueError("Unknown column.")
        self.col = self.rows[0].index(self.header)
        self.inputs = tuple(row[self.col] for row in self.rows[1:])
        if any(len(s.encode()) > 1024 or "\x00" in s for s in self.inputs):
            raise ValueError("Selected cells must be text up to 1,024 bytes.")
        self.inferred = not item.get("pairs")
        reg = Registry(self.plugins)
        if self.inferred:
            pairs, proposal = targets(brain, item["question"].strip(), reg)
        else:
            pairs = item["pairs"]
        if not 2 <= len(pairs) <= 8 or not all(
            isinstance(p, (tuple, list))
            and len(p) == 2
            and all(type(v) is str for v in p)
            for p in pairs
        ):
            raise ValueError("Provide 2 to 8 example pairs.")
        source, goal = zip(*pairs)
        if len(set(source)) < 2:
            raise ValueError("Use at least two different examples.")
        if self.inferred:
            engine = Search(reg, self.memory, mode="distance")
            try:
                self.path = engine.solve(source, goal)
            except ValueError:
                self.path = proposal
            if reg.apply(self.path, self.inputs) != reg.apply(proposal, self.inputs):
                self.path = proposal
                engine.reused = False
            self.probes, self.reused = engine.probes, engine.reused
        else:
            self.path, self.probes, self.reused = choose(
                reg, source, goal, self.inputs, self.memory
            )
        self.identities = reg.signature(self.path)
        self.count = len(reg.tools)
        self.answers = reg.apply(self.path, self.inputs)
        self.changes = sum(a != b for a, b in zip(self.inputs, self.answers))
        if not self.changes:
            raise ValueError(
                "The candidate would leave every row unchanged. Check the examples and the column."
            )
        self.expected = reg.apply(self.path, source)
        if self.expected != goal:
            raise ValueError("The examples could not be reproduced.")
        self.finish = item.get("finish", "").strip()
        self.outputs = ["transformed CSV"]
        self.plan = ""
        if self.finish:
            with tempfile.TemporaryDirectory() as tmp:
                self.write(Path(tmp))
                follow = brain.prepare(self.finish, tmp, self.output)
                self.outputs += follow.preview()["outputs"]
                self.plan = follow.goals
        self.token = secrets.token_hex(16)

    def write(self, folder):
        output = [list(r) for r in self.rows]
        for row, answer in zip(output[1:], self.answers):
            row[self.col] = answer
        # Spreadsheet-safe escaping applies to the whole exported CSV.
        output = [[safe_csv(cell) for cell in row] for row in output]
        dst = folder / "transformed.csv"
        with dst.open("x", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerows(output)
        with dst.open(encoding="utf-8-sig", newline="") as f:
            if list(csv.reader(f)) != output:
                raise ValueError("CSV readback failed.")

    def preview(self):
        changed = [
            f"{a[:44]!r} → {b[:44]!r}"
            for a, b in zip(self.inputs, self.answers)
            if a != b
        ][:3]
        description = (
            f"{self.src.name} • {self.header} • {self.changes}/{len(self.inputs)} values change\n"
            + ("Reused" if self.reused else "Discovered")
            + f" from {self.count} tools • {self.probes} trials\n"
            + " → ".join(self.path)
            + "\n"
            + "\n".join(changed)
            + "\n"
            + (
                "The language model interpreted your goal. "
                if self.inferred
                else "Matched all supplied examples. "
            )
            + "Check that these changes are what you meant.\nCreate "
            + ", ".join(self.outputs)
            + " from the transformed data. Formula-like cells in any column are escaped.\n"
            + f"Save in {self.output} and remember the tool sequence. Originals stay untouched."
        )
        return dict(
            description=description,
            token=self.token,
            outputs=self.outputs,
            goals=self.outputs,
        )

    def run(self, token):
        if not self.token or token != self.token:
            raise ValueError("Stale preview")
        self.token = None
        reg = Registry(self.plugins)
        if (
            load_csv(self.src)[1] != self.stamp
            or reg.signature(self.path) != self.identities
            or reg.apply(self.path, self.inputs) != self.answers
        ):
            raise ValueError("The source, tool or results changed. Preview again.")
        self.output.mkdir(exist_ok=True, parents=True)
        if unsafe(self.output):
            raise ValueError("Unsafe output folder.")
        final = self.output / ("Learned-" + secrets.token_hex(6))
        events = [dict(action=name, result="verified") for name in self.path]
        with tempfile.TemporaryDirectory(dir=self.output) as tmp:
            out = Path(tmp) / "publish"
            out.mkdir()
            inputs = out / "Data"
            inputs.mkdir()
            self.write(inputs)
            if self.finish:
                task = self.brain.prepare(self.finish, inputs, out)
                if task.goals != self.plan:
                    raise ValueError("The follow-up plan changed.")
                events.extend(task.run(task.token)["actions"])
            checked_json(
                out / "trace.json",
                dict(
                    actions=events,
                    versions=self.identities,
                    changes=self.changes,
                    source_sha256=self.stamp,
                    probes=self.probes,
                    reused=self.reused,
                ),
            )
            if load_csv(self.src)[1] != self.stamp:
                raise ValueError("Source changed during processing.")
            out.rename(final)
        try:
            memory = self.memory.keep(reg, self.path)
        except Exception:
            memory = "not saved"
        return dict(
            folder=str(final), actions=events, goals=self.outputs, memory=memory
        )

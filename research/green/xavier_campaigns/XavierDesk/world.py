"""Local, bounded workspace agent. No network or execution of archive contents."""

import hashlib
import json
import re
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

ACTIONS = ("score rules", "score replay", "read manifest")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def names(z):
    files = z.namelist()
    if len(set(files)) != len(files) or len(files) > 5000:
        raise ValueError("Duplicate entries or excessive archive size")
    return files


def signature(path):
    with zipfile.ZipFile(path) as z:
        ns = names(z)
        top = [Path(n).name for n in ns]
        cues = tuple(
            int(n in top)
            for n in ("panels.json", "test_cases.json", "RUN_MANIFEST.json")
        )
        fingerprint = sha(
            json.dumps(
                [(f.filename, f.file_size, f.CRC) for f in z.infolist()]
            ).encode()
        )
        return "".join(map(str, cues)), fingerprint


def inspect(path, action):
    with zipfile.ZipFile(path) as z:
        ns = names(z)
        total = 0
        checked = {}

        def get(n):
            nonlocal total
            info = z.getinfo(n)
            total += info.file_size
            if info.file_size > 16_000_000 or total > 48_000_000:
                raise ValueError("Metadata exceeds the reading budget")
            blob = z.read(n)
            if hashes is not None and hashes.get(n) != sha(blob):
                raise ValueError("Checksum mismatch or missing entry for " + n)
            checked[n] = sha(blob)
            return json.loads(blob)

        hashes = None
        for n in ("CHECKSUMS.json", "SHA256SUMS.json"):
            if n in ns:
                hashes = get(n)
                if not isinstance(hashes, dict):
                    raise ValueError("Invalid file list")
                break

        def one(suffix):
            hits = [n for n in ns if Path(n).name == suffix]
            if not hits:
                return None
            if len(hits) > 1:
                raise ValueError("Ambiguous " + suffix)
            return get(hits[0])

        rows = []
        if action == "read manifest":
            data = one("RUN_MANIFEST.json")
            if data is None:
                return None
            cells = data["cells"]
            if not cells:
                raise ValueError("Manifest has no jobs")
            done = sum(c["status"] == "COMPLETED" for c in cells)
            return dict(
                kind="manifest",
                message=f"The manifest lists {done} of {len(cells)} jobs complete. Accuracy is unknown from this evidence.",
                files=checked,
            )
        rule = action == "score rules"
        panel = one("panels.json" if rule else "test_cases.json")
        if panel is None:
            return None
        if not panel:
            raise ValueError("Empty evaluation")
        if rule:
            if set(panel) != {"train", "familiar", "held_offsets", "held_slopes"}:
                raise ValueError("Unexpected panel layout")
            prompts = [r["prompt"] for group in panel.values() for r in group]
            if len(prompts) != len(set(prompts)):
                raise ValueError("Duplicate prompts across panels")
        elif len(panel) != 1361 or [e["split"] for e in panel[:480]] != ["test"] * 480:
            raise ValueError("Unsupported replay layout")
        for n in sorted(ns):
            if not n.endswith("/result.json"):
                continue
            obj = get(n)
            key = "mode" if rule else "arm"
            arm = obj[key]
            if not re.fullmatch("[A-Za-z0-9_]+", arm) or type(obj["seed"]) is not int:
                raise ValueError("Invalid arm identity")
            if n.split("/")[-2] != f"{arm}_{obj['seed']}":
                raise ValueError("Mismatched arm folder")
            if rule:
                groups = [
                    (
                        k,
                        [ord(r["gold"]) for r in panel[k]],
                        obj["results"][k]["pred"],
                        obj["results"][k]["raw"],
                    )
                    for k in ("familiar", "held_offsets", "held_slopes")
                ]
            else:
                pred = obj["predictions"]
                if len(pred) != len(panel):
                    raise ValueError("Missing prediction")
                groups = [
                    (k, [r["answer"] for r in panel[i:j]], pred[i:j], obj["metrics"][k])
                    for k, i, j in (("replay", 480, 721), ("fresh", 721, 1361))
                ]
            for group, labels, predictions, saved in groups:
                if not labels or len(labels) != len(predictions):
                    raise ValueError("Invalid prediction count")
                if rule and (
                    obj["results"][group]["n"] != len(labels)
                    or not all(type(x) is int for x in predictions)
                ):
                    raise ValueError("Invalid byte score")
                if not rule and not all(isinstance(x, str) for x in predictions):
                    raise ValueError("Invalid replay answer")
                hits = sum(y == p for y, p in zip(labels, predictions))
                if hits != saved:
                    raise ValueError(f"Recount disagrees with {n} on {group}")
                rows.append([arm, obj["seed"], group, hits, len(labels)])
        if not rows:
            return None
        if len({tuple(r[:3]) for r in rows}) != len(rows):
            raise ValueError("Duplicate result identity")
        return dict(kind=action, rows=rows, files=checked, hashes=hashes is not None)


def summary(result):
    if "message" in result:
        return result["message"]
    totals = Counter()
    for arm, seed, group, hits, n in result["rows"]:
        totals[arm, group, "hits"] += hits
        totals[arm, group, "n"] += n
    out = []
    for arm in sorted({r[0] for r in result["rows"]}):
        parts = []
        for group in dict.fromkeys(r[2] for r in result["rows"] if r[0] == arm):
            h, n = totals[arm, group, "hits"], totals[arm, group, "n"]
            parts.append(f"{group.replace('_', ' ')} {h}/{n}")
        out.append(arm + " — " + ", ".join(parts))
    return "\n".join(out)


def compare(result):
    if "rows" not in result:
        return result["message"]
    rows = result["rows"]
    arms = sorted(set(row[0] for row in rows))
    if len(arms) < 2:
        return "I need at least two variants for a comparison."
    out = []
    for panel in dict.fromkeys(row[2] for row in rows):
        stats = {
            arm: {seed: (h, n) for a, seed, k, h, n in rows if k == panel and a == arm}
            for arm in arms
        }
        label = panel.replace("_", " ")
        if not stats[arms[0]] or any(
            set(values) != set(stats[arms[0]]) for values in stats.values()
        ):
            out.append(f"Seeds differ on {label}. I cannot rank the variants.")
            continue
        totals = {
            arm: sum(h for h, n in values.values()) for arm, values in stats.items()
        }
        best = max(totals.values())
        winners = [a for a, h in totals.items() if h == best]
        n = sum(n for h, n in stats[arms[0]].values())
        if len(winners) == 1:
            out.append(f"{winners[0]} led on {label} with {best}/{n} correct.")
        else:
            out.append(
                f"{' and '.join(winners)} tied on {label} with {best}/{n} correct."
            )
    return " ".join(out) + " These counts describe the saved runs only."


class Desk:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.memory = self.folder / "memory.json"
        self.counts = (
            json.loads(self.memory.read_text()) if self.memory.exists() else {}
        )
        self.lab = None
        self.task = []
        self.log = []
        self.report = None
        self.paused = False
        self.preview = False

    def load(self, paths):
        paths = list(dict.fromkeys(Path(p).resolve() for p in paths))
        if not 1 <= len(paths) <= 4:
            raise ValueError("Select one to four ZIPs.")
        self.lab = None
        self.task = [dict(path=p, tries=[], result=None) for p in paths]
        self.log = []
        self.report = None
        self.paused = False
        self.preview = False
        return f"I have {len(paths)} archive(s). I will read local metadata, recalculate any supported scores and save a report. Select Step to inspect first."

    def predict(self, s, a):
        yes, no = self.counts.get(s + " " + a, [0, 0])
        return (1 + yes) / (2 + yes + no)

    def update(self, s, a, found):
        pair = self.counts.setdefault(s + " " + a, [0, 0])
        pair[0 if found else 1] += 1
        tmp = self.memory.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.counts))
        tmp.replace(self.memory)

    def status(self):
        if not self.task:
            return "Select one or more ZIP files or open the sample."
        return "\n".join(
            e["path"].name
            + "\n"
            + (
                summary(e["result"])
                if e["result"]
                else "Waiting for inspection."
                if "stamp" not in e
                else "Seeking usable evidence."
            )
            for e in self.task
        )

    def refresh(self):
        for e in self.task:
            cue, stamp = signature(e["path"])
            if e.get("stamp") != stamp:
                old = "stamp" in e
                self.report = None
                e.pop("experiment", None)
                e.update(stamp=stamp, cue=cue, tries=[], result=None)
                self.log.append(
                    dict(
                        event="changed" if old else "inventory",
                        file=e["path"].name,
                        stamp=stamp,
                    )
                )
                return (
                    (
                        "Source changed. I discarded the old conclusions for "
                        if old
                        else "I indexed "
                    )
                    + e["path"].name
                    + ". "
                    + self.why()
                )
        return None

    def plan(self, e):
        available = [
            a
            for flag, a in zip(e["cue"], ACTIONS)
            if flag == "1" and a not in e["tries"]
        ]
        if not available:
            return None
        return self.rank(e, available)

    def rank(self, e, available):
        scores = {
            a: self.predict(e["cue"], a) * (0.45 if a == "read manifest" else 1)
            for a in available
        }
        if "1" in e["cue"][:2] and len(scores) > 1:
            scores.pop("read manifest", None)
        return max(scores, key=scores.get)

    def findings(self):
        if not self.task:
            return self.status()
        return "\n".join(
            e["path"].name
            + " — "
            + (
                compare(e["result"])
                if e["result"]
                else "I need more evidence. Use Continue to finish checking."
            )
            for e in self.task
        )

    def why(self):
        if self.report:
            return "The report has already been saved and reread."

        for e in self.task:
            if e["result"] is None:
                if "cue" not in e:
                    return "I need to inspect its file list before choosing a reader."
                a = self.plan(e)
                if a is None:
                    return "No remaining reader matches these files. I will record what is missing."
                prior = self.counts.get(e["cue"] + " " + a, [0, 0])
                estimate = (
                    f"{self.predict(e['cue'], a):.0%} based on {sum(prior)} prior attempts."
                    if sum(prior)
                    else "unknown for this layout. I start with a neutral 50% estimate."
                )
                return (
                    f"I plan to {a} because the archive contains the expected filename. The chance of finding evidence is "
                    + estimate
                )
        if self.preview:
            return "You asked for a preview. I will stop before writing the report."
        return (
            "I can save the evidence and reread the finished report."
            if self.task
            else self.status()
        )

    def step(self):
        if not self.task:
            return self.status()
        if self.paused:
            return "Paused. Use Continue to resume."
        change = self.refresh()
        if change:
            return change
        if self.report:
            return "Verified report saved at " + str(self.report)
        for e in self.task:
            if e["result"] is not None:
                continue
            a = self.plan(e)
            if a is None:
                e["result"] = dict(
                    kind="missing",
                    message="No supported evidence. I need a matching evaluation file before comparing scores.",
                    files={},
                )
                self.log.append(
                    dict(event="no remaining matching reader", file=e["path"].name)
                )
                return summary(e["result"])
            pr = self.predict(e["cue"], a)
            result = inspect(e["path"], a)
            if signature(e["path"])[1] != e["stamp"]:
                return self.refresh()
            self.update(e["cue"], a, bool(result))
            e["tries"].append(a)
            self.log.append(
                dict(
                    event="observation",
                    file=e["path"].name,
                    action=a,
                    prediction=pr,
                    found=bool(result),
                )
            )
            if result:
                e["result"] = result
            elif len(e["tries"]) == len(ACTIONS):
                e["result"] = dict(
                    kind="missing",
                    message="No supported evidence. I need a matching evaluation file before comparing scores.",
                    files={},
                )
            return (
                summary(e["result"])
                if e["result"]
                else "That reader found no usable evidence. " + self.why()
            )
        if self.preview:
            return (
                "Preview complete. No report written.\n"
                + self.status()
                + "\n"
                + self.findings()
            )
        return self.save()

    def save(self):
        text = [
            "# Xavier Desk | Local evidence review",
            "",
            "I used CPU-only, read-only inspection. No model training or code from the archives was executed.",
            "",
        ]
        for e in self.task:
            r = e["result"]
            safe = re.sub("[^a-zA-Z0-9_. -]", "_", e["path"].name)
            text += [
                "## " + safe,
                "",
                summary(r).replace("\n", "  \n"),
                "",
                compare(r) if "rows" in r else "",
                "",
                f"Directory fingerprint `{e['stamp']}`",
                "",
            ]
            if "experiment" in e:
                note, model_hash, data_hash = e["experiment"]
                text += [
                    "### Local neural rerun",
                    "",
                    note,
                    "",
                    f"Model SHA-256 `{model_hash}`",
                    "",
                    f"Panels SHA-256 `{data_hash}`",
                    "",
                ]
            if "rows" in r:
                text += [
                    "Totals pool predictions across seeds. They do not count independent worlds. The rows below show each saved run.",
                    "",
                    "| Arm | Seed | Panel | Hits | Cases |",
                    "|---|---:|---|---:|---:|",
                ]
                text += ["| " + " | ".join(map(str, row)) + " |" for row in r["rows"]]
                text += [
                    "",
                    "Scores were recounted from stored predictions and labels. "
                    + (
                        "Embedded checksums matched."
                        if r["hashes"]
                        else "No embedded checksum index was supplied."
                    ),
                    "",
                ]
            for n, h in r["files"].items():
                text.append(
                    "- " + re.sub("[^a-zA-Z0-9_./ -]", "_", n) + "  `" + h + "`"
                )
            text.append("")
        text += [
            "## Interpretation",
            "",
            "Compare only like panels and scoring rules. No winner is inferred across archives. Embedded hashes check consistency, not provenance.",
            "",
            "## Action log",
            "",
        ]
        for row in self.log:
            if row["event"] == "observation":
                text.append(
                    "- "
                    + re.sub("[^a-zA-Z0-9_. -]", "_", row["file"])
                    + " | "
                    + row["action"]
                    + f" — estimated {row['prediction']:.0%}, observed "
                    + ("evidence" if row["found"] else "no match")
                )
            else:
                text.append("- " + row["event"])
        change = self.refresh()
        if change:
            return change
        dest = self.folder / (
            "Xavier-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".md"
        )
        payload = ("\n".join(text) + "\n").encode()
        with dest.open("xb") as f:
            f.write(payload)
        if dest.read_bytes() != payload:
            raise OSError("Report verification failed")
        self.report = dest
        return "Verified report saved at " + str(dest)

    def test_predictor(self):
        from switch_lab import Transition

        if not self.task:
            return "Select Sample study, then ask Test predictor."
        for _ in range(len(self.task) + 1):
            if not self.refresh():
                break
        else:
            raise RuntimeError("Sources keep changing.")
        model_path = Path(__file__).with_name("steps_31.json")
        model_bytes = model_path.read_bytes()
        required = json.loads(model_bytes)["panel_sha256"]
        net = Transition()
        if model_path.read_bytes() != model_bytes:
            raise ValueError("Model changed during loading.")
        for e in self.task:
            with zipfile.ZipFile(e["path"]) as z:
                if "panels.json" not in names(z):
                    continue
                if z.getinfo("panels.json").file_size > 16_000_000:
                    continue
                data = z.read("panels.json")
                if sha(data) != required:
                    continue
            panels = json.loads(data)
            text = []
            for group in ("familiar", "held_offsets", "held_slopes"):
                hits = 0
                for case in panels[group]:
                    code = [ord(c) - 65 for c in case["prompt"]]
                    answer = net(dict(zip(code[:6:2], code[1:6:2])), code[6])
                    hits += answer == ord(case["gold"]) - 65
                text.append(group.replace("_", " ") + f" {hits}/{len(panels[group])}")
            change = self.refresh()
            if change:
                return change
            note = (
                "Xavier Desk step predictor, seed 31. "
                + ", ".join(text)
                + ". This uses a built-in cyclic rule assumption. New wiring may fail."
            )
            e["experiment"] = (note, sha(model_bytes), required)
            self.report = None
            return note + " Ask Write a report to include this run."
        return "I need the original X16 panels. Select Sample study and ask Test predictor."

    def ask(self, line):
        q = line.strip().lower()
        if q in {"switch lab", "open switch lab", "start lab", "new machine"}:
            from switch_lab import Lab

            self.lab = Lab()
            return self.lab.intro()
        if self.lab is not None:
            if q in {"exit lab", "close lab", "back to reports"}:
                self.lab = None
                return "Back to the archive task. " + (self.refresh() or self.status())
            return self.lab.ask(q)
        if q.rstrip(".!?") in {
            "test predictor",
            "test the predictor",
            "run the neural test",
        }:
            if self.paused:
                return "Paused. Use Continue to resume."
            return self.test_predictor()
        if re.search(r"\b(pause|stop|wait|cancel)\b", q):
            self.paused = True
            return "Paused. I will keep the current evidence."
        if "cpu" in q or "untouched" in q or "read only" in q or "read-only" in q:
            self.log.append(dict(event="CPU only and sources read-only"))
            return "Confirmed. This tool only uses CPU and will leave source archives untouched."
        q = q.rstrip("?.!").removeprefix("please ")
        if q in {
            "preview",
            "preview only",
            "just preview",
            "do not save",
            "don't save",
            "don't write a report",
            "no report",
        }:
            if self.report:
                return "The report was already saved. It remains on disk."
            self.preview = True
            self.log.append(dict(event="preview only"))
            return "I will show the results without saving a report. Reader statistics still update. Use Continue when ready."
        if q in {
            "which model is better",
            "who won",
            "which is better",
            "which model won",
            "what won",
            "which one is better",
        }:
            return self.refresh() or self.findings()
        if q in {"what should i test next", "what failed", "what should we test next"}:
            change = self.refresh()
            if change:
                return change
            notes = []
            for e in self.task:
                r = e["result"]
                if not r:
                    continue
                if r["kind"] == "score rules":
                    for arm in sorted({row[0] for row in r["rows"]}):
                        panel = {
                            k: [
                                (h, n)
                                for a, _, g, h, n in r["rows"]
                                if a == arm and g == k
                            ]
                            for k in ("held_offsets", "held_slopes")
                        }
                        if all(h == n for h, n in panel["held_offsets"]) and all(
                            h == 0 for h, n in panel["held_slopes"]
                        ):
                            notes.append(
                                f"{arm} passed every new offset and missed every new slope. Hold offsets fixed, vary slopes alone and compare with a baseline that always assumes the training slope."
                            )
                elif r["kind"] == "score replay":
                    notes.append(
                        "Repeat the replay and fresh panels on new seeds. Check whether gains on fresh examples cost accuracy on replay."
                    )
                elif r["kind"] == "manifest":
                    notes.append(
                        "Find saved predictions and labels. Job completion alone cannot establish accuracy."
                    )
            return (
                "\n".join(notes)
                or "I need more checked evidence before recommending a specific test."
            )
        if q in {"why", "plan", "what next", "why did you do that"}:
            return self.refresh() or self.why()
        if q in {"status", "results", "what did you find", "what happened"}:
            return (self.refresh() or self.status()) if self.task else self.status()
        if q in {"step", "next"}:
            return self.step()
        if q in {
            "save",
            "write a report",
            "save the report",
            "compare the results and write a report",
        }:
            self.log.append(dict(event="save report requested"))
            self.preview = False
            q = "continue"
        if q in {
            "run",
            "continue",
            "compare",
            "finish",
            "compare the results",
            "resume",
        }:
            self.paused = False
            for _ in range(24):
                msg = self.step()
                if self.report or not self.task or msg.startswith("Preview complete."):
                    return msg
            raise RuntimeError("Source repeatedly changed. Try again after saving.")
        return "I can inspect selected archives. Try Step, Why, Status, Pause, Continue or Write a report. I cannot run arbitrary commands."

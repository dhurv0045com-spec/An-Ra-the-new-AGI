"""Final holdout and controls. Keep outputs separate from the development panel."""

import json

from evaluate_joint import evaluate
from joint_agent import Brain
from joint_core import effect, forecast_plan, scope
from joint_data import BASE
from joint_language import load_language

FINAL = [
    [
        "put every filename into a CSV",
        "build a spreadsheet listing the files",
        "make a catalog of all files",
        "list my files in a table",
    ],
    [
        "report any repeated files",
        "find files with matching contents",
        "spot duplicate files",
        "show me the identical copies",
    ],
    [
        "sort copies of everything by file type",
        "organise the files into categories",
        "group the copies by extension",
        "put copies into folders by format",
    ],
    [
        "copy each distinct file just once",
        "produce a deduplicated copy set",
        "keep a single copy per file",
        "collect unique files in a new folder",
    ],
    [
        "zip up all my files",
        "compress these files into an archive",
        "save everything as a zip",
        "archive this folder",
    ],
    [
        "give me a summary by file type",
        "break down storage usage",
        "show folder size totals",
        "report how much space my files take",
    ],
    [
        "move the robot to position 4",
        "get to 6",
        "take the robot to position 9",
        "reach location 1",
    ],
]


def main():
    brain = Brain(*load_language())
    transfer = [
        [
            "inventory the folder",
            "write a list of filenames",
            "show every file in a csv",
            "make an index of the files",
        ],
        [
            "make a list of duplicate files",
            "which ones have identical contents",
            "scan for matching files",
            "report repeated content",
        ],
        [
            "arrange the files into type folders",
            "copy the files into groups",
            "organize copies by file format",
            "sort my files by extension",
        ],
        [
            "make one copy per distinct file",
            "give me a deduplicated collection",
            "copy unique items once",
            "build a set without repeats",
        ],
        [
            "create a zip file from everything here",
            "make a compressed backup",
            "zip the entire folder",
            "put my originals in a zip",
        ],
        [
            "total the file sizes",
            "count bytes by category",
            "summarize my disk usage",
            "give a storage breakdown",
        ],
        [
            "take the robot to 3",
            "go to 6",
            "move the robot to position 1",
            "reach position 8",
        ],
    ]
    other = [
        "describe the weather",
        "translate the report to German",
        "resize my pictures",
        "merge PDFs",
        "open the calendar",
        "write a story",
        "count words in a document",
        "create a slideshow",
        "convert photos to PNG",
        "install a game",
        "print the document",
        "order coffee",
        "rename everything",
        "delete old files",
        "upload my photos",
        "run a program",
    ]
    other += [
        "calculate the average temperature",
        "give me directions",
        "schedule a reminder",
        "edit a video",
        "find the most common word",
        "translate my notes",
        "change system settings",
        "summarize a news article",
    ]
    import tempfile
    from pathlib import Path

    rejected = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "example.txt").write_text("source")
        for question in other:
            try:
                proposal = brain.prepare(question, root, root / "out")
                rejected.append([question, proposal.goals])
            except ValueError:
                rejected.append([question, None])
    print("unsupported", rejected, flush=True)
    third = evaluate(brain, transfer, 1461)
    third["unsupported"] = rejected
    (BASE / "joint_holdout.json").write_text(json.dumps(third, indent=2))
    dev = evaluate(brain)
    (BASE / "joint_tasks_results.json").write_text(json.dumps(dev, indent=2))
    new = evaluate(brain, FINAL, 577)
    controls = {}
    valid = [s for s in range(512) if s & 3 == 3 and (s >> 2).bit_count() >= 3]
    for key, pred in (
        ("joint", brain.predicted),
        ("without_projection", brain.unfiltered),
        ("blind", [brain.predicted[0]] * 512),
        ("contract", [[effect(s, a) for a in range(10)] for s in range(512)]),
    ):
        success = 0
        for r in new["trials"]:
            allowed, target = scope(r["goals"])
            plan = forecast_plan(0, target, pred, allowed)
            state = 0
            for a in plan or []:
                e = effect(state, a)
                if e == 9:
                    break
                state |= 1 << e
            success += state & target == target
        controls[key] = dict(
            oracle_intent_solvable=success,
            effects=sum(pred[s][a] == effect(s, a) for s in valid for a in range(10)),
        )
    new["controls"] = controls
    print(controls)
    (BASE / "joint_final.json").write_text(json.dumps(new, indent=2))


if __name__ == "__main__":
    main()

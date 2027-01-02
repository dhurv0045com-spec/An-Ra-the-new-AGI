"""Independent wording stress test. No refitting or tuning on these pairs."""

import json
import sys
from pathlib import Path

import torch

from janus_nova_two.archive import Campaign, check, file_hash
from janus_nova_two.relation_reader import Reader, normalize
from janus_nova_two.relations import FIRST, LAST
from tools.nova12_audit import save
from tools.nova_relation_features import encode
from tools.nova_relation_fit import KEYS
from tools.nova_relation_predict import features_for_one

# Each pair asks for different ends of one history. None are training questions.
PAIRS = [
    ("Initial value of target?", "Final value of target?"),
    ("Oldest entry for target?", "Newest entry for target?"),
    ("Start of the history?", "End of the history?"),
    ("Take the lowest timestamp.", "Take the highest timestamp."),
    ("Choose the oldest write.", "Choose the newest write."),
    ("First assignment?", "Last assignment?"),
    ("Read the original record.", "Read the current record."),
    ("Return the earliest record.", "Return the latest record."),
    ("Use the smaller time.", "Use the larger time."),
    ("Which value came first?", "Which value came last?"),
    ("Retrieve before revision.", "Retrieve after revision."),
    ("Value at minimum time?", "Value at maximum time?"),
    ("First recorded value?", "Latest overwritten value?"),
    ("Trace the older version.", "Trace the newer version."),
    ("Prefer the prior update.", "Prefer the subsequent update."),
    ("Use the first write for each key.", "Use the last write for each key."),
]


def overlap(a, b):
    def grams(s):
        return {s[i : i + 3].lower() for i in range(len(s) - 2)}

    return len(grams(a) & grams(b)) / len(grams(a) | grams(b))


def evaluate(root):
    torch.set_num_threads(1)
    campaign = Campaign()
    phrases = [q for pair in PAIRS for q in pair]
    report = {}
    for key in KEYS:
        dest = root / key
        path = dest / "bound" / "reader.pt"
        check(
            file_hash(path) == json.loads((dest / "lock.json").read_text())["bound"],
            "wrong weights",
        )
        data = torch.load(path, map_location="cpu", weights_only=True)
        model = campaign.load(key)
        q = normalize(encode(model, phrases).double(), data["centers"]["query"])
        head = Reader(q.shape[1], "bound", data["steps"]).double().eval()
        head.load_state_dict(data["weights"])
        hits = []
        with torch.no_grad():
            for i, phrase in enumerate(phrases):
                correct = 0
                for a in range(4):
                    b = (a + 1) % 4
                    prompt = f"TASK:long_range_assoc_recall\nFACTS:target=U; log=V@90={b};U@11=V;Q@70={(a + 2) % 4};V@12={a}\nQUERY:{phrase}\nCANDIDATES:0 | 1 | 2 | 3\nOUTPUT:"
                    pred = (
                        head(**features_for_one(prompt, q[i : i + 1])).argmax(-1).item()
                    )
                    correct += int(pred == (a if i % 2 == 0 else b))
                hits.append(correct)
        report[key] = {
            "correct": sum(hits),
            "all_rotations_both": sum(
                x == y == 4 for x, y in zip(hits[::2], hits[1::2])
            ),
            "phrase_counts": hits,
        }
        del model
    lexical = [
        int((overlap(q, LAST) > overlap(q, FIRST)) == (i % 2 == 1))
        for i, q in enumerate(phrases)
    ]
    report["trigram"] = {
        "correct": 4 * sum(lexical),
        "all_rotations_both": sum(x * y for x, y in zip(lexical[::2], lexical[1::2])),
    }
    print({k: (v["correct"], v["all_rotations_both"]) for k, v in report.items()})
    save(root / "wording.json", report)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))

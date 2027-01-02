"""Score a versioned assignment log using a trained S20 relationship head."""

import argparse
import json
import re
from pathlib import Path

import torch

from janus_nova_two.archive import ARCHIVE, Campaign, check, file_hash
from janus_nova_two.relation_reader import Reader, features, normalize
from janus_nova_two.relations import FIRST, LAST, OPTIONS, parse
from tools.nova_relation_features import encode


@torch.no_grad()
def predict(dest, backbone, log, target, query):
    check(
        re.fullmatch(r"\w+", target) and target not in OPTIONS,
        "Expected a non-numeric key",
    )
    check(
        "\n" not in query and "\n" not in log and " " not in log,
        "Malformed assignment or query",
    )
    prompt = f"TASK:long_range_assoc_recall\nFACTS:log={log}; target={target}\nQUERY:{query}\nCANDIDATES:0 | 1 | 2 | 3\nOUTPUT:"
    check(len(prompt.encode()) <= 223, "Prompt length exceeds 223 bytes")
    _, rows, _ = parse(prompt)
    check(
        all(k not in OPTIONS for k, _, _ in rows)
        and any(k == target for k, _, _ in rows),
        "Missing or invalid key",
    )
    check(len({(k, t) for k, t, _ in rows}) == len(rows), "Tied versions for a key")
    check(
        len({"@" in token for token in log.split(";")}) == 1,
        "Use timestamps throughout or implicit order throughout",
    )
    path = dest / "bound" / "reader.pt"
    check(
        file_hash(path) == json.loads((dest / "lock.json").read_text())["bound"],
        "Head hash mismatch",
    )
    data = torch.load(path, map_location="cpu", weights_only=True)
    q = normalize(encode(backbone, [query]).double(), data["centers"]["query"])
    head = Reader(q.shape[1], "bound", data["steps"]).double().eval()
    head.load_state_dict(data["weights"])
    scores = head(**features_for_one(prompt, q))[0]
    return {
        "pick": OPTIONS[scores.argmax().item()],
        "scores": dict(zip(OPTIONS, scores.tolist(), strict=True)),
    }


def features_for_one(prompt, q):
    # Bound attention uses the frozen query representation and public equality links.
    d = features([prompt], q, torch.zeros_like(q), local=True)
    return {k: v.double() if v.is_floating_point() else v for k, v in d.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--key", default="nova1_s20_s7")
    parser.add_argument("--log", default="C@10=3;A@5=C;A@3=B;B@8=2;C@1=0")
    parser.add_argument("--target", default="A")
    parser.add_argument("--which", choices=["first", "latest", "both"], default="both")
    args = parser.parse_args()
    torch.set_num_threads(1)
    campaign = Campaign(args.archive)
    check(
        args.key in campaign.jobs and campaign.jobs[args.key]["tier"] == "s20",
        "Select S20",
    )
    model = campaign.load(args.key)
    for name, query in [("first", FIRST), ("latest", LAST)]:
        if args.which in ("both", name):
            print(
                name, predict(args.root / args.key, model, args.log, args.target, query)
            )


if __name__ == "__main__":
    main()

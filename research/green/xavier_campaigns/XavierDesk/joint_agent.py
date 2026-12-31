"""GPU planner. Text generation is never evaluated as a command."""

import json
import re

import torch

from joint_data import BASE, clauses
from joint_language import encode
from joint_net import bitmatrix, load_joint
from joint_tasks import Job


class Brain:
    def __init__(self, tok, net):
        self.tok = tok
        self.net = net
        self.model = load_joint()
        self.bits = bitmatrix()
        self.center = torch.load(
            BASE / "joint_center.pt", weights_only=True, map_location="cuda"
        )
        with torch.inference_mode():
            self.unfiltered = self.model.state(self.bits).argmax(-1).tolist()
            masks = torch.tensor(
                json.loads((BASE / "joint_dependencies.json").read_text()),
                device="cuda",
            )
            projected = self.bits[:, None, :] * masks.float()[None, :, :]
            # Project onto a valid state. A content digest implies an existing inventory.
            projected[:, :, 0] = torch.maximum(projected[:, :, 0], projected[:, :, 1])
            scores = self.model.state(projected.reshape(-1, 9)).reshape(512, 10, 10, 10)
            self.predicted = scores[:, range(10), range(10), :].argmax(-1).tolist()

    @torch.inference_mode()
    def motion(self, observations):
        x = torch.zeros(1, 484, device="cuda")
        x[0, [k * 11 + v for k, v in observations.items()]] = 1
        return self.model.next_move(x).argmax(-1)[0].tolist()

    @torch.inference_mode()
    def features(self, phrases):
        views = [
            prefix + phrase
            for phrase in phrases
            for prefix in ("", "please ", "could you ")
        ]
        return torch.nn.functional.normalize(
            encode(self.tok, self.net, views) - self.center
        ).reshape(len(phrases), 3, -1)

    @torch.inference_mode()
    def decode(self, x):
        per_view = self.model.language(x).softmax(-1)
        prob = per_view.mean(1)
        p, y = prob.max(-1)
        reliable = (per_view.argmax(-1) == y[:, None]).sum(1) >= 2
        return y.tolist(), (p * reliable).tolist()

    @torch.inference_mode()
    def prepare(self, q, root, output, features=None):
        parts = clauses(q)
        x = self.features(parts) if features is None else features
        goals, confidence = self.decode(x)
        if 7 in goals or min(confidence) < 0.74:
            raise ValueError(
                "One request was unclear or unavailable. Please rephrase each output separately."
            )
        if len(set(goals)) != len(goals):
            raise ValueError(
                "Two requests mapped to the same result. Please specify different outputs."
            )
        # A storage summary requires an explicit storage or folder subject.
        for phrase, goal in zip(parts, goals):
            if goal == 1 and not re.search(
                r"\b(duplicates?|dupes?|matching|match|matches|repeated|identical|same)\b",
                phrase,
            ):
                raise ValueError(
                    "For a duplicate report, ask me to find identical files."
                )
            if goal == 5 and not re.search(
                r"\b(folder|storage|space|disk|sizes?|bytes?|file types?|types?|summary|usage)\b",
                phrase,
            ):
                raise ValueError(
                    "I can summarize folder sizes and file types. Please specify a supported output."
                )
        position = None
        if 6 in goals:
            numbers = re.findall(r"\b(?:10|[0-9])\b", parts[goals.index(6)])
            if len(numbers) != 1:
                raise ValueError("Give the robot a single goal from 0 to 10.")
            position = int(numbers[0])
        states = self.bits.repeat(len(parts), 1)
        instruction = x.mean(1).repeat_interleave(len(self.bits), 0)
        priority = (
            self.model.choose(instruction, states)
            .softmax(-1)
            .reshape(len(parts), 512, 11)[:, :, :10]
            .sum(0)
            .tolist()
        )
        return Job(q, goals, position, root, output, self, priority)

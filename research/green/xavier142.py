"""Raw Xavier 14.2 and the independent persistent online predictor store."""

from pathlib import Path

import torch

from .xavier14 import Xavier14
from .xavier14_parallel import accelerate
from .xavier14_store import SkillStore


class Xavier142:
    def __init__(self, network, skills):
        self.network = network
        self.online = skills

    @classmethod
    def load(cls, backbone, skills, device="cpu", limit=8):
        network = accelerate(Xavier14.load(backbone, device))
        return cls(network, SkillStore(Path(skills), device, limit))

    @torch.no_grad()
    def rank(self, prompts, candidates):
        return self.network.choices(prompts, candidates)

    @torch.no_grad()
    def complete(self, prompt, max_bytes=16):
        """Greedy byte continuation without extracting fields or dispatching tools."""
        ids = [257, *prompt.encode()]
        answer = bytearray()
        for _ in range(max_bytes):
            x = torch.tensor([ids[-384:]], device=self.network.temperature.device)
            token = int(self.network(x)[0, -1].argmax())
            if token >= 256:
                break
            answer.append(token)
            ids.append(token)
        return answer.decode(errors="replace")

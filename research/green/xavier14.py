"""Xavier 14. A causal continual learner paired with an optional frozen Xavier 13 agent."""

from io import BytesIO

import torch
from torch import nn
from torch.nn import functional as F

from experiments.v10.briareus_v4 import RoPETransformerBlock

from .ivil_5model_20m import Xavier12Scaled20M, _ConceptExpertLayer, _IronSeqBlock
from .xavier13_reasoning import route


def prefix_mix(first, second, gate, bias):
    """Two-step PonderNet. Every position decides from its own prefix."""
    n = torch.arange(1, first.size(1) + 1, device=first.device)
    pooled = first.float().cumsum(1) / n[None, :, None]
    stop = torch.sigmoid(F.linear(pooled, gate.float(), bias.float())).float()
    return torch.lerp(second.float(), first.float(), stop), stop


class Xavier14(Xavier12Scaled20M):
    def __init__(self, width=512):
        super().__init__(d_model=width, n_layers=1, n_heads=8, d_kv=32, d_ff=width * 3)
        self.width = width
        self.stem = nn.ModuleList(
            nn.Conv1d(width, width, k, groups=width // 8) for k in (3, 5)
        )
        self.context = nn.ModuleList(RoPETransformerBlock(width, 8) for _ in range(2))
        self.experts = nn.ModuleList(
            _ConceptExpertLayer(width, 6, width * 11 // 16, 8) for _ in range(2)
        )
        self.iron = _IronSeqBlock(width, 8, 32, width * 3)
        self.halt = nn.Linear(width, 1)
        self.confidence = nn.Linear(width, 1)
        self.register_buffer("temperature", torch.ones(()))
        self.register_buffer("threshold", torch.tensor(0.5))

    def forward_with_meta(self, tokens, *, ablation_mode=0, max_k=None):
        x = self.byte_emb(tokens)
        z = x.transpose(1, 2)
        x = x + F.silu(
            sum(c(F.pad(z, (c.kernel_size[0] - 1, 0))) for c in self.stem).transpose(
                1, 2
            )
        )
        hidden = [x]
        for block in self.context:
            x = block(x, causal=True)
            hidden.append(x)
        weights = []
        for expert in self.experts:
            x, w = expert(x, ablation_mode)
            weights.append(w)
            hidden.append(x)
        first = self.layers[0](x, ablation_mode)
        # Avoid the legacy time-shift sham, which violates prefix invariance.
        if max_k == 1:
            h = first
            stop = torch.ones_like(first[:, :, :1])
        else:
            second = self.iron(first, 1 if ablation_mode == 1 else 0)
            if ablation_mode == 2:
                second = first + (second - first).roll(1, -1)
            h, stop = prefix_mix(first, second, self.halt.weight, self.halt.bias)
        h = self.final_norm(h)
        confidence = self.confidence(h.detach())
        scale = (0.75 + 0.5 * confidence.sigmoid()) / self.temperature
        return {
            "logits": self.lm_head(h) * scale,
            "hidden_states": hidden + [first, h],
            "confidence": confidence.squeeze(-1),
            "routes": torch.stack(weights),
            "exp_steps": 2 - stop.squeeze(-1),
            "protection_input": self.layers[0].norm1(x),
        }

    def protected(self):
        layer = self.layers[0]
        return (layer.wq, layer.wk, layer.wv)

    @torch.no_grad()
    def consolidate_all(self, tokens, max_rank=24):
        x = self.forward_with_meta(tokens)["protection_input"][tokens != 0]
        if not len(x):
            return
        q, k, v = self.protected()
        before = q.consolidated_rank
        if before >= max_rank:
            return
        q.consolidate_inputs(x, max_rank=min(max_rank, before + 8))
        q.u_old = q.u_old[:, :max_rank].contiguous()
        for proj in (k, v):
            proj.u_old = q.u_old.clone()

    @torch.no_grad()
    def protected_step(self, optimizer):
        # Project the actual update, including Adam momentum and weight decay.
        saved = [(p, p.weight.clone()) for p in self.protected() if p.consolidated_rank]
        optimizer.step()
        for p, old in saved:
            u = p.u_old.double()
            delta = (p.weight - old).double()
            p.weight.copy_(old + (delta - (delta @ u) @ u.T).float())

    def export(self):
        return {"format": "xavier14.0", "width": self.width, "model": self.state_dict()}

    @classmethod
    def load(cls, path, device="cpu"):
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if obj["format"] != "xavier14.0":
            raise ValueError("wrong format")
        m = cls(obj["width"])
        for name, p in m.named_buffers():
            if name.endswith(".u_old"):
                p.resize_as_(obj["model"][name])
        m.load_state_dict(obj["model"])
        return m.to(device).eval()

    @torch.no_grad()
    def choices(self, prompts, candidates, mode=0, max_k=None):
        # Keep each prompt's alternatives together so GPU reduction shapes never
        # depend on unrelated requests in the same batch.
        if len(prompts) > 1:
            return [
                self.choices([p], [cs], mode, max_k)[0]
                for p, cs in zip(prompts, candidates, strict=True)
            ]
        seqs = []
        for p, cs in zip(prompts, candidates, strict=True):
            for choice in cs:
                suffix = list(choice.encode()) + [258]
                prefix = [257] + list(p.encode())[-384:]
                seqs.append((prefix, suffix))
        scores = []
        for start in range(0, len(seqs), 32):
            batch = seqs[start : start + 32]
            n = max(len(p) + len(s) for p, s in batch)
            ids = torch.tensor(
                [p + s + [0] * (n - len(p) - len(s)) for p, s in batch],
                device=self.temperature.device,
            )
            result = self.forward_with_meta(
                ids[:, :-1], ablation_mode=mode, max_k=max_k
            )
            lp = (
                result["logits"]
                .float()
                .log_softmax(-1)
                .gather(-1, ids[:, 1:, None])
                .squeeze(-1)
            )
            scores.extend(
                float(row[len(p) - 1 : len(p) + len(s) - 1].mean())
                for row, (p, s) in zip(lp, batch)
            )
        it = iter(scores)
        return [{c: next(it) for c in cs} for cs in candidates]


class Xavier14Agent:
    """A frozen legacy network and separately trained core, with bounded verified laws."""

    def __init__(self, network, legacy=None):
        self.network = network
        self.legacy = legacy
        from .xavier14_inquiry import Inquiry

        self.inquiry = Inquiry()

    def learn_rule(self, key, domain, observe, **kwargs):
        return self.inquiry.discover(
            key, domain, observe, device=self.network.temperature.device, **kwargs
        )

    def save(self, path):
        obj = self.network.export()
        obj["verified_laws"] = self.inquiry.laws
        if self.legacy is not None:
            stream = BytesIO()
            self.legacy.save(stream)
            obj["legacy_agent"] = stream.getvalue()
        torch.save(obj, path)

    @classmethod
    def load(cls, path, legacy_path=None, device="cpu"):
        from .xavier13 import Xavier13Agent

        obj = torch.load(path, map_location="cpu", weights_only=True)
        if legacy_path is None and "legacy_agent" in obj:
            legacy_path = BytesIO(obj["legacy_agent"])
        legacy = (
            Xavier13Agent.load(legacy_path, device) if legacy_path is not None else None
        )
        agent = cls(Xavier14.load(path, device), legacy)
        agent.inquiry.laws = obj.get("verified_laws", {})
        return agent

    def rank(self, prompts, candidates, mode="clean", budget=64, trace=None):
        """Forced rankings are separate from selective deployment decisions."""
        policy = self.legacy.decision_memory if self.legacy else None
        results = []
        for prompt, choices in zip(prompts, candidates, strict=True):
            scores, depth = route(prompt, choices, policy, mode, limit=budget)
            if scores is None:
                scores = self.network.choices([prompt], [choices], max_k=budget)[0]
                depth = min(budget, 2)
            if trace is not None:
                trace.append(depth)
            results.append(scores)
        return results

    def decide(self, prompt, choices):
        policy = self.legacy.decision_memory if self.legacy else None
        row, _ = route(prompt, choices, policy)
        if row is not None:
            return {"source": "structured", "answer": max(row, key=row.get)}
        scores = self.network.choices([prompt], [choices])[0]
        best = max(scores, key=scores.get)
        if self.legacy:
            prior = self.legacy.score_choices([prompt], [choices])[0]
            if best != max(prior, key=prior.get):
                return {"source": "disagreement", "answer": None}
        with torch.no_grad():
            x = torch.tensor(
                [[257] + list(prompt.encode())[-384:]],
                device=self.network.temperature.device,
            )
            confidence = float(
                self.network.forward_with_meta(x)["confidence"][0, -1].sigmoid()
            )
        accept = (
            confidence >= float(self.network.threshold)
            and list(scores.values()).count(scores[best]) == 1
        )
        return {
            "source": "neural" if accept else "query",
            "answer": best if accept else None,
            "confidence": confidence,
        }


def hooks(model):
    def ablate(mode, cases, renderer):
        return model.choices(
            [renderer.render(c) for c in cases],
            [list(c.candidates) for c in cases],
            {"mute": 1, "sham": 2}[mode],
        )

    return {
        "module": model,
        "forward_logits_fn": model,
        "score_choices_fn": model.choices,
        "ablate_fn": ablate,
    }


def load_bundle(checkpoint_path, device, io_contract):
    return hooks(Xavier14.load(checkpoint_path, device))


def assisted_hooks(agent):
    api = hooks(agent.network)

    def ablation(mode, cases, renderer):
        return agent.rank(
            [renderer.render(c) for c in cases],
            [list(c.candidates) for c in cases],
            mode,
        )

    def stopping(cases, renderer):
        prompts = [renderer.render(c) for c in cases]
        choices = [list(c.candidates) for c in cases]
        trace = []
        full = agent.rank(prompts, choices, trace=trace)
        limited = agent.rank(prompts, choices, budget=1)
        # Compare normalized distributions across mixed scoring units.
        differences = []
        for a, b, cs in zip(full, limited, choices, strict=True):
            pa = torch.tensor([a[c] for c in cs]).softmax(0)
            pb = torch.tensor([b[c] for c in cs]).softmax(0)
            differences.append(float((pa - pb).abs().mean()))
        return {
            "coupling_delta": sum(differences) / len(differences),
            "steps_vary": len(set(trace)) > 1,
            "steps_executed_set": sorted(set(trace)),
        }

    api.update(
        score_choices_fn=agent.rank, ablate_fn=ablation, stopping_diag_fn=stopping
    )
    return api


def load_assisted(checkpoint_path, device, io_contract):
    return assisted_hooks(Xavier14Agent.load(checkpoint_path, device=device))

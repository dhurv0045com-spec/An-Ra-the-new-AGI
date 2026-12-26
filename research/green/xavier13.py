"""Xavier 13. One 20M network for state decoding, decisions and experimental forecasts."""

from copy import deepcopy
from io import BytesIO

import torch
from torch import nn
from torch.nn import functional as F

from .consolidate import ElasticMemory
from .xavier2 import Xavier2
from .xavier4 import Xavier4
from .xavier7_core import FactoredVoCHead, Xavier7Config
from .xavier8_executive import Xavier8, Xavier8Config
from .xavier9 import Xavier9Core
from .xavier10 import Xavier10
from .xavier11 import Laboratory
from .xavier_memory import XavierMemory


class Decisions(FactoredVoCHead):
    def __init__(self):
        super().__init__(512, 64)
        # Four measured statistics plus drift, cost and three utilities.
        self.stat_dim = 9
        self.net[0] = nn.Linear(16 + self.stat_dim, 64)


class Xavier13(nn.Module):
    FORMAT = "xavier-13.0"
    PARAMETERS = 20_000_000

    def __init__(self):
        super().__init__()
        context = nn.Sequential(nn.Linear(16, 45), nn.Tanh(), nn.Linear(45, 12))
        self.core = Xavier9Core(
            Xavier7Config(n_layers=6, d_ff=832), context_net=context
        )
        self.core.context.requires_grad_(True)
        self.policy = Decisions()
        cfg = Xavier8Config(
            d_model=256,
            n_stem_layers=1,
            n_thought_layers=1,
            n_head_layers=1,
            n_heads=8,
            n_kv_heads=4,
            d_ff=512,
            d_state=128,
            adapter_rank=16,
            d_kv_mem=32,
            chunk_size=8,
            default_train_thought_steps=2,
            scale="x13",
        )
        self.mind = Xavier8(cfg, device="cpu")
        self.reason = self.mind.core
        self.sensor = self.mind.sensor_adapter
        self.world = self.mind.world_model
        self.executive = self.mind.executive
        self.instrument_token = nn.Parameter(torch.randn(30) * 0.02)
        self.response = nn.Sequential(nn.Linear(2304, 59), nn.SiLU(), nn.Linear(59, 5))
        self.interactions = nn.Linear(152, 4, bias=False)
        self.register_buffer("pairs", torch.triu_indices(16, 16))
        if self.count() != self.PARAMETERS or self.count(True) != self.PARAMETERS:
            raise RuntimeError(
                f"parameter contract changed: {self.count()} / {self.count(True)}"
            )

    def _apply(self, fn, *args, **kwargs):
        result = super()._apply(fn, *args, **kwargs)
        self.mind.device = str(self.instrument_token.device)
        return result

    def count(self, trainable=False):
        return sum(
            p.numel() for p in self.parameters() if not trainable or p.requires_grad
        )

    def _controls(self, u):
        # Do not apply state sensor calibration to intervention settings.
        z = F.normalize(self.core.context(u), dim=1)
        return (
            torch.cat(
                (
                    u.reshape(-1, 4, 4),
                    self.core.place.expand(len(u), -1, -1),
                    z[:, None].expand(-1, 4, -1),
                    u.new_zeros(len(u), 4, 10),
                ),
                dim=-1,
            )
            + self.instrument_token
        )

    def _response(self, h, u):
        i, j = self.pairs
        poly = self.interactions(torch.cat((u, u[:, i] * u[:, j]), 1))
        latent = self.sensor.encode(u)
        thought, _ = self.reason.forward_hidden(latent, causal=False)
        raw = self.response(torch.cat((h.flatten(1), thought.mean(1)), 1))
        return torch.cat((raw[:, :4] + poly, raw[:, 4:]), 1)

    def forecast(self, u):
        return self._response(self.core._run_blocks(self._controls(u)), u)

    def joint(self, x, u=None, cost=0.25, byte_ids=None, action=None):
        # Numeric interface also accepts byte arrays for portable Gauntlet checks.
        if not x.is_floating_point():
            x = F.pad(x[:, :16].float() / 128 - 0.5, (0, max(0, 16 - x.shape[1])))
        if u is None:
            u = x
        if (
            x.ndim != 2
            or u.ndim != 2
            or x.shape[1] != 16
            or u.shape[1] != 16
            or len(x) != len(u)
        ):
            raise ValueError("expected paired [B,16] inputs")
        tokens = torch.cat((self.core._encode_tokens(x), self._controls(u)))
        state, lab = self.core._run_blocks(tokens).chunk(2)
        logits = self.core.head(state)
        stats = self.policy.build_stats(
            logits[:, :, :4],
            logits[:, :, 4].sigmoid().amax(1),
            drift_score=float(self.core.calibrator.last_drift),
            cost=cost,
        )
        actions, confidence = self.policy(state.mean(1), stats.detach())
        if byte_ids is None:
            byte_ids = ((x[:, :8] + 0.5) * 128).round().clamp(0, 255).long()
        if action is None:
            action = byte_ids[:, 0] % 8
        language, hidden, diag = self.reason.forward_bytes(byte_ids)
        z = self.sensor.encode(self.core.calibrator.apply(x)).mean(1)
        next_z, reward, value, uncertainty = self.world.step(z, action)
        exec_stats = torch.stack(
            [
                language[:, -1].softmax(-1).amax(-1),
                -(language[:, -1].softmax(-1) * language[:, -1].log_softmax(-1)).sum(-1)
                / 5.56,
                confidence.new_full(confidence.shape, diag["step_residuals"][-1]),
                confidence.new_full(confidence.shape, diag["expected_steps"]),
                uncertainty,
                confidence.new_full(confidence.shape, cost),
                confidence.new_full(confidence.shape, 0.05),
                confidence.new_full(confidence.shape, 0.25),
            ],
            1,
        )
        executive, belief = self.executive(hidden.mean(1), exec_stats.detach())
        return {
            "state": logits,
            "actions": actions,
            "confidence": confidence,
            "lab": self._response(lab, u),
            "byte": language[:, -1],
            "halt": diag["halt_kl"],
            "executive": executive,
            "belief": belief,
            "next": next_z,
            "reward": reward,
            "value": value,
            "uncertainty": uncertainty,
        }

    def forward(self, x, u=None):
        result = self.joint(x, u)
        return torch.cat(
            [v.reshape(len(x), -1) for k, v in result.items() if k != "halt"], 1
        )

    def graph_state(self):
        return [
            (name, node.transition.tolist(), list(node.parents), node.metadata)
            for name, node in self.mind.skill_graph.skills.items()
        ]

    def restore_graph(self, rows):
        for name, transition, parents, metadata in rows:
            self.mind.skill_graph.register_skill(
                name, transition, parents=parents, metadata=metadata
            )

    @torch.no_grad()
    def numeric(self, prompts):
        x = torch.tensor(
            [list(p.encode()[:16].ljust(16, b"\0")) for p in prompts],
            device=self.instrument_token.device,
        )
        return self.core.decode(x)[0].tolist()

    def restore_network(self, weights):
        for prefix, module in (("core.", self.core), ("reason.", self.reason)):
            part = {
                k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)
            }
            module.restore_state({"state_dict": part})
        self.load_state_dict(weights, strict=True)

    def export(self):
        return {
            "format": self.FORMAT,
            "model": self.state_dict(),
            "graph": self.graph_state(),
        }

    @classmethod
    def load(cls, path, device="cpu"):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("format") != cls.FORMAT:
            raise ValueError("expected Xavier 13 export")
        net = cls()
        net.restore_network(payload["model"])
        net.restore_graph(payload.get("graph", []))
        return net.to(device).eval()


def load_xavier13(checkpoint_path, device, io_contract):
    model = Xavier13.load(checkpoint_path, device)
    return {"module": model, "predict_numeric_fn": model.numeric}


class ExperimentBook(Laboratory):
    """Retain observations and fitted coefficients instead of copies of the transformer."""

    def __init__(self, network, seed=13000):
        self.model = network
        self.rng = torch.Generator().manual_seed(seed)
        self.history = []
        self.width = 0
        self.frozen = {}

    def hypothesis(self, width):
        """Propose a signed, falsifiable effect for an uncertain control/output pair."""
        if not self.history:
            return None
        x = torch.cat([row[0] for row in self.history])[:, :width]
        y = torch.cat([row[1] for row in self.history])
        inv = torch.linalg.inv(x.T @ x + 0.5 * torch.eye(width))
        slopes = inv @ x.T @ y
        residual = (y - x @ slopes).square().mean(0)
        priority = inv.diag()[:, None] * residual[None, :] * (1 + slopes.abs())
        i, j = divmod(int(priority.argmax()), 4)
        return {
            "control": i,
            "output": j,
            "slope": float(slopes[i, j]),
            "priority": float(priority[i, j]),
        }

    def design(self, candidates, mode="active"):
        if mode == "active" and self.history:
            width = int(candidates.ne(0).any(0).sum())
            goal = self.hypothesis(width)
            # Every fourth pair is a single-control intervention.
            if sum(len(r[0]) for r in self.history) // 2 % 4 == 3:
                v = torch.zeros(16)
                v[goal["control"]] = 0.75
                return v
        return super().design(candidates, mode)

    def _seal_width(self):
        # Width is a routing boundary. Regression uses only that domain's history.
        self.frozen[self.width] = None

    @torch.no_grad()
    def predict(self, x):
        if x.ndim != 2 or x.shape[1] != 16 or not torch.isfinite(x).all():
            raise ValueError("expected finite [N,16]")
        return self.model.forecast(x.to(self.model.instrument_token))[:, :4]

    def improve(self, steps=24, lr=0.0005):
        """Deployment updates are confined to the instrument readout and interactions."""
        if not self.history or steps < 1:
            raise ValueError("collect observations and specify a positive step count")
        model = self.model.eval()
        readouts = nn.ModuleList([model.response, model.interactions])
        old = self.losses()
        original = deepcopy(readouts.state_dict())
        x, y = [
            torch.cat([r[i] for r in self.history]).to(model.instrument_token)
            for i in (0, 1)
        ]
        opt = torch.optim.AdamW(readouts.parameters(), lr=lr)
        try:
            with torch.no_grad():
                features = model.core._run_blocks(model._controls(x))
                latent = model.reason.forward_hidden(
                    model.sensor.encode(x), causal=False
                )[0]
                inputs = torch.cat((features.flatten(1), latent.mean(1)), 1)
                poly = self.features(x, 2)
            for _ in range(steps):
                opt.zero_grad(set_to_none=True)
                loss = F.mse_loss(
                    model.response(inputs)[:, :4] + model.interactions(poly), y
                )
                loss.backward()
                nn.utils.clip_grad_norm_(
                    readouts.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
            new = self.losses()
        except Exception:
            readouts.load_state_dict(original)
            raise
        accepted = self.safe(old, new)
        if not accepted:
            readouts.load_state_dict(original)
        return {"accepted": accepted, "before": old, "candidate": new}

    def losses(self):
        return [
            F.mse_loss(self.predict(x).cpu(), y).item() for _, _, x, y in self.history
        ]

    def state(self):
        return {
            "history": self.history,
            "rng": self.rng.get_state(),
            "width": self.width,
            "domains": list(self.frozen),
        }

    def restore(self, data):
        if len(data["history"]) > self.LIMIT or any(
            not 0 < w < data["width"] for w in data["domains"]
        ):
            raise ValueError("invalid experiment history")
        self.history = data["history"]
        self.width = data["width"]
        self.rng.set_state(data["rng"].cpu())
        self.frozen = dict.fromkeys(data["domains"])


class EvidenceTokens(nn.Module):
    """Feed archived, proposed and verified evidence through the same sensor blocks."""

    def __init__(self, core):
        super().__init__()
        self.shared = core

    def forward(self, tokens):
        return self.shared.head(self.shared._run_blocks(tokens))


@torch.no_grad()
def archive_encoder(core):
    # Retain the 32 strongest paths within the original archive byte limit.
    from .neural_memory import encoder

    first, _, last = core.context
    ids = (first.weight.norm(dim=1) * last.weight.norm(dim=0)).topk(32).indices
    net = encoder()
    net[0].weight.copy_(first.weight[ids])
    net[0].bias.copy_(first.bias[ids])
    net[2].weight.copy_(last.weight[:, ids])
    net[2].bias.copy_(last.bias)
    return net


class EvidenceLearner(Xavier2):
    def __init__(self, core):
        nn.Module.__init__(self)
        self.core = EvidenceTokens(core)
        # Archive keys need a stable CPU coordinate frame, even during online updates.
        self.memory = XavierMemory(ElasticMemory(archive_encoder(core)))


class Xavier13Agent(Xavier10):
    """Optional deployment wrapper. One shared network, separately accounted skill stores."""

    FORMAT = "xavier-13-agent"

    def __init__(self, network, device="cpu"):
        device = str(torch.device(device))
        if device == "cuda:0":
            device = "cuda"
        if (
            device not in ("cpu", "cuda")
            or device == "cuda"
            and not torch.cuda.is_available()
        ):
            raise ValueError("select CPU or expose one GPU via CUDA_VISIBLE_DEVICES")
        self.network = network.to(device).eval()
        super().__init__(core=network.core, device=device)
        self.voc_head = network.policy
        self.lab = ExperimentBook(network)
        self.decision_memory = None
        self._archive = None
        self._continual = None

    @property
    def continual(self):
        """X12 adaptive store. Allocate only on deployment, outside fixed-weight training."""
        if self._continual is None:
            from .xavier12_agent import Xavier12

            self._continual = Xavier12(device=self.device)
        return self._continual

    def continual_state(self):
        if self._continual is None:
            return None
        buffer = BytesIO()
        self.continual.save(buffer)
        return buffer.getvalue()

    def resolve(self, views):
        """Prefer a committed revised rule, then a bounded concept, else ask."""
        x = self.concepts.frames(views)
        answers = self.concepts.predict(x)
        rows = [
            {
                "source": "bounded" if int(v) >= 0 else "query",
                "answer": int(v) if int(v) >= 0 else None,
            }
            for v in answers
        ]
        if self._continual is not None:
            store = self.continual
            route = store.route(x)
            for i in route.unique().tolist():
                if i not in store.links:
                    continue
                mask = route == i
                pred = store.predict_concept(i, x[mask]).detach().cpu().tolist()
                for j, v in zip(mask.nonzero().flatten().tolist(), pred, strict=True):
                    rows[j] = {
                        "source": "continual",
                        "concept": i,
                        "type": store.head_task_types[store.links[i]],
                        "answer": v,
                    }
        return rows

    @property
    def archive(self):
        if self._archive is None:
            self._archive = Xavier4(EvidenceLearner(self.core))
        return self._archive

    def archive_state(self):
        if self._archive is None:
            return None
        a = self.archive
        return {
            "memory": a.learner.memory.state_dict(),
            "threshold": a.learner.memory.bank.threshold,
            "worlds": {k: v.state_dict() for k, v in a.worlds.items()},
            "records": a._records(),
        }

    def restore_archive(self, saved):
        if saved is None:
            return
        a = self.archive
        a.learner.memory = XavierMemory.restore(
            archive_encoder(self.core), saved["memory"], saved["threshold"]
        )
        for name, state in saved["worlds"].items():
            a.add_world(name).load_state_dict(state)
        a._restore_records(saved["records"])

    def param_summary(self):
        return {
            "continual": None
            if self._continual is None
            else self.continual.storage_summary(),
            "network": self.network.count(),
            "trainable": self.network.count(True),
            "concept_head_params": sum(
                p.numel() for h in self.concepts.heads for p in h.parameters()
            ),
            "archive_params": 0
            if self._archive is None
            else sum(p.numel() for p in self.archive.learner.memory.parameters())
            + sum(p.numel() for p in self.archive.worlds.parameters()),
        }

    @classmethod
    def upgrade(cls, *args, **kwargs):
        raise ValueError("Xavier 13 requires a Xavier 13 export")

    @classmethod
    def from_core_checkpoint(cls, path, device="cpu"):
        return cls(Xavier13.load(path, device), device)

    def score_choices(self, prompts, choices_per_prompt):
        from .xavier13_reasoning import score

        return score(self, prompts, choices_per_prompt)[0]

    def save(self, path):
        torch.save(
            {
                "format": self.FORMAT,
                "model": self.network.state_dict(),
                "archive": self.archive_state(),
                "decision_memory": self.decision_memory,
                "continual": self.continual_state(),
                "graph": self.network.graph_state(),
                "lab": self.lab.state(),
                "extra": self._extra_state(),
                "tracker": self.tracker.state(),
                "counters": [self.online_pseudo_accepted, self.online_pseudo_rejected],
            },
            path,
        )

    @classmethod
    def load(cls, path, device="cpu"):
        from .xavier7 import Tracker7

        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["format"] != cls.FORMAT:
            raise ValueError("expected Xavier 13 agent")
        agent = cls(Xavier13(), device)
        agent.network.restore_network(data["model"])
        agent.network.restore_graph(data.get("graph", []))
        if data.get("continual") is not None:
            from .xavier12_agent import Xavier12

            agent._continual = Xavier12.load(BytesIO(data["continual"]), agent.device)
        if data.get("decision_memory") is not None:
            agent.decision_memory = {
                k: v.to(agent.device) for k, v in data["decision_memory"].items()
            }
        agent.restore_archive(data.get("archive"))
        agent.lab.restore(data["lab"])
        agent._load_extra(data["extra"])
        agent.tracker = Tracker7.restore(data["tracker"], device=agent.device)
        agent.online_pseudo_accepted, agent.online_pseudo_rejected = data["counters"]
        return agent

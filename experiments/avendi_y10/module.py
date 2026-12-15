"""Public byte-interface engineering canary. The campaign uses structured batches."""
from contextlib import contextmanager
import torch
from torch import nn
from anra_v5.elendril.representation import UTF8
from anra_v5.palantiri import ExperimentModule, GenericDatasetBundle, canonical_graph_isomorphism_hash
from . import PROGRAM
from .worlds import train_batch


class ByteRegister(nn.Module):
    """Small GRU transport check on serialized Y10 programs, never a scientific arm."""
    def __init__(self, seed, width):
        super().__init__()
        torch.manual_seed(seed)
        self.vocab_size = 260
        self.embed = nn.Embedding(260, width)
        self.reader = nn.GRU(width, width, batch_first=True)
        self.head = nn.Linear(width, 260)
        self.mask = False

    @contextmanager
    def ablate_mechanism(self, mode="erase"):
        old, self.mask = self.mask, True
        try:
            yield
        finally:
            self.mask = old

    def forward(self, input_ids):
        x = self.embed(input_ids)
        _, state = self.reader(x)
        return self.head(torch.zeros_like(state[-1]) if self.mask else state[-1])


def factory(architecture, model_config, seed):
    return ByteRegister(seed, int(model_config.get("width", 24)))


def data(dataset_config, cpu_canary):
    seed = int(dataset_config.get("seed", 7))
    def public(i):
        b = train_batch("register", 30000 + seed + i, 0, batch_size=8)
        rows = []
        for j in range(len(b["y"])):
            nums = torch.cat([b["init"][j], b["ops"][j].flatten(), b["query"][j:j+1]])
            prompt = "Y10|" + "".join(str(int(n)) for n in nums) + "?"
            ans = str(int(b["y"][j]))
            f = UTF8.frame(prompt, ans)
            # Graph descriptor for the transport kernel only, outside the model prompt.
            edges = [[str(k), str(k+1)] for k in range(i+1)]
            rows.append(dict(world_id=f"public{i}-{j}", family=f"public{i}-{j}",
                             family_id=f"public{i}-{j}", prompt=prompt, answer=ans,
                             canonical_family_key=canonical_graph_isomorphism_hash(edges),
                             ids=f.ids, loss_mask=f.loss_mask, live_rows=edges, query="0", depth=i+1))
        return rows
    tr, ev, mh, pr = map(public, range(4))
    return dict(train_data=GenericDatasetBundle(items=tuple(tr), dataset_name="y10_public",
                data_identity=f"y10-public-{seed}", manifest={"count":len(tr),"split":"train"}),
                train_worlds=tr, eval_worlds=ev, multihop_worlds=mh, probe_train_worlds=pr)


def objective(model, batch, recipe):
    dev = next(model.parameters()).device
    x = torch.tensor([list(UTF8.encode(b["prompt"])) for b in batch], device=dev)
    y = torch.tensor([UTF8.encode(b["answer"])[0] for b in batch], device=dev)
    return nn.functional.cross_entropy(model(x), y)


def register_planthir_backends():
    return ExperimentModule(backend_id="avendi_y10", program=PROGRAM,
        architectures=("baseline","treatment"), objectives=("ce",), model_factory=factory,
        dataset_factory=data, loss_fn=objective, default_dataset_config={"seed":7},
        default_model_config={"width":24}, treatment_architecture="treatment",
        treatment_model_config={"width":24}, extra_dataset_keys=("seed",),
        extra_model_keys=("width",), supports_fp16=False).register()


MODULE = register_planthir_backends()

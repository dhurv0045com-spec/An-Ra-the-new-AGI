"""Level-7 cartridge acceptance for the Y8 reader boundary-supervision path."""
from types import SimpleNamespace

from anra_v5.palantiri import ExperimentModule, TypedByteSequenceKernel
from experiments.avendi_y7.models import AvendiY7Reader, reader_loss_y7
from experiments.avendi_y7.tasks import build_reader_items
from .splits import structure


def dataset(cfg,cpu_canary):
    seed=int(cfg.get("seed",7))
    def fetch(offset):
        split,depth={0:("train",1),192001:("dev",4),192002:("dev",5),192003:("train",2)}[offset]
        rows=build_reader_items(seed+offset,3 if cpu_canary else 24,"procedural",split)
        return [r for r in rows if r["depth"]==depth][:4 if cpu_canary else 64]
    train=fetch(0)
    def worlds(items):
        return tuple({"world_id":str(i["world_id"])+i["query"],"family_id":i["family_id"],
                      "canon_sig":structure(i["rows"],i["query"]),"public_prompt":i["public_prompt"],
                      "hidden":{"expected":i["gold"],"expected_operation":"ANSWER"}} for i in items)
    import hashlib
    identity=hashlib.sha256(repr(train).encode()).hexdigest()
    data=SimpleNamespace(items=tuple(train),data_identity=identity,dataset_name="y8_engineering_reader",
                         manifest={"data_identity":identity,"count":len(train)})
    # Synthetic engineering partitions, entirely independent of the owner's sealed evaluation.
    return dict(train_data=data,train_worlds=worlds(train),eval_worlds=worlds(fetch(192001)),
                multihop_worlds=worlds(fetch(192002)),probe_train_worlds=worlds(fetch(192003)))


def loss(model,batch,recipe):
    return reader_loss_y7(model,batch,sham=getattr(recipe,"objective","ce")=="sham")


def register_planthir_backends():
    return ExperimentModule(backend_id="avendi_y8",backend_version="8.0",program="AVENDI-Y8",
        architectures=("reader","reader_sham"),objectives=("ce","sham"),
        model_factory=lambda arch,cfg,seed:AvendiY7Reader(seed=seed,cpu_canary=cfg.get("cpu_canary",True)),
        dataset_factory=dataset,loss_fn=loss,kernel_factory=lambda:TypedByteSequenceKernel(structural_hash_fn=lambda w:w["canon_sig"]),
        default_dataset_config={"dataset_name":"y8_engineering_reader","seed":7},default_model_config={"cpu_canary":True},
        treatment_architecture="reader_sham",treatment_model_config={"cpu_canary":True},supports_fp16=False).register()


BACKEND=register_planthir_backends()

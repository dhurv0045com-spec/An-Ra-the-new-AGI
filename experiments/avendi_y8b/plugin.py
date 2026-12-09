"""Palantiri engineering cartridge for the shared observable reader baseline."""
from anra_v5.palantiri import ExperimentModule, TypedByteSequenceKernel
from experiments.avendi_y7.models import AvendiY7Reader
from experiments.avendi_y8.plugin import dataset, loss


def register_planthir_backends():
    return ExperimentModule(
        backend_id='avendi_y8b', backend_version='8.1', program='AVENDI-Y8B',
        architectures=('reader','reader_sham'), objectives=('ce','sham'),
        model_factory=lambda arch,cfg,seed: AvendiY7Reader(seed=seed,cpu_canary=cfg.get('cpu_canary',True)),
        dataset_factory=dataset, loss_fn=loss,
        kernel_factory=lambda: TypedByteSequenceKernel(structural_hash_fn=lambda world:world['canon_sig']),
        default_dataset_config={'dataset_name':'y8_engineering_reader','seed':7},
        default_model_config={'cpu_canary':True}, treatment_architecture='reader_sham',
        treatment_model_config={'cpu_canary':True},supports_fp16=False).register()


BACKEND = register_planthir_backends()

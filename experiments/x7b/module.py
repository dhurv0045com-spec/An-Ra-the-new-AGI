"""Native Palantiri cartridge for the X7B matched evidence-read architecture."""
from anra_v5.palantiri import ExperimentModule
from experiments.x6.module import x6_dataset_factory, x6_kernel_factory, x6_policy_factory
from .math import compute_x7b_objective_losses
from .models import build_x7b_model


def model_factory(arch, config, seed):
    return build_x7b_model(arch,str(config.get("scale","tiny")),seed=seed)


def loss_fn(model,samples,recipe):
    if recipe.objective!="pure-ce-x7b-v1":
        raise ValueError("Binding-read cartridge requires matched cross-entropy")
    return compute_x7b_objective_losses(model,samples,objective=recipe.objective)["total_loss_t"]


def register_planthir_backends():
    return ExperimentModule(
        backend_id="elendril_x7b_binding",backend_version="1.0",program="ELENDRIL-X7B",
        architectures=("BindingRead-Parallel","BindingRead"),objectives=("pure-ce-x7b-v1",),
        model_factory=model_factory,dataset_factory=x6_dataset_factory,loss_fn=loss_fn,
        kernel_factory=x6_kernel_factory,policy_factory=x6_policy_factory,
        default_model_config={"scale":"tiny"},treatment_architecture="BindingRead",
        treatment_model_config={"scale":"tiny"},extra_model_keys=("scale",),
        supports_grouped_loss=True,supports_fp16=True,
    ).register()


import torch

from experiments.v95.model import Executor, parameter_counts


def test_forward_and_gradients():
    initial = torch.tensor([[0, 1, 2]])
    program = torch.tensor([[[1, 0, 1, 2], [2, 1, 2, 1]]])
    for kind in ("shared", "registers", "hybrid", "unstructured", "dependency"):
        model = Executor(5, 8, kind)
        final, trace = model(initial, program)
        assert final.shape == (1, 3, 5) and trace.shape == (1, 2, 3, 5)
        final.sum().backward()
        assert model.readout.weight.grad is not None
        assert parameter_counts(model)["total"] > 0


def test_intervention_changes_state():
    torch.manual_seed(4)
    model = Executor(5, 8)
    initial = torch.tensor([[0, 1, 2]])
    program = torch.tensor([[[1, 0, 1, 2]]])
    normal, _ = model(initial, program)
    changed, _ = model(initial, program, {"step": 0, "apply": lambda x: x * 0})
    assert not torch.allclose(normal, changed)


def test_raw_and_demo_gradients():
    from experiments.v95.model import build, collate_demo, collate_raw

    raw = collate_raw([{"initial": [0, 1], "layout": "R0 = 1 * R1 + 2 ;"}])
    demo = collate_demo(
        [{"demonstrations": [("v0", "v1"), ("v1", "v2")], "query": "v2"}]
    )
    for variant, batch in [("raw", raw), ("demo", demo)]:
        model = build(variant, width=8, modulus=5)
        result = model(batch)
        (result["final"].sum() + result["abstention"].sum()).backward()
        assert all(p.grad is not None for p in model.parameters())


def test_parsed_active_parameters_and_matched_widths():
    from experiments.v95.model import matched_widths

    initial = torch.tensor([[0, 1, 2], [2, 1, 0]])
    program = torch.tensor([[[1, 0, 1, 2]], [[2, 1, 2, 1]]])
    for kind in ("shared", "registers", "hybrid", "unstructured", "dependency"):
        model = Executor(5, 8, kind)
        final, _ = model(initial, program)
        final.square().sum().backward()
        assert all(p.grad is not None for p in model.parameters())
    sizes = matched_widths(
        ["hybrid", "registers"], reference_width=8, modulus=5, maximum_width=20
    )
    assert sizes["hybrid"]["difference"] == 0
    assert abs(sizes["registers"]["difference"]) < sizes["registers"]["target"]

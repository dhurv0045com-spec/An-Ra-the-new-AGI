import time

import pytest
import torch

from experiments.x7.evaluation import evaluate_panel
from experiments.x7.models import build_x7_model
from experiments.x7b.evaluation import evaluate_resumable


def test_resume_family_budget_parity_and_weight_rejection(tmp_path):
    torch.set_num_threads(1)
    model=build_x7_model("P-Ref+", "tiny", seed=7).eval()
    args=dict(device="cpu",folder=tmp_path,step=0,spec_hash="test",batch_size=3)
    a=evaluate_resumable(model,"dev",915,2,deadline=time.time()+300,families=["X01"],**args)
    assert a==evaluate_panel(model,"dev",915,2,families=["X01"],batch_size=1)
    with pytest.raises(TimeoutError):
        evaluate_resumable(model,"dev",915,2,deadline=0,families=["X01","X02"],**args)
    b=evaluate_resumable(model,"dev",915,2,deadline=time.time()+300,families=["X01","X02"],**args)
    assert b==evaluate_panel(model,"dev",915,2,families=["X01","X02"],batch_size=1)
    with torch.no_grad():
        next(model.parameters()).flatten()[0].add_(1)
    with pytest.raises(ValueError,match="Incompatible"):
        evaluate_resumable(model,"dev",915,2,deadline=0,families=["X01"],**args)



def test_serial_decode_preserves_order_and_bounds_when_batch_kernel_diverges():
    from experiments.x7b.models import X7BSerialDecode

    class BatchSensitiveDecoder:
        def generate_bytes_batch(self, prompts, *, max_new_bytes_list=None, **kwargs):
            return [{"text": f"{p}/{max_new_bytes_list[i]}/{len(prompts)}", **kwargs}
                    for i, p in enumerate(prompts)]

    class Model(X7BSerialDecode, BatchSensitiveDecoder):
        pass

    model = Model()
    actual = model.generate_bytes_batch(["B", "A"], max_new_bytes_list=[3, 7], eval_steps_override=2)
    assert actual == [
        {"text": "B/3/1", "eval_steps_override": 2},
        {"text": "A/7/1", "eval_steps_override": 2},
    ]
    assert model.generate_bytes_batch([], max_new_bytes_list=[]) == []
    with pytest.raises(ValueError, match="one generation bound"):
        model.generate_bytes_batch(["A"], max_new_bytes_list=[])

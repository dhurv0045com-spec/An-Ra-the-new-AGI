import unittest
from unittest.mock import patch

import torch

from research.green.agi_frontier_suite import _pick_best
from research.green.ivil_5model_20m import MODEL_IDS_6, build_20m_model


class CausalCampaign(unittest.TestCase):
    def test_tied_predictions_have_no_winner(self):
        with patch("research.green.agi_frontier_suite._score_choice", return_value=-1):
            for answers in (["a", "b"], ["b", "a"]):
                self.assertIsNone(
                    _pick_best(None, "x", answers, torch.device("cpu"))[0]
                )

    @torch.no_grad()
    def test_suffix_invariance(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        x = torch.tensor([[23, 31, 55, 4, 8, 9, 11]], device=device)
        changed = x.clone()
        changed[:, 3:] += 33
        for name in MODEL_IDS_6:
            with self.subTest(name=name):
                model = build_20m_model(name).to(device).eval()
                opts = (
                    {"early_exit_thresh": 0.75}
                    if getattr(model, "prefix_halt", False)
                    else {}
                )
                a = model.forward_with_meta(x, **opts)["logits"]
                b = model.forward_with_meta(changed, **opts)["logits"]
                torch.testing.assert_close(a[:, :3], b[:, :3], atol=1e-6, rtol=0)
                self.assertFalse(torch.equal(a[:, 3:], b[:, 3:]))
                del model

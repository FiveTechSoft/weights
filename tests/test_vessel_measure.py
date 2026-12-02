from types import SimpleNamespace

import pytest
import torch

from engine.vessel_measure import measure_doses


class ToyLM(torch.nn.Module):
    """Deterministic next-token model; actual forwards, not a pretrained LLM."""
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=3)
        self.embed = torch.nn.Embedding(3, 3)
        self.block = torch.nn.Linear(3, 3, bias=False)
        with torch.no_grad():
            self.embed.weight.copy_(torch.eye(3))
            self.block.weight.copy_(torch.tensor([[2., 0., 0.],
                                                  [0., 2., 0.],
                                                  [0., 0., 2.]]))

    def forward(self, input_ids, attention_mask, use_cache):
        assert not use_cache
        return SimpleNamespace(logits=self.block(self.embed(input_ids)))


def test_real_forward_selects_smallest_feasible_gain():
    model = ToyLM().eval()
    delta = torch.tensor([[-2., 2., 0.], [2., -2., 0.], [0., 0., 0.]])
    # Objective is to change token 0 prediction to 1; token 2 must stay correct.
    objective = [dict(ids=[0], label=1)]
    preserve = [dict(ids=[2], label=2)]
    before = {k:v.clone() for k,v in model.state_dict().items()}
    report = measure_doses(model, {"block.weight":delta}, [0,.25,.75,1.],
                           objective, preserve, max_kl=2., max_relative_delta=1.)
    assert report["selected"]["dose"] == .75
    assert report["selected"]["objective_accuracy"] == 1.
    assert report["selected"]["preserve_drop"] == 0.
    assert report["baseline_restored"] and report["state_unchanged"]
    assert report["measured_on_model"] and not report["behavior_certified"]
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in before.items())


def test_preservation_loss_veto_and_no_gain():
    model = ToyLM().eval()
    delta = torch.tensor([[-2., 2., 0.], [2., -2., 0.], [0., 0., 0.]])
    report = measure_doses(model, {"block.weight":delta}, [0,.75],
                           [dict(ids=[0], label=1)], [dict(ids=[1], label=1)],
                           max_kl=10., max_relative_delta=10., max_preserve_drop=0.)
    assert report["selected"] is None
    assert report["details"][1]["preserve_lost"] == 1
    assert report["candidates"][1]["eligible"] is False


def test_reject_protected_overlap_and_training():
    model = ToyLM().eval()
    kwargs = dict(max_kl=1.,max_relative_delta=1.)
    o,p = [dict(ids=[0],label=1)],[dict(ids=[1],label=1)]
    delta = torch.ones(3,3)
    with pytest.raises(ValueError,match="protected"):
        measure_doses(model,{"embed.weight":delta},[0,1],o,p,**kwargs)
    with pytest.raises(ValueError,match="overlapping"):
        measure_doses(model,{"block.weight":delta},[0,1],o,o,**kwargs)
    with pytest.raises(ValueError,match="including zero"):
        measure_doses(model,{"block.weight":delta},[1],o,p,**kwargs)
    model.train()
    with pytest.raises(ValueError,match="eval mode"):
        measure_doses(model,{"block.weight":delta},[0,1],o,p,**kwargs)

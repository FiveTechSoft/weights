"""Tests for exact distribution preservation and restoration."""
from types import SimpleNamespace
import pytest
import torch

from engine.native_distribution import distribution_rows, paired_metrics, passes


def test_identical_distributions_and_same_argmax_different_probabilities():
    before=torch.tensor([[3.,0.,0.],[0.,3.,0.]])
    after=before*5
    targets=torch.tensor([0,2])
    kl,b,c,bh,eh=distribution_rows(before,before,targets)
    assert torch.equal(kl,torch.zeros_like(kl))
    assert torch.equal(b,c)
    kl,b,c,bh,eh=distribution_rows(before,after,targets)
    assert torch.equal(bh,eh)
    assert (kl>0).all()
    assert c[1]>b[1]
    assert not passes(dict(mean_kl=float(kl.mean()),p95_kl=float(kl.max()),
                           delta_nll=float((c-b).mean())),
                      dict(mean_kl=.1,p95_kl=.3,delta_nll=.1))


@pytest.mark.parametrize("bad",[float("nan"),float("inf"),-1,True])
def test_bad_limit(bad):
    with pytest.raises(ValueError,match="invalid preservation limit"):
        passes(dict(mean_kl=0,p95_kl=0,delta_nll=0),dict(mean_kl=bad,p95_kl=1,delta_nll=1))


def test_restore_even_on_forward_error():
    class Fake:
        original=0
        value=0
        def install(self,value):
            self.value=value

    units=Fake()
    def forward(ids):
        if units.value==1:
            raise RuntimeError("forward failed")
        return torch.zeros(len(ids),1,3),None
    examples=SimpleNamespace(batches=[(torch.tensor([[1],[2]]),torch.tensor([0,1]))])
    with pytest.raises(RuntimeError,match="forward failed"):
        paired_metrics(SimpleNamespace(forward=forward),units,1,examples)
    assert units.value==0


def test_paired_metrics_agree_with_reference():
    class Fake:
        original=0
        value=0
        def install(self,value):
            self.value=value
    units=Fake()
    logits=torch.tensor([[2.,1.,0.],[1.,2.,0.]])
    targets=torch.tensor([0,1])
    def forward(ids):
        return (logits[ids[:,0]]*(1+units.value))[:,None,:],None
    examples=SimpleNamespace(batches=[(torch.tensor([[0],[1]]),targets)])
    result=paired_metrics(SimpleNamespace(forward=forward),units,1,examples)
    kl,b,c,bh,eh=distribution_rows(logits,2*logits,targets)
    assert result["mean_kl"]==pytest.approx(float(kl.mean()))
    assert result["delta_nll"]==pytest.approx(float((c-b).mean()))
    assert result["base_correct"]==result["candidate_correct"]==2
    assert result["lost_original_hits"]==0 and units.value==0


def test_nonfinite_logits_rejected():
    with pytest.raises(ValueError,match="nonfinite logits"):
        distribution_rows(torch.tensor([[float("inf"),0.]]),torch.zeros(1,2),torch.tensor([0]))

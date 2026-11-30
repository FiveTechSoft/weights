import itertools

import pytest
import torch

from engine.native_invariant import fit_invariant, fit_fourier_readouts


def test_factor_specific_invariance_reduces_nuisance():
    # The nuisance feature correlates with the target on fit, but changes
    # sign for unfamiliar contexts. The stable feature works everywhere.
    x=torch.tensor([[1.,2.],[1.,4.],[-1.,-2.],[-1.,-4.]],dtype=torch.double)
    y=torch.tensor([[1.],[1.],[-1.],[-1.]],dtype=torch.double)
    g=torch.tensor([0,0,1,1])
    neg=torch.tensor([[0.,0.]],dtype=torch.double)
    baseline,_=fit_invariant(x,neg,y,g,ridge=.2,invariance=0)
    w,report=fit_invariant(x,neg,y,g,ridge=.2,invariance=100)
    test=torch.tensor([[1.,-4.],[-1.,4.]],dtype=torch.double)
    expected=torch.tensor([[1.],[-1.]],dtype=torch.double)
    assert (test@w-expected).norm()<(test@baseline-expected).norm()
    assert abs(w[1,0])<abs(baseline[1,0])
    assert report['within_group_rms']<.05


def test_group_balancing_and_protected_suppression():
    x=torch.tensor([[1.,1.],[-1.,-1.]],dtype=torch.double)
    y=torch.tensor([[1.],[-1.]],dtype=torch.double)
    g=torch.tensor([0,1])
    neg=torch.tensor([[0.,10.]],dtype=torch.double)
    w,report=fit_invariant(x,neg,y,g,negative_weight=100)
    w2,_=fit_invariant(x[[0,0,0,1]],neg,y[[0,0,0,1]],g[[0,0,0,1]],negative_weight=100)
    assert torch.allclose(w,w2,atol=1e-12)
    assert report['negative_rms']<.001


def test_fourier_layout_and_factor_groups():
    p=torch.tensor(list(itertools.product(range(3),repeat=2)))
    a,b=p.double().T
    theta=2*torch.pi/3
    t=torch.stack([torch.ones_like(a),(theta*a).cos(),(theta*a).sin(),(theta*b).cos(),(theta*b).sin()],1)
    w,report=fit_fourier_readouts(t,torch.zeros(2,5,dtype=torch.double),t,p,ridge=1e-8,invariance=1.)
    assert w.shape==(5,5)
    assert torch.allclose(t@w.T,t,atol=1e-7)
    assert set(report)=={'domain','left','right'}


def test_reject_inconsistent_group_targets():
    with pytest.raises(ValueError,match='constant within'):
        fit_invariant(torch.eye(2),torch.zeros(1,2),torch.ones(2,1)*torch.arange(2)[:,None],torch.zeros(2,dtype=torch.long))


@pytest.mark.parametrize('bad',[float('nan'),-1,True])
def test_invalid_penalty(bad):
    with pytest.raises(ValueError,match='regularization'):
        fit_invariant(torch.eye(2),torch.zeros(1,2),torch.ones(2,1),torch.arange(2),invariance=bad)

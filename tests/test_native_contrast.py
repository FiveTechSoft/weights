import pytest
import torch

from engine.native_contrast import fit_contrast,fit_counterfactual_fourier
from engine.native_fourier import features


def test_matched_differences_cancel_context_offset():
    # Context is correlated with the label mean; only within-context changes
    # identify the stable coordinate. Compare identical regularization.
    x=torch.tensor([[1.,10.],[2.,10.],[3.,30.],[4.,30.]],dtype=torch.double)
    y=x[:,:1].clone()
    neg=torch.zeros(2,2,dtype=torch.double)
    contexts=[0,0,1,1]
    a,_=fit_contrast(x,neg,y,contexts,penalty=.1,contrast=0.)
    b,info=fit_contrast(x,neg,y,contexts,penalty=.1,contrast=100.)
    assert info["varying_contexts"]==2
    assert abs(b[0,0]-1)<abs(a[0,0]-1)
    assert abs(b[1,0])<abs(a[1,0])


def test_fourier_factor_order():
    pairs=torch.cartesian_prod(torch.arange(3),torch.arange(3))
    y=features(pairs,3,(1,2,1))
    rows=[dict(format="a",record=1,operands=p.tolist()) for p in pairs]
    w,info=fit_counterfactual_fourier(y,torch.zeros(2,5,dtype=torch.double),y,rows,penalty=1e-8,contrast=4.)
    assert torch.allclose(y@w.T,y,atol=1e-6)
    assert info["left"]["varying_contexts"]==3
    assert info["right"]["varying_contexts"]==3


def test_no_matched_variation_rejected():
    with pytest.raises(ValueError,match="no varying"):
        fit_contrast(torch.eye(2),torch.zeros(1,2),torch.ones(2,1),[0,1])


@pytest.mark.parametrize("bad",[float("nan"),-1.])
def test_bad_contrast(bad):
    with pytest.raises(ValueError,match="invalid penalty"):
        fit_contrast(torch.eye(2),torch.zeros(1,2),torch.ones(2,1),[0,0],contrast=bad)

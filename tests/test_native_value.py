import pytest
import torch

from engine.native_value import compile_value


def test_value_response_one_shared_group():
    # Two query heads share one V head; identity O maps their contributions
    # to separate residual coordinates. The solver must include both heads.
    x=torch.zeros(4,2,4,dtype=torch.double)
    x[:,0,0]=torch.tensor([1.,2.,3.,4.])
    x[:,1,0]=torch.tensor([2.,4.,6.,8.])
    r=torch.zeros(4,4,dtype=torch.double)
    target=x[:,0,:1].clone()
    ids,delta,info=compile_value(x,r,target,torch.eye(4,dtype=torch.double),
        torch.ones(4),torch.eye(4),kv_heads=1,group=0,right=(0,),channels=2,rank=2,
        penalty=1e-5,eps=.01)
    assert ids.unique().numel()==2
    assert delta.shape==(2,4)
    assert info["right_rmse"]<info["uncorrected_rmse"]
    assert info["rank"]==1


def test_value_rms_derivative_matches_finite_difference():
    g=torch.Generator().manual_seed(7)
    r=torch.randn(5,4,generator=g,dtype=torch.double)
    p=torch.randn(3,4,generator=g,dtype=torch.double)
    scale=torch.rand(4,generator=g,dtype=torch.double)+.1
    x=torch.randn(5,4,generator=g,dtype=torch.double)
    rms=(r.square().mean(1)+1e-6).sqrt()
    b=p*scale
    z=(r/rms[:,None])@b.T
    jac=(b[None,:,:]-z[:,:,None]*r[:,None,:]/(4*rms[:,None,None]))/rms[:,None,None]
    def f(t):
        return (t/(t.square().mean(1)+1e-6).sqrt()[:,None])@b.T
    assert torch.allclose(torch.einsum("nrd,nd->nr",jac,x),(f(r+1e-5*x)-f(r-1e-5*x))/2e-5,atol=1e-8)


def test_invalid_group_and_no_signal():
    args=(torch.zeros(3,2,4),torch.ones(3,4),torch.ones(3,1),torch.eye(4),torch.ones(4),torch.eye(4))
    with pytest.raises(ValueError,match="invalid value response data"):
        compile_value(*args,kv_heads=1,group=1,right=(0,),channels=2,rank=2)
    with pytest.raises(ValueError,match="no target-correlated"):
        compile_value(*args,kv_heads=1,group=0,right=(0,),channels=2,rank=2)

import pytest
import torch
import torch.nn.functional as F

from engine.native_bounded_gate import compile_bounded_pairs, SILU_LIPSCHITZ


def contribution(x, values):
    gate, up, down = values
    return F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)


def test_saturates_in_native_swiglu_and_preserves_zero_domain():
    scores = torch.tensor([[1., 0., 0.]], dtype=torch.float64)
    constant = torch.tensor([0., 1., 0.], dtype=torch.float64)
    domain = torch.tensor([0., 0., 1.], dtype=torch.float64)
    directions = torch.tensor([[2., -3.]], dtype=torch.float64)
    values = compile_bounded_pairs(scores, constant, domain, directions)
    x = torch.tensor([[-100.,1.,1.],[100.,1.,1.],[10000.,1.,1.],[10000.,1.,0.]],dtype=torch.float64)
    y = contribution(x, values)
    assert torch.allclose(y[0], torch.zeros(2,dtype=x.dtype), atol=1e-10)
    assert torch.allclose(y[1:3],directions.expand(2,2),atol=1e-9)
    assert torch.equal(y[3],torch.zeros(2,dtype=x.dtype))


def test_ideal_bound_for_arbitrary_scores():
    rng = torch.Generator().manual_seed(81)
    scores, constant, domain, directions = [torch.randn(shape,generator=rng,dtype=torch.float64) for shape in ((5,8),(8,),(8,),(5,4))]
    x = torch.randn(1000,8,generator=rng,dtype=torch.float64)*10
    y = contribution(x,compile_bounded_pairs(scores,constant,domain,directions))
    bound = SILU_LIPSCHITZ*(x@constant).abs()*(x@domain).abs()*directions.norm(dim=1).sum()
    assert torch.all(y.norm(dim=1)<=bound+1e-8)


def test_bfloat16_real_linear_modules_and_opposite_columns():
    scores = torch.tensor([[1.,0.,0.]])
    constant = torch.tensor([0.,1.,0.])
    domain = torch.tensor([0.,0.,1.])
    directions = torch.tensor([[1.,-1.]])
    values = [t.to(torch.bfloat16) for t in compile_bounded_pairs(scores,constant,domain,directions,cutoff=1.,width=.5,slope=16.)]
    mlp = [torch.nn.Linear(3,2,bias=False,dtype=torch.bfloat16),torch.nn.Linear(3,2,bias=False,dtype=torch.bfloat16),torch.nn.Linear(2,2,bias=False,dtype=torch.bfloat16)]
    with torch.inference_mode():
        for module, w in zip(mlp,values):
            module.weight.copy_(w)
        x = torch.tensor([[-4.,1.,1.],[4.,1.,1.],[4.,1.,0.]],dtype=torch.bfloat16)
        result = mlp[2](F.silu(mlp[0](x))*mlp[1](x)).float()
    assert torch.equal(values[2][:,0],-values[2][:,1])
    assert torch.allclose(result,torch.tensor([[0.,0.],[1.,-1.],[0.,0.]]),atol=.02)


@pytest.mark.parametrize('bad',[0.,-1.,float('nan'),float('inf'),True])
def test_reject_invalid_width(bad):
    with pytest.raises(ValueError):
        compile_bounded_pairs(torch.ones(1,2),torch.ones(2),torch.ones(2),torch.ones(1,2),width=bad)

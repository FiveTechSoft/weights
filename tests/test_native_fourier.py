import itertools

import pytest
import torch
import torch.nn.functional as F

from engine.native_fourier import compile_fourier,features


def evaluate(x,w):
    gate,up,down=w
    return F.linear(F.silu(F.linear(x,gate))*F.linear(x,up),down)


@pytest.mark.parametrize("m,law",[(3,(2,1,1)),(5,(2,3,2)),(7,(3,4,1))])
def test_exact_affine_law_on_every_pair(m,law):
    pairs=torch.tensor(list(itertools.product(range(m),repeat=2)))
    x=features(pairs,m,law)
    width=x.shape[1]
    directions=torch.randn(m,width,generator=torch.Generator().manual_seed(7),dtype=torch.float64)
    w=compile_fourier(torch.eye(width,dtype=torch.float64),directions)
    expected=directions[(law[0]*pairs[:,0]+law[1]*pairs[:,1]+law[2])%m]
    assert w[0].shape[0]==4*m-2
    assert torch.allclose(evaluate(x,w),expected,atol=1e-12,rtol=1e-12)


def test_native_bf16_and_quadratic_off_domain():
    pairs=torch.tensor(list(itertools.product(range(5),repeat=2)))
    x=features(pairs,5,(2,3,2))
    directions=torch.eye(9,dtype=torch.float64)[:5]
    w=compile_fourier(torch.eye(9,dtype=torch.float64),directions)
    expected=directions[(2*pairs[:,0]+3*pairs[:,1]+2)%5]
    assert torch.allclose(evaluate(x.bfloat16(),tuple(t.bfloat16() for t in w)).double(),expected,atol=.02)
    assert torch.equal(evaluate(torch.zeros_like(x),w),torch.zeros_like(x))
    assert torch.allclose(evaluate(.01*x,w),1e-4*expected,atol=1e-12)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        features(torch.tensor([[0,5]]),5,(2,3,2))
    with pytest.raises(ValueError):
        compile_fourier(torch.eye(8),torch.ones(5,8))

import pytest
import torch

from engine.contextual_embeddings import contextual_basis, compile_contextual_row, matched_correction


def test_linear_response_and_cap():
    g=torch.Generator().manual_seed(7)
    a,b=torch.randn(2,32,generator=g)
    q=contextual_basis(a,b,g)
    j=torch.randn(64,8,dtype=torch.float64,generator=g)
    r=j@torch.full((8,),.02,dtype=torch.float64)
    w,report=compile_contextual_row(a,q,j,r)
    assert report["predicted_residual_norm"]<.05*report["source_residual_norm"]
    assert not report["clipped"]
    w,report=compile_contextual_row(a,q,j,r*100)
    assert report["clipped"]
    assert abs(report["actual_relative_delta"]-.25)<1e-6
    control=matched_correction(a,w,g)
    assert torch.allclose((control-a).norm(),(w-a).norm(),rtol=1e-5)
    assert not torch.equal(control,w)


def test_degenerate_geometry_rejected():
    g=torch.Generator().manual_seed(7)
    a,b=torch.randn(2,32,generator=g)
    with pytest.raises(ValueError):
        contextual_basis(a,a,g)
    q=contextual_basis(a,b,g)
    with pytest.raises(ValueError):
        compile_contextual_row(a,q,torch.zeros(64,8),torch.ones(64))
    with pytest.raises(ValueError):
        compile_contextual_row(a,q,torch.ones(64,8),torch.zeros(64))
    with pytest.raises(ValueError):
        matched_correction(a,a,g)

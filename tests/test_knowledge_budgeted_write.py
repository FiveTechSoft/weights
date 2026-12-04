import pytest
import torch

from engine.knowledge_budgeted_write import budgeted_factors
from engine.nullspace_write import NullSpaceProjector


def test_budgeted_factors_match_analytic_kkt_solution():
    keys = torch.diag(torch.tensor([2.,1.],dtype=torch.float64))
    targets = torch.tensor([[3.,4.]],dtype=torch.float64)
    expected = torch.tensor([[1.,4./3.]],dtype=torch.float64)
    cap = float(expected.norm())
    r,x,report = budgeted_factors(keys,targets,norm_cap=cap)
    dense = r.double()@x.double()
    assert torch.allclose(dense,expected,rtol=1e-6,atol=1e-7)
    assert report["stored_norm"] <= cap
    assert report["stored_residual_norm"] == pytest.approx(float((expected@keys-targets).norm()),rel=1e-6)
    assert report["numerical_optimum"]["scaled_multiplier"] == pytest.approx(.5)
    assert not report["behavior_certified"]


def test_budgeted_writer_protects_basis_and_respects_collision_floor():
    keys = torch.tensor([[1.,1.],[1.,-1.]],dtype=torch.float64)
    targets = torch.tensor([[3.,1.]],dtype=torch.float64)
    p = NullSpaceProjector(torch.tensor([[0.],[1.]],dtype=torch.float64),1,2,1.)
    r,x,report = budgeted_factors(keys,targets,p,norm_cap=3.)
    dense = r.double()@x.double()
    assert report["stored_width"]==1
    assert torch.allclose(dense,torch.tensor([[2.,0.]],dtype=torch.float64),atol=1e-6)
    assert report["protected_response_norm"] < 1e-7
    assert report["stored_residual_norm"] == pytest.approx(2.**.5)


def test_budgeted_writer_beats_uniformly_clipped_minimum_norm_solution():
    keys = torch.diag(torch.tensor([5.,1.],dtype=torch.float64))
    targets = torch.tensor([[2.,3.]],dtype=torch.float64)
    cap = .5
    unconstrained = targets@torch.linalg.pinv(keys)
    clipped = unconstrained*(cap/unconstrained.norm())
    r,x,report = budgeted_factors(keys,targets,norm_cap=cap)
    assert report["stored_norm"] <= cap
    assert (r.double()@x.double()@keys-targets).norm() < (clipped@keys-targets).norm()


@pytest.mark.parametrize("keys,targets,cap",[
    (torch.eye(2),torch.ones(1,2),0.),
    (torch.zeros(2,2),torch.ones(1,2),1.),
    (torch.eye(2),torch.zeros(1,2),1.),
])
def test_zero_update_is_explicit(keys,targets,cap):
    r,x,report = budgeted_factors(keys,targets,norm_cap=cap)
    assert r.shape==(1,0) and x.shape==(0,2)
    assert report["stored_norm"]==0.
    assert report["stored_residual_norm"]==pytest.approx(float(targets.norm()))


def test_reject_invalid_basis_and_budget():
    p = NullSpaceProjector(torch.ones(2,1,dtype=torch.float64),1,2,1.)
    with pytest.raises(ValueError,match="orthonormal"):
        budgeted_factors(torch.eye(2),torch.ones(1,2),p,norm_cap=1.)
    with pytest.raises(ValueError,match="norm cap"):
        budgeted_factors(torch.eye(2),torch.ones(1,2),norm_cap=-1.)
    with pytest.raises(ValueError,match="nonfinite"):
        budgeted_factors(torch.tensor([[float("nan")]]),torch.ones(1,1),norm_cap=1.)

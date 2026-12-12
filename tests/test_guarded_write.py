import pytest
import torch
from engine.guarded_write import guarded_write


def solve(w,k,r,g,**kwargs):
    policy=dict(max_relative_norm=.5,max_fit_residual=.001,max_guard_drift=1e-7)
    policy.update(kwargs)
    return guarded_write(w,k,r,g,**policy)


def test_exact_guard_and_target():
    w=torch.eye(4)
    x=w.clone()
    k=x[:,2:3]
    g=x[:,:2]
    r=torch.tensor([[.25],[0.],[0.],[0.]])
    result=solve(w,k,r,g)
    assert result.accepted and result.guard_rank==2 and result.target_rank==1
    assert torch.equal((w+result.delta)@g,w@g)
    assert torch.allclose(result.delta@k,r)
    assert torch.equal(w,x)


def test_conflicting_target_refused():
    w=torch.eye(4)
    result=solve(w,w[:,:1],w[:,:1],w[:,:1])
    assert not result.accepted and result.reason=="TARGET_CONFLICT"
    assert result.irreducible_residual==pytest.approx(1.) and not result.delta.any()


def test_norm_cap_refuses_unreachable_fit():
    w=torch.eye(4)
    result=solve(w,w[:,1:2],w[:,2:3],w[:,:1],max_relative_norm=.01)
    assert not result.accepted and result.relative_norm<=.01000002
    assert not result.delta.any()


def test_repeated_guards_and_rank_deficient_targets():
    w=torch.eye(4,dtype=torch.float64)
    k=w[:,2:3].repeat(1,2)
    r=.2*w[:,3:4].repeat(1,2)
    g=torch.cat([w[:,:1],2*w[:,:1],torch.zeros(4,1)],dim=1)
    result=solve(w,k,r,g)
    assert result.accepted and result.guard_rank==1 and result.target_rank==1
    assert result.fit_residual<1e-10


def test_nonfinite_and_bad_policy_fail():
    w=torch.eye(4)
    with pytest.raises(ValueError):
        solve(w,w[:,:1],w[:,:1]*float('nan'),w[:,1:2])
    with pytest.raises(ValueError):
        solve(w,w[:,:1],w[:,:1],w[:,1:2],max_relative_norm=-1)


def test_trust_region_beats_uniform_scaling():
    w=torch.eye(4,dtype=torch.float64)
    k=w[:,1:3]*torch.tensor([1.,10.],dtype=w.dtype)
    r=torch.ones(4,2,dtype=w.dtype)*.1
    cap=.05*float(w.norm())
    unconstrained=r@torch.linalg.pinv(k)
    scaled=unconstrained*(cap/float(unconstrained.norm()))
    result=solve(w,k,r,w[:,:1],max_relative_norm=.05,max_fit_residual=.8)
    assert result.accepted
    assert (result.delta@k-r).norm()<(scaled@k-r).norm()
    assert result.relative_norm<=.05000005


def test_inconsistent_repeated_target_refused():
    w=torch.eye(4,dtype=torch.float64)
    k=w[:,1:2].repeat(1,2)
    r=torch.cat([w[:,2:3],-w[:,2:3]],dim=1)
    result=solve(w,k,r,w[:,:1])
    assert not result.accepted and result.irreducible_residual==pytest.approx(1.)
    assert not result.delta.any()


def test_empty_guards_supported():
    w=torch.eye(4,dtype=torch.float64)
    result=solve(w,w[:,:1],.2*w[:,1:2],torch.empty(4,0))
    assert result.accepted and result.guard_rank==0 and result.guard_drift==0.

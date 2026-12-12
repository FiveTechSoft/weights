import pytest
import torch

from engine.nullspace_write import NullSpaceProjector
from lab.probes.nullspace_k2w.invariant_keys import invariant_factors, dense_norm


def test_invariant_write_annihilates_observed_context_variation():
    eye = torch.eye(6,dtype=torch.float64)
    k = torch.stack((eye[:,0]+eye[:,2],eye[:,0]-eye[:,2],
                     eye[:,1]+eye[:,3],eye[:,1]-eye[:,3]),dim=1)
    ids = ["a","a","b","b"]
    targets = {"a":torch.tensor([2.,1.]),"b":torch.tensor([-1.,3.])}
    p = NullSpaceProjector(eye[:,4:5],5,6,1.)
    r,x,joint,report = invariant_factors(torch.zeros(2,6),k,ids,targets,p,norm_cap=100.,lam=1e-8)
    d = r.double()@x.double()
    assert r.shape==(2,2) and x.shape==(2,6)
    assert report["nuisance_dim"]==2
    assert joint.kept_dim==3
    assert torch.allclose(d@k[:,0],d@k[:,1],atol=1e-6)
    assert torch.allclose(d@k[:,2],d@k[:,3],atol=1e-6)
    assert torch.allclose(d@k[:,0],targets["a"].double(),atol=1e-6)
    assert torch.allclose(d@k[:,2],targets["b"].double(),atol=1e-6)
    assert (d@eye[:,4:5]).norm()<1e-6

    rr,xx,_,capped = invariant_factors(torch.zeros(2,6),k,ids,targets,p,norm_cap=.1,lam=1e-8)
    assert dense_norm(rr,xx)<=.1000001
    assert capped["cap_scale"]<1.


def test_invariant_write_rejects_bad_inputs():
    w = torch.zeros(2,4)
    keys = torch.eye(4)[:,:2]
    targets = {"a":torch.ones(2)}
    p = NullSpaceProjector(torch.eye(4,dtype=torch.float64)[:,2:3],3,4,1.)
    with pytest.raises(ValueError,match="facts"):
        invariant_factors(w,keys,["a","b"],targets,p,norm_cap=1.)
    with pytest.raises(ValueError,match="norm cap"):
        invariant_factors(w,keys,["a","a"],targets,p,norm_cap=0.)

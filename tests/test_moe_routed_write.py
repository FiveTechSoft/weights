import math

import pytest
import torch
import torch.nn.functional as F

from engine.moe_routed_write import compile_routed_down


def test_joint_budget_uses_effective_gate_coefficients():
    # One sample, two experts, coefficients deliberately not normalized.
    ids = torch.tensor([[0,1]])
    coeff = torch.tensor([[2.,1.]],dtype=torch.float64)
    keys = torch.ones(1,2,1,dtype=torch.float64)
    targets = torch.tensor([[5.]],dtype=torch.float64)
    updates,rep = compile_routed_down(ids,coeff,keys,targets,num_experts=3,
                                      selected_experts=[1,0],norm_cap=1.)
    actual = [float(r.double()@x.double()) for r,x in updates.values()]
    assert actual == pytest.approx([2/math.sqrt(5),1/math.sqrt(5)],rel=1e-6)
    assert rep["joint_norm"]<=1.
    assert rep["stored_relative_residual"] == pytest.approx((5-math.sqrt(5))/5,rel=1e-6)
    assert rep["selected_experts"]==[0,1] and 2 not in updates
    assert rep["fixed_routing_only"] and not rep["behavior_certified"]


def test_swiglu_local_forward_parity_and_preservation():
    g = torch.Generator().manual_seed(20261205)
    def rand(*shape):
        return torch.randn(shape,generator=g,dtype=torch.float64)
    h,router = rand(64,6),rand(4,6)
    gu,down = rand(4,6,6),rand(4,6,3)
    probs = (h@router.T).softmax(dim=-1)
    c,ids = probs.topk(2,dim=-1)
    c = c/c.sum(dim=-1,keepdim=True)

    def forward(bank):
        output = torch.zeros_like(h)
        key_rows = []
        for i in range(len(h)):
            slot_keys = []
            for slot in range(2):
                e = int(ids[i,slot])
                gate,up = F.linear(h[i],gu[e]).chunk(2)
                key = F.silu(gate)*up
                slot_keys.append(key)
                output[i] += c[i,slot]*F.linear(key,bank[e])
            key_rows.append(torch.stack(slot_keys))
        return output,torch.stack(key_rows)

    base,keys = forward(down)
    truth = torch.zeros_like(down)
    for expert in (1,3):
        truth[expert,:,1:] = .1*rand(6,2)
    desired,_ = forward(down+truth)
    protected = torch.tensor([[1.],[0.],[0.]],dtype=torch.float64)
    updates,rep = compile_routed_down(ids,c,keys,(desired-base).T,num_experts=4,
                selected_experts=[3,1],norm_cap=float(truth.norm())*1.1,
                preservation_bases={1:protected,3:protected})
    candidate = down.clone()
    for e,(r,x) in updates.items():
        candidate[e] += r.double()@x.double()
    actual,_ = forward(candidate)
    assert torch.allclose(actual,desired,atol=2e-6,rtol=1e-6)
    assert torch.equal(candidate[[0,2]],down[[0,2]])
    assert torch.equal(candidate[:,:,:1],down[:,:,:1])
    assert rep["stored_relative_residual"]<1e-6
    assert rep["covered_samples"]==int(((ids==1)|(ids==3)).any(dim=1).sum())
    assert all(v["protected_response_norm"]<1e-8 for v in rep["expert_diagnostics"].values())


def test_fully_protected_expert_does_not_receive_update():
    ids = torch.tensor([[0,1],[0,2]])
    coeff = torch.ones(2,2)
    keys = torch.ones(2,2,2)
    updates,rep = compile_routed_down(ids,coeff,keys,torch.tensor([[2.,3.]]),
        num_experts=3,selected_experts=[0,1],norm_cap=10.,
        preservation_bases={0:torch.eye(2)})
    r,x = updates[0]
    assert torch.count_nonzero(r@x)==0
    assert rep["expert_diagnostics"][0]["null_width"]==0
    # Second sample cannot be addressed by expert 1.
    assert rep["stored_relative_residual"]==pytest.approx(3/math.sqrt(13),rel=1e-6)


def test_invalid_routes_fail_closed():
    ids = torch.tensor([[0,1]])
    c,k,y = torch.ones(1,2),torch.ones(1,2,3),torch.ones(2,1)
    args = dict(num_experts=3,selected_experts=[0,1],norm_cap=1.)
    with pytest.raises(ValueError,match="duplicate expert"):
        compile_routed_down(torch.tensor([[0,0]]),c,k,y,**args)
    with pytest.raises(ValueError,match="invalid routing values"):
        compile_routed_down(ids,-c,k,y,**args)
    with pytest.raises(ValueError,match="no selected expert"):
        compile_routed_down(ids,c,k,y,**dict(args,selected_experts=[2]))
    with pytest.raises(ValueError,match="orthonormal"):
        compile_routed_down(ids,c,k,y,**args,preservation_bases={0:torch.ones(3,1)})
    with pytest.raises(ValueError,match="fully protected"):
        compile_routed_down(ids,c,k,y,**args,preservation_bases={0:torch.eye(3),1:torch.eye(3)})

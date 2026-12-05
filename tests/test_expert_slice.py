import pytest
import torch

from engine.expert_slice import create_slice_patch, replay_slice, slice_sha256


def test_replay_is_exact_and_bound_to_both_payloads():
    w = torch.ones(3,4,dtype=torch.bfloat16)
    r = torch.full((3,1),.01)
    x = torch.ones(1,4)
    patch,report = create_slice_patch(w,r,x,relative_cap=.02)
    candidate = replay_slice(w,patch,report)
    assert report["changed_elements"]==12
    assert torch.equal(w,torch.ones_like(w))
    assert slice_sha256(replay_slice(candidate,patch,report,reverse=True))==slice_sha256(w)
    with pytest.raises(ValueError,match="fingerprint"):
        replay_slice(candidate,patch,report)
    patch["after"][0,0] = 2.
    with pytest.raises(ValueError,match="digest"):
        replay_slice(w,patch,report)


def test_rounded_cap_and_invalid_inputs():
    w = torch.full((2,3),256.,dtype=torch.bfloat16)
    r,x = torch.full((2,1),1.1),torch.ones(1,3)
    with pytest.raises(ValueError,match="budget exceeded"):
        create_slice_patch(w,r,x,relative_cap=.005)
    with pytest.raises(ValueError,match="invalid relative cap"):
        create_slice_patch(w,r,x,relative_cap=float("nan"))
    with pytest.raises(ValueError,match="invalid factors"):
        create_slice_patch(w,torch.ones(3,1),x,relative_cap=.01)

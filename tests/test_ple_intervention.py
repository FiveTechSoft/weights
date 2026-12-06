import pytest
import torch

from engine.expert_slice import replay_slice, slice_sha256
from engine.ple_intervention import make_patch, causal_gates


def test_bf16_row_roundtrip():
    w = torch.linspace(-1,1,128).bfloat16()
    d = torch.ones(128,dtype=torch.float64)
    patch,report = make_patch(w,d,.04*float(w.double().norm()))
    assert 0<report["actual_relative_norm"]<=.05
    assert report["source_sha256"]==slice_sha256(w)
    edited = replay_slice(w[None],patch,report)
    assert not torch.equal(edited[0],w)
    restored = replay_slice(edited,patch,report,reverse=True)
    assert torch.equal(restored[0],w)
    with pytest.raises(ValueError):
        replay_slice(edited,patch,report)


def test_invalid_or_excessive_dose():
    w = torch.ones(128,dtype=torch.bfloat16)
    d = torch.ones(128)
    for dose in (0,-1,float("nan"),.06*float(w.double().norm())):
        with pytest.raises(ValueError):
            make_patch(w,d,dose)
    with pytest.raises(ValueError):
        make_patch(w,d*0,.1)
    with pytest.raises(ValueError):
        make_patch(w.float(),d,.1)


def test_causal_gates():
    assert all(causal_gates(.08,-.06,.02,True,True,True,[1,1.05,.95,1]).values())
    result = causal_gates(.02,.01,.02,False,True,False,[1,1,.8,1])
    assert not result["signed_negative"]
    assert not result["beats_random"]
    assert not result["wrong_address_exact"]
    assert not result["restore_exact"]
    assert not result["matched_actual_norm"]
    with pytest.raises(ValueError):
        causal_gates(float("nan"),-.06,.02,True,True,True,[1,1,1,1])

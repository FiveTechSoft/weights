"""B4 two-matrix bridge tests, no pretrained model weights required."""
import numpy as np
import pytest
import torch

from lab.probes.pretrained_edits import context_to_weights as m
from lab.probes.pretrained_edits import context_to_weights_b2 as b2
from lab.probes.pretrained_edits import context_to_weights_b3 as b3
from lab.probes.pretrained_edits import context_to_weights_b4 as b


def test_identity_codes_are_orthogonal_and_head_repeated():
    c=b.identity_codes(10,2,64,3.)
    assert c.shape==(10,128)
    assert np.allclose(c@c.T,9*np.eye(10),atol=1e-12)
    assert np.array_equal(c[:,:64],c[:,64:])
    assert np.array_equal(c,b.identity_codes(10,2,64,3.))
    with pytest.raises(ValueError):
        b.identity_codes(10,2,8,1.)


def test_combined_virtual_bridge_matches_dense_weights():
    from transformers import Qwen2Config,Qwen2ForCausalLM
    torch.manual_seed(17)
    cfg=Qwen2Config(vocab_size=64,hidden_size=32,intermediate_size=64,
                    num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,
                    max_position_embeddings=64,attention_dropout=0.)
    cfg._attn_implementation="eager"
    model=Qwen2ForCausalLM(cfg).eval()
    ids=[1,4,9,13,11,8,7]
    original=m.state_hash(model)
    base=m.direct(model,ids)
    E=(torch.randn(5,32)*.02,torch.randn(5,16)*.02)
    D=(torch.randn(5,64)*.02,torch.randn(5,32)*.02)
    with b3.native_hooks(model,{1:E}),b2.installed(model,{1:D}):
        virtual=m.direct(model,ids)
    assert m.state_hash(model)==original
    layer=model.model.layers[1]
    weights=(layer.self_attn.v_proj.weight,layer.mlp.down_proj.weight)
    originals=[w.detach().clone() for w in weights]
    try:
        with torch.no_grad():
            for w,(F,R) in zip(weights,(E,D)):
                w.add_(R.T@F)
        assert torch.allclose(virtual,m.direct(model,ids),atol=m.ATOL,rtol=m.RTOL)
    finally:
        with torch.no_grad():
            for w,x in zip(weights,originals):
                w.copy_(x)
    assert m.state_hash(model)==original
    assert torch.equal(m.direct(model,ids),base)


def test_bridge_gate_requires_development_gain_and_preservation():
    def stats(l,d,p=35):
        return dict(learning=dict(facts=l),development=dict(facts=d,median_margin_delta=1.),
                    preserve=dict(baseline_hits=35,retained=p))
    metrics=dict(bridge=stats(9,8),decoder_only=stats(9,6),
                 wrong_fact=stats(0,0),random=stats(1,1))
    assert all(b.gate(metrics).values())
    metrics["decoder_only"]=stats(9,7)
    assert not b.gate(metrics)["decoder_advantage"]
    metrics["bridge"]=stats(9,8,34)
    assert not b.gate(metrics)["preservation"]

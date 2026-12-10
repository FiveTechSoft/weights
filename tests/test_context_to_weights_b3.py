"""B3 native V layout, oracle position, virtual weight equivalence and gates."""
import pytest
import torch

from lab.probes.pretrained_edits import context_to_weights as m
from lab.probes.pretrained_edits import context_to_weights_b3 as b


def tiny():
    from transformers import Qwen2Config,Qwen2ForCausalLM
    torch.manual_seed(19)
    cfg=Qwen2Config(vocab_size=64,hidden_size=32,intermediate_size=64,
                    num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,
                    max_position_embeddings=64,attention_dropout=0.)
    cfg._attn_implementation="eager"
    return Qwen2ForCausalLM(cfg).eval()


def test_color_token_single_difference():
    row=dict(prefix_ids=dict(A=[1,4,5],B=[1,7,5],neutral=[1,8,5]),
             labels=dict(red=4,blue=7),expected_A="red",expected_B="blue")
    assert b.color_index(row)==1
    row["prefix_ids"]["neutral"]=[2,8,5]
    with pytest.raises(ValueError):
        b.color_index(row)


def test_native_value_cache_layout_and_oracle_position():
    model=tiny()
    ids=[1,4,9,13,11]
    original=m.state_hash(model)
    _,_,v=b.capture_v(model,ids,1)
    cache=m.prefill(model,ids)
    native=m.cache_tensors(cache,model.config,len(ids))
    assert torch.equal(b.flatten_value(native["layer.1.V"],2),v[2])
    expected=torch.randn_like(v[2])
    with b.oracle_hooks(model,2,{1:expected},"absolute"):
        _,_,edited=b.capture_v(model,ids,1)
    assert torch.equal(edited[2],expected)
    assert torch.equal(edited[:2],v[:2])
    assert torch.equal(edited[3:],v[3:])
    with b.oracle_hooks(model,2,{1:expected},"delta"):
        _,_,edited=b.capture_v(model,ids,1)
    assert torch.equal(edited[2],v[2]+expected)
    assert m.state_hash(model)==original


def test_virtual_v_matrix_equivalence_all_tokens_and_restoration():
    model=tiny()
    ids=[1,4,9,13,11]
    original=m.state_hash(model)
    base=m.direct(model,ids)
    F=torch.randn(5,32)*.02
    R=torch.randn(5,16)*.02
    with b.native_hooks(model,{1:(F,R)}):
        virtual=m.direct(model,ids)
        _,x,v=b.capture_v(model,ids,1)
    w=model.model.layers[1].self_attn.v_proj.weight
    orig=w.detach().clone()
    try:
        with torch.no_grad():
            w.add_(R.T@F)
        assert torch.allclose(virtual,m.direct(model,ids),atol=m.ATOL,rtol=m.RTOL)
        _,x2,v2=b.capture_v(model,ids,1)
        assert torch.equal(x,x2)
        assert torch.allclose(v,v2,atol=m.ATOL,rtol=m.RTOL)
    finally:
        with torch.no_grad():
            w.copy_(orig)
    assert m.state_hash(model)==original
    assert torch.equal(m.direct(model,ids),base)
    with pytest.raises(RuntimeError):
        with b.native_hooks(model,{1:(F,R)}):
            raise RuntimeError("cleanup")
    assert not model.model.layers[1].self_attn.v_proj._forward_hooks


def test_rule_selection_requires_reverse_and_wrong_controls():
    def stats(a,b_,n,w):
        def row(f):
            return dict(facts=f,hits=2*f,median_margin_delta=1.)
        return dict(A=row(a),B=row(b_),neutral=row(n),wrong=row(w))
    assert b.select_rule(dict(absolute=stats(10,5,0,0),delta=stats(8,8,0,0)))=="delta"
    assert b.select_rule(dict(absolute=stats(10,10,7,0),delta=stats(8,8,0,5))) is None
    assert b.select_rule(dict(absolute=stats(8,8,0,0),delta=stats(8,8,0,0)))=="absolute"

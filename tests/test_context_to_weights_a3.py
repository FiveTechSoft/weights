"""C2W A3/A4 tests on random tiny Qwen only."""
import pytest
import torch

from lab.probes.pretrained_edits import context_to_weights as m
from lab.probes.pretrained_edits import context_to_weights_a3 as a


def tiny():
    from transformers import Qwen2Config,Qwen2ForCausalLM
    torch.manual_seed(12)
    cfg=Qwen2Config(vocab_size=64,hidden_size=32,intermediate_size=64,
                    num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,
                    max_position_embeddings=64,attention_dropout=0.)
    cfg._attn_implementation="eager"
    return Qwen2ForCausalLM(cfg).eval()


def test_full_sham_partial_and_immutable_cache():
    model=tiny()
    x,y=[1,4,9,13],[1,4,10,13]
    suffix=[11,8,7]
    ca,cb=m.prefill(model,x),m.prefill(model,y)
    cfg=model.config
    ha,hb=a.cache_hash(ca,cfg,4),a.cache_hash(cb,cfg,4)
    full=a.swap_cache(cb,ca,cfg,4,range(3))
    assert a.cache_hash(full,cfg,4)==ha
    assert torch.equal(m.continue_prefix(model,full,suffix,4),m.continue_prefix(model,ca,suffix,4))
    sham=a.swap_cache(cb,cb,cfg,4,range(3))
    assert torch.equal(m.continue_prefix(model,sham,suffix,4),m.continue_prefix(model,cb,suffix,4))
    partial=a.swap_cache(cb,ca,cfg,4,[1],["V"])
    expected=dict(hb)
    expected["layer.1.V"]=ha["layer.1.V"]
    assert a.cache_hash(partial,cfg,4)==expected
    logits,states=a.replay_capture(model,partial,suffix,4)
    assert len(states)==9
    assert torch.equal(logits,m.continue_prefix(model,partial,suffix,4))
    assert a.cache_hash(ca,cfg,4)==ha and a.cache_hash(cb,cfg,4)==hb
    with pytest.raises(ValueError):
        a.swap_cache(cb,ca,cfg,5,[1])
    with pytest.raises(ValueError):
        a.swap_cache(cb,ca,cfg,4,[1,1])
    with pytest.raises(ValueError):
        a.swap_cache(cb,ca,cfg,4,[3])


def test_select_requires_two_templates_per_fact_and_matched_control():
    def arm(v):
        return dict(A_minus_B=v,A=dict(correct=v>0))
    rows=[]
    for i in range(10):
        for t in range(2):
            arms={"B":arm(-2)}
            for band,v,control in (("early",0,1),("middle",1,0),("late",2,0)):
                arms[band]=arm(v)
                arms[band+"_unrelated"]=arm(control)
            rows.append(dict(id=f"{i}-{t}",entity=str(i),arms=arms))
    selected,stats=a.select_band(rows)
    assert selected=="late" and stats["late"]["improved_facts"]==10
    assert not stats["early"]["supported"]
    for row in rows[::2]:
        row["arms"]["late"]=arm(-3)
    assert a.select_band(rows)[0]=="middle"


def test_capture_file_and_tensor_integrity(tmp_path):
    payload={"layer.0.K":torch.ones(1,2,4,8)}
    path=tmp_path/"captures"/"entity-L1-A.safetensors"
    entry=dict(id="entity-L1",arm="A",**m.archive_capture(path,payload))
    assert torch.equal(a.load_archive(tmp_path,entry)["layer.0.K"],payload["layer.0.K"])
    entry["tensors"]["layer.0.K"]["sha256"]="0"*64
    with pytest.raises(ValueError,match="tensor mismatch"):
        a.load_archive(tmp_path,entry)

"""B2 sequential virtual compiler tests on random tiny Qwen."""
import numpy as np
import pytest
import torch

from lab.probes.pretrained_edits import context_to_weights as m
from lab.probes.pretrained_edits import context_to_weights_b2 as b


def tiny():
    from transformers import Qwen2Config,Qwen2ForCausalLM
    torch.manual_seed(11)
    cfg=Qwen2Config(vocab_size=64,hidden_size=32,intermediate_size=64,
                    num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,
                    max_position_embeddings=64,attention_dropout=0.)
    cfg._attn_implementation="eager"
    return Qwen2ForCausalLM(cfg).eval()


def test_sequential_virtual_equals_dense_toy_update_and_restores():
    model=tiny()
    rows=[dict(id="a",ids=[1,3,7,9]),dict(id="b",ids=[1,5,8,10])]
    background=[[1,4,6,12],[2,11,13,14]]
    original=m.state_hash(model)
    desired={}
    for row in rows:
        for layer in (0,2):
            _,_,h=b.capture(model,row["ids"],layer)
            desired[(row["id"],layer)]=h+torch.randn_like(h)*.01
    patches,stats=b.sequential_fit(model,rows,background,desired,.5,layers=(0,2))
    assert set(patches)=={0,2}
    assert all(stats[str(i)]["solve"]["rank_bound"]==2 for i in patches)
    with b.installed(model,patches):
        virtual=m.direct(model,rows[0]["ids"])
    assert m.state_hash(model)==original
    weights={i:model.model.layers[i].mlp.down_proj.weight for i in patches}
    originals={i:w.detach().clone() for i,w in weights.items()}
    try:
        with torch.no_grad():
            for i,(F,R) in patches.items():
                weights[i].add_(R.T@F)
        assert torch.allclose(virtual,m.direct(model,rows[0]["ids"]),atol=m.ATOL,rtol=m.RTOL)
    finally:
        with torch.no_grad():
            for i,w in weights.items():
                w.copy_(originals[i])
    assert m.state_hash(model)==original
    with pytest.raises(RuntimeError):
        with b.installed(model,patches):
            raise RuntimeError("test cleanup")
    assert all(not model.model.layers[i].mlp.down_proj._forward_hooks for i in patches)


def test_geometry_reports_entity_not_only_color():
    learn=[dict(id="a",entity="a",expected_A="red"),dict(id="b",entity="b",expected_A="red")]
    dev=[dict(id="c",entity="a",expected_A="red")]
    keys={("a",0):torch.tensor([[1.,0.],[0.,1.]]),
          ("b",0):torch.tensor([[0.,1.],[1.,0.]]),
          ("c",0):torch.tensor([[1.,0.],[1.,0.]])}
    indices={r["id"]:0 for r in learn+dev}
    assert b.geometry(learn,dev,keys,indices,0,"entity")["entity_matches"]==1
    final=b.geometry(learn,dev,keys,indices,0,"final")
    assert final["entity_matches"]==0 and final["color_matches"]==1
    assert np.isclose(final["rows"][0]["margin"],-1.)


def test_selection_rejects_high_gain_with_preservation_loss():
    def stats(retained,facts,hits):
        return dict(preserve=dict(retained=retained,baseline_hits=35),
                    development=dict(facts=facts,hits=hits))
    assert b.select({"0.5":stats(35,3,8),"1.0":stats(33,10,20)})==.5
    assert b.select({"0.5":stats(34,3,8),"1.0":stats(35,3,8)})==.5

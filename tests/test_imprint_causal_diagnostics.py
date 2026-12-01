"""Numeric and hook tests; no pretrained transfer claim."""
import numpy as np
import pytest
import torch

from engine.imprint_subspace import image_basis,projected_state
from lab.probes.pretrained_edits import imprint_causal_diagnostics as d
from lab.probes.pretrained_edits import imprint_real_pilot as p


def test_projected_transfer_preserves_orthogonal_recipient_component():
    rng = np.random.default_rng(20261201)
    q = image_basis(rng.normal(size=(896,128)))
    h = rng.normal(size=(20,896))
    t = rng.normal(size=(20,128))@q.T
    result = projected_state(torch.from_numpy(h),torch.from_numpy(t),torch.from_numpy(q)).numpy()
    np.testing.assert_allclose((result-t)@q,0.,atol=2e-13)
    change = result-h
    np.testing.assert_allclose(change-(change@q)@q.T,0.,atol=2e-13)
    assert np.linalg.norm(result-t)>1
    assert np.linalg.norm((t-h)-((t-h)@q)@q.T)>1


def test_projection_cast_is_explicit():
    h = torch.tensor([[2.,3.,5.]],dtype=torch.bfloat16)
    t = torch.tensor([[7.,0.,0.]],dtype=torch.float64)
    q = torch.tensor([[1.],[0.],[0.]],dtype=torch.float64)
    out = projected_state(h,t,q)
    assert out.dtype==h.dtype
    assert torch.equal(out,torch.tensor([[7.,3.,5.]],dtype=h.dtype))
    assert torch.equal(h,torch.tensor([[2.,3.,5.]],dtype=h.dtype))


def test_basis_rejects_bad_rank():
    with pytest.raises(ValueError):
        image_basis(np.ones((4,2)))
    with pytest.raises(ValueError):
        image_basis(np.array([[np.inf]]))
    with pytest.raises(ValueError):
        image_basis(np.zeros((1,2)))


def test_logit_metrics_distinguish_tie_from_correctness():
    x = torch.tensor([4.,4.,1.,-2.])
    assert d.true_token_metrics(x,1)==dict(prediction=0,correct=False,rank=1,margin=0.)
    assert d.true_token_metrics(x,2)==dict(prediction=0,correct=False,rank=3,margin=-3.)
    assert d.true_token_metrics(torch.tensor([1.,5.,4.]),1)==dict(prediction=1,correct=True,rank=1,margin=1.)


def test_development_selection_excludes_all_old_rows_and_balances_relations():
    rels = sorted(p.V2_TARGET_REL)[:4]
    rows = [{"relation":r,"labels":[1,2]} for r in rels for _ in range(10)]
    pd = [1]*40
    pr = [0]*40
    sel = dict(targets=[0,10,20,30],anchors=[1],background=[11])
    selected = d.development_targets(rows,pd,pr,sel,n=8)
    assert len(set(selected))==8
    assert not set(selected).intersection([0,10,20,30,1,11])
    assert all(sum(rows[i]["relation"]==r for i in selected)==2 for r in rels)
    with pytest.raises(ValueError):
        d.development_targets(rows,pd,pr,sel,n=40)


def test_projected_online_hook_preserves_non_target_rows_and_current_complement():
    from types import SimpleNamespace
    class Core(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Identity()])
        def forward(self,input_ids,use_cache=False):
            states = torch.nn.functional.one_hot(input_ids,num_classes=8).float()
            return SimpleNamespace(last_hidden_state=self.layers[0](states))
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1))
            self.model = Core()
            self.lm_head = torch.nn.Identity()
    model = Model()
    ids = [[0,2],[0,3],[0,4]]
    plan = [[0,1,2]]
    before = p.state_hash(model)
    desired = np.zeros((1,8))
    desired[0,6] = .5
    basis = np.eye(8)[:,[6]]
    base = d.measure(model,ids,plan,[0,1,2],[6,3,4])
    full = d.measure(model,ids,plan,[0,1,2],[6,3,4],positions=[1]*3,
                targets={0:np.vstack([desired,np.eye(8)[3],np.eye(8)[4]])})
    sparse = p.score(model,ids,3,batch_plan=plan,positions=[1]*3,
                targets={0:desired},target_rows=[0],preserve_basis={0:basis})
    assert base["hits"]==2
    assert full["hits"]==3
    assert sparse==[2,3,4]
    assert p.score(model,ids,3,batch_plan=plan)==[2,3,4]
    assert p.state_hash(model)==before
    assert not model.model.layers[0]._forward_hooks


def test_paired_metrics_keep_fixed_mask_and_measure_per_row_delta():
    base = dict(rows=[dict(correct=False,margin=-5.),dict(correct=False,margin=-1.),
                      dict(correct=True,margin=3.)])
    arm = dict(rows=[dict(correct=True,margin=2.),dict(correct=False,margin=-2.),
                     dict(correct=False,margin=-99.)])
    assert d.paired_metrics(base,arm,[True,True,False]) == dict(
        total=2,hits=1,gained=1,lost=0,median_margin_delta=3.,
        margin_delta=[7.,-1.,None])
    all_rows = d.paired_metrics(base,arm,[True,True,True])
    assert all_rows["lost"]==1 and all_rows["total"]==3
    with pytest.raises(ValueError):
        d.paired_metrics(base,arm,[False,False,False])
    with pytest.raises(ValueError):
        d.paired_metrics(base,arm,[True])


def test_compact_plan_contains_only_selected_in_fixed_length_groups():
    ids = [[0,1],[1],[2,3],[3],[4,5],[5]]
    assert d.compact_plan(ids,[4,1,0,3],2)==[[4,0],[1,3]]
    with pytest.raises(ValueError):
        d.compact_plan(ids,[4,4])


@pytest.mark.parametrize("family",["llama","qwen2"])
def test_dual_capture_equals_two_separate_real_architecture_captures(family):
    from transformers import LlamaConfig,LlamaForCausalLM,Qwen2Config,Qwen2ForCausalLM
    config,cls = ((LlamaConfig,LlamaForCausalLM) if family=="llama"
                  else (Qwen2Config,Qwen2ForCausalLM))
    torch.manual_seed(17)
    model = cls(config(vocab_size=32,hidden_size=32,intermediate_size=64,
                num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,
                tie_word_embeddings=False)).eval()
    rows = [([1,2,3],1),([4,5],0),([6,7,8],0)]
    layers = [0,2]
    before = p.state_hash(model)
    both = d.capture_positions(model,rows,layers,2)
    for position in ("subject","last"):
        expected,_ = p.capture_many(model,[(ids,pos if position=="subject" else len(ids)-1)
                                           for ids,pos in rows],layers,2)
        for layer in layers:
            np.testing.assert_array_equal(both[position][layer],expected[layer])
    assert p.state_hash(model)==before
    assert not any(block._forward_hooks for block in model.model.layers)

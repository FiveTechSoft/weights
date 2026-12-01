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


def test_d2_control_permutations_preserve_relation_only_for_matched_control():
    relations = [f"r{i}" for i in range(10)]*10
    controls = d.relation_controls(relations)
    for indices in controls.values():
        assert sorted(indices.tolist())==list(range(100))
        assert not np.any(indices==np.arange(100))
    assert all(relations[i]==relations[j] for i,j in enumerate(controls["relation_shuffled"]))
    assert all(relations[i]!=relations[j] for i,j in enumerate(controls["global_shuffled"]))
    with pytest.raises(ValueError):
        d.relation_controls(relations[:-1])


def test_d2_gate_requires_absolute_recovery_paired_control_and_margin():
    def arm(hits,margin):
        return dict(rows=[dict(correct=i in hits,margin=margin) for i in range(100)])
    base = arm(set(),-2.)
    candidate = arm(set(range(20)),-1.)
    control = arm(set(range(5)),-3.)
    arms = {"base":base,"last_projected_aligned":candidate,
            "last_projected_global_shuffled":control,"last_projected_relation_shuffled":control}
    result = d.confirmation_result(arms,[True]*100)
    assert result["supported"]
    assert result["comparisons"]["relation_shuffled"]["wins"]==15
    assert result["comparisons"]["relation_shuffled"]["exact_mcnemar_p"]==2/2**15
    arms["last_projected_relation_shuffled"] = arm(set(range(15)),-3.)
    assert not d.confirmation_result(arms,[True]*100)["supported"]
    arms["last_projected_relation_shuffled"] = control
    arms["last_projected_aligned"] = arm(set(range(20)),-3.)
    assert not d.confirmation_result(arms,[True]*100)["supported"]
    assert not d.confirmation_result(arms,[True]*84+[False]*16)["supported"]


def test_d2_selection_excludes_d1_and_checks_case_identity(monkeypatch):
    import hashlib
    import json
    rels = sorted(p.V2_TARGET_REL)[:10]
    rows = [dict(relation=r,labels=[1,2],case_id=i*20+j)
            for i,r in enumerate(rels) for j in range(20)]
    pd = [1]*len(rows)
    pr = [0]*len(rows)
    sel = dict(targets=[0],anchors=[20],background=[40])
    d1 = d.development_targets(rows,pd,pr,sel)
    expected = d.development_targets(rows,pd,pr,dict(sel,d1=d1),n=100)
    case_sha = hashlib.sha256(json.dumps([rows[i]["case_id"] for i in expected],
                               separators=(",",":")).encode()).hexdigest()
    monkeypatch.setattr(d,"D2_CASE_SHA",case_sha)
    assert d.confirmation_targets(rows,pd,pr,sel)==expected
    assert not set(expected).intersection(d1+[0,20,40])
    monkeypatch.setattr(d,"D2_CASE_SHA","0"*64)
    with pytest.raises(ValueError,match="case identity"):
        d.confirmation_targets(rows,pd,pr,sel)


def test_d3_relation_mean_replacement_and_matched_control():
    from lab.probes.pretrained_edits import imprint_d3
    # Donor relation offset is removed; recipient calibration offset replaces it.
    target = np.array([[12.,1.],[14.,2.],[30.,3.],[34.,4.]])
    donor_cal = np.array([[8.,0.],[12.,0.],[26.,0.],[30.,0.]])
    recipient_cal = np.array([[98.,0.],[102.,0.],[198.,0.],[202.,0.]])
    rel = ["A","A","B","B"]
    ix = np.array([1,0,3,2])
    arms = imprint_d3.relation_targets(target,donor_cal,recipient_cal,rel,rel,ix)
    np.testing.assert_array_equal(arms["centered_aligned"],[[102.,1.],[104.,2.],[202.,3.],[206.,4.]])
    np.testing.assert_array_equal(arms["centered_shuffled"],arms["centered_aligned"][ix])
    np.testing.assert_array_equal(arms["recipient_mean"],[[100.,0.],[100.,0.],[200.,0.],[200.,0.]])
    np.testing.assert_array_equal(arms["uncentered_shuffled"],target[ix])
    with pytest.raises(ValueError):
        imprint_d3.relation_targets(target,donor_cal,recipient_cal,rel,rel,[2,3,0,1])
    with pytest.raises(ValueError):
        imprint_d3.relation_targets(target,donor_cal,recipient_cal,rel,["A"]*4,ix)


def test_d3_cohort_disjoint_and_no_same_answer_collisions(monkeypatch):
    from lab.probes.pretrained_edits import imprint_d3
    rows,pd,pr = [],[],[]
    for rel in imprint_d3.RELATIONS:
        # Ten differential cases, five of each answer, then seven calibration cases.
        for j in range(17):
            rows.append(dict(case_id=len(rows),relation=rel,labels=[1,2+(j%10>=5)]))
            pd.append(1)
            pr.append(0 if j<10 else rows[-1]["labels"][1])
    expected = [17*i+j for j in range(10) for i in range(7)]
    cal = [17*i+j for i in range(7) for j in range(10,17)]
    perm = list(range(35,70))+list(range(35))
    monkeypatch.setattr(imprint_d3,"CASE_SHA",imprint_d3.sha(expected))
    monkeypatch.setattr(imprint_d3,"PERM_SHA",imprint_d3.sha(perm))
    monkeypatch.setattr(imprint_d3,"CAL_SHA",imprint_d3.sha(cal))
    selected,calibration,ix = imprint_d3.cohort(rows,pd,pr,set())
    assert selected==expected and calibration==cal
    assert not set(selected).intersection(calibration)
    assert ix.tolist()==perm
    assert all(rows[i]["labels"][1]!=rows[selected[j]]["labels"][1] for i,j in zip(selected,ix))
    with pytest.raises(ValueError):
        imprint_d3.cohort(rows,pd,pr,{0})


def test_d3_gate_and_rank_strata():
    def arm(hits,margin):
        return dict(rows=[dict(correct=i in hits,margin=margin,rank=4,prediction=1 if i in hits else 0)
                          for i in range(70)])
    base = arm(set(),-2.)
    candidate = arm(set(range(18)),-1.)
    control = arm(set(range(5)),-3.)
    arms = {"base":base,"last_projected_centered_aligned":candidate,
            "last_projected_centered_shuffled":control,"last_projected_recipient_mean":control}
    result = d.d3_result(arms,[True]*70,[1]*70,list(range(35,70))+list(range(35)))
    assert result["supported"]
    assert result["rank_strata"]["2-5"]["total"]==70
    assert result["comparisons"]["centered_shuffled"]["wins"]==13
    arms["last_projected_recipient_mean"] = arm(set(range(12)),-1.)
    assert not d.d3_result(arms,[True]*70,[1]*70,list(range(35,70))+list(range(35)))["supported"]


def test_d4_recipient_only_pca_basis():
    from lab.probes.pretrained_edits import imprint_d4
    rng = np.random.default_rng(42)
    x = rng.normal(size=(30,5))
    q,energy = imprint_d4.recipient_basis(x,3)
    np.testing.assert_allclose(q.T@q,np.eye(3),atol=1e-12)
    assert 0<energy<1
    with pytest.raises(ValueError):
        imprint_d4.recipient_basis(np.ones((30,5)),3)


def test_d4_centroids_use_only_separate_calibration():
    from lab.probes.pretrained_edits import imprint_d4
    rel = [r for r in imprint_d4.RELATIONS for _ in range(7)]
    x = np.repeat(np.arange(6,dtype=float),7)[:,None]
    arms = imprint_d4.centroids(x,rel,list(imprint_d4.RELATIONS))
    np.testing.assert_array_equal(arms["relation_pca"][:,0],np.arange(6))
    np.testing.assert_array_equal(arms["global_pca"][:,0],np.full(6,2.5))
    np.testing.assert_array_equal(arms["wrong_relation_pca"][:,0],[1,2,3,4,5,0])
    with pytest.raises(ValueError):
        imprint_d4.centroids(x[:-1],rel[:-1],list(imprint_d4.RELATIONS))


def test_d4_gate_requires_recovery_retention_and_output_control():
    from lab.probes.pretrained_edits import imprint_d4
    def arm(recovered,lost=0):
        hits = set(range(recovered))|set(range(60+lost,120))
        return dict(rows=[dict(correct=i in hits,margin=1. if i in hits else (-1. if recovered else -2.),
                               rank=1 if i in hits else 4) for i in range(120)])
    base = arm(0)
    candidate = arm(20)
    control = arm(5)
    arms = dict(base=base,relation_pca=candidate,global_pca=control,logit_relation=control)
    eligible = [True]*60+[False]*60
    preserve = [False]*60+[True]*60
    assert imprint_d4.summarize(arms,eligible,preserve)["supported"]
    arms["relation_pca"]=arm(20,4)
    assert not imprint_d4.summarize(arms,eligible,preserve)["supported"]
    arms["relation_pca"]=candidate
    arms["logit_relation"]=arm(15)
    assert not imprint_d4.summarize(arms,eligible,preserve)["supported"]


def test_d5_bounded_strength_preserves_complement_and_zero():
    from engine.imprint_subspace import projected_state
    from lab.probes.pretrained_edits import imprint_d5
    h = torch.tensor([[2.,3.,4.],[5.,6.,7.]])
    t = torch.tensor([[10.,20.,30.],[10.,20.,30.]])
    q = torch.tensor([[1.],[0.],[0.]])
    torch.testing.assert_close(projected_state(h,t,q,strength=[0.,.5]),
                               torch.tensor([[2.,3.,4.],[7.5,6.,7.]]))
    torch.testing.assert_close(projected_state(h,t,q,strength=[1.,1.]),projected_state(h,t,q),rtol=0,atol=0)
    with pytest.raises(ValueError):
        projected_state(h,t,q,strength=[0.,1.1])
    np.testing.assert_array_equal(imprint_d5.strengths(("confidence",.5),[0.,1.,3.]),[.5,.25,.125])
    with pytest.raises(ValueError):
        imprint_d5.strengths(("confidence",.5),[-1.])


def test_d5_selection_uses_preservation_constraint_and_fixed_ties():
    from lab.probes.pretrained_edits import imprint_d5 as m
    def arm(recovered,lost):
        hits = set(range(recovered))|set(range(60+lost,120))
        return dict(rows=[dict(correct=i in hits,margin=1. if i in hits else (-1. if recovered else -2.))
                          for i in range(120)])
    base = arm(0,0)
    arms = {m.name(policy):base for policy in m.POLICIES}
    arms["constant_1"]=arm(40,4)
    arms["constant_0.5"]=arm(20,1)
    arms["confidence_1"]=arm(20,1)
    eligible = [True]*60+[False]*60
    preserve = [False]*60+[True]*60
    assert m.select_policy(base,arms,eligible,preserve)[0]==("constant",.5)
    assert m.select_policy(base,{k:base for k in arms},eligible,preserve)[0]==("zero",0.)


def test_d5_joint_utility_requires_superior_control_and_retention():
    from lab.probes.pretrained_edits import imprint_d5 as m
    def arm(recovered,lost):
        hits = set(range(recovered))|set(range(120+lost,240))
        return dict(rows=[dict(correct=i in hits,margin=1. if i in hits else (-1. if recovered else -2.))
                          for i in range(240)])
    base = arm(0,0)
    candidate = arm(36,2)
    eligible = [True]*120+[False]*120
    preserve = [False]*120+[True]*120
    assert m.verdict(base,candidate,arm(15,2),eligible,preserve)["supported"]
    assert not m.verdict(base,candidate,arm(30,2),eligible,preserve)["supported"]
    assert not m.verdict(base,arm(36,7),arm(15,2),eligible,preserve)["supported"]

"""D6 synthetic task and rank-report tests; no pretrained downloads."""
import numpy as np
import pytest
import torch

from lab.probes.pretrained_edits import imprint_d6 as m


@pytest.mark.parametrize("domain,seed",[("arithmetic",61301),("logic",61401)])
def test_fixed_synthetic_cohorts_and_solutions(domain,seed):
    used=set()
    a=m.synthetic(domain,seed,96,used)
    b=m.synthetic(domain,seed+1,120,used)
    assert len(used)==216
    assert a+b==m.synthetic(domain,seed,96,used2:=set())+m.synthetic(domain,seed+1,120,used2)
    assert len({r["prompt"] for r in a+b})==216
    for r in a+b:
        assert len(set(r["options"]))==4
        assert r["options"][m.LETTERS.index(r["answer"])]==r["solution"]
        if domain=="arithmetic":
            _,mode,x,y,z=r["problem_key"]
            assert r["solution"]==((x+y)*z if mode==0 else x*y-z)
        else:
            _,order,rank=r["problem_key"]
            assert r["solution"]==order[rank]


def test_rank_summary_counts_non_top1_changes():
    def arm(ranks):
        return dict(rows=[dict(rank=r,correct=r==1,full=dict(rank=r,correct=r==1)) for r in ranks])
    s=m.rank_summary(arm([5,2,20,1]),arm([2,2,30,1]))["full_base_wrong"]
    assert (s["improved"],s["unchanged"],s["worsened"])==(1,1,1)
    assert s["topk_after"]["3"]==2
    assert s["median_after"]==2
    assert s["mrr_after"]==pytest.approx(np.mean([1/2,1/2,1/30]))


def test_choice_scoring_keeps_full_vocab_distinct(monkeypatch):
    def score(model,ids,batch_size,*,batch_plan,logit_observer,**kwargs):
        for ix in batch_plan:
            logit_observer(ix,torch.tensor([[9.,1.,3.,2.,0.]]*len(ix)))
    monkeypatch.setattr(m.p,"score",score)
    rows=[dict(ids=[1,2],label=2,choices=[1,2,3,4],relation="logic")]
    r=m.scores(rows,object())
    assert r["hits"]==1 and r["full_hits"]==0
    assert r["rows"][0]["prediction"]==2
    assert r["rows"][0]["rank"]==1 and r["rows"][0]["full"]["rank"]==2

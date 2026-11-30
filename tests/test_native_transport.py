import pytest
import torch

from engine.native_transport import compile_transport,choose_rows


def test_transport_corrects_selected_features_only():
    x=torch.eye(4,dtype=torch.double)
    negative=torch.zeros(2,4,dtype=torch.double)
    readouts=torch.eye(4,dtype=torch.double)
    residual=torch.tensor([[1.,2.],[2.,1.],[0.,3.],[3.,0.]],dtype=torch.double)
    rows,delta,info=compile_transport(x,negative,residual,readouts,torch.ones(4),torch.ones(4),right=(1,3),count=4,penalty=1e-8)
    full=torch.zeros(4,4,dtype=torch.double)
    full[rows]=delta
    pred=x@full.T
    assert torch.allclose(pred[:,[1,3]],residual,atol=1e-6)
    assert torch.equal(pred[:,[0,2]],torch.zeros(4,2,dtype=torch.double))
    assert info["rank"]==4


def test_rank_revealing_allocation():
    b=torch.tensor([[9.,8.,0.,0.],[0.,0.,.1,.2]],dtype=torch.double)
    ids=choose_rows(b,2)
    assert len(set(ids.tolist()))==2
    assert torch.linalg.matrix_rank(b[:,ids])==2


def test_protected_context_suppresses_transport():
    x=torch.tensor([[1.,1.],[2.,2.]],dtype=torch.double)
    neg=torch.tensor([[0.,10.]],dtype=torch.double)
    _,delta,info=compile_transport(x,neg,torch.ones(2,1),torch.eye(2),torch.ones(2),torch.ones(2),right=(1,),count=2)
    assert info["negative_rms"]<.1
    assert delta.shape==(2,2)


def test_rank_deficiency_rejected():
    with pytest.raises(ValueError,match="rank-deficient"):
        choose_rows(torch.ones(2,3,dtype=torch.double),2)

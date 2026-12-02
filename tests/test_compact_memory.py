import hashlib

import pytest
import torch

from engine import compact_memory as cm


@pytest.fixture
def fixture(monkeypatch):
    # Small hidden/vocab matrices, same signed 18-bit code as deployment.
    monkeypatch.setattr(cm,"HIDDEN",3)
    monkeypatch.setattr(cm,"VOCAB",8)
    ids=torch.tensor([2,3,4,5])
    bits=(((ids[:,None]>>torch.arange(18))&1)*2-1).float()
    p=dict(conv=bits.reshape(2,2,18).transpose(1,2).contiguous(),
           bias=torch.tensor([-35.,-35.]),relation=torch.tensor([1.,0.,0.]),
           hidden_A=torch.tensor([[1.,2.,3.],[3.,2.,1.]]))
    return p


def test_single_world(fixture):
    p=fixture
    model=cm.CompactMemory(p)
    base=torch.arange(8).float().reshape(1,-1)
    w=torch.arange(24).float().reshape(8,3)
    rel=torch.tensor([[1.,0.,0.]])
    out,active=model.edit_logits(torch.tensor([[0,2,3,1]]),rel,base,w)
    assert torch.equal(active,torch.tensor([[1.,0.]]))
    assert torch.equal(out,base+p["hidden_A"][:1]@w.T)
    for ids,r in (([3],rel),([3,2],rel),([2,3,4,5],rel),([2,3],-rel)):
        out,active=model.edit_logits(torch.tensor([ids]),r,base,w)
        assert not active.any() and torch.equal(out,base)


def test_validation_and_hash(fixture,tmp_path):
    from safetensors.torch import save_file
    p=fixture
    path=tmp_path/"memory.safetensors"
    save_file(p,str(path))
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    assert isinstance(cm.CompactMemory.load(path,sha),cm.CompactMemory)
    with pytest.raises(ValueError,match="SHA256"):
        cm.CompactMemory.load(path,"0"*64)
    with pytest.raises(ValueError,match="keys"):
        cm.CompactMemory(dict(p,hidden_B=p["hidden_A"]))
    with pytest.raises(ValueError,match="bias"):
        cm.CompactMemory(dict(p,bias=torch.zeros(2)))

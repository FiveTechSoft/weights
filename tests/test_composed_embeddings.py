import pytest
import torch

from engine.composed_embeddings import compose_rows, matched_controls


def test_composition_and_matched_controls():
    a = torch.tensor([[2., 0., 0.], [0., 3., 0.]])
    b = torch.tensor([[0., 1., 0.], [0., 0., 4.]])
    c = compose_rows(a, b)
    assert torch.allclose(c.norm(dim=1), ((a.square().sum(1)+b.square().sum(1))/2).sqrt())
    assert torch.allclose(c/c.norm(dim=1,keepdim=True), (a+b)/(a+b).norm(dim=1,keepdim=True))
    wrong, rand = matched_controls(c,[1,0])
    assert torch.allclose(wrong.norm(dim=1),c.norm(dim=1))
    assert torch.allclose(rand.norm(dim=1),c.norm(dim=1))
    assert torch.equal(rand,matched_controls(c,[1,0])[1])
    assert not torch.equal(wrong,c)


def test_fail_closed():
    a = torch.ones(2,3)
    with pytest.raises(ValueError):
        compose_rows(a,-a)
    with pytest.raises(ValueError):
        compose_rows(a,a[:1])
    with pytest.raises(ValueError):
        matched_controls(a,[0,1])
    with pytest.raises(ValueError):
        matched_controls(torch.zeros_like(a),[1,0])

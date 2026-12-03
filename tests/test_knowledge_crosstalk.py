import torch

from engine.knowledge_crosstalk import correct_factors
from engine.nullspace_write import NullSpaceProjector


def test_cross_suppression_preserves_orthogonal_own_and_protected():
    eye = torch.eye(4, dtype=torch.float64)
    r = torch.tensor([[2.], [1.]])
    x = torch.tensor([[1., 1., 0.5, 0.]])
    p = NullSpaceProjector(eye[:, 2:3], 3, 4, 1.)
    rr, xx, report = correct_factors(r, x, eye[:, :1], eye[:, 1:2], p,
                                      ridge=1e-8, norm_cap=1.)
    before = r.double() @ x.double()
    after = rr.double() @ xx.double()
    assert torch.allclose(after @ eye[:, :1], before @ eye[:, :1], atol=1e-6)
    assert torch.allclose(after @ eye[:, 2:3], before @ eye[:, 2:3], atol=1e-6)
    assert report["cross_after"] < 1e-6
    assert report["correction_norm"] <= report["original_norm"] * 1.000001


def test_overlapping_keys_cannot_be_perfectly_separated():
    r, x = torch.ones(2, 1), torch.ones(1, 3)
    key = torch.ones(3, 1)
    rr, xx, report = correct_factors(r, x, key, key, None, norm_cap=.1)
    assert torch.isfinite(rr).all() and torch.isfinite(xx).all()
    assert report["cross_after"] > 0
    assert report["own_residual"] > 0
    assert report["correction_norm"] <= .100001 * report["original_norm"]


def test_compact_correction_preserves_rank_and_update():
    gen = torch.Generator().manual_seed(7)
    r = torch.randn(11, 3, generator=gen)
    x = torch.randn(3, 17, generator=gen)
    own = torch.randn(17, 5, generator=gen)
    other = torch.randn(17, 7, generator=gen)
    u, _ = torch.linalg.qr(torch.randn(17, 2, generator=gen, dtype=torch.float64))
    p = NullSpaceProjector(u, 15, 17, 1.)
    for cap in (.1, 1.):
        ar, ax, ad = correct_factors(r, x, own, other, p, norm_cap=cap)
        cr, cx, cd = correct_factors(r, x, own, other, p, norm_cap=cap, compact=True)
        assert torch.equal(cr, r)
        assert cx.shape == x.shape
        assert ar.shape[1] > cr.shape[1]
        expanded = ar.double() @ ax.double()
        compact = cr.double() @ cx.double()
        assert (compact - expanded).norm() <= 1e-6 * expanded.norm()
        assert cd["correction_norm"] <= 1.00001 * cap * cd["original_norm"]
        assert abs(cd["cross_after"] - ad["cross_after"]) <= 1e-6 * ad["cross_before"]


def test_compact_zero_cross_talk_is_identity():
    eye = torch.eye(4, dtype=torch.float64)
    r = torch.tensor([[2.], [1.]])
    x = torch.tensor([[1., 0., 0., 0.]])
    cr, cx, report = correct_factors(r, x, eye[:, :1], eye[:, 1:2], None, compact=True)
    assert torch.equal(cr, r) and torch.equal(cx, x)
    assert report["correction_norm"] == 0.

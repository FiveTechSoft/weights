import pytest
import torch

from engine.nullspace_write import NullSpaceProjector
from lab.probes.nullspace_k2w.directional_balance_support import (
    choose_mask, correct_factors, matched_placebo,
)


def test_mask_selection_prefers_no_regression_and_minimal_edit():
    scores = {
        "raw": dict(capital=8, region=8),
        "capital": dict(capital=7, region=12),
        "region": dict(capital=10, region=9),
        "both": dict(capital=10, region=9),
    }
    assert choose_mask(scores) == "region"
    scores["region"] = scores["both"] = scores["raw"]
    assert choose_mask(scores) == "raw"
    with pytest.raises(ValueError):
        choose_mask({"raw": scores["raw"]})


def test_placebo_matches_correction_norm_and_preserves_protected_keys():
    g = torch.Generator().manual_seed(17)
    r = torch.randn(7, 3, generator=g)
    x = torch.randn(3, 12, generator=g)
    own = torch.randn(12, 4, generator=g)
    other = torch.randn(12, 4, generator=g)
    u, _ = torch.linalg.qr(torch.randn(12, 2, generator=g, dtype=torch.float64))
    p = NullSpaceProjector(u, 10, 12, 1.)
    rr, xx, _ = correct_factors(r, x, own, other, p)
    pr, px, report = matched_placebo(r, x, rr, xx, p, 3)
    assert report["target_norm"] > 0
    assert report["relative_error"] < 1e-5
    assert torch.equal(pr[:, :3], r)
    assert torch.equal(px[:3], x)
    assert (pr[:,3:].double() @ px[3:].double() @ u).norm() < 1e-5
    a, b, _ = matched_placebo(r, x, rr, xx, p, 3)
    assert torch.equal(a, pr) and torch.equal(b, px)

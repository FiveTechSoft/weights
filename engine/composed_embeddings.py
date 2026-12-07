"""Native vocabulary-row composition, with no learned parameters or runtime lookup."""
import torch


def compose_rows(a, b):
    """Sum two source rows, normalized to their RMS L2 norm in float64."""
    if a.ndim != 2 or a.shape != b.shape or not a.is_floating_point() or a.dtype != b.dtype:
        raise ValueError("invalid source embedding rows")
    x, y = a.detach().cpu().double(), b.detach().cpu().double()
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("nonfinite source rows")
    norms = ((x.square().sum(1) + y.square().sum(1)) / 2).sqrt()
    combined = x + y
    length = combined.norm(dim=1)
    if (norms <= 0).any() or (length <= 0).any():
        raise ValueError("degenerate concept")
    return (combined * (norms / length)[:, None]).to(a.dtype)


def matched_controls(rows, permutation, seed=20261207):
    """Wrong semantics and isotropic placebo at equal row norm to the candidate."""
    if rows.ndim != 2 or not rows.is_floating_point() or not torch.isfinite(rows).all():
        raise ValueError("invalid compiled rows")
    p = list(permutation)
    if sorted(p) != list(range(len(rows))) or any(i == j for i, j in enumerate(p)):
        raise ValueError("permutation must be a derangement")
    x = rows.detach().cpu().double()
    norm = x.norm(dim=1)
    if (norm <= 0).any():
        raise ValueError("zero compiled row")
    wrong = x[p]
    rand = torch.randn(x.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))
    return tuple((v * (norm / v.norm(dim=1))[:, None]).to(rows.dtype) for v in (wrong, rand))

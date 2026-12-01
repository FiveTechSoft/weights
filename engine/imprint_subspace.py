"""Transfer only the part of a residual represented by an alignment map.

This is a numerical primitive, not a behavioral guarantee. Use the actual
recipient activation at intervention time; do not zero its orthogonal complement.
"""
import numpy as np


def image_basis(right):
    """Orthonormal basis for the image of the centered alignment."""
    a = np.asarray(right,dtype=np.float64)
    if a.ndim!=2 or not a.shape[1] or a.shape[1]>a.shape[0] or not np.isfinite(a).all():
        raise ValueError("invalid alignment image")
    q,r = np.linalg.qr(a,mode="reduced")
    if np.linalg.matrix_rank(r)!=a.shape[1]:
        raise ValueError("rank-deficient alignment image")
    return q


def projected_state(current, target, basis, *, strength=None):
    """Replace coordinates in span(basis), preserving the complement before cast."""
    if (current.ndim!=2 or target.shape!=current.shape or basis.ndim!=2
            or basis.shape[0]!=current.shape[1] or not 1<=basis.shape[1]<=basis.shape[0]
            or current.device!=target.device or current.device!=basis.device):
        raise ValueError("incompatible projected-state tensors")
    # Use float64 for the small activation-space operation; cast once.
    h,t,q = current.double(),target.double(),basis.double()
    delta = ((t-h)@q)@q.T
    if strength is not None:
        import torch
        a = torch.as_tensor(strength,device=h.device,dtype=torch.float64)
        if a.shape!=(len(h),) or not torch.isfinite(a).all() or ((a<0)|(a>1)).any():
            raise ValueError("invalid per-row projection strength")
        delta = a[:,None]*delta
    return (h+delta).to(current.dtype)

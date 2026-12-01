"""Non-neural reference geometry via classical metric MDS.

A reference built from explicit distances is not evidence that an LLM
shares it. The caller must test alignment and causal transfer independently.
No recipient activations, labels or neural donor are used in this fit.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReferenceGeometry:
    """Anchor coordinates and a fixed out-of-sample projection."""
    coordinates: np.ndarray
    eigenvectors: np.ndarray
    eigenvalues: np.ndarray
    anchor_mean_sq: np.ndarray
    grand_mean_sq: float
    diagnostics: dict

    def project(self, distances):
        """Map new points from distances to the original anchors in order."""
        d = np.asarray(distances, dtype=np.float64)
        if (d.ndim != 2 or d.shape[1] != len(self.coordinates)
                or not np.isfinite(d).all() or np.any(d < 0)):
            raise ValueError("invalid distances to anchors")
        with np.errstate(over="raise", invalid="raise"):
            sq = d*d
            b = -.5*(sq-sq.mean(axis=1, keepdims=True)
                     -self.anchor_mean_sq+self.grand_mean_sq)
            return (b @ self.eigenvectors)/np.sqrt(self.eigenvalues)


def fit_reference(distances, *, rank=None, rcond=1e-10):
    """Classical MDS with an explicit positive-spectrum rank cap.

    Non-Euclidean dissimilarities are approximated, never silently called
    exact distances. Diagnostics quantify negative spectrum and distortion.
    """
    d = np.asarray(distances, dtype=np.float64)
    if (d.ndim != 2 or d.shape[0] != d.shape[1] or len(d) < 2
            or not np.isfinite(d).all() or np.any(d < 0)):
        raise ValueError("invalid square distance matrix")
    if not np.allclose(d, d.T, rtol=1e-10, atol=1e-12) or np.any(np.diag(d) != 0):
        raise ValueError("distances must be symmetric with zero diagonal")
    if rank is not None and (type(rank) is not int or rank < 1):
        raise ValueError("invalid rank")
    if not 0 < rcond < 1:
        raise ValueError("invalid rcond")
    with np.errstate(over="raise", invalid="raise"):
        sq = d*d
        mean = sq.mean(axis=0)
        grand = float(mean.mean())
        gram = -.5*(sq-mean[:, None]-mean[None, :]+grand)
        values, vectors = np.linalg.eigh((gram+gram.T)*.5)
        values, vectors = values[::-1], vectors[:, ::-1]
        scale = np.max(np.abs(values))
        positive = int(np.count_nonzero(values > rcond*scale))
        if not positive:
            raise ValueError("degenerate reference")
        r = positive if rank is None else min(rank, positive)
        v, s = vectors[:, :r].copy(), values[:r].copy()
        coords = v*np.sqrt(s)
        reconstructed = (v*s) @ v.T
        diag = {
            "rank": r, "positive_rank": positive,
            "negative_spectral_fraction": float(-values[values < 0].sum()
                                                /np.abs(values).sum()),
            "relative_gram_error": float(np.linalg.norm(gram-reconstructed)
                                         /np.linalg.norm(gram)),
            "behavior_verified": False,
        }
        return ReferenceGeometry(coords, v, s, mean, grand, diag)

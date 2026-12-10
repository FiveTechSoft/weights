"""Exact byte-bound expert-slice patch, independent of checkpoint container.

Replacement payloads are local matrices, not whole-model adapters. Caller
must verify the checkpoint identity, tensor name and expert index separately.
"""
import hashlib
import math

import torch


def slice_sha256(weight):
    return hashlib.sha256(weight.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


@torch.no_grad()
def create_slice_patch(weight, r, x, *, relative_cap):
    """Return original/replacement bytes as tensors and explicit norm audit."""
    cap = float(relative_cap)
    if not math.isfinite(cap) or cap < 0:
        raise ValueError("invalid relative cap")
    w = weight.detach().cpu().contiguous()
    if (w.ndim != 2 or min(w.shape) <= 0 or w.dtype not in
            (torch.float16,torch.bfloat16,torch.float32,torch.float64)):
        raise ValueError("unsupported source slice")
    if (r.ndim != 2 or x.ndim != 2 or r.shape[0] != w.shape[0]
            or x.shape[1] != w.shape[1] or r.shape[1] != x.shape[0]
            or not r.is_floating_point() or not x.is_floating_point()):
        raise ValueError("invalid factors")
    rd,xd = r.detach().cpu().double(),x.detach().cpu().double()
    if not all(torch.isfinite(t).all() for t in (w,rd,xd)):
        raise ValueError("nonfinite patch input")
    delta = rd@xd
    candidate = (w.double()+delta).to(w.dtype).contiguous()
    if not torch.isfinite(candidate).all():
        raise ValueError("nonfinite replacement")
    source_norm = float(w.double().norm())
    ideal_norm = float(delta.norm())
    actual_norm = float((candidate.double()-w.double()).norm())
    if not all(math.isfinite(n) for n in (source_norm,ideal_norm,actual_norm)):
        raise ValueError("nonfinite norm")
    if ideal_norm > cap*source_norm or actual_norm > cap*source_norm:
        raise ValueError("expert slice budget exceeded")
    patch = {"before":w.clone(),"after":candidate}
    report = dict(source_sha256=slice_sha256(w),candidate_sha256=slice_sha256(candidate),
                  source_norm=source_norm,represented_norm=ideal_norm,
                  actual_norm=actual_norm,relative_cap=cap,
                  actual_relative_norm=actual_norm/source_norm if source_norm else 0.,
                  changed_elements=int(torch.count_nonzero(candidate!=w)),
                  shape=list(w.shape),dtype=str(w.dtype),
                  behavior_certified=False)
    return patch,report


def replay_slice(current,patch,report,*,reverse=False):
    """Replace only if the current slice and both payloads match pinned hashes.

    Restoration uses original bytes, not subtraction in low precision.
    """
    if set(patch)!={"before","after"}:
        raise ValueError("invalid slice patch keys")
    before,after = patch["before"],patch["after"]
    if (before.shape != after.shape or before.dtype != after.dtype
            or current.shape != before.shape or current.dtype != before.dtype):
        raise ValueError("slice layout mismatch")
    if (slice_sha256(before)!=report["source_sha256"]
            or slice_sha256(after)!=report["candidate_sha256"]):
        raise ValueError("patch digest mismatch")
    expected = report["candidate_sha256"] if reverse else report["source_sha256"]
    if slice_sha256(current)!=expected:
        raise ValueError("current expert slice fingerprint mismatch")
    return (before if reverse else after).detach().cpu().clone()

"""Paired full-vocabulary preservation, evaluated on unchanged prompt/target pairs."""
import math

import torch
import torch.nn.functional as F


def distribution_rows(before, after, targets):
    """Return KL(base||candidate), reference NLLs and exact greedy retention per row."""
    if before.ndim != 2 or before.shape != after.shape or targets.shape != (before.shape[0],):
        raise ValueError("incompatible logits or targets")
    if not torch.isfinite(before).all() or not torch.isfinite(after).all():
        raise ValueError("nonfinite logits")
    if targets.dtype != torch.long or not ((targets >= 0) & (targets < before.shape[1])).all():
        raise ValueError("invalid targets")
    p, q = F.log_softmax(before.double(), -1), F.log_softmax(after.double(), -1)
    kl = (p.exp() * (p-q)).sum(-1).clamp_min(0)
    base_nll = -p.gather(1, targets[:,None]).squeeze(1)
    candidate_nll = -q.gather(1, targets[:,None]).squeeze(1)
    base_hit = before.argmax(-1) == targets
    candidate_hit = after.argmax(-1) == targets
    return kl, base_nll, candidate_nll, base_hit, candidate_hit


@torch.inference_mode()
def paired_metrics(rt, units, candidate, examples):
    """Measure actual model logits, not a truncated vocabulary or linearization.

    units.original is the baseline. Restore that exact state even on failure.
    Work in bounded batches to avoid caching an entire vocabulary x corpus.
    """
    parts = [[] for _ in range(5)]
    try:
        for ids, targets in examples.batches:
            for a, b in zip(ids.split(16), targets.split(16)):
                units.install(units.original)
                before = rt.forward(a)[0][:,-1].cpu()
                units.install(candidate)
                after = rt.forward(a)[0][:,-1].cpu()
                for bucket, result in zip(parts, distribution_rows(before,after,b.cpu())):
                    bucket.append(result)
    finally:
        units.install(units.original)
    kl, base, edited, bh, eh = [torch.cat(p) for p in parts]
    n = len(kl)
    if n == 0:
        raise ValueError("empty preservation suite")
    return dict(total=n, mean_kl=float(kl.mean()), p95_kl=float(torch.quantile(kl,.95)),
                max_kl=float(kl.max()), base_nll=float(base.mean()),
                candidate_nll=float(edited.mean()), delta_nll=float((edited-base).mean()),
                base_correct=int(bh.sum()), candidate_correct=int(eh.sum()),
                lost_original_hits=int((bh & ~eh).sum()))


def passes(metrics, limits):
    for key in ("mean_kl","p95_kl","delta_nll"):
        limit = limits[key]
        if isinstance(limit,bool) or not isinstance(limit,(int,float)) or not math.isfinite(limit) or limit < 0:
            raise ValueError("invalid preservation limit: "+key)
    return all(math.isfinite(metrics[k]) and metrics[k] <= limits[k]
               for k in ("mean_kl","p95_kl","delta_nll"))

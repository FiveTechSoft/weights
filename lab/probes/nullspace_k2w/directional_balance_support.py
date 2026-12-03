"""Experimental closed-form correction of module cross-talk on observed keys.

No behavioral certificate; input activations must come from fit data only.
"""
import gc
import math

import torch
from transformers import AutoModelForCausalLM
from engine.nullspace_write import _find_subject_last_token_idx, _layers_of


def _norm(r, x):
    # Frobenius norm of the represented matrix without constructing it.
    square = ((r.T @ r) * (x @ x.T)).sum()
    return float(square.clamp_min(0).sqrt())


def correct_factors(r, x, own, other, projector, *, ridge=.01, norm_cap=1., compact=False):
    """Preserve own responses, suppress responses on other keys, protect P.

    r,x are low rank factors; own and other contain activation columns.
    By default append correction factors, preserving the original reference method.
    With compact=True retain R and absorb the correction into X: the desired
    response is in col(R), so no increase in stored rank is necessary.
    All fitting is FP64; output factors use FP32 storage.
    """
    if not math.isfinite(ridge) or ridge <= 0 or not math.isfinite(norm_cap) or norm_cap <= 0:
        raise ValueError("positive finite ridge and norm cap required")
    r, x, own, other = (t.detach().to(dtype=torch.float64, device="cpu") for t in (r, x, own, other))
    if (r.ndim != 2 or x.ndim != 2 or own.ndim != 2 or other.ndim != 2
            or r.shape[1] != x.shape[0] or own.shape[0] != x.shape[1]
            or other.shape[0] != x.shape[1] or not own.shape[1] or not other.shape[1]
            or not r.shape[1] or not all(torch.isfinite(t).all() for t in (r,x,own,other))):
        raise ValueError("invalid factors or keys")
    def unit(k):
        n = k.norm(dim=0, keepdim=True)
        if (n <= 1e-12).any():
            raise ValueError("zero activation key")
        return k / n
    own, other = unit(own), unit(other)
    k = torch.cat((own, other), dim=1)
    coordinates = torch.cat((torch.zeros((r.shape[1], own.shape[1]), dtype=torch.float64),
                             -(x @ other)), dim=1)
    # Preserve the reference arithmetic used in R4b.
    target = torch.cat((torch.zeros((r.shape[0], own.shape[1]), dtype=torch.float64),
                        -(r @ (x @ other))), dim=1)
    kt = projector.project(k) if projector is not None else k
    gram = kt.T @ kt
    scale = gram.diagonal().mean().clamp_min(1e-12)
    z = torch.linalg.solve(gram + ridge * scale * torch.eye(gram.shape[0], dtype=gram.dtype), kt.T)
    original_norm = _norm(r,x)
    correction_norm = _norm(target,z)
    cap_scale = min(1., norm_cap * original_norm / max(correction_norm, 1e-30))
    cr = (target * cap_scale).float().contiguous()
    cx = z.float().contiguous()
    if compact:
        rr = r.float().contiguous()
        xx = (x + (coordinates * cap_scale) @ z).float().contiguous()
        stored_correction_norm = _norm(rr.double(), xx.double() - x)
    else:
        rr = torch.cat((r.float(), cr),dim=1).contiguous()
        xx = torch.cat((x.float(), cx),dim=0).contiguous()
        stored_correction_norm = _norm(cr.double(),cx.double())
    # Report the actual stored factors, not the higher precision fit.
    cross_before = r @ (x @ other)
    cross_after = rr.double() @ (xx.double() @ other)
    own_before = r @ (x @ own)
    own_after = rr.double() @ (xx.double() @ own)
    diagnostics = dict(
        cross_before=float(cross_before.norm()),
        cross_after=float(cross_after.norm()),
        own_residual=float((own_after-own_before).norm()),
        own_before=float(own_before.norm()),
        original_norm=original_norm,
        correction_norm=stored_correction_norm,
        cap_scale=cap_scale,
    )
    if not all(math.isfinite(v) for v in diagnostics.values()):
        raise ValueError("nonfinite correction")
    return rr, xx, diagnostics


@torch.inference_mode()
def capture(path, tok, layers, prompts, corpus=()):
    model = AutoModelForCausalLM.from_pretrained(
        str(path), dtype=torch.bfloat16, local_files_only=True, trust_remote_code=False).eval()
    model_layers = _layers_of(model)
    keys = {rel: {l: [] for l in layers} for rel in prompts}
    protection = {l: [] for l in layers}
    current = {}
    hooks = []
    for l in layers:
        def make_hook(layer):
            def hook(_m, args):
                values = args[0][0].detach().cpu().double()
                if current["rel"] is None:
                    protection[layer].append(values)
                else:
                    keys[current["rel"]][layer].append(values[current["pos"]].clone())
            return hook
        hooks.append(model_layers[l].mlp.down_proj.register_forward_pre_hook(make_hook(l)))
    try:
        for rel, items in prompts.items():
            for text, subject in items:
                current.update(rel=rel, pos=_find_subject_last_token_idx(tok, text, subject))
                model(tok(text, return_tensors="pt", add_special_tokens=False).input_ids, use_cache=False)
        for text in corpus:
            current.update(rel=None)
            model(tok(text, return_tensors="pt", add_special_tokens=False).input_ids, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    del model
    gc.collect()
    return ({rel: {l: torch.stack(v, dim=1) for l, v in by_layer.items()}
             for rel, by_layer in keys.items()},
            {l: torch.cat(v, dim=0) for l, v in protection.items() if v})



def matched_placebo(r, x, rr, xx, projector, seed):
    """Match the appended correction's dense Frobenius norm without using labels."""
    rank = r.shape[1]
    if not torch.equal(rr[:, :rank], r) or not torch.equal(xx[:rank], x):
        raise ValueError("expanded reference factors required")
    cr, cx = rr[:, rank:].double(), xx[rank:].double()
    target = _norm(cr, cx)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(cx.shape, dtype=torch.float64, generator=gen)
    noise = projector.project(noise.T).T
    initial = _norm(cr, noise)
    if target > 0 and initial <= 0:
        raise ValueError("degenerate placebo")
    random_x = (noise * (target / initial if target > 0 else 0.)).float()
    actual = _norm(cr, random_x.double())
    return rr.clone(), torch.cat((x, random_x), dim=0).contiguous(), dict(
        target_norm=target, actual_norm=actual,
        relative_error=abs(actual-target)/max(target,1e-30))


def choose_mask(scores):
    """Calibration-only deterministic choice, rejecting per-relation regression."""
    masks = {"raw": 0, "capital": 1, "region": 1, "both": 2}
    if set(scores) != set(masks) or any(set(v) != {"capital","region"} for v in scores.values()):
        raise ValueError("four complete masks required")
    if any(type(n) is not int or not 0 <= n <= 12 for v in scores.values() for n in v.values()):
        raise ValueError("invalid calibration count")
    base = scores["raw"]
    eligible = [m for m,v in scores.items() if all(v[r] >= base[r] for r in base)]
    return min(eligible, key=lambda m: (-sum(scores[m].values()), masks[m], m))

"""CPU FP32 development-dose measurement; no checkpoint writes.

Call with an exclusively owned eval-mode causal LM and precomputed deltas.
The caller supplies frozen, disjoint objective/preservation token rows.
All doses are common multipliers of the supplied joint edit, not a layer search.
"""
import hashlib
import json
import math

import numpy as np
import torch

from engine.measured_vessel_policy import _logsoftmax, vessel_cap
from engine.safety import is_protected_tensor


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _state_digest(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        v = value.detach().cpu().contiguous()
        h.update(json.dumps([name, list(v.shape), str(v.dtype)]).encode())
        h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _cohorts(objective, preserve, vocab):
    rows = []
    used = set()
    for family, group in (("objective", objective), ("preserve", preserve)):
        if not group:
            raise ValueError(f"{family}: nonempty cohort required")
        for r in group:
            ids = r["ids"]
            label = r["label"]
            if (not isinstance(ids, (list, tuple)) or not ids or
                    any(type(i) is not int or not 0 <= i < vocab for i in ids) or
                    type(label) is not int or not 0 <= label < vocab):
                raise ValueError("invalid token row")
            if tuple(ids) in used:
                raise ValueError("duplicate or overlapping prompt")
            used.add(tuple(ids))
            rows.append(dict(family=family, ids=list(ids), label=label))
    return rows


@torch.inference_mode()
def measure_doses(model, deltas, doses, objective, preserve, *, max_kl,
                  max_relative_delta, max_preserve_drop=.02):
    """Measure all predeclared scales with functional_call; do not mutate weights.

    Preservation loss is baseline-correct answers lost / preservation cohort size,
    not net accuracy drop (new correct answers cannot hide losses).
    Full-vocabulary next-token KL is measured across both cohorts.
    Returned reports are development evidence, not sealed certification.
    """
    if any(module.training for module in model.modules()):
        raise ValueError("all modules must be in eval mode")
    named = dict(model.named_parameters())
    if not named or any(p.device.type != "cpu" or p.dtype != torch.float32 for p in named.values()):
        raise ValueError("CPU FP32 model required")
    if not deltas:
        raise ValueError("nonempty deltas required")
    aliases = list(model.named_parameters(remove_duplicate=False))
    clean = {}
    for name, delta in deltas.items():
        if name not in named or is_protected_tensor(name):
            raise ValueError(f"unavailable or protected tensor: {name}")
        w = named[name]
        if sum(p is w for _, p in aliases) != 1:
            raise ValueError(f"tied tensor unsupported: {name}")
        if (not isinstance(delta, torch.Tensor) or delta.shape != w.shape or
                delta.device.type != "cpu" or delta.dtype != torch.float32 or
                not torch.isfinite(delta).all() or not torch.isfinite(w).all()):
            raise ValueError(f"invalid delta: {name}")
        if float(torch.linalg.vector_norm(w.double())) == 0:
            raise ValueError(f"zero base norm: {name}")
        clean[name] = delta.detach().clone()
    scales = list(doses)
    if (not scales or any(isinstance(d, bool) or not isinstance(d, (int, float))
                          or not math.isfinite(d) or d < 0 for d in scales) or
            len(set(scales)) != len(scales) or 0 not in scales):
        raise ValueError("distinct finite nonnegative doses including zero required")
    vocab = model.config.vocab_size
    rows = _cohorts(objective, preserve, vocab)
    n = len(objective)
    labels = np.array([r["label"] for r in rows])
    before = _state_digest(model)

    def evaluate(replacements=None):
        out = []
        for r in rows:
            x = torch.tensor([r["ids"]], dtype=torch.long)
            kw = dict(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False)
            result = (model(**kw) if replacements is None else
                      torch.func.functional_call(model, replacements, (), kw, strict=False))
            logits = result.logits
            if logits.shape != (1, len(r["ids"]), vocab) or not torch.isfinite(logits[0, -1]).all():
                raise ValueError("invalid full-vocabulary output")
            out.append(logits[0, -1].double().cpu().numpy().copy())
        return np.stack(out)

    base = evaluate()
    base_hit = base.argmax(1) == labels
    measurements = []
    details = []
    try:
        for dose in scales:
            replacements = {k: named[k].detach() + float(dose)*v for k, v in clean.items()}
            if any(not torch.isfinite(v).all() for v in replacements.values()):
                raise ValueError("nonfinite edited tensor")
            relative = {k: float(torch.linalg.vector_norm((v.double()-named[k].double())) /
                                 torch.linalg.vector_norm(named[k].double()))
                        for k, v in replacements.items()}
            logits = evaluate(replacements)
            if dose == 0 and not np.array_equal(logits, base):
                raise RuntimeError("zero-dose parity failure")
            hits = logits.argmax(1) == labels
            lost = int(np.sum(base_hit[n:] & ~hits[n:]))
            measurements.append(dict(dose=float(dose), logits=logits,
                                objective_accuracy=float(hits[:n].mean()),
                                preserve_drop=lost/len(preserve),
                                max_layer_relative_delta=max(relative.values())))
            row_kl = np.maximum(0, (np.exp(_logsoftmax(base)) *
                                    (_logsoftmax(base) - _logsoftmax(logits))).sum(axis=1))
            details.append(dict(dose=float(dose), objective_hits=int(hits[:n].sum()),
                                preserve_hits=int(hits[n:].sum()), preserve_lost=lost,
                                relative_delta_by_tensor=relative,
                                predictions=logits.argmax(1).tolist(),
                                row_kl=row_kl.tolist()))
    finally:
        if _state_digest(model) != before:
            raise RuntimeError("model state changed during measurement")
    if not np.array_equal(evaluate(), base) or _state_digest(model) != before:
        raise RuntimeError("baseline restoration failed")
    report = vessel_cap(base, measurements, max_kl, max_relative_delta, max_preserve_drop)
    report.update(metrics_supplied_by_caller=False, measured_on_model=True,
                  evidence_stage="development", model_state_sha256=before,
                  cohort_sha256=_digest(rows), objective_count=n,
                  preserve_count=len(preserve), baseline_preserve_hits=int(base_hit[n:].sum()),
                  state_unchanged=True, baseline_restored=True, details=details,
                  calibration_scope="joint_scalar")
    return report

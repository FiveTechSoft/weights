"""Sparse, gradient-free repair of one repeated next-token error in the last MLP.

Fit a conditional residual displacement using discovery examples and a zero
displacement target on preservation examples. Freeze the selected donor-free
edit before either acceptance split is evaluated.
"""

import torch
from engine.verified_model import checkpoint, save_candidate
from engine.wsplpatch import sha256_file


def capture(rt, examples):
    model = rt.model
    values, residuals, labels, inputs = [], [], [], []

    def remember(target):
        def hook(module, args):
            target.append(args[0][:, -1].double().clone())

        return hook

    a = model.transformer.h[-1].mlp.c_proj.register_forward_pre_hook(remember(values))
    b = model.transformer.ln_f.register_forward_pre_hook(remember(residuals))
    c = model.transformer.h[-1].mlp.c_fc.register_forward_pre_hook(remember(inputs))
    try:
        for ids, targets in examples.batches:
            rt.forward(ids)
            labels.append(targets)
    finally:
        a.remove()
        b.remove()
        c.remove()
    return torch.cat(values), torch.cat(residuals), torch.cat(labels), torch.cat(inputs)


def linear_candidates(design, response, std, direction, placebo_direction, weight):
    order = (design.T @ response).abs().argsort(descending=True)
    for width in (4, 8, 16, 32):
        if width > len(order):
            continue
        cols = order[:width]
        matrix = design[:, cols]
        gram = matrix.T @ matrix
        ridge = 0.01 * len(matrix) * torch.eye(width, dtype=gram.dtype)
        coefficients = torch.linalg.solve(gram + ridge, matrix.T @ response) / std[cols]
        for scale in (0.5, 1.0, 1.5):
            delta, noise = torch.zeros_like(weight), torch.zeros_like(weight)
            delta[:, cols] = (scale * direction[:, None] * coefficients).to(weight)
            noise[:, cols] = (scale * placebo_direction[:, None] * coefficients).to(weight)
            yield {weight: delta}, {weight: noise}, dict(columns=cols.tolist(), scale=scale)


def detector_candidates(mlp, inputs, negatives, activations, desired, direction, placebo_direction):
    if mlp.c_fc.bias is None:
        raise ValueError("detector repair needs a checkpoint with MLP biases")
    centered = torch.cat((inputs - inputs.mean(0), negatives - negatives.mean(0)))
    cov = centered.T @ centered / len(centered)
    ridge = 0.05 * cov.diag().mean().clamp_min(1e-6) * torch.eye(len(cov), dtype=cov.dtype)
    axis = torch.linalg.solve(cov + ridge, inputs.mean(0) - negatives.mean(0))
    axis /= axis.norm().clamp_min(1e-10)
    pos, neg = inputs @ axis, negatives @ axis
    incoming, bias, outgoing = mlp.c_fc.weight, mlp.c_fc.bias, mlp.c_proj.weight
    impact = activations.square().mean(0).sqrt() * outgoing.double().norm(dim=0)
    for idx in impact.argsort()[:4].tolist():
        for q in (0.98, 0.99, 0.995):
            cutoff = torch.quantile(neg, q)
            sharp = 32 / (pos.median() - cutoff).abs().clamp_min(0.05)
            response = torch.nn.functional.gelu(sharp * (pos - cutoff))
            alpha = (response @ desired) / response.square().sum().clamp_min(1e-10)
            for scale in (0.5, 1.0, 1.5):
                d_in, d_bias = torch.zeros_like(incoming), torch.zeros_like(bias)
                d_out, random_out = torch.zeros_like(outgoing), torch.zeros_like(outgoing)
                d_in[idx] = (sharp * axis).to(incoming) - incoming[idx]
                d_bias[idx] = -sharp * cutoff - bias[idx]
                d_out[:, idx] = (scale * alpha * direction).to(outgoing) - outgoing[:, idx]
                random_out[:, idx] = (d_out[:, idx].double().norm() * placebo_direction).to(outgoing)
                yield (
                    {incoming: d_in, bias: d_bias, outgoing: d_out},
                    {incoming: d_in, bias: d_bias, outgoing: random_out},
                    dict(columns=[idx], control_quantile=q, scale=scale),
                )


@torch.no_grad()
def conditional(rt, source, meta, splits, sealed_control, stage, budgets, seed, method, tolerance):
    if sealed_control is None:
        raise ValueError("conditional repair requires independent sealed_preservation rows")
    model = rt.model
    n = len(model.transformer.h) - 1
    name = f"transformer.h.{n}.mlp.c_proj.weight"
    weight = model.transformer.h[-1].mlp.c_proj.weight
    x, residuals, labels, inputs = capture(rt, splits["discovery"])
    control_x, _, _, neg = capture(rt, splits["preservation"])
    if labels.unique().numel() != 1:
        raise ValueError("conditional repair needs a common discovery target token")
    target = int(labels[0])

    def predict(hidden):
        logits = model.lm_head(model.transformer.ln_f(hidden.to(weight)))
        return logits.argmax(-1)

    predicted = predict(residuals)
    errors = predicted != target
    base = {k: splits[k].measure(rt) for k in ("discovery", "preservation")}
    report = dict(
        method=method,
        max_preservation_loss=tolerance,
        passed=False,
        checkpoint_written=False,
        tensor=name,
        target=target,
        baseline=base,
        candidates=[],
        seed=seed,
    )
    screen_hits = splits["preservation"].hits(rt)
    if not screen_hits:
        raise ValueError("preservation set has no correct baseline predictions")
    if not errors.any():
        report["reason"] = "no discovery errors"
        return report
    embedding = model.lm_head.weight.double()
    direction = embedding[target] - embedding[predicted[errors]].mean(0)
    direction /= direction.norm().clamp_min(1e-12)
    # Desired displacement along u at each discovery position. This only
    # evaluates the existing final norm and head; no optimizer or derivatives.
    high = 4 * residuals.norm(dim=1).clamp_min(1e-3)
    low = torch.zeros_like(high)
    for _ in range(16):
        mid = (low + high) / 2
        hit = predict(residuals + mid[:, None] * direction) == target
        low, high = torch.where(hit, low, mid), torch.where(hit, mid, high)
    desired = torch.where(errors, high, 0.0)
    # Whiten scales and fit the sparse coefficients by ridge regression.
    # Equal total discovery/control weight despite unequal split sizes.
    protection = (4 * len(x) / len(control_x)) ** 0.5
    design = torch.cat([x, protection * control_x])
    response = torch.cat([desired, torch.zeros(len(control_x), dtype=desired.dtype)])
    std = design.square().mean(0).sqrt().clamp_min(1e-8)
    design /= std
    rng = torch.Generator().manual_seed(seed)
    placebo_direction = torch.randn(direction.shape, dtype=direction.dtype, generator=rng)
    placebo_direction /= placebo_direction.norm()
    best = None
    if method == "detector":
        proposals = detector_candidates(
            model.transformer.h[-1].mlp, inputs, neg, control_x, desired, direction, placebo_direction
        )
    else:
        proposals = linear_candidates(design, response, std, direction, placebo_direction, weight)

    def measure(changes, examples):
        previous = {param: param.clone() for param in changes}
        try:
            for param, delta in changes.items():
                param.add_(delta)
            hits = examples.hits(rt)
            if examples is splits["preservation"]:
                hits &= screen_hits
            return examples.counts(hits)
        finally:
            for param, old in previous.items():
                param.copy_(old)

    def actual_norm(changes):
        return sum(float(((w + change) - w).double().square().sum()) for w, change in changes.items()) ** 0.5

    for delta, noise, parameters in proposals:
        actual, matched = actual_norm(delta), actual_norm(noise)
        if abs(actual - matched) > 1e-5 * actual:
            raise ValueError("conditional placebo norm mismatch")
        observed = measure(delta, splits["discovery"])
        placebo = measure(noise, splits["discovery"])
        keep = measure(delta, splits["preservation"])
        gain = observed["accuracy"] - base["discovery"]["accuracy"]
        gap = observed["accuracy"] - placebo["accuracy"]
        loss = base["preservation"]["accuracy"] - keep["accuracy"]
        eligible = gain >= 0.05 and gap >= 0.05 and loss <= tolerance
        row = dict(
            **parameters,
            discovery=observed,
            placebo=placebo,
            preservation=keep,
            eligible=eligible,
            delta_norm=actual,
            placebo_norm=matched,
        )
        report["candidates"].append(row)
        key = (gap, gain, -loss, -len(parameters["columns"]))
        if eligible and (best is None or key > best[0]):
            best = key, delta, noise, row
    if best is None:
        report["reason"] = "no discovery candidate met all gates"
        return report
    _, delta, noise, chosen = best
    target_set = splits["heldout"]
    sealed_hits = sealed_control.hits(rt)
    before, preservation = target_set.measure(rt), sealed_control.counts(sealed_hits)
    placebo = measure(noise, target_set)
    for param, change in delta.items():
        param.add_(change)
    out = stage / "model.safetensors"
    report["edit"] = save_candidate(rt, source, out, meta, budgets)
    _, loaded, _ = checkpoint(out)
    final = target_set.measure(loaded)
    keep = sealed_control.counts(sealed_control.hits(loaded) & sealed_hits)
    passed = (
        final["accuracy"] - max(before["accuracy"], placebo["accuracy"]) >= 0.05
        and preservation["accuracy"] - keep["accuracy"] <= tolerance
    )
    report.update(
        passed=passed,
        selected=chosen,
        heldout_base=before,
        heldout_placebo=placebo,
        heldout_candidate=final,
        sealed_preservation_base=preservation,
        sealed_preservation_candidate=keep,
        checkpoint_written=passed,
    )
    if passed:
        report["model_sha256"] = sha256_file(out)
    return report

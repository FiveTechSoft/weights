"""Correccion: una sola cosa cambia, conexiones residuales capas 2-6."""
import hashlib
import json
import os

import numpy as np

import experiment as e

HERE = os.path.dirname(os.path.abspath(__file__))


def encode_residual(x, weights, upto=e.LAYERS):
    pres, acts = [], []
    a = x
    for layer in range(upto):
        pre = e.conv(a, weights[layer][:, :, 2])
        pres.append(pre)
        out = np.tanh(pre)
        a = out if layer == 0 else out + a
        acts.append(a)
    return pres, acts


def fit_residual(photo, drawing, base_weights, lam, mode="aligned"):
    weights = [w.copy() for w in base_weights]
    target_pres, target_acts = encode_residual(drawing, base_weights)
    for layer in range(e.LAYERS):
        _, acts = encode_residual(photo, weights, upto=layer)
        a_in = photo if layer == 0 else acts[-1]
        p = e.patches(a_in)
        current = e.conv(a_in, weights[layer][:, :, 2])
        if layer == 0:
            desired_pre = target_pres[layer]
        else:
            desired_tanh = np.clip(target_acts[layer] - a_in, -0.999, 0.999)
            desired_pre = np.arctanh(desired_tanh)
        residual = (desired_pre - current).transpose(0, 2, 3, 1).reshape(-1, e.C)
        if mode == "global":
            residual = np.repeat(residual.mean(axis=0, keepdims=True),
                                 residual.shape[0], axis=0)
        elif mode == "shuffled":
            residual = e.shuffled_residual(residual, 199 + layer)
        gram = p.T @ p + lam * len(p) * np.eye(p.shape[1])
        delta = np.linalg.solve(gram, p.T @ residual).T
        weights[layer][:, :, 2] += delta.reshape(weights[layer][:, :, 2].shape)
    return weights


def evaluate(photo, drawing, centers, weights, base_weights):
    _, acts = encode_residual(photo, weights)
    _, target = encode_residual(drawing, base_weights)
    _, base_acts = encode_residual(photo, base_weights)
    dist = float(np.mean((acts[-1] - target[-1]) ** 2))
    base_dist = float(np.mean((base_acts[-1] - target[-1]) ** 2))
    errs = []
    yy, xx = np.mgrid[0:e.H, 0:e.W].astype(float)
    for i in range(len(photo)):
        energy = np.sum(acts[-1][i] ** 2, axis=0)
        w = np.maximum(energy - np.median(energy), 0) ** 2
        cy = float(np.sum(w * yy) / np.sum(w))
        cx = float(np.sum(w * xx) / np.sum(w))
        errs.append(np.hypot(cy - centers[i][0], cx - centers[i][1]))
    return {"feature_mse": dist, "base_feature_mse": base_dist,
            "reduction_pct": 100.0 * (1 - dist / base_dist),
            "centroid_error_px": float(np.mean(errs))}


def main():
    train_p, train_d, _ = e.scenes(24, 1100)
    dev_p, dev_d, dev_c = e.scenes(20, 1200)
    seal_p, seal_d, seal_c = e.scenes(40, 1300, sealed=True)
    base, decoder = e.init_encoder()
    decoder_hash = hashlib.sha256(decoder.tobytes()).hexdigest()
    dev_scores = {}
    for lam in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1):
        w = fit_residual(train_p, train_d, base, lam)
        dev_scores[str(lam)] = evaluate(dev_p, dev_d, dev_c, w, base)
    lam = float(max(dev_scores, key=lambda k: dev_scores[k]["reduction_pct"]))
    aligned = fit_residual(train_p, train_d, base, lam, "aligned")
    arms = {"aligned": aligned}
    arms["global"] = e.rescale_to(
        fit_residual(train_p, train_d, base, lam, "global"), aligned, base)
    arms["shuffled"] = e.rescale_to(
        fit_residual(train_p, train_d, base, lam, "shuffled"), aligned, base)
    rng = np.random.default_rng(1555)
    placebo, constant = [], []
    for w, b in zip(aligned, base):
        d = w - b
        noise = np.zeros_like(d)
        noise[:, :, 2] = rng.normal(0, 1, d[:, :, 2].shape)
        placebo.append(b + noise * (np.linalg.norm(d) / np.linalg.norm(noise)))
        const = np.zeros_like(d)
        const[:, :, 2] = np.mean(d[:, :, 2]) or 1.0
        constant.append(b + const * (np.linalg.norm(d) / np.linalg.norm(const)))
    arms["placebo_same_norm"] = placebo
    arms["constant_same_norm"] = constant
    arms["base"] = base
    results = {name: evaluate(seal_p, seal_d, seal_c, w, base)
               for name, w in arms.items()}
    changed = sum(int(np.any(w != b)) for w, b in zip(aligned, base))
    past_ok = all(np.array_equal(w[:, :, :2], b[:, :, :2])
                  for w, b in zip(aligned, base))
    values = int(sum(w[:, :, 2].size for w in aligned))
    a = results["aligned"]
    gate = {
        "reduction_ge_50": a["reduction_pct"] >= 50,
        "beats_global_20pp": a["reduction_pct"] - results["global"]["reduction_pct"] >= 20,
        "beats_placebo_20pp": a["reduction_pct"] - results["placebo_same_norm"]["reduction_pct"] >= 20,
        "beats_constant_20pp": a["reduction_pct"] - results["constant_same_norm"]["reduction_pct"] >= 20,
        "centroid_le_1px": a["centroid_error_px"] <= 1.0,
        "centroid_not_worse_base_0_25": a["centroid_error_px"] <=
            results["base"]["centroid_error_px"] + 0.25,
        "only_six_tensors": changed == 6,
        "past_slices_unchanged": bool(past_ok),
        "decoder_unchanged": hashlib.sha256(decoder.tobytes()).hexdigest() == decoder_hash,
        "bytes_le_4096": values * 2 <= 4096,
    }
    verdict = "POSITIVO" if all(gate.values()) else (
        "PARCIAL" if gate["reduction_ge_50"] else "NEGATIVO")
    out = {"verdict": verdict, "change": "residual connections layers 2-6",
           "lambda_chosen_on_dev": lam, "dev_scores": dev_scores,
           "sealed": results, "gate": gate, "changed_tensors": changed,
           "edited_values": values, "edited_bytes_fp16": values * 2,
           "train_scenes": 24, "dev_scenes": 20, "sealed_scenes": 40,
           "seeds": {"train": 1100, "dev": 1200, "sealed": 1300},
           "decoder_sha256": decoder_hash}
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

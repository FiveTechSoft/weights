"""Correccion 2: editar la conv2 de seis bloques residuales.

Bloque: salida = atajo + conv2_editada(tanh(conv1_fija(entrada))).
La salida de conv2 es lineal en sus pesos: el ajuste cerrado ridge
hacia el peso base es alcanzable, como en la fuente. Solo rebanada
temporal actual de los seis tensores editados.
"""
import hashlib
import json
import os

import numpy as np

import experiment as e

HERE = os.path.dirname(os.path.abspath(__file__))


def init_residual_encoder(seed=17):
    rng = np.random.default_rng(seed)
    stem = rng.normal(0, 0.55 * np.sqrt(2 / 27), (e.C, 3, 3, 3))
    fixed1, edited = [], []
    for _ in range(e.LAYERS):
        fixed1.append(rng.normal(0, 0.55 * np.sqrt(2 / 54), (e.C, e.C, 3, 3)))
        edited.append(rng.normal(0, 0.20 * np.sqrt(2 / 54),
                                 (e.C, e.C, 3, 3, 3)))
    decoder = rng.normal(0, 0.4, (3, e.C))
    return stem, fixed1, edited, decoder


def encode_blocks(x, stem, fixed1, edited, upto=e.LAYERS):
    a = np.tanh(e.conv(x, stem))
    block_outs = []
    for layer in range(upto):
        h = np.tanh(e.conv(a, fixed1[layer]))
        a = a + e.conv(h, edited[layer][:, :, 2])
        block_outs.append(a)
    return a, block_outs


def fit_blocks(photo, drawing, stem, fixed1, base_edited, lam, mode="aligned"):
    edited = [w.copy() for w in base_edited]
    _, target_outs = encode_blocks(drawing, stem, fixed1, base_edited)
    for layer in range(e.LAYERS):
        a_in, _ = encode_blocks(photo, stem, fixed1, edited, upto=layer)
        h = np.tanh(e.conv(a_in, fixed1[layer]))
        p = e.patches(h)
        # Salida deseada de conv2 = objetivo del bloque - atajo foto.
        y = (target_outs[layer] - a_in).transpose(0, 2, 3, 1).reshape(-1, e.C)
        if mode == "global":
            y = np.repeat(y.mean(axis=0, keepdims=True), y.shape[0], axis=0)
        elif mode == "shuffled":
            y = e.shuffled_residual(y, 299 + layer)
        w0 = base_edited[layer][:, :, 2].reshape(e.C, -1)
        gram = p.T @ p + lam * len(p) * np.eye(p.shape[1])
        # Ridge hacia w0: min ||P W^T - Y||^2 + lam*N*||W-W0||^2
        rhs = p.T @ y + lam * len(p) * w0.T
        w_new = np.linalg.solve(gram, rhs).T
        edited[layer][:, :, 2] = w_new.reshape(edited[layer][:, :, 2].shape)
    return edited


def evaluate(photo, drawing, centers, stem, fixed1, edited, base_edited):
    acts, _ = encode_blocks(photo, stem, fixed1, edited)
    target, _ = encode_blocks(drawing, stem, fixed1, base_edited)
    base_acts, _ = encode_blocks(photo, stem, fixed1, base_edited)
    dist = float(np.mean((acts - target) ** 2))
    base_dist = float(np.mean((base_acts - target) ** 2))
    errs = []
    yy, xx = np.mgrid[0:e.H, 0:e.W].astype(float)
    for i in range(len(photo)):
        energy = np.sum(acts[i] ** 2, axis=0)
        w = np.maximum(energy - np.median(energy), 0) ** 2
        cy = float(np.sum(w * yy) / np.sum(w))
        cx = float(np.sum(w * xx) / np.sum(w))
        errs.append(np.hypot(cy - centers[i][0], cx - centers[i][1]))
    return {"feature_mse": dist, "base_feature_mse": base_dist,
            "reduction_pct": 100.0 * (1 - dist / base_dist),
            "centroid_error_px": float(np.mean(errs))}


def main():
    train_p, train_d, _ = e.scenes(24, 2100)
    dev_p, dev_d, dev_c = e.scenes(20, 2200)
    seal_p, seal_d, seal_c = e.scenes(40, 2300, sealed=True)
    stem, fixed1, base, decoder = init_residual_encoder()
    decoder_hash = hashlib.sha256(decoder.tobytes()).hexdigest()
    fixed_hash = hashlib.sha256(
        stem.tobytes() + b"".join(f.tobytes() for f in fixed1)).hexdigest()
    dev_scores = {}
    for lam in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1):
        w = fit_blocks(train_p, train_d, stem, fixed1, base, lam)
        dev_scores[str(lam)] = evaluate(dev_p, dev_d, dev_c, stem, fixed1, w, base)
    lam = float(max(dev_scores, key=lambda k: dev_scores[k]["reduction_pct"]))
    aligned = fit_blocks(train_p, train_d, stem, fixed1, base, lam, "aligned")
    arms = {"aligned": aligned}
    arms["global"] = e.rescale_to(
        fit_blocks(train_p, train_d, stem, fixed1, base, lam, "global"),
        aligned, base)
    arms["shuffled"] = e.rescale_to(
        fit_blocks(train_p, train_d, stem, fixed1, base, lam, "shuffled"),
        aligned, base)
    rng = np.random.default_rng(2555)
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
    results = {name: evaluate(seal_p, seal_d, seal_c, stem, fixed1, w, base)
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
        "fixed_unchanged": hashlib.sha256(
            stem.tobytes() + b"".join(f.tobytes() for f in fixed1)).hexdigest() == fixed_hash,
        "bytes_le_4096": values * 2 <= 4096,
    }
    verdict = "POSITIVO" if all(gate.values()) else (
        "PARCIAL" if gate["reduction_ge_50"] else "NEGATIVO")
    out = {"verdict": verdict,
           "change": "edit conv2 of six residual blocks",
           "lambda_chosen_on_dev": lam, "dev_scores": dev_scores,
           "sealed": results, "gate": gate, "changed_tensors": changed,
           "edited_values": values, "edited_bytes_fp16": values * 2,
           "train_scenes": 24, "dev_scenes": 20, "sealed_scenes": 40,
           "seeds": {"train": 2100, "dev": 2200, "sealed": 2300},
           "decoder_sha256": decoder_hash}
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

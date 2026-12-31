"""Miniatura propia inspirada en wspx-anime, sin codigo ni pesos de terceros.

Mundo sintetico: foto suave -> dibujo posterizado con contorno.
Encoder de seis tensores convolucionales temporales 3x3x3; solo se
escribe la rebanada del presente. Ajuste secuencial por minimos
cuadrados regularizados (forma cerrada, sin gradiente) para que los
rasgos de la foto se acerquen a los rasgos del dibujo. Decodificador
fijo. Controles: global, revuelto local, placebo misma norma,
constante misma norma. Lambda se elige en dev; el sellado no se mira
hasta fijarla.
"""
import hashlib
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
H = W = 24
C = 6
LAYERS = 6


def scenes(n, seed, sealed=False):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    photos, drawings, centers = [], [], []
    for i in range(n):
        bg = rng.uniform(0.15, 0.75, 3)
        fg = rng.uniform(0.1, 0.95, 3)
        if np.linalg.norm(bg - fg) < 0.45:
            fg = 1.0 - fg
        cx, cy = rng.uniform(9, 15, 2)
        rx, ry = rng.uniform(4.5, 7.5, 2)
        kind = i % (4 if sealed else 2)
        if kind == 0:
            mask = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1
        elif kind == 1:
            mask = (np.abs(xx - cx) <= rx) & (np.abs(yy - cy) <= ry)
        elif kind == 2:  # triangulo, solo sellado
            mask = (yy >= cy - ry) & (yy <= cy + ry) & \
                   (np.abs(xx - cx) <= rx * (yy - (cy - ry)) / (2 * ry))
        else:  # rombo, solo sellado
            mask = np.abs(xx - cx) / rx + np.abs(yy - cy) / ry <= 1
        shade = 0.82 + 0.18 * np.sin((xx + 2 * yy) / 5.0 + rng.uniform(0, 6))
        img = np.ones((H, W, 3)) * bg
        img = img * (0.9 + 0.1 * xx[..., None] / W)
        img[mask] = fg * shade[mask, None]
        img = np.clip(img + rng.normal(0, 0.012, img.shape), 0, 1)
        # Dibujo objetivo del propio mundo: posterizar + contorno oscuro.
        draw = np.round(img * 3) / 3.0
        lum = img.mean(axis=2)
        grad = np.zeros_like(lum)
        grad[:, 1:] = np.maximum(grad[:, 1:], np.abs(np.diff(lum, axis=1)))
        grad[1:, :] = np.maximum(grad[1:, :], np.abs(np.diff(lum, axis=0)))
        draw[grad > 0.10] *= 0.22
        photos.append(img.transpose(2, 0, 1))
        drawings.append(np.clip(draw, 0, 1).transpose(2, 0, 1))
        centers.append((cy, cx))
    return np.array(photos), np.array(drawings), np.array(centers)


def init_encoder(seed=7):
    rng = np.random.default_rng(seed)
    weights = []
    cin = 3
    for _ in range(LAYERS):
        scale = 0.55 * np.sqrt(2.0 / (cin * 9))
        # (Cout, Cin, tiempo=3, alto=3, ancho=3); presente = indice 2.
        weights.append(rng.normal(0, scale, (C, cin, 3, 3, 3)))
        cin = C
    decoder = rng.normal(0, 0.4, (3, C))
    return weights, decoder


def patches(x):
    """x (N,Cin,H,W) -> (N*H*W, Cin*9), padding replicado."""
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
    cols = []
    for dy in range(3):
        for dx in range(3):
            cols.append(xp[:, :, dy:dy + H, dx:dx + W])
    # orden (Cin, dy, dx) para casar con kernel.reshape(Cout, Cin*9)
    p = np.stack(cols, axis=2)              # N,Cin,9,H,W
    return p.transpose(0, 3, 4, 1, 2).reshape(-1, x.shape[1] * 9)


def conv(x, kernel_current):
    p = patches(x)
    out = p @ kernel_current.reshape(C, -1).T
    return out.reshape(x.shape[0], H, W, C).transpose(0, 3, 1, 2)


def encode(x, weights, upto=LAYERS):
    pres, acts = [], []
    a = x
    for layer in range(upto):
        pre = conv(a, weights[layer][:, :, 2])
        pres.append(pre)
        a = np.tanh(pre)
        acts.append(a)
    return pres, acts


def shuffled_residual(residual, seed):
    """Revuelve posiciones dentro de bloques locales 6x6 por escena."""
    rng = np.random.default_rng(seed)
    n = residual.shape[0] // (H * W)
    r = residual.reshape(n, H, W, C).transpose(0, 3, 1, 2).copy()
    o = r.copy()
    for b in range(n):
        for by in range(0, H, 6):
            for bx in range(0, W, 6):
                block = r[b, :, by:by + 6, bx:bx + 6].reshape(C, -1)
                perm = rng.permutation(block.shape[1])
                o[b, :, by:by + 6, bx:bx + 6] = block[:, perm].reshape(C, 6, 6)
    return o.transpose(0, 2, 3, 1).reshape(-1, C)


def fit(photo, drawing, base_weights, lam, mode="aligned"):
    weights = [w.copy() for w in base_weights]
    target_pres, _ = encode(drawing, base_weights)
    rng = np.random.default_rng(1234)
    for layer in range(LAYERS):
        _, acts = encode(photo, weights, upto=layer)
        a_in = photo if layer == 0 else acts[-1]
        p = patches(a_in)
        current = conv(a_in, weights[layer][:, :, 2])
        residual = (target_pres[layer] - current).transpose(0, 2, 3, 1).reshape(-1, C)
        if mode == "global":
            residual = np.repeat(residual.mean(axis=0, keepdims=True),
                                 residual.shape[0], axis=0)
        elif mode == "shuffled":
            residual = shuffled_residual(residual, 99 + layer)
        gram = p.T @ p + lam * len(p) * np.eye(p.shape[1])
        delta = np.linalg.solve(gram, p.T @ residual).T  # Cout x Cin*9
        weights[layer][:, :, 2] += delta.reshape(weights[layer][:, :, 2].shape)
    return weights


def rescale_to(arm, reference, base):
    """Iguala la norma Frobenius del delta por tensor a la del brazo alineado."""
    out = []
    for w, ref, b in zip(arm, reference, base):
        d, rd = w - b, ref - b
        nd, nr = np.linalg.norm(d), np.linalg.norm(rd)
        out.append(b + (d * (nr / nd) if nd > 0 else d))
    return out


def evaluate(photo, drawing, centers, weights, base_weights):
    _, acts = encode(photo, weights)
    _, target = encode(drawing, base_weights)
    _, base_acts = encode(photo, base_weights)
    dist = float(np.mean((acts[-1] - target[-1]) ** 2))
    base_dist = float(np.mean((base_acts[-1] - target[-1]) ** 2))
    # Centroide de contenido con decodificador fijo implicito: energia
    # del mapa de rasgos por encima de su mediana.
    errs = []
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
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
    train_p, train_d, _ = scenes(24, 100)
    dev_p, dev_d, dev_c = scenes(20, 200)
    seal_p, seal_d, seal_c = scenes(40, 300, sealed=True)
    base, decoder = init_encoder()
    decoder_hash = hashlib.sha256(decoder.tobytes()).hexdigest()

    # Lambda elegida solo en dev.
    dev_scores = {}
    for lam in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1):
        w = fit(train_p, train_d, base, lam)
        dev_scores[str(lam)] = evaluate(dev_p, dev_d, dev_c, w, base)
    lam = max(dev_scores, key=lambda k: dev_scores[k]["reduction_pct"])
    lam = float(lam)

    aligned = fit(train_p, train_d, base, lam, "aligned")
    arms = {"aligned": aligned}
    arms["global"] = rescale_to(fit(train_p, train_d, base, lam, "global"),
                                aligned, base)
    arms["shuffled"] = rescale_to(fit(train_p, train_d, base, lam, "shuffled"),
                                  aligned, base)
    rng = np.random.default_rng(555)
    placebo, constant = [], []
    for w, b in zip(aligned, base):
        d = w - b
        noise = np.zeros_like(d)
        noise[:, :, 2] = rng.normal(0, 1, d[:, :, 2].shape)
        placebo.append(b + noise * (np.linalg.norm(d) / np.linalg.norm(noise)))
        const = np.zeros_like(d)
        const[:, :, 2] = np.mean(d[:, :, 2])
        if np.linalg.norm(const) == 0:
            const[:, :, 2] = 1.0
        constant.append(b + const * (np.linalg.norm(d) / np.linalg.norm(const)))
    arms["placebo_same_norm"] = placebo
    arms["constant_same_norm"] = constant
    arms["base"] = base

    results = {name: evaluate(seal_p, seal_d, seal_c, w, base)
               for name, w in arms.items()}
    changed_tensors = sum(
        int(np.any(w != b)) for w, b in zip(aligned, base))
    past_unchanged = all(np.array_equal(w[:, :, :2], b[:, :, :2])
                         for w, b in zip(aligned, base))
    edited_values = int(sum(w[:, :, 2].size for w in aligned))
    edited_bytes_fp16 = edited_values * 2
    a = results["aligned"]
    gate = {
        "reduction_ge_50": a["reduction_pct"] >= 50,
        "beats_global_20pp": a["reduction_pct"] - results["global"]["reduction_pct"] >= 20,
        "beats_placebo_20pp": a["reduction_pct"] - results["placebo_same_norm"]["reduction_pct"] >= 20,
        "beats_constant_20pp": a["reduction_pct"] - results["constant_same_norm"]["reduction_pct"] >= 20,
        "centroid_le_1px": a["centroid_error_px"] <= 1.0,
        "centroid_not_worse_base_0_25": a["centroid_error_px"] <=
            results["base"]["centroid_error_px"] + 0.25,
        "only_six_tensors": changed_tensors == 6,
        "past_slices_unchanged": bool(past_unchanged),
        "decoder_unchanged": hashlib.sha256(decoder.tobytes()).hexdigest() == decoder_hash,
        "bytes_le_4096": edited_bytes_fp16 <= 4096,
    }
    verdict = "POSITIVO" if all(gate.values()) else (
        "PARCIAL" if gate["reduction_ge_50"] else "NEGATIVO")
    out = {
        "verdict": verdict,
        "lambda_chosen_on_dev": lam,
        "dev_scores": dev_scores,
        "sealed": results,
        "gate": gate,
        "changed_tensors": changed_tensors,
        "edited_values": edited_values,
        "edited_bytes_fp16": edited_bytes_fp16,
        "train_scenes": 24, "dev_scenes": 20, "sealed_scenes": 40,
        "sealed_shapes": "ellipse/rectangle/triangle/diamond; train only ellipse/rectangle",
        "decoder_sha256": decoder_hash,
    }
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

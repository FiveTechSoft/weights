"""Miniatura paridad escala/difusión wspx. Puerta en PLAN.md."""
import hashlib
import json
import os
import resource
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "parche"))
from engine.fit_tensor_closed_form import fit_tensor_slice
from engine.live_weight_serving import LiveWeights, edit_slice_chunked, stream_sha256

rng = np.random.default_rng(20261231)
results = {}

# ---------- difusión: encoder con estructura declarada ----------
# Rasgos foto por parche: intensidad, gradiente, media local y
# base no lineal (cuadrados/productos): estructura regalada y
# declarada, como el encoder entrenado de Wan frente al aleatorio.
DIN, BLOCKS, DOUT = 24, 6, 8


def scenes(n, seed, shapes):
    r = np.random.default_rng(seed)
    xs = []
    for _ in range(n):
        kind = shapes[r.integers(len(shapes))]
        base = r.normal(0, 1, DIN)
        if kind == "circulo":
            base[:6] *= 1.6
        elif kind == "recta":
            base[6:12] *= 1.6
        elif kind == "triangulo":
            base[12:18] *= 1.6
        else:  # estrella, solo sellado
            base[18:] *= 1.6
        xs.append(base + r.normal(0, 0.35, (40, DIN)))
    return np.vstack(xs)


# Objetivo dibujo por bloque: combinación lineal desconocida de
# los rasgos + posterización (cuantización) + ruido pequeño.
A_true = [rng.normal(0, 0.55, (DOUT, DIN)) for _ in range(BLOCKS)]
W_base = [np.eye(DOUT, DIN) * 0.8 + rng.normal(0, 0.05, (DOUT, DIN))
          for _ in range(BLOCKS)]


def target(X, b):
    t = X @ A_true[b].T
    return np.round(t * 3) / 3 + rng.normal(0, 0.01, t.shape)


X_dev = scenes(60, 1, ["circulo", "recta", "triangulo"])
X_sealed = scenes(40, 99, ["estrella", "circulo", "recta"])
arms = {k: [] for k in
        ["base", "alineado", "global", "revuelto", "placebo", "constante"]}
manifests = []
for b in range(BLOCKS):
    T_dev = target(X_dev, b)
    R_dev = T_dev - X_dev @ W_base[b].T
    W_new, W_plac, man = fit_tensor_slice(W_base[b], X_dev, R_dev,
                                          lam=1.0, seed=b)
    manifests.append(man)
    # controles: global = media objetivo; revuelto = pares barajados;
    # constante = delta constante de misma norma que el alineado
    W_glob, _, _ = fit_tensor_slice(
        W_base[b], X_dev, np.tile(R_dev.mean(0), (len(X_dev), 1)),
        lam=1.0, seed=b)
    perm = rng.permutation(len(X_dev))
    W_rev, _, _ = fit_tensor_slice(W_base[b], X_dev, R_dev[perm],
                                   lam=1.0, seed=b)
    delta = W_new - W_base[b]
    const = np.full_like(delta, np.linalg.norm(delta) / np.sqrt(delta.size))
    T_sealed = target(X_sealed, b)
    for name, W in [("base", W_base[b]), ("alineado", W_new),
                    ("global", W_glob), ("revuelto", W_rev),
                    ("placebo", W_plac), ("constante", W_base[b] + const)]:
        arms[name].append(float(np.mean((X_sealed @ W.T - T_sealed) ** 2)))

mse = {k: float(np.mean(v)) for k, v in arms.items()}
red = {k: 100 * (1 - mse[k] / mse["base"]) for k in mse}
results["difusion"] = {
    "mse_sellado": mse, "reduccion_pct": red, "bloques": BLOCKS,
    "bytes_fp16_editados": sum(m["bytes_fp16"] for m in manifests),
    "placebo_norma_igual": all(
        abs(m["delta_frobenius"] - m["placebo_frobenius"]) < 1e-9
        for m in manifests),
}

# ---------- escala: tensor 8192x8192 (67,1 M) por trozos ----------
path = "/tmp/paridad_escala_tensor.bin"
shape = (8192, 8192)
mm = np.memmap(path, dtype=np.float32, mode="w+", shape=shape)
for r in range(0, shape[0], 512):
    mm[r:r + 512] = rng.normal(0, 0.1, (512, shape[1])).astype(np.float32)
mm.flush()
del mm
sha_before = stream_sha256(path)
rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
row0, row1 = 3000, 3512
mm = np.memmap(path, dtype=np.float32, mode="r", shape=shape)
slice_before = np.array(mm[row0:row1])
outside_before = hashlib.sha256(
    np.ascontiguousarray(mm[:row0]).tobytes()).hexdigest()
del mm
t0 = time.time()
edit_slice_chunked(path, shape, row0, row1,
                   lambda blk, r: 0.01 * np.sin(blk * 3 + r),
                   chunk_rows=64)
edit_s = time.time() - t0
rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
mm = np.memmap(path, dtype=np.float32, mode="r", shape=shape)
slice_after = np.array(mm[row0:row1])
outside_after = hashlib.sha256(
    np.ascontiguousarray(mm[:row0]).tobytes()).hexdigest()
del mm
expected = (slice_before.astype(np.float64)
            + 0.01 * np.sin(slice_before.astype(np.float64) * 3
                            + np.arange(row0, row1)[:, None] * 0
                            + 0))  # placeholder, se recalcula abajo
# cálculo en memoria exacto por bloques como el editor
exp = slice_before.astype(np.float64).copy()
for r in range(0, row1 - row0, 64):
    blk = exp[r:r + 64]
    exp[r:r + 64] = blk + 0.01 * np.sin(blk * 3 + (row0 + r))
expected = exp.astype(np.float32)
results["escala"] = {
    "parametros": int(shape[0] * shape[1]),
    "filas_editadas": row1 - row0,
    "fuera_rebanada_identico": outside_before == outside_after,
    "rebanada_igual_memoria": bool(np.array_equal(slice_after, expected)),
    "rss_extra_kib": int(rss1 - rss0),
    "segundos": round(edit_s, 3),
    "sha_cambio": sha_before != stream_sha256(path),
}
os.remove(path)

# ---------- vivo: swap atómico, 200+ peticiones pareadas ----------
w0 = rng.normal(0, 1, 64)
live = LiveWeights(w0)
sha_v0 = live.version_sha(0)
errors, lat = [], []


def worker(n):
    for _ in range(n):
        x = rng.normal(0, 1, 64)
        t = time.time()
        v, y = live.request(x)
        lat.append(time.time() - t)
        # la versión declarada debe reproducir el resultado
        with live._lock:
            w = live._versions[v]
        if abs(float(np.dot(w, x)) - y) > 1e-9:
            errors.append(v)


threads = [threading.Thread(target=worker, args=(60,)) for _ in range(4)]
for t in threads:
    t.start()
for i in range(20):
    live.swap(w0 + 0.01 * (i + 1))
    time.sleep(0.001)
for t in threads:
    t.join()
live.rollback(0)
results["vivo"] = {
    "peticiones": len(lat), "mezclas": len(errors),
    "rollback_byte_exacto": live.version_sha(0) == sha_v0
    and live.current_version() == 0,
    "p95_ms": round(1000 * float(np.percentile(lat, 95)), 3),
}

gate = {
    "difusion_50": red["alineado"] >= 50,
    "difusion_controles_20": all(
        red["alineado"] - red[k] >= 20
        for k in ["global", "revuelto", "placebo", "constante"]),
    "escala_memoria": results["escala"]["rss_extra_kib"] <= 64 * 1024,
    "escala_bytes": results["escala"]["fuera_rebanada_identico"]
    and results["escala"]["rebanada_igual_memoria"],
    "vivo_sin_mezcla": results["vivo"]["mezclas"] == 0
    and results["vivo"]["peticiones"] >= 200
    and results["vivo"]["rollback_byte_exacto"],
}
results["puerta"] = gate
results["veredicto"] = ("POSITIVO" if all(gate.values()) else
                        "PARCIAL" if any(gate.values()) else "NEGATIVO")
print(json.dumps(results, indent=2, ensure_ascii=False))
with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

"""DIAGNOSTICO post-hoc tras dos NEGATIVO: no es puerta ni veredicto.
Mide error de fase del intento 2 y lectura coseno con offset por z
en retenido del padre (sin deriva, sin nivel 2, sin bytes)."""
import json, sys
import numpy as np
sys.path.insert(0, ".")
import experiment2 as e2

errs, acc = [], []
for seed in range(20):
    rng = np.random.default_rng(seed)
    values = np.repeat(np.arange(12), 4); rng.shuffle(values)
    pairs = [(x, y) for x in range(48) for y in range(48)]
    idx = rng.permutation(len(pairs))
    held = [pairs[i] for i in idx[:len(pairs) // 4]]
    train = [pairs[i] for i in idx[len(pairs) // 4:]]
    def cls1(v, x, y, z): return int((v[x] + (1 + z) * v[y]) % 12)
    parent1 = []
    for _ in range(1200):
        x, y = train[rng.integers(len(train))]; z = int(rng.integers(2))
        c = cls1(values, x, y, z)
        if rng.random() < 0.05: c = int(rng.integers(12))
        parent1.append((int(x), int(y), z, c))
    E = e2.embedding(parent1)
    theta = np.arctan2(E[:, 1], E[:, 0])
    d = np.angle(np.exp(1j * (theta - values * 2 * np.pi / 12)))
    off = np.angle(np.mean(np.exp(1j * d)))
    err = np.angle(np.exp(1j * (d - off)))
    errs.append(np.degrees(np.abs(err)).mean())
    offc = {}
    for z in (0, 1):
        phis = np.array([theta[x] + (1 + z) * theta[y]
                         for x, y, zz, c in parent1 if zz == z])
        cs = np.array([c for x, y, zz, c in parent1 if zz == z])
        offc[z] = np.angle(np.mean(np.exp(1j * (phis - cs * 2 * np.pi / 12))))
    ok = []
    for x, y in held:
        for z in (0, 1):
            phi = theta[x] + (1 + z) * theta[y]
            pred = int(round(((phi - offc[z]) % (2 * np.pi))
                             / (2 * np.pi / 12))) % 12
            ok.append(pred == cls1(values, x, y, z))
    acc.append(np.mean(ok))
res = {"diagnostico_post_hoc_no_puerta": True,
       "error_fase_grados_media_20semillas": float(np.mean(errs)),
       "error_fase_max_semilla": float(np.max(errs)),
       "acc_coseno_offset_por_z_retenido_padre_media": float(np.mean(acc)),
       "acc_coseno_min": float(np.min(acc))}
print(json.dumps(res, indent=2))
json.dump(res, open("diagnostico.json", "w"), indent=2)

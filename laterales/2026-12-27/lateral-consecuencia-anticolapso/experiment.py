"""Lateral consecuencia anti-colapso (Roll-JEPA miniatura).
Puerta en PLAN.md, declarada y validada MCP 17/17 antes de medir."""
import json, os, time
from collections import Counter, defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_SYM, N_VAL, LIFE, NOISE, SEEDS, DIM = 48, 12, 1200, 0.05, 20, 16
HEADER, EPOCHS, PROBE_EPOCHS, LR = 16, 500, 300, 0.01
torch.set_num_threads(2)

def majority(counter, default=0):
    return max(sorted(counter), key=lambda k: counter[k]) if counter else default

def vicreg(E):
    std = E.std(dim=0)
    var_loss = F.relu(1.0 - std).mean()
    Ec = E - E.mean(dim=0)
    cov = (Ec.T @ Ec) / (E.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    cov_loss = (off ** 2).sum() / DIM
    return var_loss + 0.1 * cov_loss

def quantize_int8(E):
    scale = E.abs().max() / 127.0
    if scale == 0:
        return E.clone()
    return torch.round(E / scale).clamp(-127, 127) * scale

def collapse_metrics(E_np, values):
    norms = np.linalg.norm(E_np, axis=1, keepdims=True)
    En = E_np / np.maximum(norms, 1e-12)
    cos = En @ En.T
    iu = np.triu_indices(N_SYM, 1)
    mean_cos = float(cos[iu].mean())
    # codigos efectivos: agrupacion voraz coseno >= 0.90 en orden
    assigned = [-1] * N_SYM
    n_groups = 0
    for i in range(N_SYM):
        if assigned[i] >= 0:
            continue
        assigned[i] = n_groups
        for j in range(i + 1, N_SYM):
            if assigned[j] < 0 and cos[i, j] >= 0.90:
                assigned[j] = n_groups
        n_groups += 1
    s = np.linalg.svd(E_np - E_np.mean(axis=0), compute_uv=False)
    p = s / s.sum() if s.sum() > 0 else s
    eff_rank = float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())) if (p > 0).any() else 0.0
    # diagnostico post-hoc: vecino mas cercano mismo valor oculto
    cos_nodiag = cos.copy()
    np.fill_diagonal(cos_nodiag, -2)
    nn_idx = cos_nodiag.argmax(axis=1)
    nn_same = float(np.mean(values[nn_idx] == values))
    return {"effective_codes": int(n_groups), "effective_rank": eff_rank,
            "mean_pairwise_cosine": mean_cos,
            "mean_dim_std": float(E_np.std(axis=0).mean()),
            "nn_same_value_rate": nn_same}

def train_arm(arm, life, init_E, seed, shuffle_labels=False):
    torch.manual_seed(1000 + seed)
    E = nn.Parameter(init_E.clone())
    head = nn.Sequential(nn.Linear(2 * DIM, 32), nn.GELU(), nn.Linear(32, N_VAL))
    predictor = nn.Sequential(nn.Linear(DIM, 32), nn.GELU(), nn.Linear(32, DIM))
    params = [E] + list(head.parameters()) + list(predictor.parameters())
    opt = torch.optim.Adam(params, lr=LR)
    xs = torch.tensor([x for x, y, c in life])
    ys = torch.tensor([y for x, y, c in life])
    cs = [c for x, y, c in life]
    if shuffle_labels:
        rng = np.random.default_rng(5000 + seed)
        cs = list(rng.permutation(cs))
    cs_t = torch.tensor(cs)
    for _ in range(EPOCHS):
        opt.zero_grad()
        loss = 0.0
        if arm in ("consecuencia", "consecuencia_reg", "revuelto"):
            logits = head(torch.cat([E[xs], E[ys]], dim=1))
            loss = loss + F.cross_entropy(logits, cs_t)
        if arm in ("latente", "regularizador_solo"):
            loss = loss + F.mse_loss(predictor(E[xs]), E[ys])
        if arm in ("consecuencia_reg", "regularizador_solo"):
            loss = loss + vicreg(E)
        loss.backward()
        opt.step()
    return E.detach(), head

def probe_accuracy(E_q, life, held, values):
    torch.manual_seed(7)
    probe = nn.Linear(2 * DIM, N_VAL)
    opt = torch.optim.Adam(probe.parameters(), lr=LR)
    xs = torch.tensor([x for x, y, c in life]); ys = torch.tensor([y for x, y, c in life])
    cs = torch.tensor([c for x, y, c in life])
    feats = torch.cat([E_q[xs], E_q[ys]], dim=1).detach()
    for _ in range(PROBE_EPOCHS):
        opt.zero_grad()
        loss = F.cross_entropy(probe(feats), cs)
        loss.backward(); opt.step()
    with torch.no_grad():
        hx = torch.tensor([x for x, y in held]); hy = torch.tensor([y for x, y in held])
        pred = probe(torch.cat([E_q[hx], E_q[hy]], dim=1)).argmax(dim=1).numpy()
    truth = np.array([(values[x] + values[y]) % N_VAL for x, y in held])
    return float(np.mean(pred == truth))

def run_seed(seed):
    rng = np.random.default_rng(seed)
    values = np.repeat(np.arange(N_VAL), N_SYM // N_VAL)
    rng.shuffle(values)
    pairs = [(x, y) for x in range(N_SYM) for y in range(N_SYM)]
    idx = rng.permutation(len(pairs))
    held = [pairs[i] for i in idx[:len(pairs) // 4]]
    train_pairs = [pairs[i] for i in idx[len(pairs) // 4:]]
    life = []
    for _ in range(LIFE):
        x, y = train_pairs[rng.integers(len(train_pairs))]
        c = int((values[x] + values[y]) % N_VAL)
        if rng.random() < NOISE:
            c = int(rng.integers(N_VAL))
        life.append((int(x), int(y), c))
    init_E = torch.tensor(rng.normal(0, 0.5, size=(N_SYM, DIM)), dtype=torch.float32)

    # tabla / pieza apagada / constante
    table = defaultdict(Counter); global_c = Counter()
    for x, y, c in life:
        table[(x, y)][c] += 1; global_c[c] += 1
    g = majority(global_c)
    table_pred = {p: majority(cnt) for p, cnt in table.items()}
    truth = np.array([(values[x] + values[y]) % N_VAL for x, y in held])
    acc_tabla = float(np.mean([table_pred.get(p, g) == t for p, t in zip(held, truth)]))
    acc_const = float(np.mean([g == t for t in truth]))

    out = {"tabla": {"accuracy": acc_tabla, "bytes": HEADER + 2 * len(table_pred)},
           "pieza_apagada": {"accuracy": acc_tabla},
           "constante": {"accuracy": acc_const}}
    arms = {"consecuencia": ("consecuencia", False),
            "consecuencia_reg": ("consecuencia_reg", False),
            "latente_sin_ninguno": ("latente", False),
            "regularizador_solo": ("regularizador_solo", False),
            "revuelto": ("revuelto", True)}
    for name, (arm, shuf) in arms.items():
        E, head = train_arm(arm, life, init_E, seed, shuffle_labels=shuf)
        E_q = quantize_int8(E)
        acc = probe_accuracy(E_q, life, held, values)
        entry = {"accuracy": acc, "bytes": HEADER + N_SYM * DIM + (2 * DIM * N_VAL + N_VAL)}
        entry.update(collapse_metrics(E_q.numpy(), values))
        if arm in ("consecuencia", "consecuencia_reg"):
            with torch.no_grad():
                hx = torch.tensor([x for x, y in held]); hy = torch.tensor([y for x, y in held])
                pred = head(torch.cat([E[hx], E[hy]], dim=1)).argmax(dim=1).numpy()
            entry["own_head_accuracy"] = float(np.mean(pred == truth))
        out[name] = entry
    return out

def main():
    t0 = time.time()
    per_seed = [run_seed(s) for s in range(SEEDS)]
    names = ["consecuencia", "consecuencia_reg", "latente_sin_ninguno",
             "regularizador_solo", "revuelto", "tabla", "constante", "pieza_apagada"]
    agg = {}
    for n in names:
        acc = [r[n]["accuracy"] for r in per_seed]
        agg[n] = {"accuracy_mean": float(np.mean(acc)), "accuracy_min": float(np.min(acc)),
                  "pains_per100": float(100 * (1 - np.mean(acc)))}
        for k in ("effective_codes", "effective_rank", "mean_pairwise_cosine",
                  "mean_dim_std", "nn_same_value_rate", "own_head_accuracy", "bytes"):
            if k in per_seed[0][n]:
                agg[n][k] = float(np.mean([r[n][k] for r in per_seed]))
    piece_off_exact = all(r["pieza_apagada"]["accuracy"] == r["tabla"]["accuracy"]
                          for r in per_seed)
    gate = {
        "1_consecuencia>=0.90": agg["consecuencia"]["accuracy_mean"] >= 0.90,
        "2_codigos_consecuencia>=10": agg["consecuencia"]["effective_codes"] >= 10,
        "3_consecuencia-latente>=0.20": agg["consecuencia"]["accuracy_mean"]
            - agg["latente_sin_ninguno"]["accuracy_mean"] >= 0.20,
        "4_consecuencia>=reg-0.05": agg["consecuencia"]["accuracy_mean"]
            >= agg["consecuencia_reg"]["accuracy_mean"] - 0.05,
        "5_latente_codigos<=5": agg["latente_sin_ninguno"]["effective_codes"] <= 5,
        "6_bytes<=4096_y_dolores<=10": agg["consecuencia"]["bytes"] <= 4096
            and agg["consecuencia"]["pains_per100"] <= 10,
        "7_controles": agg["constante"]["accuracy_mean"] <= 0.25
            and agg["revuelto"]["accuracy_mean"] <= 0.25 and piece_off_exact,
    }
    if all(gate.values()):
        verdict = "POSITIVO"
    elif agg["consecuencia"]["accuracy_mean"] >= 0.70 and agg["consecuencia"]["effective_codes"] >= 10:
        verdict = "PARCIAL"
    else:
        verdict = "NEGATIVO"
    results = {"seeds": SEEDS, "arms": agg, "gate": gate, "verdict": verdict,
               "piece_off_exact_20of20": piece_off_exact,
               "cpu_seconds": time.time() - t0,
               "per_seed": {n: [r[n]["accuracy"] for r in per_seed] for n in names},
               "per_seed_codes": {n: [r[n].get("effective_codes") for r in per_seed]
                                  for n in names}}
    print(json.dumps(results, indent=2))
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json"), "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()

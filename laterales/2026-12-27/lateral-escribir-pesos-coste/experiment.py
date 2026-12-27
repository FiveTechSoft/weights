import json, time, itertools
import numpy as np
import torch, torch.nn as nn

COMBOS = list(itertools.product(range(8), range(4), range(4)))  # K,S,M

def law(B, k, s, m):
    t = (int(B[k]) + s) % 8
    return [t, 7 - t, (t + 3) % 8, t ^ 1][m]

def onehot(k, s, m):
    x = np.zeros(16); x[k] = 1; x[8 + s] = 1; x[12 + m] = 1; return x

def compile_weights(B):
    """Spec -> weights (same construction as lateral-transpilador-pesos)."""
    W1 = np.zeros((32, 16)); b1 = -np.ones(32)
    for k in range(8):
        for s in range(4):
            u = k * 4 + s; W1[u, k] = 1; W1[u, 8 + s] = 1
    W2 = np.zeros((32, 48)); b2 = -np.ones(32)
    for t in range(8):
        for m in range(4):
            w = t * 4 + m
            for k in range(8):
                for s in range(4):
                    if (int(B[k]) + s) % 8 == t:
                        W2[w, k * 4 + s] = 1
            W2[w, 32 + 12 + m] = 1
    W3 = np.zeros((8, 32)); b3 = np.zeros(8)
    for t in range(8):
        for m in range(4):
            c = [t, 7 - t, (t + 3) % 8, t ^ 1][m]
            W3[c, t * 4 + m] = 1
    return W1, b1, W2, b2, W3, b3

def predict_B(B, combos):
    W1, b1, W2, b2, W3, b3 = compile_weights(B)
    X = np.array([onehot(*c) for c in combos])
    h1 = np.maximum(0, X @ W1.T + b1)
    h2 = np.maximum(0, np.hstack([h1, X]) @ W2.T + b2)
    return np.argmax(h2 @ W3.T + b3, axis=1)

def train_mlp(seed, life, y_life, held, epochs=300):
    torch.manual_seed(seed)
    X = torch.tensor(np.array([onehot(*c) for c in life]), dtype=torch.float32)
    Y = torch.tensor(y_life, dtype=torch.long)
    net = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 8))
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    t0 = time.perf_counter()
    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(net(X), Y)
        loss.backward(); opt.step()
    dt = time.perf_counter() - t0
    with torch.no_grad():
        Xh = torch.tensor(np.array([onehot(*c) for c in held]), dtype=torch.float32)
        acc = float(np.mean(net(Xh).argmax(1).numpy() ==
                            np.array([law_current[c] for c in held])))
    params = int(sum(p.numel() for p in net.parameters()))
    return acc, dt, params

law_current = {}

def run_seed(seed):
    global law_current
    rng = np.random.default_rng(seed)
    B = rng.permutation(8)
    combos = COMBOS[:]; rng.shuffle(combos)
    life_combos, held = combos[:64], combos[64:]
    idx = rng.integers(0, 64, 200)
    life = [life_combos[i] for i in idx]
    y_life = np.array([law(B, *c) for c in life])
    y_held = np.array([law(B, *c) for c in held])
    y_lifecombos = np.array([law(B, *c) for c in life_combos])
    law_current = {c: law(B, *c) for c in COMBOS}
    out = {}

    # (a) compile known law, timed over repeats
    t0 = time.perf_counter()
    for _ in range(200):
        w = compile_weights(B)
    out["t_compiled_s"] = (time.perf_counter() - t0) / 200
    out["compiled_held"] = float(np.mean(predict_B(B, held) == y_held))
    out["compiled_life"] = float(np.mean(predict_B(B, life_combos) == y_lifecombos))
    out["compiled_nonzero"] = int(sum(int(np.count_nonzero(x)) for x in w))
    out["compiled_dense_int8_bytes"] = int(sum(x.size for x in w))
    out["spec_bits"] = 24

    # (b) write prior: B = identity, no law, no data
    B_prior = np.arange(8)
    out["prior_held"] = float(np.mean(predict_B(B_prior, held) == y_held))
    out["prior_life"] = float(np.mean(predict_B(B_prior, life_combos) == y_lifecombos))

    # (c) write + feedback: hill-climb swaps of B on aggregate life accuracy only
    def life_acc(Bc):
        return float(np.mean(predict_B(Bc, life_combos) == y_lifecombos))
    t0 = time.perf_counter()
    Bc = B_prior.copy(); best = life_acc(Bc); queries = 1
    improved = True
    while improved and queries < 200:
        improved = False
        for i in range(8):
            for j in range(i + 1, 8):
                if queries >= 200:
                    break
                cand = Bc.copy(); cand[i], cand[j] = cand[j], cand[i]
                a = life_acc(cand); queries += 1
                if a > best:
                    Bc, best, improved = cand, a, True
    out["t_feedback_s"] = time.perf_counter() - t0
    out["feedback_queries"] = queries
    out["feedback_label_equiv"] = queries * 64
    out["feedback_life_acc"] = best
    out["feedback_held"] = float(np.mean(predict_B(Bc, held) == y_held))
    out["feedback_exact_B"] = bool(np.array_equal(Bc, B))

    # (d) train standard, 200 experiences
    acc, dt, params = train_mlp(seed, life, y_life, held)
    out["trained_held"] = acc; out["t_trained_s"] = dt
    out["trained_params"] = params
    out["trained_examples_seen"] = 200 * 300

    # (e) train 10%: 20 experiences
    acc10, dt10, _ = train_mlp(seed + 777, life[:20], y_life[:20], held)
    out["trained10_held"] = acc10; out["t_trained10_s"] = dt10
    out["trained10_examples_seen"] = 20 * 300

    # (f) constant
    const = int(np.bincount(y_life, minlength=8).argmax())
    out["constant_held"] = float(np.mean(y_held == const))

    # (g) altered spec control
    B_alt = rng.permutation(8)
    out["altered_held"] = float(np.mean(predict_B(B_alt, held) == y_held))

    # (h) shuffled labels control
    y_shuf = y_life.copy(); rng.shuffle(y_shuf)
    accs, _, _ = train_mlp(seed + 555, life, y_shuf, held)
    out["shuffled_labels_held"] = accs
    return out

results = [run_seed(1000 + i) for i in range(20)]
keys = [k for k in results[0] if isinstance(results[0][k], (int, float))]
summary = {k: {"mean": float(np.mean([r[k] for r in results])),
               "min": float(np.min([r[k] for r in results])),
               "max": float(np.max([r[k] for r in results]))} for k in keys}
summary["feedback_exact_B_frac"] = float(np.mean([r["feedback_exact_B"] for r in results]))
gate = {
 "1_compile>=0.90_y_t<train/10": bool(summary["compiled_held"]["mean"] >= 0.90
     and summary["t_compiled_s"]["mean"] < summary["t_trained_s"]["mean"] / 10),
 "2_prior<0.50": bool(summary["prior_held"]["mean"] < 0.50),
 "3_train10>prior+0.20": bool(summary["trained10_held"]["mean"]
     >= summary["prior_held"]["mean"] + 0.20),
 "4_feedback_coste": bool(summary["feedback_held"]["mean"] < 0.90
     or summary["feedback_queries"]["mean"] >= 50),
 "5_controles<0.50": bool(summary["constant_held"]["mean"] < 0.50
     and summary["altered_held"]["mean"] < 0.50
     and summary["shuffled_labels_held"]["mean"] < 0.50),
 "secundaria_compile_life>=0.90": bool(summary["compiled_life"]["mean"] >= 0.90),
}
print(json.dumps({"summary": summary, "gate": gate}, indent=1))
with open("results.json", "w") as f:
    json.dump({"per_seed": results, "summary": summary, "gate": gate}, f, indent=1)

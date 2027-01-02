#!/usr/bin/env python3
"""WSRL miniature: interpret rollouts + direct closed-form weight edit
vs gradient RL (REINFORCE) at double the episodes, 40 envs, sealed starts.
Structured editor (no LLM), declared in PLAN.md. Gate declared before
measuring; MCP validate_plan 17/17 in mcp_validate.json."""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DT, H, KP, KD = 0.1, 40, 2.0, 1.4
W0 = np.array([[-KP, 0, -KD, 0, 0], [0, -KP, 0, -KD, 0]], float)

def make_env(i):
    rng = np.random.default_rng(1000 + i)
    sign = -1.0 if rng.random() < 0.5 else 1.0
    return dict(g=sign * rng.uniform(0.5, 2.0), c=rng.uniform(0.0, 0.3),
                drift=rng.uniform(-0.3, 0.3, 2))

def rollout(env, W, starts, rng=None, sigma=0.0, collect=False):
    """starts: (N,4) [px,py,vx,vy]. Returns mean return, transitions."""
    s = starts.copy(); total = 0.0; trans = []
    for _ in range(H):
        x = np.hstack([s, np.ones((len(s), 1))])
        a = np.clip(x @ W.T, -3, 3)
        if sigma and rng is not None:
            a = np.clip(a + sigma * rng.standard_normal(a.shape), -3, 3)
        total += (-np.linalg.norm(s[:, :2], axis=1) - 0.01 * np.abs(a).sum(1)).mean()
        v_new = s[:, 2:] + DT * (env["g"] * a - env["c"] * s[:, 2:] + env["drift"])
        p_new = s[:, :2] + DT * v_new
        p_new = np.clip(p_new, -8, 8); v_new = np.clip(v_new, -8, 8)
        if collect:
            trans.append((s.copy(), a.copy(), np.hstack([p_new, v_new])))
        s = np.hstack([p_new, v_new])
    return total / H, trans

def editor(trans, shuffle=False, seed=0):
    """Interpret rollouts: regress dv/dt = g*a - c*v + drift, then write
    W = desired law / g (bias cancels drift) in one direct edit."""
    rows, ys = [], []
    for s, a, s2 in trans:
        for d in range(2):
            row = np.zeros((len(s), 4))
            row[:, 0] = a[:, d]; row[:, 1] = -s[:, 2 + d]; row[:, 2 + d] = 1.0
            rows.append(row); ys.append((s2[:, 2 + d] - s[:, 2 + d]) / DT)
    X = np.vstack(rows); y = np.concatenate(ys)
    if shuffle:
        y = np.random.default_rng(seed).permutation(y)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    r2 = 1 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
    if r2 < 0.5:  # abstain: rollouts do not explain, do not edit
        return W0.copy(), float(coef[0])
    g, drift = coef[0], coef[2:]
    if abs(g) < 0.1:
        g = 0.1 * np.sign(g if g else 1)
    W = W0 / g
    W[:, 4] = -drift / g
    return W, float(g)

def gradient(env, episodes, seed):
    """REINFORCE with baseline, stochastic linear policy, per-episode update."""
    rng = np.random.default_rng(seed)
    W = W0.copy(); sigma, lr, base = 0.6, 0.03, None
    for ep in range(episodes):
        start = rng.uniform(-2, 2, (1, 4)); start[0, 2:] *= 0.5
        s = start.copy(); grad = np.zeros_like(W); ret = 0.0
        for _ in range(H):
            x = np.hstack([s, np.ones((1, 1))])[0]
            mu = np.clip(W @ x, -3, 3)
            a = np.clip(mu + sigma * rng.standard_normal(2), -3, 3)
            ret += -np.linalg.norm(s[0, :2]) - 0.01 * np.abs(a).sum()
            grad += np.outer((a - mu) / sigma**2, x) / H
            v = np.clip(s[0, 2:] + DT * (env["g"] * a - env["c"] * s[0, 2:] + env["drift"]), -8, 8)
            p = np.clip(s[0, :2] + DT * v, -8, 8)
            s = np.hstack([p, v])[None]
        ret /= H
        base = ret if base is None else 0.8 * base + 0.2 * ret
        W = np.clip(W + lr * (ret - base) * grad, -6, 6)
    return W

def main():
    arms = ["editor16", "grad32", "grad16", "revuelto", "placebo", "constante", "oraculo", "inicial"]
    per_env = []
    for i in range(40):
        env = make_env(i)
        rng = np.random.default_rng(5000 + i)
        starts16 = rng.uniform(-2, 2, (16, 4)); starts16[:, 2:] *= 0.5
        _, trans = rollout(env, W0, starts16, collect=True)
        W_ed, g_hat = editor(trans)
        W_rev, _ = editor(trans, shuffle=True, seed=i)
        rngp = np.random.default_rng(9000 + i)
        delta = W_ed - W0
        rand = rngp.standard_normal(W0.shape)
        W_pl = W0 + rand / np.linalg.norm(rand) * np.linalg.norm(delta)
        W_or = W0 / env["g"]; W_or[:, 4] = -env["drift"] / env["g"]
        Ws = dict(editor16=W_ed, grad32=gradient(env, 32, 7000 + i),
                  grad16=gradient(env, 16, 7000 + i), revuelto=W_rev,
                  placebo=W_pl, constante=W0.copy(), oraculo=W_or, inicial=W0.copy())
        sealed = np.random.default_rng(20000 + i).uniform(-2, 2, (200, 4))
        sealed[:, 2:] *= 0.5
        row = {a: round(float(rollout(env, Ws[a], sealed)[0]), 4) for a in arms}
        row.update(env=i, g=round(float(env["g"]), 3), g_hat=round(g_hat, 3))
        per_env.append(row)
    mean = {a: round(float(np.mean([r[a] for r in per_env])), 4) for a in arms}
    wins = sum(r["editor16"] > r["grad32"] for r in per_env)
    gate = {
        "editor_beats_grad32_envs": wins, "gate_envs_ge_24": wins >= 24,
        "editor_mean_ge_2x_inicial": mean["editor16"] >= mean["inicial"] / 2,
        "editor_mean_ge_grad32": mean["editor16"] >= mean["grad32"],
        "controls_no_mejoran_5pct": all(
            mean[a] <= mean["inicial"] + 0.05 * abs(mean["inicial"])
            for a in ["revuelto", "placebo", "constante"]),
    }
    gate["POSITIVE"] = all(v for k, v in gate.items() if k != "editor_beats_grad32_envs")
    out = dict(mean_sealed_return=mean, per_env=per_env, gate=gate,
               bytes=dict(pesos_editados_int8=10, estructura_dada=48),
               nota="editor estructurado sin LLM; ley de control y estimador dados; g/deriva descubiertos en rollouts")
    json.dump(out, open(os.path.join(HERE, "results2.json"), "w"), indent=2, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in ["mean_sealed_return", "gate", "bytes"]}, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()

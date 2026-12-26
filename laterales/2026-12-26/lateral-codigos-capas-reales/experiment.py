"""Codigos elaborados por capas en Qwen2.5-0.5B. Puerta en PLAN.md, declarada antes."""
import json, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

MODEL = "/home/hatch/workspace/weights-improvement/models/Qwen2.5-0.5B"
GROUPS = [
    ["big", "large", "huge"], ["small", "tiny", "little"],
    ["fast", "quick", "rapid"], ["happy", "glad", "joyful"],
    ["sad", "unhappy", "gloomy"], ["smart", "clever", "intelligent"],
    ["strong", "powerful", "mighty"], ["beautiful", "pretty", "lovely"],
    ["difficult", "hard", "tough"], ["easy", "simple", "effortless"],
    ["rich", "wealthy", "affluent"], ["bright", "shining", "radiant"],
]
PREFIXES = [
    "He described it as", "It seemed", "The situation became",
    "Everyone agreed it was", "She called the experience",
    "The report described the outcome as",
]
WORDS = [w for g in GROUPS for w in g]
GROUP_OF = {w: i for i, g in enumerate(GROUPS) for w in g}
torch.set_num_threads(4)


def representations(model, tok):
    """[n_layers+1, n_words, n_prefixes, hidden] at last target token."""
    seqs, pos = [], []
    for w in WORDS:
        for p in PREFIXES:
            ids = tok(f"{p} {w}", add_special_tokens=False)["input_ids"]
            seqs.append(ids); pos.append(len(ids) - 1)
    maxlen = max(len(s) for s in seqs)
    pad = tok.pad_token_id or tok.eos_token_id
    reps = None
    with torch.no_grad():
        for i in range(0, len(seqs), 36):
            batch = seqs[i:i + 36]
            L = max(len(s) for s in batch)
            input_ids = torch.full((len(batch), L), pad, dtype=torch.long)
            attn = torch.zeros((len(batch), L), dtype=torch.long)
            for j, s in enumerate(batch):
                input_ids[j, :len(s)] = torch.tensor(s); attn[j, :len(s)] = 1
            out = model(input_ids=input_ids, attention_mask=attn,
                        output_hidden_states=True)
            hs = torch.stack(out.hidden_states)  # layers, batch, seq, hidden
            for j in range(len(batch)):
                r = hs[:, j, pos[i + j], :].float().numpy()
                if reps is None:
                    reps = np.zeros((hs.shape[0], len(seqs), hs.shape[3]), dtype=np.float64)
                reps[:, i + j, :] = r
    return reps.reshape(reps.shape[0], len(WORDS), len(PREFIXES), -1)


def accuracy(reps, center=True, labels=None):
    """12-way alias-neighbor accuracy per layer. reps [L, W, P, H]."""
    labels = labels if labels is not None else [GROUP_OF[w] for w in WORDS]
    L, W, P, H = reps.shape
    acc = []
    for layer in range(L):
        r = reps[layer].copy()
        if center:
            r = r - r.mean(axis=0, keepdims=True)  # mean over words per prefix
        r = r / (np.linalg.norm(r, axis=2, keepdims=True) + 1e-12)
        correct = total = 0
        for wi, w in enumerate(WORDS):
            for p in range(P):
                q = r[wi, p]
                for pp in range(P):
                    if pp == p:
                        continue
                    cand_idx, cand_lab = [], []
                    for g in range(len(GROUPS)):
                        members = [WORDS.index(x) for x in GROUPS[g]]
                        if g == GROUP_OF[w]:
                            pool = [m for m in members if m != wi]
                        else:
                            pool = members
                        cand_idx.append(pool[pp % len(pool)])
                        cand_lab.append(labels[cand_idx[-1]])
                    sims = [float(q @ r[c, pp]) for c in cand_idx]
                    pred = cand_lab[int(np.argmax(sims))]
                    correct += int(pred == labels[wi]); total += 1
        acc.append(correct / total)
    return acc


def sim_gap(reps):
    """mean cos alias - non-alias, different prefixes, centered, per layer."""
    L, W, P, H = reps.shape
    gaps = []
    for layer in range(L):
        r = reps[layer] - reps[layer].mean(axis=0, keepdims=True)
        r = r / (np.linalg.norm(r, axis=2, keepdims=True) + 1e-12)
        a, n = [], []
        for i in range(W):
            for j in range(W):
                if i == j:
                    continue
                for p in range(P):
                    for pp in range(P):
                        if p == pp:
                            continue
                        s = float(r[i, p] @ r[j, pp])
                        (a if GROUP_OF[WORDS[i]] == GROUP_OF[WORDS[j]] else n).append(s)
        gaps.append(float(np.mean(a) - np.mean(n)))
    return gaps


def main():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    sub = {w: len(tok(f" {w}", add_special_tokens=False)["input_ids"]) for w in WORDS}
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    model.eval()
    reps = representations(model, tok)
    del model
    rng = np.random.default_rng(0)
    base_labels = np.array([GROUP_OF[w] for w in WORDS])
    shuffled_labels = [int(x) for x in base_labels[rng.permutation(len(WORDS))]]

    res = {
        "subtokens_per_word": sub,
        "real_centered": accuracy(reps, center=True),
        "real_raw": accuracy(reps, center=False),
        "real_centered_repeat_embedding": accuracy(reps[:1], center=True),
        "shuffled_centered": accuracy(reps, center=True, labels=shuffled_labels),
        "sim_gap_centered": sim_gap(reps),
    }
    # forma sin contenido: misma arquitectura, pesos aleatorios semilla 0
    torch.manual_seed(0)
    cfg = AutoConfig.from_pretrained(MODEL)
    rand = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    rand.eval()
    reps_r = representations(rand, tok)
    del rand
    res["random_centered"] = accuracy(reps_r, center=True)
    res["random_raw"] = accuracy(reps_r, center=False)

    def high(a): return float(np.mean(a[20:25]))
    res["summary"] = {
        "embedding": res["real_centered"][0],
        "high_20_24": high(res["real_centered"]),
        "growth_points": 100 * (high(res["real_centered"]) - res["real_centered"][0]),
        "random_high": high(res["random_centered"]),
        "real_minus_random_points": 100 * (high(res["real_centered"]) - high(res["random_centered"])),
        "constant": 1 / 12,
        "shuffled_high": high(res["shuffled_centered"]),
        "pieza_apagada_exact": bool(res["real_centered_repeat_embedding"][0] == res["real_centered"][0]),
        "sim_gap_embedding": res["sim_gap_centered"][0],
        "sim_gap_high": float(np.mean(res["sim_gap_centered"][20:25])),
        "nominal_assignment_bytes": len(WORDS),
        "cpu_seconds": time.time() - t0,
    }
    s = res["summary"]
    clauses = [
        s["high_20_24"] >= 0.90,
        s["growth_points"] >= 20,
        s["real_minus_random_points"] >= 30,
        s["constant"] <= 0.10 and s["shuffled_high"] <= 0.15,
        s["pieza_apagada_exact"],
        s["nominal_assignment_bytes"] <= 4096,
    ]
    res["gate_clauses"] = clauses
    if all(clauses):
        verdict = "POSITIVO"
    elif clauses[3] and clauses[4] and ((s["high_20_24"] >= 0.90 and s["growth_points"] < 20)
                                        or (s["growth_points"] >= 20 and 0.70 <= s["high_20_24"] < 0.90)):
        verdict = "PARCIAL"
    else:
        verdict = "NEGATIVO"
    res["verdict"] = verdict
    json.dump(res, open("/home/hatch/workspace/weights-improvement/lateral-codigos-capas-reales/results.json", "w"), indent=1)
    print(json.dumps(s, indent=1))
    print("clauses", clauses, "verdict", verdict)
    print("real_centered", [round(100 * x, 1) for x in res["real_centered"]])
    print("real_raw", [round(100 * x, 1) for x in res["real_raw"]])
    print("random_centered", [round(100 * x, 1) for x in res["random_centered"]])
    print("sim_gap", [round(x, 3) for x in res["sim_gap_centered"]])


if __name__ == "__main__":
    main()

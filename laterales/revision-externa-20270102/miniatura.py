#!/usr/bin/env python3
"""Unwritten-rule experiment (external review 2027-01-02).

World (designer-given, declared): 36 unknown symbols, hidden values in
Z9 (4 aliases per value), an unspecified operation chosen per seed from
a family the organism is NOT told, 5% label noise, 70% of pairs lived,
30% reserved combinations never lived. The organism receives only
episodes (x, y, class). It must discover equivalences, elaborate its
own symbols (codes) and infer the pair law. Nobody writes the rule.

Arms: complete (codes + code-pair table), concrete table (memory
without learning), structure given (true codes, ceiling), shuffled
(labels permuted), no-symbol (row analogy, forms no codes), constant.
"""
import itertools, json, random
from collections import Counter, defaultdict

N_SYM, N_VAL, NOISE, TRAIN_FRAC = 36, 9, 0.05, 0.70
OPS = [lambda a, b: (a + b) % 9, lambda a, b: (a - b) % 9,
       lambda a, b: (a + 2 * b) % 9, lambda a, b: (2 * a + b) % 9,
       lambda a, b: (a * b) % 9]

def make_world(seed):
    rng = random.Random(seed)
    values = [i // 4 for i in range(N_SYM)]
    rng.shuffle(values)
    op = OPS[seed % len(OPS)]
    pairs = [(x, y) for x in range(N_SYM) for y in range(N_SYM)]
    rng.shuffle(pairs)
    cut = int(len(pairs) * TRAIN_FRAC)
    train, sealed = pairs[:cut], pairs[cut:]
    episodes = []
    for x, y in train:
        c = op(values[x], values[y])
        if rng.random() < NOISE:
            c = rng.randrange(N_VAL)
        episodes.append((x, y, c))
    truth = {(x, y): op(values[x], values[y]) for x, y in sealed}
    return values, episodes, sealed, truth

def discover_codes(episodes):
    """Group symbols interchangeable in lived context (given bias)."""
    rows = defaultdict(dict)   # x -> {y: class}
    cols = defaultdict(dict)   # y -> {x: class}
    for x, y, c in episodes:
        rows[x][y] = c
        cols[y][x] = c
    parent = list(range(N_SYM))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb: parent[rb] = ra
    def agree(d1, d2):
        common = set(d1) & set(d2)
        if len(common) < 8: return 0.0
        return sum(d1[k] == d2[k] for k in common) / len(common)
    for a, b in itertools.combinations(range(N_SYM), 2):
        if agree(rows[a], rows[b]) >= 0.85 and agree(cols[a], cols[b]) >= 0.85:
            union(a, b)
    groups = defaultdict(list)
    for s in range(N_SYM):
        groups[find(s)].append(s)
    code = {}
    for i, members in enumerate(sorted(groups.values(), key=min)):
        for s in members: code[s] = i
    return code, len(groups)

def learn_pair_table(episodes, code):
    votes = defaultdict(Counter)
    for x, y, c in episodes:
        votes[(code[x], code[y])][c] += 1
    return {k: v.most_common(1)[0][0] for k, v in votes.items()}

def run_seed(seed):
    values, episodes, sealed, truth = make_world(seed)
    rng = random.Random(10_000 + seed)
    const = Counter(c for _, _, c in episodes).most_common(1)[0][0]

    def score(pred):
        return sum(pred(x, y) == truth[(x, y)] for x, y in sealed) / len(sealed)

    # complete organism
    code, n_codes = discover_codes(episodes)
    table = learn_pair_table(episodes, code)
    complete = score(lambda x, y: table.get((code[x], code[y]), -1))
    # concrete table: memory without learning (sealed pairs never lived)
    lived = {(x, y): c for x, y, c in episodes}
    concrete = score(lambda x, y: lived.get((x, y), -1))  # abstains unseen
    # structure given: true codes (ceiling)
    true_code = {s: values[s] for s in range(N_SYM)}
    ttable = learn_pair_table(episodes, true_code)
    given = score(lambda x, y: ttable.get((values[x], values[y]), -1))
    # shuffled labels
    labels = [c for _, _, c in episodes]; rng.shuffle(labels)
    shuf_eps = [(x, y, labels[i]) for i, (x, y, _) in enumerate(episodes)]
    scode, _ = discover_codes(shuf_eps)
    stable = learn_pair_table(shuf_eps, scode)
    shuffled = score(lambda x, y: stable.get((scode[x], scode[y]), -1))
    # no-symbol: row analogy, forms no codes
    rows = defaultdict(dict)
    for x, y, c in episodes: rows[x][y] = c
    def analogy(x, y):
        best, best_agree = None, -1
        for a in range(N_SYM):
            if a == x or y not in rows[a]: continue
            common = set(rows[x]) & set(rows[a])
            if len(common) < 8: continue
            ag = sum(rows[x][k] == rows[a][k] for k in common) / len(common)
            if ag > best_agree: best, best_agree = a, ag
        return rows[best][y] if best is not None else const
    nosymbol = score(analogy)
    # bytes: code assignment (36 nibbles) + code-pair table (1 B/entry)
    org_bytes = (N_SYM + 1) // 2 + len(table)
    concrete_bytes = len(episodes) * 3  # x, y, class per lived pair
    return {"seed": seed, "op_index": seed % len(OPS), "codes_found": n_codes,
            "true_codes": N_VAL, "sealed_pairs": len(sealed),
            "complete": round(complete, 4), "concrete": round(concrete, 4),
            "structure_given": round(given, 4), "shuffled": round(shuffled, 4),
            "no_symbol": round(nosymbol, 4),
            "constant": round(score(lambda x, y: const), 4),
            "organism_bytes": org_bytes, "concrete_bytes": concrete_bytes,
            "byte_ratio": round(org_bytes / concrete_bytes, 4)}

def main():
    seeds = [run_seed(s) for s in range(5)]
    gate = {
        "sealed_ge_90_every_seed": all(s["complete"] >= 0.90 for s in seeds),
        "controls_le_20": all(max(s["concrete"], s["shuffled"]) <= 0.20 for s in seeds),
        "beats_constant_60pp": all(s["complete"] - s["constant"] >= 0.60 for s in seeds),
        "intelligence_per_byte_5x": all(((s["complete"]-s["shuffled"])/s["organism_bytes"]) >= 5*((s["no_symbol"]-s["shuffled"])/s["concrete_bytes"]) for s in seeds),
        "bytes_lt_25pct": all(s["byte_ratio"] < 0.25 for s in seeds),
    }
    out = {"experiment": "unwritten rule (external review 2027-01-02)",
           "world": {"symbols": N_SYM, "hidden_values": N_VAL, "noise": NOISE,
                     "train_frac": TRAIN_FRAC, "seeds": 5},
           "seeds": seeds, "gate": gate, "positive": all(gate.values())}
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    for s in seeds: print(s)
    print("gate", gate, "positive", out["positive"])

if __name__ == "__main__":
    main()

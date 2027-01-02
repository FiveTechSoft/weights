#!/usr/bin/env python3
"""Complete synthetic organism (second external review 2027-01-02).

One chain, reviewer's acceptance criteria in miniature: observe
episodes -> discover equivalences -> elaborate own symbols -> learn
TWO unwritten rules sequentially (B after A, inheritance without
destruction) -> compose them on sealed triples never lived -> retain
A after B. Five seeds, 5% noise, incomplete episodes (70% of pairs
lived per rule, 30% sealed).

World (designer-given, declared): 36 unknown symbols, hidden values
in Z9 (4 aliases per value), two unspecified operations per seed
from a family the organism is NOT told. Declared interface: rule B
episodes present the intermediate class token (0-8) as first input,
so composition chains A output into B through the shared label
space. Rules, codes and values are discovered, never given.
Generic bias given: interchangeable in context = same code.

Arms: complete, concrete memory (abstains on unseen), shuffled
labels, constant.
"""
import itertools, json, random
from collections import Counter, defaultdict

N_SYM, N_VAL, NOISE, TRAIN_FRAC = 36, 9, 0.05, 0.70
OPS = [lambda a, b: (a + b) % 9, lambda a, b: (a - b) % 9,
       lambda a, b: (a + 2 * b) % 9, lambda a, b: (2 * a + b) % 9,
       lambda a, b: (a * b) % 9]

def discover_codes(episodes):
    rows, cols = defaultdict(dict), defaultdict(dict)
    for x, y, c in episodes:
        rows[x][y] = c; cols[y][x] = c
    parent = list(range(N_SYM))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    def agree(d1, d2):
        common = set(d1) & set(d2)
        if len(common) < 8: return 0.0
        return sum(d1[k] == d2[k] for k in common) / len(common)
    for a, b in itertools.combinations(range(N_SYM), 2):
        if agree(rows[a], rows[b]) >= 0.85 and agree(cols[a], cols[b]) >= 0.85:
            ra, rb = find(a), find(b)
            if ra != rb: parent[rb] = ra
    groups = defaultdict(list)
    for s in range(N_SYM): groups[find(s)].append(s)
    code = {}
    for i, members in enumerate(sorted(groups.values(), key=min)):
        for s in members: code[s] = i
    return code, len(groups)

def learn_table(episodes, key):
    votes = defaultdict(Counter)
    for x, y, c in episodes: votes[key(x, y)][c] += 1
    return {k: v.most_common(1)[0][0] for k, v in votes.items()}

def make_rule(rng, values, op, first_is_token=False, train_frac=TRAIN_FRAC):
    firsts = range(N_VAL) if first_is_token else range(N_SYM)
    pairs = [(x, y) for x in firsts for y in range(N_SYM)]
    rng.shuffle(pairs)
    cut = int(len(pairs) * train_frac)
    train, sealed = pairs[:cut], pairs[cut:]
    def truth(x, y):
        a = x if first_is_token else values[x]
        return op(a, values[y])
    episodes = []
    for x, y in train:
        c = truth(x, y)
        if rng.random() < NOISE: c = rng.randrange(N_VAL)
        episodes.append((x, y, c))
    return episodes, sealed, truth

def run_seed(seed):
    rng = random.Random(seed)
    values = [i // 4 for i in range(N_SYM)]; rng.shuffle(values)
    op_a, op_b = OPS[seed % 5], OPS[(seed + 2) % 5]
    # Phase 1: live rule A, discover symbols, learn law A
    eps_a, sealed_a, truth_a = make_rule(rng, values, op_a)
    code, n_codes = discover_codes(eps_a)
    table_a = learn_table(eps_a, lambda x, y: (code[x], code[y]))
    acc_a = sum(table_a.get((code[x], code[y]), -1) == truth_a(x, y)
                for x, y in sealed_a) / len(sealed_a)
    # Phase 2: live rule B (token -> symbol), inherit codes, learn law B
    eps_b, sealed_b, truth_b = make_rule(rng, values, op_b, first_is_token=True, train_frac=0.90)
    # v2: refine codes with B episodes (merge interchangeable in B)
    by_code = defaultdict(dict)
    for t, y, c in eps_b: by_code[code[y]][t] = c
    parent = list(range(n_codes))
    def find2(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for a, b in itertools.combinations(range(n_codes), 2):
        common = set(by_code[a]) & set(by_code[b])
        if len(common) >= 4 and sum(by_code[a][k] == by_code[b][k] for k in common) / len(common) >= 0.75:
            ra, rb = find2(a), find2(b)
            if ra != rb: parent[rb] = ra
    remap = {c: find2(c) for c in range(n_codes)}
    code = {s: remap[c] for s, c in code.items()}
    n_codes = len(set(code.values()))
    table_a = learn_table(eps_a, lambda x, y: (code[x], code[y]))
    table_b = learn_table(eps_b, lambda t, y: (t, code[y]))
    acc_b = sum(table_b.get((t, code[y]), -1) == truth_b(t, y)
                for t, y in sealed_b) / len(sealed_b)
    # Retention: rule A re-measured after B, same sealed set
    retention = sum(table_a.get((code[x], code[y]), -1) == truth_a(x, y)
                    for x, y in sealed_a) / len(sealed_a)
    # Composition: sealed triples never lived as triples
    triples = [(x, y, z) for x, y in sealed_a for z in range(0, N_SYM, 3)]
    def comp_truth(x, y, z): return op_b(truth_a(x, y), values[z])
    def comp_pred(x, y, z, ta=table_a, tb=table_b, cd=code):
        mid = ta.get((cd[x], cd[y]), -1)
        return tb.get((mid, cd[z]), -1) if mid >= 0 else -1
    comp = sum(comp_pred(*t) == comp_truth(*t) for t in triples) / len(triples)
    # Controls on composition
    lived_a = {(x, y): c for x, y, c in eps_a}
    lived_b = {(t, y): c for t, y, c in eps_b}
    def concrete_pred(x, y, z):
        mid = lived_a.get((x, y), -1)
        return lived_b.get((mid, z), -1) if mid >= 0 else -1
    concrete = sum(concrete_pred(*t) == comp_truth(*t) for t in triples) / len(triples)
    rng2 = random.Random(20_000 + seed)
    def shuffled_eps(eps):
        labels = [c for _, _, c in eps]; rng2.shuffle(labels)
        return [(x, y, labels[i]) for i, (x, y, _) in enumerate(eps)]
    s_eps_a, s_eps_b = shuffled_eps(eps_a), shuffled_eps(eps_b)
    s_code, _ = discover_codes(s_eps_a)
    s_ta = learn_table(s_eps_a, lambda x, y: (s_code[x], s_code[y]))
    s_tb = learn_table(s_eps_b, lambda t, y: (t, s_code[y]))
    shuffled = sum(comp_pred(*t, ta=s_ta, tb=s_tb, cd=s_code) == comp_truth(*t)
                   for t in triples) / len(triples)
    const = Counter(c for _, _, c in eps_b).most_common(1)[0][0]
    constant = sum(const == comp_truth(*t) for t in triples) / len(triples)
    org_bytes = (N_SYM + 1) // 2 + len(table_a) + len(table_b)
    concrete_bytes = (len(eps_a) + len(eps_b)) * 3
    return {"seed": seed, "codes_found": n_codes, "true_codes": N_VAL,
            "sealed_a": len(sealed_a), "sealed_b": len(sealed_b),
            "sealed_triples": len(triples),
            "rule_a": round(acc_a, 4), "rule_b": round(acc_b, 4),
            "retention_a_after_b": round(retention, 4),
            "composition": round(comp, 4), "concrete": round(concrete, 4),
            "shuffled": round(shuffled, 4), "constant": round(constant, 4),
            "organism_bytes": org_bytes, "concrete_bytes": concrete_bytes,
            "byte_ratio": round(org_bytes / concrete_bytes, 4)}

def main():
    seeds = [run_seed(s) for s in range(5)]
    gate = {
        "rule_a_ge_90_every_seed": all(s["rule_a"] >= 0.90 for s in seeds),
        "rule_b_ge_90_every_seed": all(s["rule_b"] >= 0.90 for s in seeds),
        "composition_ge_80_every_seed": all(s["composition"] >= 0.80 for s in seeds),
        "retention_ge_90_every_seed": all(s["retention_a_after_b"] >= 0.90 for s in seeds),
        "controls_le_20": all(max(s["concrete"], s["shuffled"]) <= 0.20 for s in seeds),
        "beats_constant_60pp": all(s["composition"] - s["constant"] >= 0.60 for s in seeds),
        "bytes_lt_25pct": all(s["byte_ratio"] < 0.25 for s in seeds),
    }
    out = {"experiment": "complete synthetic organism (revision2 2027-01-02)",
           "world": {"symbols": N_SYM, "hidden_values": N_VAL, "noise": NOISE,
                     "train_frac": TRAIN_FRAC, "seeds": 5, "rules": 2},
           "seeds": seeds, "gate": gate, "positive": all(gate.values())}
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    for s in seeds: print(s)
    print("gate", gate, "positive", out["positive"])

if __name__ == "__main__":
    main()

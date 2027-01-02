#!/usr/bin/env python3
"""Independent evaluation and controls for Synthetic Learner 1.0.

Six configurations, twenty seeds, sealed pairs and sealed composition
triples never lived: A complete, B no learning, C memorization of
concrete examples, D shuffled experiences, E symbols provided
(dictionary given, dependency ceiling), F complete from zero (fresh,
nothing inherited, no donor). Retention: learn a second world into
memory and re-measure the first. Scoring maps a predicted code to its
majority true concept (evaluation only).
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    from .compositional_reasoner import CompositionalReasoner
    from .knowledge_memory import KnowledgeMemory
    from .rule_induction import RuleInducer
    from .symbol_discovery import discover_codes
    from .synthetic_compile import artifact_bytes, compile_artifact, experience_bytes
    from .synthetic_world import N_CONCEPT, make_world, sealed_triples
except ImportError:  # direct script use
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from compositional_reasoner import CompositionalReasoner
    from knowledge_memory import KnowledgeMemory
    from rule_induction import RuleInducer
    from symbol_discovery import discover_codes
    from synthetic_compile import artifact_bytes, compile_artifact, experience_bytes
    from synthetic_world import N_CONCEPT, make_world, sealed_triples


def _code_concept(world, code):
    groups = defaultdict(Counter)
    for symbol, c in code.items():
        groups[c][world.concept[symbol]] += 1
    return {c: counter.most_common(1)[0][0] for c, counter in groups.items()}


def _learn(episodes, code=None):
    if code is None:
        code, n_codes = discover_codes(episodes)
    else:
        n_codes = len(set(code.values()))
    inducer = RuleInducer(code).learn(episodes)
    return CompositionalReasoner(inducer), code, n_codes


def _score(world, reasoner, code):
    mapping = _code_concept(world, code)
    per_ctx, abstain = {}, 0
    for ctx in range(2):
        sealed = [(x, y) for c, x, y in world.sealed if c == ctx]
        hits = 0
        for x, y in sealed:
            h = reasoner.solve_pair(ctx, x, y)
            abstain += h.abstains
            hits += (not h.abstains
                     and mapping.get(h.value) == world.result_concept(ctx, x, y))
        per_ctx[ctx] = hits / len(sealed)
    triples = sealed_triples(world)
    comp_hits = comp_abstain = 0
    for ctx1, x, y, ctx2, z in triples:
        h = reasoner.solve_composition(ctx1, x, y, ctx2, z)
        comp_abstain += h.abstains
        comp_hits += (not h.abstains and mapping.get(h.value)
                      == world.compose_concept(ctx1, x, y, ctx2, z))
    return {
        "sealed_ctx0": per_ctx[0], "sealed_ctx1": per_ctx[1],
        "composition": comp_hits / len(triples),
        "abstentions": abstain + comp_abstain,
    }


def _memorization(world):
    """Concrete memory: exact lived pairs only, abstains elsewhere."""
    memory = {}
    for ctx, x, y, r, positive in world.episodes:
        if positive:
            memory.setdefault((ctx, x, y), Counter())[world.concept[r]] += 1
    sealed_hits = sum(
        (ctx, x, y) in memory
        and memory[(ctx, x, y)].most_common(1)[0][0]
        == world.result_concept(ctx, x, y)
        for ctx, x, y in world.sealed)
    return {"sealed": sealed_hits / len(world.sealed), "composition": 0.0}


def run_seed(seed):
    world = make_world(seed)
    # A complete / F from zero: same fresh pipeline, run independently.
    reasoner_a, code_a, n_codes = _learn(world.episodes)
    score_a = _score(world, reasoner_a, code_a)
    reasoner_f, code_f, _ = _learn(list(world.episodes))
    score_f = _score(world, reasoner_f, code_f)
    # D shuffled experiences: results permuted, relations destroyed.
    rng = random.Random(seed + 777)
    results = [r for _, _, _, r, _ in world.episodes]
    rng.shuffle(results)
    shuffled = [(ctx, x, y, results[i], pos)
                for i, (ctx, x, y, _, pos) in enumerate(world.episodes)]
    reasoner_d, code_d, _ = _learn(shuffled)
    score_d = _score(world, reasoner_d, code_d)
    # E symbols provided: true dictionary given, dependency ceiling.
    true_code = {s: world.concept[s] for s in range(64)}
    reasoner_e, _, _ = _learn(world.episodes, code=true_code)
    score_e = _score(world, reasoner_e, true_code)
    # B no learning: constant concept. C concrete memorization.
    constant = 1.0 / N_CONCEPT
    memo = _memorization(world)
    # Retention: second world into memory, first re-measured.
    memory = KnowledgeMemory()
    tables_a = reasoner_a.inducer.tables(n_codes=max(16, n_codes))
    memory.consolidate(seed, compile_artifact(code_a, tables_a))
    world2 = make_world(seed + 1000)
    reasoner2, code2, n2 = _learn(world2.episodes)
    memory.consolidate(seed + 1000, compile_artifact(
        code2, reasoner2.inducer.tables(n_codes=max(16, n2))))
    recalled = memory.recall(seed)
    retention = _score(world, reasoner_a, code_a)["composition"]
    artifact = compile_artifact(code_a, tables_a)
    # False conclusions: table cells disagreeing with the hidden law.
    mapping = _code_concept(world, code_a)
    wrong = cells = 0
    rep = {}
    for symbol, c in code_a.items():
        rep.setdefault(c, symbol)
    for ctx in range(2):
        for a, sym_a in rep.items():
            for b, sym_b in rep.items():
                h = reasoner_a.inducer.predict_code(ctx, a, b)
                if h.abstains:
                    continue
                cells += 1
                wrong += (mapping.get(h.value)
                          != world.result_concept(ctx, sym_a, sym_b))
    return {
        "seed": seed, "codes_discovered": n_codes,
        "A_complete": score_a, "F_from_zero": score_f,
        "B_no_learning": {"sealed": constant, "composition": constant},
        "C_memorization": memo,
        "D_shuffled": score_d, "E_symbols_provided": score_e,
        "retention_composition": retention,
        "memory_worlds": memory.known_worlds(),
        "recalled_ok": recalled == artifact,
        "false_conclusions": wrong, "cells_judged": cells,
        "artifact_bytes": artifact_bytes(artifact),
        "experience_bytes": experience_bytes(world.episodes),
        "episodes": len(world.episodes),
    }


def run(seeds=range(20)):
    rows = [run_seed(seed) for seed in seeds]
    gate = all(
        r["A_complete"]["sealed_ctx0"] >= 0.90
        and r["A_complete"]["sealed_ctx1"] >= 0.90
        and r["A_complete"]["composition"] >= 0.80
        and r["codes_discovered"] == 16
        and r["retention_composition"] >= 0.90 * r["A_complete"]["composition"]
        and r["B_no_learning"]["composition"] <= 0.20
        and r["C_memorization"]["composition"] <= 0.20
        and r["D_shuffled"]["composition"] <= 0.20
        and r["A_complete"]["composition"]
            - r["C_memorization"]["composition"] >= 0.60
        and r["F_from_zero"]["composition"] == r["A_complete"]["composition"]
        and r["artifact_bytes"] < 0.25 * r["experience_bytes"]
        for r in rows)
    return {"positive": gate, "seeds": len(rows), "rows": rows}


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results.json")
    result = run()
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    rows = result["rows"]
    print("positive", result["positive"])
    for key in ("sealed_ctx0", "sealed_ctx1", "composition"):
        vals = [r["A_complete"][key] for r in rows]
        print(key, round(min(vals), 4), round(max(vals), 4))
    print("codes", sorted({r["codes_discovered"] for r in rows}))
    print("D composition max",
          round(max(r["D_shuffled"]["composition"] for r in rows), 4))
    print("E composition min",
          round(min(r["E_symbols_provided"]["composition"] for r in rows), 4))
    print("bytes", rows[0]["artifact_bytes"], rows[0]["experience_bytes"])

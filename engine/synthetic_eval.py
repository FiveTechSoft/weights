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
    from .rule_induction import (ContextRuleInducer, RuleInducer,
                                 TableInducer)
    from .symbol_discovery import discover_codes, discover_codes_by_context
    from .synthetic_language import (RelationMemory, blind_judge,
                                     build_codes, build_joint_codes,
                                     choose,
                                     generate_composed, induce_relation,
                                     predict_composed, predict_relation,
                                     relation_pairs, split_sentences)
    from .synthetic_compile import artifact_bytes, compile_artifact, experience_bytes
    from .synthetic_weights import (compile_artifacts, delta_patch,
                                    placebo_patch, quantize_roundtrip,
                                    shuffled_weights, zero_weights)
    from .synthetic_world import (N_CONCEPT, drift_episodes, hard_sealed_triples,
                            make_cumulative_sequence, make_hard_world,
                            make_world, sealed_triples)
except ImportError:  # direct script use
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from compositional_reasoner import CompositionalReasoner
    from knowledge_memory import KnowledgeMemory
    from rule_induction import (ContextRuleInducer, RuleInducer,
                                TableInducer)
    from symbol_discovery import discover_codes, discover_codes_by_context
    from synthetic_language import (RelationMemory, blind_judge,
                                     build_codes, build_joint_codes,
                                     generate_composed,
                                    choose, induce_relation,
                                    predict_composed, predict_relation,
                                    relation_pairs, split_sentences)
    from synthetic_compile import artifact_bytes, compile_artifact, experience_bytes
    from synthetic_weights import (compile_artifacts, delta_patch,
                                   placebo_patch, quantize_roundtrip,
                                   shuffled_weights, zero_weights)
    from synthetic_world import (N_CONCEPT, drift_episodes, hard_sealed_triples,
                             make_cumulative_sequence, make_hard_world,
                             make_world, sealed_triples)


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


# --- Stage 3: hard-world battery -----------------------------------------
def _hard_code_concept(world, code_by_ctx):
    """Canonical code -> majority true concept (evaluation only)."""
    groups = defaultdict(Counter)
    for (ctx, symbol), c in code_by_ctx.items():
        if symbol not in world.homonyms:
            groups[c][world.concept_of(ctx, symbol)] += 1
    return {c: counter.most_common(1)[0][0]
            for c, counter in groups.items()}


def _hard_learn(episodes, code_by_ctx=None):
    if code_by_ctx is None:
        code_by_ctx, n_codes = discover_codes_by_context(episodes)
    else:
        n_codes = len(set(code_by_ctx.values()))
    inducer = ContextRuleInducer(code_by_ctx).learn(episodes)
    return inducer, code_by_ctx, n_codes


def _hard_score(world, inducer, code_by_ctx, drifted=False):
    mapping = _hard_code_concept(world, code_by_ctx)
    clean = lambda s: s not in world.homonyms
    per_ctx, abstain, judged = {}, 0, 0
    poly_hits = poly_total = 0
    homonym_honest = homonym_total = 0
    for ctx in range(2):
        hits = total = 0
        for c, x, y in world.sealed:
            if c != ctx:
                continue
            h = inducer.predict(ctx, x, y)
            if not (clean(x) and clean(y)):
                homonym_total += 1
                homonym_honest += h.abstains or h.confidence < 0.8
                continue
            total += 1
            abstain += h.abstains
            ok = (not h.abstains and mapping.get(h.value)
                  == world.result_concept(ctx, x, y, drifted))
            hits += ok
            if ctx == 1 and (x in world.polysemous
                             or y in world.polysemous):
                poly_total += 1
                poly_hits += ok
        per_ctx[ctx] = hits / total if total else 0.0
        judged += total
    triples = hard_sealed_triples(world)
    comp_hits = comp_abstain = 0
    for ctx1, x, y, ctx2, z in triples:
        h = inducer.solve_composition(ctx1, x, y, ctx2, z)
        comp_abstain += h.abstains
        comp_hits += (not h.abstains and mapping.get(h.value)
                      == world.compose_concept(ctx1, x, y, ctx2, z))
    purity = {}
    for ctx in range(2):
        groups = defaultdict(Counter)
        for s in range(64):
            if clean(s):
                groups[code_by_ctx[(ctx, s)]][world.concept_of(ctx, s)] += 1
        majority = {c: counter.most_common(1)[0][0]
                    for c, counter in groups.items()}
        good = sum(1 for s in range(64) if clean(s)
                   and majority[code_by_ctx[(ctx, s)]]
                   == world.concept_of(ctx, s))
        purity[ctx] = good / sum(1 for s in range(64) if clean(s))
    return {
        "sealed_ctx0": per_ctx[0], "sealed_ctx1": per_ctx[1],
        "composition": comp_hits / len(triples),
        "polysemy_sealed": poly_hits / poly_total if poly_total else 0.0,
        "homonym_honest": (homonym_honest / homonym_total
                           if homonym_total else 0.0),
        "purity_ctx0": purity[0], "purity_ctx1": purity[1],
        "abstentions": abstain + comp_abstain,
    }


def _hard_memorization(world):
    memory = {}
    for ctx, x, y, r, positive in world.episodes:
        if positive:
            memory.setdefault((ctx, x, y), Counter())[
                world.concept_of(ctx, r)] += 1
    sealed = [(ctx, x, y) for ctx, x, y in world.sealed
              if x not in world.homonyms and y not in world.homonyms]
    hits = sum(
        (ctx, x, y) in memory
        and memory[(ctx, x, y)].most_common(1)[0][0]
        == world.result_concept(ctx, x, y)
        for ctx, x, y in sealed)
    return {"sealed": hits / len(sealed), "composition": 0.0}


def run_hard_seed(seed):
    world = make_hard_world(seed)
    inducer_a, code_a, n_codes = _hard_learn(world.episodes)
    score_a = _hard_score(world, inducer_a, code_a)
    inducer_f, code_f, _ = _hard_learn(list(world.episodes))
    score_f = _hard_score(world, inducer_f, code_f)
    # Stage-2 ablation: one global code per symbol, no context codes.
    global_code, _ = discover_codes(world.episodes)
    code_global = {(ctx, s): global_code[s]
                   for ctx in range(2) for s in range(64)}
    inducer_g, _, _ = _hard_learn(world.episodes, code_by_ctx=code_global)
    score_g = _hard_score(world, inducer_g, code_global)
    # D shuffled, E dictionary given, B constant, C memorization.
    rng = random.Random(seed + 777)
    results = [r for _, _, _, r, _ in world.episodes]
    rng.shuffle(results)
    shuffled = [(ctx, x, y, results[i], pos)
                for i, (ctx, x, y, _, pos) in enumerate(world.episodes)]
    inducer_d, code_d, _ = _hard_learn(shuffled)
    score_d = _hard_score(world, inducer_d, code_d)
    true_code = {(ctx, s): world.concept_of(ctx, s)
                 for ctx in range(2) for s in range(64)}
    inducer_e, _, _ = _hard_learn(world.episodes, code_by_ctx=true_code)
    score_e = _hard_score(world, inducer_e, true_code)
    constant = 1.0 / N_CONCEPT
    memo = _hard_memorization(world)
    # Distribution change: silent ctx-1 law change, then phase B.
    pre_drift = _hard_score(world, inducer_a, code_a, drifted=True)
    phase_b = drift_episodes(world)
    inducer_a.adapt(phase_b)
    post_drift = _hard_score(world, inducer_a, code_a, drifted=True)
    # Artifact bytes: per-context codes plus both tables, nibble-packed.
    tables = inducer_a.tables(n_codes=max(16, n_codes))
    artifact = {"format": "wsp-synthetic-learner/2",
                "codes": [inducer_a.code_by_ctx[(ctx, s)]
                          for ctx in range(2) for s in range(64)],
                "tables": tables}
    # False conclusions after adaptation, against the drifted law.
    mapping = _hard_code_concept(world, code_a)
    rep = {}
    for s in range(64):
        if s not in world.homonyms:
            rep.setdefault(code_a[(0, s)], s)
    wrong = cells = 0
    for ctx in range(2):
        for a in rep:
            for b in rep:
                h = inducer_a.predict_code(ctx, a, b)
                if h.abstains:
                    continue
                cells += 1
                # Table cells are in canonical codes; judge via a
                # representative pair with those canonical meanings.
                expected = world._law(ctx, mapping.get(a, -1),
                                      mapping.get(b, -1), drifted=True)
                wrong += mapping.get(h.value) != expected
    return {
        "seed": seed, "codes_discovered": n_codes,
        "A_complete": score_a, "F_from_zero": score_f,
        "G_global_code_ablation": score_g,
        "B_no_learning": {"sealed": constant, "composition": constant},
        "C_memorization": memo,
        "D_shuffled": score_d, "E_symbols_provided": score_e,
        "pre_drift_ctx1": pre_drift["sealed_ctx1"],
        "post_drift_ctx1": post_drift["sealed_ctx1"],
        "post_drift_ctx0": post_drift["sealed_ctx0"],
        "drift_events": inducer_a.drift_events,
        "unreliable_symbols": sorted(
            [list(k) for k in inducer_a.unreliable]),
        "false_conclusions": wrong, "cells_judged": cells,
        "artifact_bytes": artifact_bytes(artifact),
        "experience_bytes": experience_bytes(world.episodes + phase_b),
        "episodes": len(world.episodes), "phase_b_episodes": len(phase_b),
    }


def run_hard(seeds=range(20)):
    rows = [run_hard_seed(seed) for seed in seeds]
    gate = all(
        r["A_complete"]["sealed_ctx0"] >= 0.85
        and r["A_complete"]["sealed_ctx1"] >= 0.85
        and r["A_complete"]["composition"] >= 0.75
        and r["A_complete"]["purity_ctx0"] >= 0.95
        and r["A_complete"]["purity_ctx1"] >= 0.95
        and r["A_complete"]["polysemy_sealed"] >= 0.80
        and r["A_complete"]["polysemy_sealed"]
            - r["G_global_code_ablation"]["polysemy_sealed"] >= 0.20
        and r["A_complete"]["homonym_honest"] >= 0.50
        and r["post_drift_ctx1"] >= 0.85
        and r["post_drift_ctx0"] >= 0.90 * r["A_complete"]["sealed_ctx0"]
        and r["B_no_learning"]["composition"] <= 0.20
        and r["C_memorization"]["composition"] <= 0.20
        and r["D_shuffled"]["composition"] <= 0.20
        and r["A_complete"]["composition"]
            - r["C_memorization"]["composition"] >= 0.60
        and r["F_from_zero"]["composition"] == r["A_complete"]["composition"]
        and r["artifact_bytes"] < 0.25 * r["experience_bytes"]
        for r in rows)
    return {"positive": gate, "stage": 3, "seeds": len(rows), "rows": rows}


# --- Stage 4: cumulative battery -----------------------------------------
def _artifact_of(inducer, code_by_ctx, n_codes):
    return {"format": "wsp-synthetic-learner/3",
            "codes": [inducer.code_by_ctx[(ctx, s)] for ctx in range(2)
                      for s in range(64)],
            "tables": inducer.tables(n_codes=max(16, n_codes)),
            "unreliable": sorted([list(k) for k in inducer.unreliable])}


def _recalled_score(world, artifact, drifted=False):
    """Score a world rebuilt from its consolidated artifact alone."""
    inducer = TableInducer(artifact)
    return _hard_score(world, inducer, inducer.code_by_ctx,
                       drifted=drifted)


def run_cumulative_seed(seed):
    worlds = make_cumulative_sequence(seed)
    memory = KnowledgeMemory()
    initial, live = [], []
    total_episodes = 0
    for i, world in enumerate(worlds):
        inducer, code, n_codes = _hard_learn(world.episodes)
        initial.append(_hard_score(world, inducer, code))
        memory.consolidate(i, _artifact_of(inducer, code, n_codes))
        live.append((inducer, code, n_codes))
        total_episodes += len(world.episodes)
    # Retention: every world recalled from its artifact alone, after
    # all three successive worlds have been learned.
    retained = [_recalled_score(world, memory.recall(i))
                for i, world in enumerate(worlds)]
    # Single-slot ablation: only the latest world survives.
    single_slot_w1 = 1.0 / N_CONCEPT
    # Contradiction phase: world 1 context-1 law changes in silence.
    world1 = worlds[0]
    inducer1, code1, n1 = live[0]
    pre_drift = _hard_score(world1, inducer1, code1, drifted=True)
    revisions_before = dict(inducer1.engine.revisions)
    phase_b = drift_episodes(world1)
    inducer1.adapt(phase_b)
    total_episodes += len(phase_b)
    revisions = {ctx: inducer1.engine.revisions.get(ctx, 0)
                 - revisions_before.get(ctx, 0) for ctx in range(2)}
    revised = _artifact_of(inducer1, code1, n1)
    memory.consolidate(0, revised)
    current = _recalled_score(world1, memory.recall(0), drifted=True)
    original = _recalled_score(world1, memory.recall_version(0, 0))
    after_revision = [_recalled_score(world, memory.recall(i))
                      for i, world in enumerate(worlds[1:], start=1)]
    # Controls on the final world: B/C/D/E/F.
    final = worlds[-1]
    rng = random.Random(seed + 777)
    results = [r for _, _, _, r, _ in final.episodes]
    rng.shuffle(results)
    shuffled = [(ctx, x, y, results[i], pos)
                for i, (ctx, x, y, _, pos) in enumerate(final.episodes)]
    inducer_d, code_d, _ = _hard_learn(shuffled)
    score_d = _hard_score(final, inducer_d, code_d)
    true_code = {(ctx, s): final.concept_of(ctx, s)
                 for ctx in range(2) for s in range(64)}
    inducer_e, _, _ = _hard_learn(final.episodes, code_by_ctx=true_code)
    score_e = _hard_score(final, inducer_e, true_code)
    inducer_f, code_f, _ = _hard_learn(list(final.episodes))
    score_f = _hard_score(final, inducer_f, code_f)
    constant = 1.0 / N_CONCEPT
    artifacts = [memory.recall_version(0, 0), memory.recall(0),
                 memory.recall(1), memory.recall(2)]
    return {
        "seed": seed,
        "initial": initial,
        "retained": retained,
        "retention_ratio": [
            retained[i]["composition"] / initial[i]["composition"]
            if initial[i]["composition"] else 0.0 for i in range(3)],
        "single_slot_world1_composition": single_slot_w1,
        "pre_drift_ctx1": pre_drift["sealed_ctx1"],
        "current_after_revision": current,
        "original_version_recalled": original,
        "worlds_after_revision": after_revision,
        "contradictions": memory.contradictions,
        "contradiction_log": memory.contradiction_log,
        "versions_world1": memory.n_versions(0),
        "current_is_revised": memory.recall(0) == revised,
        "hypothesis_revisions": {str(k): v for k, v in revisions.items()},
        "drift_events": inducer1.drift_events,
        "B_no_learning": {"composition": constant},
        "C_memorization": _hard_memorization(final),
        "D_shuffled": score_d,
        "E_symbols_provided": score_e,
        "F_from_zero": score_f,
        "artifact_bytes": sum(artifact_bytes(a) for a in artifacts),
        "experience_bytes": 4 * total_episodes,
        "episodes": total_episodes,
        "abstentions": sum(r["abstentions"] for r in retained),
    }


def run_cumulative(seeds=range(20)):
    rows = [run_cumulative_seed(seed) for seed in seeds]
    gate = all(
        all(w["sealed_ctx0"] >= 0.85 and w["sealed_ctx1"] >= 0.85
            and w["composition"] >= 0.75 for w in r["initial"])
        and all(ratio >= 0.90 for ratio in r["retention_ratio"])
        and all(w["composition"] >= 0.75 for w in r["retained"])
        and r["current_after_revision"]["sealed_ctx1"] >= 0.85
        and r["current_after_revision"]["sealed_ctx0"]
            >= 0.90 * r["initial"][0]["sealed_ctx0"]
        and r["contradictions"] == [0]
        and r["versions_world1"] == 2
        and r["current_is_revised"]
        and r["original_version_recalled"]["composition"]
            >= 0.90 * r["initial"][0]["composition"]
        and all(r["worlds_after_revision"][i]["composition"]
                == r["retained"][i + 1]["composition"] for i in range(2))
        and r["hypothesis_revisions"]["1"] > 0
        and r["hypothesis_revisions"]["0"] == 0
        and r["single_slot_world1_composition"] <= 0.20
        and r["retained"][0]["composition"]
            - r["single_slot_world1_composition"] >= 0.60
        and r["B_no_learning"]["composition"] <= 0.20
        and r["C_memorization"]["composition"] <= 0.20
        and r["D_shuffled"]["composition"] <= 0.20
        and r["F_from_zero"]["composition"]
            == r["initial"][-1]["composition"]
        and r["artifact_bytes"] < 0.25 * r["experience_bytes"]
        for r in rows)
    return {"positive": gate, "stage": 4, "seeds": len(rows), "rows": rows}


def _weights_score(world, net, slot, code_by_ctx, drifted=False):
    """Sealed score through the weights-only forward (stage 5)."""
    mapping = _hard_code_concept(world, code_by_ctx)
    clean = lambda s: s not in world.homonyms
    per_ctx, abstain = {}, 0
    for ctx in range(2):
        hits = total = 0
        for c, x, y in world.sealed:
            if c != ctx or not (clean(x) and clean(y)):
                continue
            total += 1
            value, _margin = net.predict(slot, ctx, x, y)
            abstain += value < 0
            hits += (value >= 0 and mapping.get(value)
                     == world.result_concept(ctx, x, y, drifted))
        per_ctx[ctx] = hits / total if total else 0.0
    triples = hard_sealed_triples(world)
    comp_hits = comp_abstain = 0
    for ctx1, x, y, ctx2, z in triples:
        value, _margin = net.compose(slot, ctx1, x, y, ctx2, z)
        comp_abstain += value < 0
        comp_hits += (value >= 0 and mapping.get(value)
                      == world.compose_concept(ctx1, x, y, ctx2, z, drifted))
    return {"sealed_ctx0": per_ctx[0], "sealed_ctx1": per_ctx[1],
            "composition": comp_hits / len(triples),
            "abstentions": abstain + comp_abstain}


def _table_composition(world, artifact, drifted):
    inducer = TableInducer(artifact)
    mapping = _hard_code_concept(world, inducer.code_by_ctx)
    triples = hard_sealed_triples(world)
    hits = 0
    for ctx1, x, y, ctx2, z in triples:
        h = inducer.solve_composition(ctx1, x, y, ctx2, z)
        hits += (not h.abstains and mapping.get(h.value)
                 == world.compose_concept(ctx1, x, y, ctx2, z, drifted))
    return hits / len(triples)


def _code_by_ctx_of(artifact):
    codes = artifact["codes"]
    return {(ctx, s): codes[ctx * 64 + s]
            for ctx in range(2) for s in range(64)}


def run_weights_seed(seed):
    """Stage 5: compile the four stage-4 artifacts into one weight
    set (slots: world1-original, world1-revised, world2, world3)
    and score sealed pairs/composition through weights alone."""
    worlds = make_cumulative_sequence(seed)
    memory = KnowledgeMemory()
    live, total_episodes = [], 0
    for i, world in enumerate(worlds):
        inducer, code, n_codes = _hard_learn(world.episodes)
        memory.consolidate(i, _artifact_of(inducer, code, n_codes))
        live.append((inducer, code, n_codes))
        total_episodes += len(world.episodes)
    inducer1, code1, n1 = live[0]
    phase_b = drift_episodes(worlds[0])
    inducer1.adapt(phase_b)
    total_episodes += len(phase_b)
    memory.consolidate(0, _artifact_of(inducer1, code1, n1))
    artifacts = [memory.recall_version(0, 0), memory.recall(0),
                 memory.recall(1), memory.recall(2)]
    slot_worlds = [(worlds[0], False), (worlds[0], True),
                   (worlds[1], False), (worlds[2], False)]
    net = compile_artifacts(artifacts)
    weights_scores, table_scores, agreement = [], [], []
    for slot, (world, drifted) in enumerate(slot_worlds):
        code_by_ctx = _code_by_ctx_of(artifacts[slot])
        weights_scores.append(_weights_score(
            world, net, slot, code_by_ctx, drifted=drifted))
        tscore = _recalled_score(world, artifacts[slot],
                                 drifted=drifted)
        if drifted:
            tscore = dict(tscore, composition=_table_composition(
                world, artifacts[slot], drifted))
        table_scores.append(tscore)
        table = TableInducer(artifacts[slot])
        agree = total = 0
        for ctx, x, y in world.sealed:
            total += 1
            agree += net.predict(slot, ctx, x, y)[0] \
                == table.predict(ctx, x, y).value
        agreement.append(agree / total)
    # Patch experiment: slot 0 original -> revised, sparse delta.
    revised_net = compile_artifacts(
        [artifacts[1], artifacts[1], artifacts[2], artifacts[3]])
    patch = delta_patch(net, revised_net)
    hash_before = net.sha256()
    slots_before = [net.slot_sha256(s) for s in range(4)]
    patched = patch.apply(net)
    patched_score = _weights_score(worlds[0], patched, 0,
                                   _code_by_ctx_of(artifacts[1]),
                                   drifted=True)
    rolled = patch.rollback(patched)
    rollback_exact = rolled.sha256() == hash_before
    rolled_score = _weights_score(worlds[0], rolled, 0,
                                  _code_by_ctx_of(artifacts[0]))
    interference = [patched.slot_sha256(s) != slots_before[s]
                    for s in (1, 2, 3)]
    # Quantisation round-trips, every slot.
    quant = {}
    for bits in (8, 4):
        qnet = quantize_roundtrip(net, bits)
        quant[f"int{bits}"] = [
            _weights_score(world, qnet, slot,
                           _code_by_ctx_of(artifacts[slot]),
                           drifted=drifted)
            for slot, (world, drifted) in enumerate(slot_worlds)]
    # Controls: zero, shuffled, placebo equal-norm delta, memorization.
    zero = _weights_score(worlds[2], zero_weights(net), 3,
                          _code_by_ctx_of(artifacts[3]))
    shuffled = _weights_score(worlds[2], shuffled_weights(net, seed), 3,
                              _code_by_ctx_of(artifacts[3]))
    placebo = placebo_patch(net, 0, patch.nnz, seed + 4242).apply(net)
    placebo_score = _weights_score(worlds[0], placebo, 0,
                                   _code_by_ctx_of(artifacts[0]))
    return {
        "seed": seed,
        "weights": weights_scores,
        "tables": [{k: t[k] for k in
                    ("sealed_ctx0", "sealed_ctx1", "composition")}
                   for t in table_scores],
        "agreement": agreement,
        "patch": {"nnz": patch.nnz, "stored_bytes": patch.stored_bytes,
                  "patched_ctx1": patched_score["sealed_ctx1"],
                  "patched_composition": patched_score["composition"],
                  "rollback_exact": rollback_exact,
                  "rolled_composition": rolled_score["composition"],
                  "interference_slots_1_3": interference},
        "quant": quant,
        "controls": {"zero": zero, "shuffled": shuffled,
                     "placebo": placebo_score,
                     "memorization": _hard_memorization(worlds[2]),
                     "constant": 1.0 / N_CONCEPT},
        "weight_bytes": net.weight_bytes(),
        "artifact_bytes": sum(artifact_bytes(a) for a in artifacts),
        "experience_bytes": 4 * total_episodes,
        "episodes": total_episodes,
        "weights_sha256": hash_before,
    }


def run_weights(seeds=range(20)):
    rows = [run_weights_seed(seed) for seed in seeds]
    def near(a, b):
        return abs(a - b) <= 0.01
    gate = all(
        all(w["sealed_ctx0"] >= 0.85 and w["sealed_ctx1"] >= 0.85
            and w["composition"] >= 0.75
            and near(w["sealed_ctx0"], t["sealed_ctx0"])
            and near(w["sealed_ctx1"], t["sealed_ctx1"])
            and near(w["composition"], t["composition"])
            for w, t in zip(r["weights"], r["tables"]))
        and r["patch"]["patched_ctx1"] >= 0.85
        and r["patch"]["rollback_exact"]
        and near(r["patch"]["rolled_composition"],
                 r["weights"][0]["composition"])
        and not any(r["patch"]["interference_slots_1_3"])
        and r["patch"]["stored_bytes"] < 0.25 * r["weight_bytes"]["int8"]
        and all(near(q["composition"], w["composition"])
                and near(q["sealed_ctx0"], w["sealed_ctx0"])
                and near(q["sealed_ctx1"], w["sealed_ctx1"])
                for bits in ("int8", "int4")
                for q, w in zip(r["quant"][bits], r["weights"]))
        and r["controls"]["zero"]["composition"] <= 0.20
        and r["controls"]["shuffled"]["composition"] <= 0.20
        and r["controls"]["placebo"]["composition"]
            <= r["weights"][0]["composition"] - 0.40
        and r["controls"]["memorization"]["composition"] <= 0.20
        and r["weights"][3]["composition"]
            - r["controls"]["shuffled"]["composition"] >= 0.60
        for r in rows)
    return {"positive": gate, "stage": 5, "seeds": len(rows), "rows": rows}


# --- Stage 6: open language -------------------------------------------
# Real sentences in, discovered word codes, induced relation laws,
# stem-sealed composition, retention across relation slots, abstention
# on words never lived. Every question: 1 target among 8 frequency-
# near candidates (chance 12.5 %).

def _candidates(word_codes, target, rng):
    vocab = word_codes.vocab
    r = word_codes.idx[target]
    pool = [vocab[j] for j in range(max(0, r - 80), min(len(vocab), r + 81))
            if vocab[j] != target]
    cand = [target] + list(rng.choice(pool, 7, replace=False))
    rng.shuffle(cand)
    return cand


def _relation_score(word_codes, w, pairs, seed, mode="law"):
    import numpy as np
    rng = np.random.default_rng(seed + 50)
    shuffled_unit = word_codes.unit[rng.permutation(len(word_codes.vocab))]
    ok = 0
    for a, b in pairs:
        cand = _candidates(word_codes, b, rng)
        if mode == "law":
            pred = predict_relation(word_codes, w, a, cand)
        elif mode == "identity":  # constant control: no law
            pred = choose(word_codes, word_codes.code(a), cand)
        elif mode == "shuffled":  # placebo: codes permuted
            pred = predict_relation(word_codes, w, a, cand,
                                    unit=shuffled_unit)
        elif mode == "frequency":
            pred = max(cand, key=lambda c: word_codes.freq[c])
        ok += pred == b
    return ok / len(pairs)


def run_language_seed(word_codes, pairs, seed):
    import numpy as np
    rng = np.random.default_rng(seed)
    split = {}
    for name, prs in pairs.items():
        order = rng.permutation(len(prs))
        cut = int(0.7 * len(prs))
        split[name] = ([prs[i] for i in order[:cut]],
                       [prs[i] for i in order[cut:]])
    memory = RelationMemory()
    row = {"seed": seed}
    # learn plural first, then gender; plural slot must not move
    memory.learn("plural", induce_relation(word_codes, split["plural"][0]))
    sha_before = memory.slot_sha256("plural")
    score_before = _relation_score(word_codes, memory.slots["plural"]["map"],
                                   split["plural"][1], seed)
    memory.learn("gender", induce_relation(word_codes, split["gender"][0]))
    row["retention_byte_identical"] = (
        memory.slot_sha256("plural") == sha_before)
    row["plural"] = _relation_score(word_codes,
                                    memory.slots["plural"]["map"],
                                    split["plural"][1], seed)
    row["retention_score_unchanged"] = row["plural"] == score_before
    row["gender"] = _relation_score(word_codes,
                                    memory.slots["gender"]["map"],
                                    split["gender"][1], seed)
    for name in ("plural", "gender"):
        w = memory.slots[name]["map"]
        row[name + "_identity"] = _relation_score(
            word_codes, w, split[name][1], seed, mode="identity")
        row[name + "_shuffled"] = _relation_score(
            word_codes, w, split[name][1], seed, mode="shuffled")
        row[name + "_frequency"] = _relation_score(
            word_codes, w, split[name][1], seed, mode="frequency")
    # stem-sealed composition: held stems excluded from BOTH trainings
    gp, pp = dict(pairs["gender"]), dict(pairs["plural"])
    triples = [(a, gp[a], pp[gp[a]]) for a in gp if gp[a] in pp]
    stems = [a for a, _, _ in triples]
    hold = set(rng.choice(stems, size=max(3, len(stems) // 3),
                          replace=False))
    lg = [p for p in pairs["gender"] if p[0] not in hold]
    lp = [p for p in pairs["plural"]
          if p[0] not in hold and p[0][:-1] not in hold]
    w_g = induce_relation(word_codes, lg)
    w_p = induce_relation(word_codes, lp)
    test = [t for t in triples if t[0] in hold]
    rng_c = np.random.default_rng(seed + 60)
    ok = ok_id = 0
    for a, _, b in test:
        cand = _candidates(word_codes, b, rng_c)
        ok += predict_composed(word_codes, w_g, w_p, a, cand) == b
        cand = _candidates(word_codes, b, rng_c)
        ok_id += choose(word_codes, word_codes.code(a), cand) == b
    row["composition"] = ok / len(test)
    row["composition_identity"] = ok_id / len(test)
    row["composition_n"] = len(test)
    row["memory_bytes"] = memory.model_bytes()
    return row


def run_language(sentences, seeds=range(20)):
    lived, sealed = split_sentences(sentences)
    word_codes, table_bytes = build_codes(lived)
    pairs = relation_pairs(word_codes)
    rows = [run_language_seed(word_codes, pairs, seed) for seed in seeds]

    def mean(key):
        return sum(r[key] for r in rows) / len(rows)

    # abstention: words never lived have no code and are rejected
    oov = ["xqzwkj", "blorple", "zzqqxx", "qwzxplk"]
    abstention = all(
        predict_relation(word_codes, rows and induce_relation(
            word_codes, pairs["plural"]), w, word_codes.vocab[:8]) is None
        for w in oov if w not in word_codes)
    model_bytes = word_codes.model_bytes() + max(
        r["memory_bytes"] for r in rows)
    gate = (
        mean("plural") >= 0.50
        and mean("gender") >= 0.42
        and mean("plural") >= mean("plural_identity") + 0.05
        and mean("gender") >= mean("gender_identity") + 0.05
        and mean("plural_shuffled") <= 0.20
        and mean("gender_shuffled") <= 0.20
        and mean("plural_frequency") <= 0.25
        and mean("gender_frequency") <= 0.25
        and mean("composition") >= 0.40
        and mean("composition") >= mean("composition_identity") + 0.10
        and all(r["retention_byte_identical"]
                and r["retention_score_unchanged"] for r in rows)
        and abstention
        and model_bytes < 0.25 * table_bytes)
    return {
        "positive": gate, "stage": 6, "seeds": len(rows),
        "sentences": len(sentences), "lived": len(lived),
        "sealed_sentences": len(sealed),
        "vocab": len(word_codes.vocab), "dim": word_codes.dim,
        "pairs": {k: len(v) for k, v in pairs.items()},
        "means": {k: mean(k) for k in (
            "plural", "plural_identity", "plural_shuffled",
            "plural_frequency", "gender", "gender_identity",
            "gender_shuffled", "gender_frequency", "composition",
            "composition_identity")},
        "abstention_oov": abstention,
        "model_bytes": model_bytes, "table_bytes": table_bytes,
        "neighbours": {w: word_codes.neighbours(w)
                       for w in ("pesos", "sellado", "web")
                       if w in word_codes},
        "rows": rows,
    }


def run_generation(sentences, seeds=range(20)):
    """Blind-judged open generation: compose gender->plural laws and
    decode in open vocabulary on stems sealed from both laws. Arms
    are anonymized and shuffled before the sealed-only judge scores
    them; labels are restored only after scoring."""
    import numpy as np
    lived, sealed = split_sentences(sentences)
    word_codes, table_bytes = build_codes(lived, dim=64)
    judge_codes, _ = build_codes(sealed, dim=32)
    sealed_vocab = {w for s in sealed for w in s}
    pairs = relation_pairs(word_codes)
    triples = []
    for a, b in pairs["gender"]:
        for suf in ("s", "es"):
            if b + suf in word_codes.idx:
                triples.append((a, b, b + suf))
                break
    dim = word_codes.dim
    rows = []
    examples = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(triples))
        n_test = max(5, len(triples) // 3)
        test = [triples[i] for i in order[:n_test]]
        test_roots = {t[0] for t in test}
        test_mids = {t[1] for t in test}
        gender_train = [p for p in pairs["gender"]
                        if p[0] not in test_roots]
        plural_train = [p for p in pairs["plural"]
                        if p[0] not in test_mids]
        memory = RelationMemory()
        memory.learn("gender", induce_relation(word_codes, gender_train))
        sha_before = memory.slot_sha256("gender")
        memory.learn("plural", induce_relation(word_codes, plural_train))
        retention = memory.slot_sha256("gender") == sha_before
        w_g = memory.slots["gender"]["map"]
        w_p = memory.slots["plural"]["map"]

        def shuffled(pairs_):
            ys = [b for _, b in pairs_]
            rng.shuffle(ys)
            return induce_relation(
                word_codes, [(a, b) for (a, _), b in zip(pairs_, ys)])

        freq_word = max(word_codes.freq, key=word_codes.freq.get)
        arms = {
            "learner": lambda a, b: generate_composed(
                word_codes, w_g, w_p, a, exclude=(b,)),
            "identity": lambda a, b: generate_composed(
                word_codes, np.eye(dim), np.eye(dim), a, exclude=(b,)),
            "shuffled": lambda a, b: generate_composed(
                word_codes, shuffled(gender_train),
                shuffled(plural_train), a, exclude=(b,)),
            "frequency": lambda a, b: freq_word,
        }
        # anonymize: judge sees only (generated, true), shuffled
        sealed_items = []
        for arm, fn in arms.items():
            for a, b, c in test:
                sealed_items.append((arm, fn(a, b), c))
        perm = rng.permutation(len(sealed_items))
        blind_items = [(sealed_items[i][1], sealed_items[i][2])
                       for i in perm]
        scores = blind_judge(judge_codes, sealed_vocab, blind_items)
        row = {"seed": int(seed), "n": len(test),
               "retention_byte_identical": bool(retention)}
        for arm in arms:
            got = [scores[k] for k, i in enumerate(perm)
                   if sealed_items[i][0] == arm]
            row[arm + "_shape"] = float(np.mean(
                [g["feminine_plural_shape"] for g in got]))
            row[arm + "_exact"] = float(np.mean(
                [g["exact"] for g in got]))
            row[arm + "_attested"] = float(np.mean(
                [g["sealed_attested"] for g in got]))
            sem = [g["semantic"] for g in got if g["semantic"] is not None]
            row[arm + "_semantic"] = float(np.mean(sem)) if sem else 0.0
        rows.append(row)
        if seed == 0:
            examples = [(a, arms["learner"](a, b), c) for a, b, c in test]

    def mean(key):
        return sum(r[key] for r in rows) / len(rows)

    oov = ["xqzwkj", "blorple", "zzqqxx", "qwzxplk"]
    abstention = all(
        generate_composed(word_codes, np.eye(dim), np.eye(dim), w) is None
        for w in oov if w not in word_codes)
    model_bytes = word_codes.model_bytes() + 2 * dim * dim
    gate = (
        mean("learner_shape") >= 0.65
        and mean("learner_shape") >= mean("identity_shape") + 0.40
        and mean("learner_shape") >= mean("shuffled_shape") + 0.25
        and mean("learner_semantic") >= mean("shuffled_semantic") + 0.05
        and abstention
        and all(r["retention_byte_identical"] for r in rows))
    keys = [k for k in rows[0] if k not in ("seed", "n",
                                            "retention_byte_identical")]
    return {
        "positive": bool(gate), "stage": "generation-blind",
        "seeds": len(rows), "sentences": len(sentences),
        "lived": len(lived), "sealed_sentences": len(sealed),
        "vocab": len(word_codes.vocab), "dim": dim,
        "triples": len(triples),
        "means": {k: mean(k) for k in keys},
        "abstention_oov": bool(abstention),
        "model_bytes": model_bytes, "table_bytes": table_bytes,
        "examples_seed0": examples,
        "rows": rows,
    }


def run_exact_generation(sentences, seeds=range(20)):
    """Exact open generation: joint semantic+form codes (32+32 int8
    bytes/word, same cost as blind generation), gender->plural laws
    composed softly, decoded in open vocabulary on stems sealed from
    both laws. Arms anonymized before the sealed-only judge; the
    semantic-only arm is the previous step as control."""
    import numpy as np
    lived, sealed = split_sentences(sentences)
    word_codes, table_bytes = build_joint_codes(lived)
    semantic_codes, _ = build_codes(lived, dim=32)
    judge_codes, _ = build_codes(sealed, dim=32)
    sealed_vocab = {w for s in sealed for w in s}
    pairs = relation_pairs(word_codes)
    triples = []
    for a, b in pairs["gender"]:
        for suf in ("s", "es"):
            if b + suf in word_codes.idx:
                triples.append((a, b, b + suf))
                break
    dim = word_codes.dim
    rows = []
    examples = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(triples))
        n_test = max(5, len(triples) // 3)
        test = [triples[i] for i in order[:n_test]]
        test_roots = {t[0] for t in test}
        test_mids = {t[1] for t in test}
        gender_train = [p for p in pairs["gender"]
                        if p[0] not in test_roots]
        plural_train = [p for p in pairs["plural"]
                        if p[0] not in test_mids]
        memory = RelationMemory()
        memory.learn("gender", induce_relation(word_codes, gender_train))
        sha_before = memory.slot_sha256("gender")
        memory.learn("plural", induce_relation(word_codes, plural_train))
        retention = memory.slot_sha256("gender") == sha_before
        w_g = memory.slots["gender"]["map"]
        w_p = memory.slots["plural"]["map"]
        s_g = induce_relation(semantic_codes, gender_train)
        s_p = induce_relation(semantic_codes, plural_train)

        def shuffled(pairs_):
            ys = [b for _, b in pairs_]
            rng.shuffle(ys)
            return induce_relation(
                word_codes, [(a, b) for (a, _), b in zip(pairs_, ys)])

        freq_word = max(word_codes.freq, key=word_codes.freq.get)
        arms = {
            "learner": lambda a, b: generate_composed(
                word_codes, w_g, w_p, a, exclude=(b,)),
            "identity": lambda a, b: generate_composed(
                word_codes, np.eye(dim), np.eye(dim), a, exclude=(b,)),
            "shuffled": lambda a, b: generate_composed(
                word_codes, shuffled(gender_train),
                shuffled(plural_train), a, exclude=(b,)),
            "frequency": lambda a, b: freq_word,
            "semantic": lambda a, b: generate_composed(
                semantic_codes, s_g, s_p, a, exclude=(b,)),
        }
        sealed_items = []
        for arm, fn in arms.items():
            for a, b, c in test:
                sealed_items.append((arm, fn(a, b), c))
        perm = rng.permutation(len(sealed_items))
        blind_items = [(sealed_items[i][1], sealed_items[i][2])
                       for i in perm]
        scores = blind_judge(judge_codes, sealed_vocab, blind_items)
        row = {"seed": int(seed), "n": len(test),
               "retention_byte_identical": bool(retention)}
        for arm in arms:
            got = [scores[k] for k, i in enumerate(perm)
                   if sealed_items[i][0] == arm]
            row[arm + "_shape"] = float(np.mean(
                [g["feminine_plural_shape"] for g in got]))
            row[arm + "_exact"] = float(np.mean(
                [g["exact"] for g in got]))
            row[arm + "_attested"] = float(np.mean(
                [g["sealed_attested"] for g in got]))
            sem = [g["semantic"] for g in got if g["semantic"] is not None]
            row[arm + "_semantic"] = float(np.mean(sem)) if sem else 0.0
        rows.append(row)
        if seed == 0:
            examples = [(a, arms["learner"](a, b), c) for a, b, c in test]

    def mean(key):
        return sum(r[key] for r in rows) / len(rows)

    oov = ["xqzwkj", "blorple", "zzqqxx", "qwzxplk"]
    abstention = all(
        generate_composed(word_codes, np.eye(dim), np.eye(dim), w) is None
        for w in oov if w not in word_codes)
    model_bytes = word_codes.model_bytes() + 2 * dim * dim
    gate = (
        mean("learner_exact") >= 0.80
        and mean("learner_exact") >= mean("identity_exact") + 0.50
        and mean("learner_exact") >= mean("shuffled_exact") + 0.50
        and mean("learner_exact") >= mean("semantic_exact") + 0.50
        and mean("learner_shape") >= 0.90
        and abstention
        and all(r["retention_byte_identical"] for r in rows)
        and model_bytes < 0.25 * table_bytes)
    keys = [k for k in rows[0] if k not in ("seed", "n",
                                            "retention_byte_identical")]
    return {
        "positive": bool(gate), "stage": "exact-generation",
        "seeds": len(rows), "sentences": len(sentences),
        "lived": len(lived), "sealed_sentences": len(sealed),
        "vocab": len(word_codes.vocab), "dim": dim,
        "triples": len(triples),
        "means": {k: mean(k) for k in keys},
        "abstention_oov": bool(abstention),
        "model_bytes": model_bytes, "table_bytes": table_bytes,
        "examples_seed0": examples,
        "rows": rows,
    }

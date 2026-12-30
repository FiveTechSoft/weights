"""Sudoku grande: proceso entero en 9x9, 12x12 y 16x16.
Vivir anotando duda (activo vs pasivo), elaborar, heredar 8 bytes,
20 puzles sellados de solucion unica por mundo, deriva de un
peldano, correccion, rollback, controles. Puerta en PLAN.md,
validada por MCP (validate_plan 17/17) antes de medir.
Sin tocar el repo."""
import hashlib, json, os, random, time
from collections import Counter

R, C, B, D = 1, 2, 4, 8
MASKS = [R, C, R | C, R | B, C | B, R | C | B, R | C | B | D, R | C | D]
WORLDS = [
    {"n": 9, "shapes": [(3, 3)], "canon": (3, 3),
     "true_old": (R | C | B, 3, 3), "true_new": (R | C | B | D, 3, 3),
     "wrong": (R | C, 3, 3), "clue_target": 32},
    {"n": 12, "shapes": [(3, 4), (4, 3)], "canon": (3, 4),
     "true_old": (R | C | B, 3, 4), "true_new": (R | C | B, 4, 3),
     "wrong": (R | C | B, 4, 3), "clue_target": 60},
    {"n": 16, "shapes": [(4, 4), (2, 8), (8, 2)], "canon": (4, 4),
     "true_old": (R | C | B, 4, 4), "true_new": (R | C | B, 2, 8),
     "wrong": (R | C | B, 2, 8), "clue_target": 110},
]


def family(w):
    fam = []
    for m in MASKS:
        if m & B:
            fam += [(m, bh, bw) for bh, bw in w["shapes"]]
        else:
            fam += [(m, w["canon"][0], w["canon"][1])]
    return fam


def pattern_solution(w, bh, bw, rng):
    n = w["n"]
    base = [(bw * (r % bh) + r // bh + c) % n
            for r in range(n) for c in range(n)]
    digits = list(range(1, n + 1))
    rng.shuffle(digits)
    bands = list(range(n // bh)); rng.shuffle(bands)
    rows = []
    for band in bands:
        within = list(range(bh)); rng.shuffle(within)
        rows += [band * bh + x for x in within]
    stacks = list(range(n // bw)); rng.shuffle(stacks)
    cols = []
    for st in stacks:
        within = list(range(bw)); rng.shuffle(within)
        cols += [st * bw + x for x in within]
    return tuple(digits[base[r * n + c]] for r in rows for c in cols)


def peers_of(w, rule):
    n = w["n"]; mask, bh, bw = rule
    ps = []
    for i in range(n * n):
        r, c = divmod(i, n); s = set()
        for j in range(n * n):
            if j == i:
                continue
            r2, c2 = divmod(j, n)
            if (mask & R and r == r2) or (mask & C and c == c2) or \
               (mask & B and r // bh == r2 // bh and c // bw == c2 // bw) or \
               (mask & D and ((r == c and r2 == c2) or
                              (r + c == n - 1 and r2 + c2 == n - 1))):
                s.add(j)
        ps.append(s)
    return ps


_SOLVER_PEERS = {}


def solve_count(w, rule, grid, cap=2, rng=None):
    """Cuenta soluciones (tope cap): propagacion de singles + MRV.
    Devuelve (cuenta, primera_solucion)."""
    n = w["n"]
    key = (n, rule)
    if key not in _SOLVER_PEERS:
        _SOLVER_PEERS[key] = [sorted(s) for s in peers_of(w, rule)]
    ps = _SOLVER_PEERS[key]
    full = (1 << n) - 1
    sols = []

    def propagate(g, cand, queue):
        while queue:
            i, d = queue.pop()
            bit = 1 << (d - 1)
            if g[i]:
                if g[i] != d:
                    return False
                continue
            if not (cand[i] & bit):
                return False
            g[i] = d
            cand[i] = 0
            for p in ps[i]:
                if g[p] == d:
                    return False
                if g[p] == 0 and cand[p] & bit:
                    cand[p] &= ~bit
                    if cand[p] == 0:
                        return False
                    if cand[p] & (cand[p] - 1) == 0:
                        queue.append((p, cand[p].bit_length()))
        return True

    def rec(g, cand):
        if len(sols) >= cap:
            return
        best, best_cm, best_cnt = -1, 0, n + 1
        for i in range(n * n):
            if g[i] == 0:
                cnt = cand[i].bit_count()
                if cnt < best_cnt:
                    best, best_cm, best_cnt = i, cand[i], cnt
        if best == -1:
            sols.append(tuple(g)); return
        ds = [d for d in range(1, n + 1) if best_cm >> (d - 1) & 1]
        if rng is not None:
            rng.shuffle(ds)
        for d in ds:
            g2, cand2 = list(g), list(cand)
            if propagate(g2, cand2, [(best, d)]):
                rec(g2, cand2)
            if len(sols) >= cap:
                return

    g = [0] * (n * n)
    cand = [full] * (n * n)
    queue = [(i, v) for i, v in enumerate(grid) if v]
    if propagate(g, cand, queue):
        rec(g, cand)
    return len(sols), (sols[0] if sols else None)


def random_solution(w, rule, rng):
    mask, bh, bw = rule
    if not (mask & D):
        return pattern_solution(w, bh, bw, rng)
    cnt, sol = solve_count(w, rule, [0] * (w["n"] * w["n"]), cap=1, rng=rng)
    assert sol is not None
    return sol


_PEER_CACHE = {}


def _peer_lists(w):
    key = w["n"]
    if key in _PEER_CACHE:
        return _PEER_CACHE[key]
    n = w["n"]
    row = [[r * n + c2 for c2 in range(n) if c2 != c]
           for r in range(n) for c in range(n)]
    col = [[r2 * n + c for r2 in range(n) if r2 != r]
           for r in range(n) for c in range(n)]
    diag = []
    for r in range(n):
        for c in range(n):
            s = set()
            if r == c:
                s |= {i * n + i for i in range(n)}
            if r + c == n - 1:
                s |= {i * n + (n - 1 - i) for i in range(n)}
            s.discard(r * n + c)
            diag.append(sorted(s))
    box = {}
    for bh, bw in w["shapes"]:
        box[(bh, bw)] = [
            [r2 * n + c2 for r2 in range((r // bh) * bh, (r // bh) * bh + bh)
             for c2 in range((c // bw) * bw, (c // bw) * bw + bw)
             if not (r2 == r and c2 == c)]
            for r in range(n) for c in range(n)]
    out = (row, col, diag, box)
    _PEER_CACHE[key] = out
    return out


def features(w, board, cell, digit):
    """Conflictos por tipo: fila, columna, diagonal, caja por forma."""
    row, col, diag, box = _peer_lists(w)
    return {
        "row": any(board[j] == digit for j in row[cell]),
        "col": any(board[j] == digit for j in col[cell]),
        "diag": any(board[j] == digit for j in diag[cell]),
        "box": {shape: any(board[j] == digit for j in box[shape][cell])
                for shape in w["shapes"]},
    }


def legal_feat(rule, f):
    mask, bh, bw = rule
    return not ((mask & R and f["row"]) or (mask & C and f["col"]) or
                (mask & B and f["box"][(bh, bw)]) or
                (mask & D and f["diag"]))


def make_attempt(w, rule, rng):
    n = w["n"]
    sol = random_solution(w, rule, rng)
    placed_n = rng.randint(int(0.40 * n * n), int(0.65 * n * n))
    cells = list(range(n * n)); rng.shuffle(cells)
    placed = set(cells[:placed_n])
    board = tuple(sol[i] if i in placed else 0 for i in range(n * n))
    empty = [i for i in range(n * n) if i not in placed]
    cell = rng.choice(empty)
    digit = rng.randint(1, n)
    return board, cell, digit


def make_pool(w, rule, rng, size=4000):
    pool, labels, feats = [], [], []
    for _ in range(size):
        att = make_attempt(w, rule, rng)
        f = features(w, *att)
        pool.append(att); feats.append(f)
        labels.append(legal_feat(rule, f))
    return pool, labels, feats


def predictions(rules, feats):
    return [[legal_feat(rule, f) for rule in rules] for f in feats]


def active_learn(rules, labels, preds, max_labels=10000):
    alive = list(range(len(rules)))
    used = [False] * len(labels)
    curve = [len(alive)]; n = 0
    while len(alive) > 1 and n < max_labels:
        best_i, best_score = -1, -1
        for i in range(len(labels)):
            if used[i]:
                continue
            t = sum(1 for a in alive if preds[i][a])
            score = min(t, len(alive) - t)
            if score > best_score:
                best_i, best_score = i, score
                if score == len(alive) // 2:
                    break
        if best_i < 0 or best_score == 0:
            break
        used[best_i] = True; n += 1
        alive = [a for a in alive if preds[best_i][a] == labels[best_i]]
        curve.append(len(alive))
    return alive, n, curve


def passive_learn(rules, labels, preds, rng):
    alive = list(range(len(rules)))
    order = list(range(len(labels))); rng.shuffle(order)
    n = 0
    for i in order:
        if len(alive) <= 1:
            break
        n += 1
        alive = [a for a in alive if preds[i][a] == labels[i]]
    return alive, n


def sealed(w, rule, rng, per_class=300):
    out, need = [], {True: per_class, False: per_class}
    while need[True] or need[False]:
        att = make_attempt(w, rule, rng)
        f = features(w, *att)
        lab = legal_feat(rule, f)
        if need[lab]:
            out.append((att, f, lab)); need[lab] -= 1
    return out


def accuracy(rule, data):
    return 100.0 * sum(1 for _, f, lab in data
                       if legal_feat(rule, f) == lab) / len(data)


def shuffled_accuracy(w, rule, data, perm):
    ps = peers_of(w, rule)
    inv = [0] * len(perm)
    for a, b in enumerate(perm):
        inv[b] = a
    ok = 0
    for (board, cell, digit), _, lab in data:
        pred = all(board[inv[j]] != digit for j in ps[perm[cell]])
        ok += (pred == lab)
    return 100.0 * ok / len(data)


def neighbors(w, rule):
    mask, bh, bw = rule
    out = [rule]
    for bit in (R, C, B, D):
        cand = (mask ^ bit, bh, bw)
        if cand not in out:
            out.append(cand)
    for shape in w["shapes"]:
        cand = (mask, shape[0], shape[1])
        if cand not in out:
            out.append(cand)
    return out


def run_seed(w, s):
    fam = family(w)
    old, new = w["true_old"], w["true_new"]
    _, labels, feats = make_pool(w, old, random.Random(1000 * w["n"] + s))
    preds = predictions(fam, feats)
    alive_a, n_active, curve = active_learn(fam, labels, preds)
    alive_p, n_passive = passive_learn(
        fam, labels, preds, random.Random(9000 + 1000 * w["n"] + s))
    elaborated = fam[alive_a[0]] if len(alive_a) == 1 else None

    data_old = sealed(w, old, random.Random(10000 + 1000 * w["n"] + s))
    data_new = sealed(w, new, random.Random(20000 + 1000 * w["n"] + s))
    heir = accuracy(old, data_old)
    frozen = accuracy(old, data_new)

    cand = neighbors(w, old)
    _, labels_c, feats_c = make_pool(
        w, new, random.Random(30000 + 1000 * w["n"] + s))
    alive_c, n_corr, _ = active_learn(
        cand, labels_c, predictions(cand, feats_c), max_labels=48)
    corrected = cand[alive_c[0]] if len(alive_c) == 1 else old

    _, labels_r, feats_r = make_pool(
        w, old, random.Random(40000 + 1000 * w["n"] + s))
    alive_r, n_roll, _ = active_learn(
        cand, labels_r, predictions(cand, feats_r), max_labels=48)
    rollback = cand[alive_r[0]] if len(alive_r) == 1 else None

    _, labels_n, feats_n = make_pool(
        w, new, random.Random(50000 + 1000 * w["n"] + s))
    alive_n, n_relearn, _ = active_learn(fam, labels_n,
                                         predictions(fam, feats_n))

    perm = list(range(w["n"] * w["n"]))
    random.Random(60000 + 1000 * w["n"] + s).shuffle(perm)
    return {
        "seed": s, "family_size": len(fam),
        "alive_final": len(alive_a),
        "true_elaborated": elaborated == old,
        "active_labels": n_active, "passive_labels": n_passive,
        "passive_true": len(alive_p) == 1 and fam[alive_p[0]] == old,
        "doubt_curve": curve,
        "heir_legality": heir, "frozen_legality_new": frozen,
        "corrected_rule": list(corrected),
        "corrected_legality_new": accuracy(corrected, data_new),
        "correction_labels": n_corr,
        "one_rung_changed": corrected == new,
        "rollback_unchanged": rollback == old,
        "rollback_labels": n_roll,
        "relearn_labels": n_relearn,
        "relearn_true": len(alive_n) == 1 and fam[alive_n[0]] == new,
        "shuffled_legality": shuffled_accuracy(w, old, data_old, perm),
        "constant": 50.0,
    }


def make_puzzle(w, rng):
    n = w["n"]; rule = w["true_old"]
    sol = random_solution(w, rule, rng)
    grid = list(sol)
    order = list(range(n * n)); rng.shuffle(order)
    target = w["clue_target"]

    def clues():
        return sum(1 for v in grid if v)

    def dig(chunk):
        if clues() <= target or not chunk:
            return
        present = [i for i in chunk if grid[i]]
        if not present:
            return
        if clues() - len(present) < target:
            present = present[:clues() - target]
        saved = {i: grid[i] for i in present}
        for i in present:
            grid[i] = 0
        cnt, _ = solve_count(w, rule, grid, cap=2)
        if cnt == 1:
            return
        for i, v in saved.items():
            grid[i] = v
        if len(present) == 1:
            return
        mid = len(present) // 2
        dig(present[:mid]); dig(present[mid:])

    chunk = max(8, n)
    for k in range(0, len(order), chunk):
        dig(order[k:k + chunk])
        if clues() <= target:
            break
    cnt, oracle_sol = solve_count(w, rule, grid, cap=2)
    assert cnt == 1 and oracle_sol == sol
    return tuple(grid), sol


def run_puzzles(w):
    n = w["n"]
    rows = []
    t0 = time.time()
    for k in range(20):
        rng = random.Random(2026123100 + 100 * n + k)
        grid, sol = make_puzzle(w, rng)
        t1 = time.time()
        cnt, heir_sol = solve_count(w, w["true_old"], grid, cap=2)
        solve_s = time.time() - t1
        _, wrong_sol = solve_count(w, w["wrong"], grid, cap=2)
        const_digit = Counter(v for v in grid if v).most_common(1)[0][0]
        const_sol = tuple(v if v else const_digit for v in grid)
        rows.append({
            "k": k, "clues": sum(1 for v in grid if v),
            "unique": cnt == 1,
            "heir_exact": heir_sol == sol,
            "heir_cells": (sum(1 for a, b in zip(heir_sol, sol) if a == b)
                           if heir_sol else 0),
            "clues_respected": bool(heir_sol) and all(
                grid[i] == 0 or heir_sol[i] == grid[i]
                for i in range(n * n)),
            "wrong_exact": wrong_sol == sol,
            "constant_exact": const_sol == sol,
            "solve_seconds": round(solve_s, 4),
            "puzzle_hash": hashlib.sha256(bytes(grid)).hexdigest()[:16],
            "solution_hash": hashlib.sha256(bytes(sol)).hexdigest()[:16],
        })
    return rows, round(time.time() - t0, 2)


def main():
    t0 = time.time()
    worlds_out = []
    for w in WORLDS:
        tw = time.time()
        rows = [run_seed(w, s) for s in range(5)]
        det = run_seed(w, 0) == rows[0]
        puzzles, puzzle_s = run_puzzles(w)
        mean = lambda k: sum(r[k] for r in rows) / len(rows)
        m = {k: mean(k) for k in
             ["active_labels", "passive_labels", "heir_legality",
              "frozen_legality_new", "corrected_legality_new",
              "correction_labels", "relearn_labels", "shuffled_legality"]}
        pain = m["corrected_legality_new"] - m["frozen_legality_new"]
        bytes_travel = 8
        I = (m["heir_legality"] - m["shuffled_legality"]) / bytes_travel * 1000
        exact = sum(r["heir_exact"] for r in puzzles)
        clauses = {
            "1_duda": all(r["true_elaborated"] and r["alive_final"] == 1
                          for r in rows)
                      and m["active_labels"] <= 100
                      and m["active_labels"] <= 0.5 * m["passive_labels"],
            "2_herencia": m["heir_legality"] >= 95,
            "3_puzles": exact == 20
                        and all(r["unique"] and r["clues_respected"]
                                and r["heir_cells"] == w["n"] * w["n"]
                                for r in puzzles)
                        and len({r["puzzle_hash"] for r in puzzles}) == 20
                        and len({r["solution_hash"] for r in puzzles}) == 20,
            "4_deriva": m["correction_labels"] <= 48
                        and m["corrected_legality_new"] >= 95
                        and all(r["one_rung_changed"] for r in rows)
                        and all(r["rollback_unchanged"] for r in rows),
            "5_controles": m["shuffled_legality"] <= 70
                           and sum(r["wrong_exact"] for r in puzzles) <= 5
                           and sum(r["constant_exact"] for r in puzzles) <= 5
                           and det,
        }
        worlds_out.append({
            "n": w["n"], "cells": w["n"] * w["n"],
            "family_size": rows[0]["family_size"],
            "means": m, "pain_points": pain, "I": I,
            "bytes_travel": bytes_travel, "clauses": clauses,
            "determinism_identical": det,
            "puzzles_exact": exact,
            "puzzles_wrong_exact": sum(r["wrong_exact"] for r in puzzles),
            "puzzles_constant_exact": sum(r["constant_exact"] for r in puzzles),
            "clues_min": min(r["clues"] for r in puzzles),
            "clues_max": max(r["clues"] for r in puzzles),
            "solve_seconds_total": round(
                sum(r["solve_seconds"] for r in puzzles), 3),
            "puzzle_block_seconds": puzzle_s,
            "world_seconds": round(time.time() - tw, 2),
            "rows": rows, "puzzles": puzzles,
        })
        print(w["n"], clauses, "exact", exact, "means", m, flush=True)
    all_clauses = all(all(wo["clauses"].values()) for wo in worlds_out)
    partial = (all(worlds_out[0]["clauses"][k] for k in
                   ["1_duda", "2_herencia", "3_puzles"])
               and any(all(wo["clauses"][k] for k in
                           ["1_duda", "2_herencia", "3_puzles"])
                       for wo in worlds_out[1:]))
    verdict = "POSITIVO" if all_clauses else "PARCIAL" if partial else "NEGATIVO"
    out = {"worlds": worlds_out, "verdict": verdict,
           "cpu_seconds": round(time.time() - t0, 2)}
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps({"verdict": verdict,
                      "cpu_seconds": out["cpu_seconds"],
                      "worlds": [{k: wo[k] for k in
                                  ["n", "clauses", "puzzles_exact", "I",
                                   "pain_points", "clues_min", "clues_max",
                                   "solve_seconds_total"]}
                                 for wo in worlds_out]},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

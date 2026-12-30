"""Sudoku otro camino: 6x6, deriva fuerte (cajas 2x3 -> 3x2).
Proceso entero: vivir anotando duda (activo vs pasivo), elaborar,
heredar 8 bytes, corregir un peldano, rollback. Puerta en PLAN.md,
validada por MCP antes de medir. Sin tocar el repo."""
import json, os, random, time
from itertools import combinations

N = 6
R, C, B, D = 1, 2, 4, 8
TRUE_OLD = (R | C | B, 2, 3)
TRUE_NEW = (R | C | B, 3, 2)
MASKS = [R, C, R | C, R | B, C | B, R | C | B, R | C | B | D, R | C | D]
FAMILY = []
for m in MASKS:
    if m & B:
        FAMILY += [(m, 2, 3), (m, 3, 2)]
    else:
        FAMILY += [(m, 2, 3)]


def peers(rule):
    mask, bh, bw = rule
    ps = []
    for i in range(N * N):
        r, c = divmod(i, N)
        s = set()
        for j in range(N * N):
            if j == i:
                continue
            r2, c2 = divmod(j, N)
            if (mask & R and r == r2) or (mask & C and c == c2) or \
               (mask & B and r // bh == r2 // bh and c // bw == c2 // bw) or \
               (mask & D and ((r == c and r2 == c2) or
                              (r + c == N - 1 and r2 + c2 == N - 1))):
                s.add(j)
        ps.append(s)
    return ps


PEERS = {rule: peers(rule) for rule in set(FAMILY) | {TRUE_OLD, TRUE_NEW}}


def legal(rule, board, cell, digit, perm=None):
    ps = PEERS[rule]
    if perm is None:
        return all(board[j] != digit for j in ps[cell])
    inv = [0] * (N * N)
    for a, b in enumerate(perm):
        inv[b] = a
    return all(board[inv[j]] != digit for j in ps[perm[cell]])


def solve_count(rule, grid, cap=2):
    """Cuenta soluciones (cap) y devuelve (cuenta, primera). Bitmask MRV."""
    ps = PEERS[rule]
    g = list(grid)
    sols = []

    def rec():
        if len(sols) >= cap:
            return
        best, best_cand = -1, None
        for i in range(N * N):
            if g[i] == 0:
                used = {g[j] for j in ps[i] if g[j]}
                cand = [d for d in range(1, N + 1) if d not in used]
                if not cand:
                    return
                if best_cand is None or len(cand) < len(best_cand):
                    best, best_cand = i, cand
                    if len(cand) == 1:
                        break
        if best == -1:
            sols.append(tuple(g))
            return
        for d in best_cand:
            g[best] = d
            rec()
            g[best] = 0
            if len(sols) >= cap:
                return
    rec()
    return len(sols), (sols[0] if sols else None)


def random_solution(rule, rng):
    ps = PEERS[rule]
    g = [0] * (N * N)

    def rec():
        empties = [i for i in range(N * N) if g[i] == 0]
        if not empties:
            return True
        # MRV
        best, best_cand = -1, None
        for i in empties:
            used = {g[j] for j in ps[i] if g[j]}
            cand = [d for d in range(1, N + 1) if d not in used]
            if not cand:
                return False
            if best_cand is None or len(cand) < len(best_cand):
                best, best_cand = i, cand
        rng.shuffle(best_cand)
        for d in best_cand:
            g[best] = d
            if rec():
                return True
            g[best] = 0
        return False
    assert rec()
    return tuple(g)


def make_attempt(rule, rng):
    sol = random_solution(rule, rng)
    placed_n = rng.randint(18, 26)
    cells = list(range(N * N))
    rng.shuffle(cells)
    placed = set(cells[:placed_n])
    board = tuple(sol[i] if i in placed else 0 for i in range(N * N))
    empty = [i for i in range(N * N) if i not in placed]
    cell = rng.choice(empty)
    digit = rng.randint(1, N)
    return board, cell, digit


def make_pool(rule, rng, size):
    pool = [make_attempt(rule, rng) for _ in range(size)]
    labels = [legal(rule, b, c, d) for b, c, d in pool]
    return pool, labels


def predictions(rules, pool):
    return [[legal(rule, b, c, d) for rule in rules] for b, c, d in pool]


def active_learn(rules, pool, labels, preds, max_labels=10000):
    alive = list(range(len(rules)))
    used = [False] * len(pool)
    curve = [len(alive)]
    n = 0
    while len(alive) > 1 and n < max_labels:
        best_i, best_score = -1, -1
        for i in range(len(pool)):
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
        used[best_i] = True
        n += 1
        alive = [a for a in alive if preds[best_i][a] == labels[best_i]]
        curve.append(len(alive))
    return alive, n, curve


def passive_learn(rules, labels, preds, rng):
    alive = list(range(len(rules)))
    order = list(range(len(labels)))
    rng.shuffle(order)
    n = 0
    for i in order:
        if len(alive) <= 1:
            break
        n += 1
        alive = [a for a in alive if preds[i][a] == labels[i]]
    return alive, n


def sealed(rule, rng, per_class=300):
    out, need = [], {True: per_class, False: per_class}
    while need[True] or need[False]:
        att = make_attempt(rule, rng)
        lab = legal(rule, *att)
        if need[lab]:
            out.append((att, lab))
            need[lab] -= 1
    return out


def accuracy(rule, data, perm=None):
    ok = sum(1 for (b, c, d), lab in data
             if legal(rule, b, c, d, perm=perm) == lab)
    return 100.0 * ok / len(data)


def forced(rule_true, rule_heir, rng, puzzles=30):
    correct = total = 0
    for _ in range(puzzles):
        sol = random_solution(rule_true, rng)
        grid = list(sol)
        order = list(range(N * N))
        rng.shuffle(order)
        for i in order:
            keep = grid[i]
            grid[i] = 0
            cnt, _ = solve_count(rule_true, grid, cap=2)
            if cnt != 1:
                grid[i] = keep
        cnt, heir_sol = solve_count(rule_heir, grid, cap=2)
        for i in range(N * N):
            if grid[i] == 0:
                total += 1
                if heir_sol is not None and heir_sol[i] == sol[i]:
                    correct += 1
    return 100.0 * correct / total if total else 0.0


def run_seed(s):
    rng = random.Random(s)
    pool, labels = make_pool(TRUE_OLD, rng, 4000)
    preds = predictions(FAMILY, pool)
    alive_a, n_active, curve = active_learn(FAMILY, pool, labels, preds)
    alive_p, n_passive = passive_learn(FAMILY, labels, preds,
                                       random.Random(9000 + s))
    elaborated = FAMILY[alive_a[0]] if len(alive_a) == 1 else None

    data_old = sealed(TRUE_OLD, random.Random(10000 + s))
    data_new = sealed(TRUE_NEW, random.Random(20000 + s))
    heir_old = accuracy(TRUE_OLD, data_old)
    heir_forced = forced(TRUE_OLD, TRUE_OLD, random.Random(70000 + s))
    frozen_new = accuracy(TRUE_OLD, data_new)

    # Correccion de un peldano en mundo derivado
    cand = [TRUE_OLD,
            (C | B, 2, 3), (R | B, 2, 3), (R | C, 2, 3),
            (R | C | B | D, 2, 3), TRUE_NEW]
    pool_c, labels_c = make_pool(TRUE_NEW, random.Random(30000 + s), 4000)
    preds_c = predictions(cand, pool_c)
    alive_c, n_corr, _ = active_learn(cand, pool_c, labels_c, preds_c,
                                      max_labels=48)
    corrected = cand[alive_c[0]] if len(alive_c) == 1 else TRUE_OLD
    corr_new = accuracy(corrected, data_new)
    corr_forced = forced(TRUE_NEW, corrected, random.Random(80000 + s))

    # Rollback en mundo viejo
    pool_r, labels_r = make_pool(TRUE_OLD, random.Random(40000 + s), 4000)
    preds_r = predictions(cand, pool_r)
    alive_r, n_roll, _ = active_learn(cand, pool_r, labels_r, preds_r,
                                      max_labels=48)
    rollback_rule = cand[alive_r[0]] if len(alive_r) == 1 else None

    # Reaprender todo en mundo derivado
    pool_n, labels_n = make_pool(TRUE_NEW, random.Random(50000 + s), 4000)
    preds_n = predictions(FAMILY, pool_n)
    alive_n, n_relearn, _ = active_learn(FAMILY, pool_n, labels_n, preds_n)

    perm = list(range(N * N))
    random.Random(60000 + s).shuffle(perm)
    shuffled = accuracy(corrected, data_new, perm=perm)

    return {
        "seed": s,
        "alive_initial": len(FAMILY),
        "alive_final": len(alive_a),
        "true_elaborated": elaborated == TRUE_OLD,
        "active_labels": n_active,
        "passive_labels": n_passive,
        "passive_true": len(alive_p) == 1 and FAMILY[alive_p[0]] == TRUE_OLD,
        "doubt_curve": curve,
        "heir_legality_old": heir_old,
        "heir_forced_old": heir_forced,
        "frozen_legality_new": frozen_new,
        "corrected_rule": list(corrected),
        "corrected_legality_new": corr_new,
        "corrected_forced_new": corr_forced,
        "correction_labels": n_corr,
        "one_rung_changed": corrected == TRUE_NEW,
        "rollback_unchanged": rollback_rule == TRUE_OLD,
        "rollback_labels": n_roll,
        "relearn_labels": n_relearn,
        "relearn_true": len(alive_n) == 1 and FAMILY[alive_n[0]] == TRUE_NEW,
        "shuffled_legality_new": shuffled,
        "constant": 50.0,
    }


def main():
    t0 = time.time()
    rows = [run_seed(s) for s in range(10)]
    det = run_seed(0) == rows[0]
    mean = lambda k: sum(r[k] for r in rows) / len(rows)
    m = {k: mean(k) for k in
         ["active_labels", "passive_labels", "heir_legality_old",
          "heir_forced_old", "frozen_legality_new", "corrected_legality_new",
          "corrected_forced_new", "correction_labels", "relearn_labels",
          "shuffled_legality_new"]}
    pain = m["corrected_legality_new"] - m["frozen_legality_new"]
    bytes_travel = 8
    I = (m["corrected_legality_new"] - m["shuffled_legality_new"]) / bytes_travel * 1000
    clauses = {
        "1_duda": all(r["true_elaborated"] and r["alive_final"] == 1
                      for r in rows)
                  and m["active_labels"] <= 100
                  and m["active_labels"] <= 0.5 * m["passive_labels"],
        "2_herencia": m["heir_legality_old"] >= 95 and m["heir_forced_old"] >= 95,
        "3_deriva_fuerte": m["corrected_legality_new"] >= 95
                           and m["corrected_forced_new"] >= 90 and pain >= 10,
        "4_coste_rollback": m["correction_labels"] <= 48
                            and all(r["one_rung_changed"] for r in rows)
                            and all(r["rollback_unchanged"] for r in rows)
                            and m["heir_legality_old"] >= 95,
        "5_controles": m["shuffled_legality_new"] <= 70 and det,
    }
    verdict = ("POSITIVO" if all(clauses.values()) else
               "PARCIAL" if clauses["1_duda"] and clauses["2_herencia"]
               else "NEGATIVO")
    out = {"means": m, "pain_points": pain, "I": I,
           "bytes_travel": bytes_travel, "clauses": clauses,
           "verdict": verdict, "determinism_identical": det,
           "cpu_seconds": round(time.time() - t0, 2), "rows": rows}
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in
                      ["means", "pain_points", "I", "clauses", "verdict",
                       "determinism_identical", "cpu_seconds"]},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

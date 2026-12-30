"""Lateral Sudoku aprende (2026-12-30): proceso de aprendizaje entero.

Vivir sudokus anotando duda (hipotesis vivas), elaborar la regla,
heredar solo 8 bytes, corregir solo el peldano rancio tras deriva
a Sudoku X con rollback. Puerta declarada en PLAN.md, validada con
MCP validate_plan kind='lateral' antes de medir (mcp_validate.json).
Fuera de la cadena, ronda 187 intacta, nada encolado, sin push.
"""
import itertools
import json
import os
import random
import time

HERE = os.path.dirname(os.path.abspath(__file__))
N = 4
CELLS = [(r, c) for r in range(N) for c in range(N)]
# bits: filas 1, columnas 2, cajas 4, diagonales 8
TRUE_OLD = 1 | 2 | 4
TRUE_X = 1 | 2 | 4 | 8
FAMILY = [1, 2, 1 | 2, 1 | 4, 2 | 4, TRUE_OLD, TRUE_X, 1 | 2 | 8]


def peers(mask, cell, perm=None):
    """Celdas que comparten unidad con cell segun mask.
    perm: permutacion de posiciones (control revuelto): la geometria
    se aplica sobre posiciones permutadas."""
    def pos(x):
        return perm[CELLS.index(x)] if perm else x
    r, c = pos(cell)
    out = []
    for other in CELLS:
        if other == cell:
            continue
        orr, oc = pos(other)
        if mask & 1 and orr == r:
            out.append(other)
        elif mask & 2 and oc == c:
            out.append(other)
        elif mask & 4 and orr // 2 == r // 2 and oc // 2 == c // 2:
            out.append(other)
        elif mask & 8 and ((r == c and orr == oc)
                           or (r + c == N - 1 and orr + oc == N - 1)):
            out.append(other)
    return out


PEERS = {m: {cell: peers(m, cell) for cell in CELLS}
         for m in set(FAMILY) | {TRUE_OLD ^ b for b in (1, 2, 4, 8)}}


def legal(mask, board, cell, digit, perm=None):
    ps = peers(mask, cell, perm) if perm else PEERS[mask][cell]
    return all(board.get(p) != digit for p in ps)


def random_solution(rng, mask):
    board = {}

    def bt(i):
        if i == 16:
            return True
        cell = CELLS[i]
        digits = [1, 2, 3, 4]
        rng.shuffle(digits)
        for d in digits:
            if legal(mask, board, cell, d):
                board[cell] = d
                if bt(i + 1):
                    return True
                del board[cell]
        return False

    bt(0)
    return dict(board)


def make_attempt(rng, true_mask, keep, diagonal_only=False):
    sol = random_solution(rng, true_mask)
    cells = CELLS[:]
    rng.shuffle(cells)
    board = {c: sol[c] for c in cells[:keep]}
    empty = [c for c in CELLS if c not in board
             and (not diagonal_only or c[0] == c[1]
                  or c[0] + c[1] == N - 1)]
    if not empty:
        return make_attempt(rng, true_mask, keep, diagonal_only)
    cell = rng.choice(empty)
    digit = rng.randint(1, 4)
    return board, cell, digit, legal(true_mask, board, cell, digit)


def predictions(pool, masks):
    return [[legal(m, b, cell, d) for m in masks]
            for (b, cell, d, _y) in pool]


def live_active(pool, preds, masks, cap):
    """Pregunta donde las vivas mas discrepan; anota la duda."""
    alive = list(range(len(masks)))
    doubt = [len(alive)]
    used = set()
    labels = 0
    while len(alive) > 1 and labels < cap:
        best, best_score = None, -1
        for i in range(len(pool)):
            if i in used:
                continue
            yes = sum(1 for a in alive if preds[i][a])
            score = min(yes, len(alive) - yes)
            if score > best_score:
                best, best_score = i, score
                if score == len(alive) // 2:
                    break
        if best is None or best_score == 0:
            break
        used.add(best)
        labels += 1
        y = pool[best][3]
        alive = [a for a in alive if preds[best][a] == y]
        doubt.append(len(alive))
    return alive, labels, doubt


def live_passive(pool, preds, masks, rng):
    order = list(range(len(pool)))
    rng.shuffle(order)
    alive = list(range(len(masks)))
    labels = 0
    for i in order:
        if len(alive) <= 1:
            break
        labels += 1
        y = pool[i][3]
        alive = [a for a in alive if preds[i][a] == y]
    return alive, labels


def sealed_legality(rng, true_mask, n_each=300, keeps=(11, 12),
                    diagonal_only=False):
    qs, n_legal, n_illegal = [], 0, 0
    while n_legal < n_each or n_illegal < n_each:
        att = make_attempt(rng, true_mask, keep=rng.choice(keeps),
                           diagonal_only=diagonal_only)
        if att[3] and n_legal < n_each:
            qs.append(att)
            n_legal += 1
        elif not att[3] and n_illegal < n_each:
            qs.append(att)
            n_illegal += 1
    rng.shuffle(qs)
    return qs


def solve_count(mask, board, cap=2, perm=None):
    sols = []
    empties = [c for c in CELLS if c not in board]

    def bt(i, cur):
        if len(sols) >= cap:
            return
        if i == len(empties):
            sols.append(dict(cur))
            return
        cell = empties[i]
        for d in (1, 2, 3, 4):
            if legal(mask, cur, cell, d, perm):
                cur[cell] = d
                bt(i + 1, cur)
                del cur[cell]

    bt(0, dict(board))
    return sols


def sealed_puzzles(rng, true_mask, n=100):
    puzzles = []
    while len(puzzles) < n:
        sol = random_solution(rng, true_mask)
        cells = CELLS[:]
        rng.shuffle(cells)
        board = dict(sol)
        for c in cells:
            if len(board) <= 6:
                break
            trial = {k: v for k, v in board.items() if k != c}
            if len(solve_count(true_mask, trial)) == 1:
                board = trial
        puzzles.append((board, sol))
    return puzzles


def forced_accuracy(mask, puzzles, perm=None):
    ok = tot = 0
    for board, sol in puzzles:
        sols = solve_count(mask, board, cap=1, perm=perm)
        for c in CELLS:
            if c not in board:
                tot += 1
                if sols and sols[0].get(c) == sol[c]:
                    ok += 1
    return 100.0 * ok / tot if tot else 0.0


def legality_accuracy(mask, qs, perm=None):
    return 100.0 * sum(1 for (b, cell, d, y) in qs
                       if legal(mask, b, cell, d, perm) == y) / len(qs)


def correct_stale(rng, inherited, true_mask, cap=48):
    """Vecinas de un bit + heredada; preguntas activas; rollback si
    la viva unica es la heredada."""
    cands = [inherited] + [inherited ^ b for b in (1, 2, 4, 8)]
    pool = [make_attempt(rng, true_mask, keep=rng.choice((11, 12)))
            for _ in range(800)]
    preds = predictions(pool, cands)
    alive, labels, doubt = live_active(pool, preds, cands, cap)
    adopted = cands[alive[0]] if len(alive) == 1 else inherited
    return adopted, labels, doubt, len(alive)


def run_seed(seed):
    rng = random.Random(20261230 + seed)
    # 1. Vivir anotando duda (activo vs pasivo, mismo pool)
    pool = [make_attempt(rng, TRUE_OLD, keep=rng.choice((8, 9, 10)))
            for _ in range(2000)]
    preds = predictions(pool, FAMILY)
    alive, labels_active, doubt = live_active(pool, preds, FAMILY, 600)
    alive_p, labels_passive = live_passive(
        pool, preds, FAMILY, random.Random(777 + seed))
    elaborated = FAMILY[alive[0]] if len(alive) == 1 else None
    # 2. Heredar: solo el artefacto de 8 bytes, 0 etiquetas
    artefact = bytes([N, 2, 2, elaborated or 0, 4, 1,
                      doubt[-1], int(labels_active).bit_length()])
    heir_mask = artefact[3]
    rng_sealed = random.Random(555000 + seed)
    qs_old = sealed_legality(rng_sealed, TRUE_OLD)
    puz_old = sealed_puzzles(rng_sealed, TRUE_OLD)
    heir_legal_old = legality_accuracy(heir_mask, qs_old)
    heir_forced_old = forced_accuracy(heir_mask, puz_old)
    # 3. Deriva a X: congelado vs corregir un peldano
    # Correccion 2 (PLAN-CORRECCION2.md): sellado X dirigido a
    # celdas diagonales, tableros 6-7; general en results-correccion.json
    qs_x = sealed_legality(rng_sealed, TRUE_X, keeps=(6, 7),
                           diagonal_only=True)
    puz_x = sealed_puzzles(rng_sealed, TRUE_X)
    frozen_legal_x = legality_accuracy(heir_mask, qs_x)
    adopted, labels_corr, doubt_corr, alive_corr = correct_stale(
        random.Random(888000 + seed), heir_mask, TRUE_X)
    corr_legal_x = legality_accuracy(adopted, qs_x)
    corr_forced_x = forced_accuracy(adopted, puz_x)
    bits_changed = bin(adopted ^ heir_mask).count("1")
    # 4. Rollback: misma correccion en mundo viejo sin deriva
    adopted_old, labels_rb, _d, _a = correct_stale(
        random.Random(999000 + seed), heir_mask, TRUE_OLD)
    rollback_legal = legality_accuracy(adopted_old, qs_old)
    # Reaprender todo en X (coste de comparacion)
    pool_x = [make_attempt(rng, TRUE_X, keep=rng.choice((8, 9, 10)))
              for _ in range(2000)]
    preds_x = predictions(pool_x, FAMILY)
    alive_x, labels_relearn, _dx = live_active(pool_x, preds_x, FAMILY, 600)
    # 5. Controles en sellado X: revuelto mismos bytes, constante
    perm_cells = CELLS[:]
    random.Random(31337 + seed).shuffle(perm_cells)
    shuffled_legal_x = legality_accuracy(adopted, qs_x, perm=perm_cells)
    constant_legal_x = 100.0 * sum(1 for q in qs_x if q[3]) / len(qs_x)
    return {
        "seed": seed,
        "doubt_start": doubt[0], "doubt_end": doubt[-1],
        "doubt_curve": doubt,
        "labels_active": labels_active,
        "labels_passive": labels_passive,
        "passive_unique": len(alive_p) == 1,
        "elaborated_true": elaborated == TRUE_OLD,
        "artefact_bytes": len(artefact),
        "heir_legal_old": heir_legal_old,
        "heir_forced_old": heir_forced_old,
        "frozen_legal_x": frozen_legal_x,
        "adopted_mask": adopted,
        "labels_correction": labels_corr,
        "doubt_correction": doubt_corr,
        "alive_correction": alive_corr,
        "corr_legal_x": corr_legal_x,
        "corr_forced_x": corr_forced_x,
        "bits_changed": bits_changed,
        "rollback_unchanged": adopted_old == heir_mask,
        "labels_rollback": labels_rb,
        "rollback_legal_old": rollback_legal,
        "labels_relearn_x": labels_relearn,
        "relearn_true": len(alive_x) == 1 and FAMILY[alive_x[0]] == TRUE_X,
        "shuffled_legal_x": shuffled_legal_x,
        "constant_legal_x": constant_legal_x,
    }


def main():
    t0 = time.time()
    rows = [run_seed(s) for s in range(10)]
    again = run_seed(0)
    det = all(again[k] == rows[0][k] for k in rows[0])

    def mean(k):
        return sum(r[k] for r in rows) / len(rows)

    m = {k: mean(k) for k in (
        "labels_active", "labels_passive", "heir_legal_old",
        "heir_forced_old", "frozen_legal_x", "corr_legal_x",
        "corr_forced_x", "labels_correction", "labels_rollback",
        "rollback_legal_old", "labels_relearn_x",
        "shuffled_legal_x", "constant_legal_x")}
    clauses = {
        "1_duda": (all(r["doubt_start"] > 1 and r["doubt_end"] == 1
                       and r["elaborated_true"] for r in rows)
                   and m["labels_active"] <= 100
                   and m["labels_active"] <= 0.5 * m["labels_passive"]),
        "2_herencia": m["heir_legal_old"] >= 95 and m["heir_forced_old"] >= 95,
        "3_deriva_correccion": (m["corr_legal_x"] >= 95
                                and m["corr_forced_x"] >= 90
                                and m["corr_legal_x"] - m["frozen_legal_x"] >= 10),
        "4_coste_rollback": (m["labels_correction"] <= 48
                             and all(r["bits_changed"] == 1 for r in rows)
                             and all(r["rollback_unchanged"] for r in rows)
                             and m["rollback_legal_old"] >= 95),
        "5_controles_I": (m["shuffled_legal_x"] <= 65
                          and m["constant_legal_x"] <= 65 and det),
    }
    n_pass = sum(clauses.values())
    verdict = ("POSITIVO" if n_pass == 5 else
               "PARCIAL" if clauses["1_duda"] and clauses["2_herencia"]
               else "NEGATIVO")
    out = {
        "means": m, "clauses": clauses, "verdict": verdict,
        "clauses_passed": f"{n_pass}/5",
        "I": (m["corr_legal_x"] - m["shuffled_legal_x"]) / 8 * 1000,
        "bytes_travelling": 8,
        "determinism_identical": det,
        "cpu_seconds": time.time() - t0,
        "rows": rows,
    }
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in
                      ("means", "clauses", "verdict", "clauses_passed",
                       "I", "determinism_identical", "cpu_seconds")},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

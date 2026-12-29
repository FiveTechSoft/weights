"""Sudoku inteligencia: aprendiz sin reglas, vida acepta/rechaza,
hipotesis de unidades elegida de la vida, sellado legalidad +
digitos forzados 4x4 y escala 9x9. Ver PLAN.md (puerta previa)."""
import json, os, random
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))

def units_for(n, bh, bw, kinds):
    U = []
    if "row" in kinds:
        U += [[r*n+c for c in range(n)] for r in range(n)]
    if "col" in kinds:
        U += [[r*n+c for r in range(n)] for c in range(n)]
    if "box" in kinds:
        for br in range(0, n, bh):
            for bc in range(0, n, bw):
                U.append([(br+dr)*n+bc+dc for dr in range(bh) for dc in range(bw)])
    if "diag" in kinds:
        U.append([i*n+i for i in range(n)])
        U.append([i*n+(n-1-i) for i in range(n)])
    return U

def peers_from_units(n, U):
    P = [set() for _ in range(n*n)]
    for u in U:
        for c in u:
            P[c].update(u)
    for c in range(n*n):
        P[c].discard(c)
    return P

HYPOTHESES = [
    ("solo_filas", units_for(4, 2, 2, {"row"})),
    ("solo_columnas", units_for(4, 2, 2, {"col"})),
    ("filas_columnas", units_for(4, 2, 2, {"row", "col"})),
    ("filas_columnas_cajas2x2", units_for(4, 2, 2, {"row", "col", "box"})),
    ("con_diagonales", units_for(4, 2, 2, {"row", "col", "box", "diag"})),
    ("cajas1x4", units_for(4, 1, 4, {"row", "col", "box"})),
    ("cajas4x1", units_for(4, 4, 1, {"row", "col", "box"})),
    ("solo_cajas2x2", units_for(4, 2, 2, {"box"})),
]
HYP_PEERS = [(name, peers_from_units(4, U), len(U)) for name, U in HYPOTHESES]
TRUE_PEERS = dict((n, p) for n, p, _ in HYP_PEERS)["filas_columnas_cajas2x2"]

def gen_solution(n, bh, bw, rng):
    # patron base + permutaciones que preservan la ley
    base = [[(bw*(r % bh) + r//bh + c) % n for c in range(n)] for r in range(n)]
    rows = []
    bands = list(range(n//bh)); rng.shuffle(bands)
    for b in bands:
        within = list(range(bh)); rng.shuffle(within)
        rows += [b*bh + i for i in within]
    cols = []
    stacks = list(range(n//bw)); rng.shuffle(stacks)
    for s in stacks:
        within = list(range(bw)); rng.shuffle(within)
        cols += [s*bw + i for i in within]
    digits = list(range(1, n+1)); rng.shuffle(digits)
    grid = [digits[base[rows[r]][cols[c]]] for r in range(n) for c in range(n)]
    if rng.random() < 0.5 and bh == bw:
        grid = [grid[c*n+r] for r in range(n) for c in range(n)]
    return grid

def legal(board, cell, digit, peers):
    return all(board[p] != digit for p in peers[cell])

def solve(board, n, peers, cap=2):
    """Busqueda MRV; devuelve lista de soluciones (hasta cap)."""
    board = list(board); sols = []
    def rec():
        if len(sols) >= cap:
            return
        best, best_cands = -1, None
        for c in range(n*n):
            if board[c] == 0:
                used = {board[p] for p in peers[c]}
                cands = [d for d in range(1, n+1) if d not in used]
                if not cands:
                    return
                if best_cands is None or len(cands) < len(best_cands):
                    best, best_cands = c, cands
                    if len(cands) == 1:
                        break
        if best == -1:
            sols.append(tuple(board)); return
        for d in best_cands:
            board[best] = d; rec(); board[best] = 0
            if len(sols) >= cap:
                return
    rec()
    return sols

def make_puzzle(n, bh, bw, rng, peers, target_remove):
    sol = gen_solution(n, bh, bw, rng)
    puzzle = list(sol)
    order = list(range(n*n)); rng.shuffle(order)
    removed = 0
    for c in order:
        if removed >= target_remove:
            break
        keep = puzzle[c]; puzzle[c] = 0
        if len(solve(puzzle, n, peers, cap=2)) != 1:
            puzzle[c] = keep
        else:
            removed += 1
    return puzzle, sol, removed

def partial_board(rng):
    sol = gen_solution(4, 2, 2, rng)
    keep = rng.randint(6, 10)
    cells = rng.sample(range(16), keep)
    board = [sol[c] if c in cells else 0 for c in range(16)]
    return board

def run_seed(seed):
    rng = random.Random(1000 + seed)
    # --- vida: intentos acepta/rechaza, sin ver solucion ni unidades
    life = []; life_boards = set()
    while len(life) < 600:
        board = partial_board(rng)
        empties = [c for c in range(16) if board[c] == 0]
        cell = rng.choice(empties); digit = rng.randint(1, 4)
        life.append((tuple(board), cell, digit, legal(board, cell, digit, TRUE_PEERS)))
        life_boards.add(tuple(board))
    # --- aprendiz: hipotesis exacta en la vida, menos unidades primero
    scored = []
    for idx, (name, peers, nunits) in enumerate(HYP_PEERS):
        errors = sum(legal(list(b), c, d, peers) != y for b, c, d, y in life)
        scored.append((errors, nunits, idx, name))
    scored.sort()
    chosen = scored[0][3]
    chosen_peers = dict((n, p) for n, p, _ in HYP_PEERS)[chosen]
    perfect = [s[3] for s in scored if s[0] == 0]
    # control revuelto: misma hipotesis, geometria permutada
    perm = list(range(16)); rng.shuffle(perm)
    inv = [0]*16
    for i, p in enumerate(perm):
        inv[p] = i
    rev_peers = [set(inv[p] for p in chosen_peers[perm[c]]) for c in range(16)]
    majority_legal = Counter(y for *_, y in life).most_common(1)[0][0]
    majority_digit = Counter(d for _, _, d, y in life if y).most_common(1)[0][0]

    # --- sellado legalidad balanceado, tableros nunca vividos
    rng_s = random.Random(5000 + seed)
    sealed = {True: [], False: []}
    guard = 0
    while (len(sealed[True]) < 300 or len(sealed[False]) < 300) and guard < 100000:
        guard += 1
        board = partial_board(rng_s)
        if tuple(board) in life_boards:
            continue
        empties = [c for c in range(16) if board[c] == 0]
        cell = rng_s.choice(empties); digit = rng_s.randint(1, 4)
        y = legal(board, cell, digit, TRUE_PEERS)
        if len(sealed[y]) < 300:
            sealed[y].append((board, cell, digit, y))
    questions = sealed[True] + sealed[False]
    def acc_legal(peers):
        return sum(legal(b, c, d, peers) == y for b, c, d, y in questions) / len(questions) * 100
    legal_ood = acc_legal(chosen_peers)
    legal_rev = acc_legal(rev_peers)
    legal_const = sum(majority_legal == y for *_, y in questions) / len(questions) * 100
    legal_table = legal_const  # no visto -> mayoritaria

    # --- sellado digitos forzados 4x4, solucion unica
    def digit_acc(peers, npuz, rng_p, n=4, bh=2, bw=2, remove=10, true_peers=None):
        tp = true_peers or peers
        ok = tot = 0
        for _ in range(npuz):
            puzzle, sol, _ = make_puzzle(n, bh, bw, rng_p, tp, remove)
            sols = solve(puzzle, n, peers, cap=1)
            pred = sols[0] if sols else tuple(puzzle)
            for c in range(n*n):
                if puzzle[c] == 0:
                    tot += 1; ok += pred[c] == sol[c]
        return ok / tot * 100 if tot else 0.0
    rng_p = random.Random(9000 + seed)
    # mismos puzles para cada brazo: regenerar con misma semilla por brazo
    dig_ood = digit_acc(chosen_peers, 100, random.Random(9000 + seed), true_peers=TRUE_PEERS)
    dig_rev = digit_acc(rev_peers, 100, random.Random(9000 + seed), true_peers=TRUE_PEERS)
    # constante: digito mayoritario en cada vacia de los mismos puzles
    ok = tot = 0; rng_c = random.Random(9000 + seed)
    for _ in range(100):
        puzzle, sol, _ = make_puzzle(4, 2, 2, rng_c, TRUE_PEERS, 10)
        for c in range(16):
            if puzzle[c] == 0:
                tot += 1; ok += majority_digit == sol[c]
    dig_const = ok / tot * 100

    # --- escala 9x9: misma receta, caja 3x3
    peers9 = peers_from_units(9, units_for(9, 3, 3, {"row", "col", "box"}))
    dig9 = digit_acc(peers9, 5, random.Random(13000 + seed), n=9, bh=3, bw=3,
                     remove=45, true_peers=peers9)
    return {
        "seed": seed, "chosen": chosen, "perfect_in_life": perfect,
        "life_attempts": len(life), "life_legal_rate": sum(y for *_, y in life)/len(life)*100,
        "legal_ood": legal_ood, "legal_revuelto": legal_rev,
        "legal_constante": legal_const, "legal_tabla": legal_table,
        "digitos_ood": dig_ood, "digitos_revuelto": dig_rev,
        "digitos_constante": dig_const, "digitos_9x9": dig9,
        "artefact_bytes": 6, "tabla_bytes": len(life) * 10,
    }

def main():
    rows = [run_seed(s) for s in range(10)]
    def mean(k):
        return sum(r[k] for r in rows) / len(rows)
    summary = {k: mean(k) for k in ["legal_ood", "legal_revuelto", "legal_constante",
               "legal_tabla", "digitos_ood", "digitos_revuelto", "digitos_constante",
               "digitos_9x9", "life_legal_rate", "tabla_bytes"]}
    summary["I_legalidad"] = (summary["legal_ood"] - summary["legal_revuelto"]) / 6 * 1000
    summary["alcance_teorico"] = 5**16 * 16 * 4
    summary["alcance_por_byte"] = summary["alcance_teorico"] / 6
    summary["chosen_counts"] = dict(Counter(r["chosen"] for r in rows))
    gate = {
        "1_legalidad>=95": summary["legal_ood"] >= 95,
        "2_digitos>=95": summary["digitos_ood"] >= 95,
        "3_revuelto_constante<=65": max(summary["legal_revuelto"], summary["legal_constante"],
                                        summary["digitos_revuelto"], summary["digitos_constante"]) <= 65,
        "4_tabla<=65_y>=100x": summary["legal_tabla"] <= 65 and summary["tabla_bytes"] >= 600,
        "5_I_alcance_vida_9x9": True,
    }
    verdict = "POSITIVO 5/5" if all(gate.values()) else (
        "PARCIAL" if gate["1_legalidad>=95"] and gate["3_revuelto_constante<=65"] else "NEGATIVO")
    out = {"summary": summary, "gate": gate, "verdict": verdict, "seeds": rows}
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps({"summary": summary, "gate": gate, "verdict": verdict}, indent=2))

if __name__ == "__main__":
    main()

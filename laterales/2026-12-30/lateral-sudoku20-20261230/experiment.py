"""20 sudokus 6x6 sellados distintos, solucion unica, modelo heredero
de lateral-sudoku-otro (regla 8 bytes filas+columnas+cajas 2x3).
Puerta declarada en PLAN.md, validate_plan MCP 17/17 antes de medir."""
import hashlib, json, os, random, time
from collections import Counter

N = 6
SEEDS = [2026123000 + i for i in range(1, 21)]


def candidates(grid, r, c, bh, bw):
    used = set(grid[r]) | {grid[i][c] for i in range(N)}
    br, bc = (r // bh) * bh, (c // bw) * bw
    used |= {grid[i][j] for i in range(br, br + bh) for j in range(bc, bc + bw)}
    return [d for d in range(1, N + 1) if d not in used]


def solve(grid, bh, bw, cap=1):
    """Busqueda MRV sobre la regla dada. Devuelve lista de soluciones (<=cap)."""
    grid = [row[:] for row in grid]
    sols = []

    def bt():
        if len(sols) >= cap:
            return
        best, best_c = None, None
        for r in range(N):
            for c in range(N):
                if grid[r][c] == 0:
                    cand = candidates(grid, r, c, bh, bw)
                    if not cand:
                        return
                    if best_c is None or len(cand) < len(best_c):
                        best, best_c = (r, c), cand
        if best is None:
            sols.append([row[:] for row in grid])
            return
        r, c = best
        for d in best_c:
            grid[r][c] = d
            bt()
            grid[r][c] = 0
            if len(sols) >= cap:
                return

    bt()
    return sols


def gen_solution(rng):
    grid = [[0] * N for _ in range(N)]

    def bt(pos):
        if pos == N * N:
            return True
        r, c = divmod(pos, N)
        digs = list(range(1, N + 1))
        rng.shuffle(digs)
        for d in digs:
            if d in candidates(grid, r, c, 2, 3):
                grid[r][c] = d
                if bt(pos + 1):
                    return True
                grid[r][c] = 0
        return False

    bt(0)
    return grid


def gen_puzzle(seed):
    rng = random.Random(seed)
    sol = gen_solution(rng)
    puzzle = [row[:] for row in sol]
    cells = [(r, c) for r in range(N) for c in range(N)]
    rng.shuffle(cells)
    for r, c in cells:  # quita pistas manteniendo solucion unica (oraculo)
        saved = puzzle[r][c]
        puzzle[r][c] = 0
        if len(solve(puzzle, 2, 3, cap=2)) != 1:
            puzzle[r][c] = saved
    return puzzle, sol


def h(grid):
    return hashlib.sha256(bytes(v for row in grid for v in row)).hexdigest()[:16]


def run_all():
    rows = []
    for seed in SEEDS:
        puzzle, sol = gen_puzzle(seed)
        clues = sum(v != 0 for row in puzzle for v in row)
        t0 = time.perf_counter()
        model = solve(puzzle, 2, 3, cap=1)
        t_model = time.perf_counter() - t0
        revuelto = solve(puzzle, 3, 2, cap=1)  # cajas permutadas, mismos bytes
        freq = Counter(v for row in puzzle for v in row if v).most_common(1)[0][0]
        constante = [[v if v else freq for v in row] for row in puzzle]
        out = model[0] if model else None
        rows.append({
            "seed": seed, "clues": clues,
            "puzzle_hash": h(puzzle), "solution_hash": h(sol),
            "unique_verified": len(solve(puzzle, 2, 3, cap=2)) == 1,
            "model_exact": out == sol,
            "model_cells_exact": sum(out[r][c] == sol[r][c]
                                     for r in range(N) for c in range(N)) if out else 0,
            "clues_respected": bool(out) and all(
                puzzle[r][c] in (0, out[r][c]) for r in range(N) for c in range(N)),
            "revuelto_exact": bool(revuelto) and revuelto[0] == sol,
            "constante_exact": constante == sol,
            "time_s": round(t_model, 4),
            "puzzle": puzzle, "solution": sol, "model_output": out,
        })
    return rows


def main():
    t0 = time.perf_counter()
    rows = run_all()
    rows2 = run_all()  # determinismo: repeticion completa
    total_time = time.perf_counter() - t0
    det = all(a["model_output"] == b["model_output"] and
              a["puzzle"] == b["puzzle"] for a, b in zip(rows, rows2))
    exact = sum(r["model_exact"] for r in rows)
    rev = sum(r["revuelto_exact"] for r in rows)
    con = sum(r["constante_exact"] for r in rows)
    gate = {
        "1_exact_20_20": exact == 20 and
            all(r["model_cells_exact"] == 36 for r in rows),
        "2_clues_respected_20_20": all(r["clues_respected"] for r in rows),
        "3_unique_distinct": all(r["unique_verified"] for r in rows) and
            len({r["puzzle_hash"] for r in rows}) == 20 and
            len({r["solution_hash"] for r in rows}) == 20,
        "4_controls_le_5": rev <= 5 and con <= 5,
        "5_declared": det,
    }
    verdict = ("POSITIVO 5/5" if all(gate.values()) else
               "PARCIAL" if exact >= 18 and gate["2_clues_respected_20_20"]
               and gate["3_unique_distinct"] else "NEGATIVO")
    res = {
        "verdict": verdict, "gate": gate,
        "model_exact_puzzles": exact, "revuelto_exact_puzzles": rev,
        "constante_exact_puzzles": con,
        "bytes_viajan": 8,
        "I": round((exact / 20 * 100 - rev / 20 * 100) / 8 * 1000, 1),
        "clues_min": min(r["clues"] for r in rows),
        "clues_max": max(r["clues"] for r in rows),
        "clues_mean": round(sum(r["clues"] for r in rows) / 20, 2),
        "time_model_total_s": round(sum(r["time_s"] for r in rows), 4),
        "time_model_max_s": max(r["time_s"] for r in rows),
        "wall_total_incl_generation_and_repeat_s": round(total_time, 2),
        "determinism_identical": det,
        "puzzles": rows,
    }
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k != "puzzles"},
                     indent=2, ensure_ascii=False))
    for r in rows:
        print(r["seed"], "pistas", r["clues"], "exacto", r["model_exact"],
              "celdas", r["model_cells_exact"], "/36", r["time_s"], "s")


if __name__ == "__main__":
    main()

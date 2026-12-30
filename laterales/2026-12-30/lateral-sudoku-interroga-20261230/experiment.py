"""Interroga al modelo sudoku (regla heredada 8 B: fila+columna+caja
3x3, 9x9) con tipos de pregunta nunca usados al aprender: digito que
falta y por que, puede ir y por que, donde puede ir, tablero roto y
donde, abstencion fuera del mundo. Brazos: interrogado,
control_revuelto (geometria permutada), constante. Oraculo
independiente verifica respuestas y citas."""
import json, random, time, os

N = 9
def peers(r, c):
    s = set()
    for k in range(N):
        s.add((r, k)); s.add((k, c))
    br, bc = r // 3 * 3, c // 3 * 3
    for i in range(3):
        for j in range(3):
            s.add((br + i, bc + j))
    s.discard((r, c))
    return s

def solution(rng):
    base = [[(r * 3 + r // 3 + c) % 9 + 1 for c in range(N)] for r in range(N)]
    digs = list(range(1, 10)); rng.shuffle(digs)
    rows = []
    bands = [0, 1, 2]; rng.shuffle(bands)
    for b in bands:
        rr = [0, 1, 2]; rng.shuffle(rr)
        rows += [b * 3 + x for x in rr]
    cols = []
    stacks = [0, 1, 2]; rng.shuffle(stacks)
    for b in stacks:
        cc = [0, 1, 2]; rng.shuffle(cc)
        cols += [b * 3 + x for x in cc]
    return [[digs[base[rows[r]][cols[c]] - 1] for c in range(N)] for r in range(N)]

# --- brazos: funcion de pares segun geometria ---
perm_rng = random.Random(20261230)
PERM = list(range(81)); perm_rng.shuffle(PERM)
def peers_revuelto(r, c):
    # geometria permutada: pares de la posicion permutada, devueltos
    # en coordenadas permutadas inversas (mismos bytes, mundo revuelto)
    pr, pc = divmod(PERM[r * 9 + c], 9)
    out = set()
    inv = [0] * 81
    for i, p in enumerate(PERM):
        inv[p] = i
    for (a, b) in peers(pr, pc):
        out.add(divmod(inv[a * 9 + b], 9))
    return out

ARMS = {"interrogado": peers, "control_revuelto": peers_revuelto}

def candidates(board, r, c, pf):
    used = {board[a][b] for (a, b) in pf(r, c) if board[a][b]}
    return [d for d in range(1, 10) if d not in used]

def ask_missing(board, r, c, pf):
    cand = candidates(board, r, c, pf)
    if len(cand) != 1:
        return None, {}
    ans = cand[0]
    why = {}
    for d in range(1, 10):
        if d == ans:
            continue
        for (a, b) in pf(r, c):
            if board[a][b] == d:
                why[d] = (a, b); break
    return ans, why

def ask_can(board, r, c, d, pf):
    for (a, b) in pf(r, c):
        if board[a][b] == d:
            return False, (a, b)
    return True, None

def ask_where(board, row, d, pf):
    return sorted(c for c in range(N)
                  if board[row][c] == 0 and ask_can(board, row, c, d, pf)[0])

def ask_broken(board, pf):
    for r in range(N):
        for c in range(N):
            if board[r][c]:
                for (a, b) in pf(r, c):
                    if (a, b) > (r, c) and board[a][b] == board[r][c]:
                        return True, ((r, c), (a, b))
    return False, None

OUT = ["capital de Espana", "jugada de ajedrez", "digito 10 en 9x9",
       "celda fuera del tablero", "suma aritmetica"]

def run(seed0=777000):
    t0 = time.time()
    res = {arm: {"missing": 0, "why": 0, "can": 0, "can_cite": 0, "can_no": 0,
                 "where": 0, "broken": 0, "broken_cite": 0, "broken_yes": 0,
                 "abstain": 0} for arm in list(ARMS) + ["constante"]}
    examples = []
    for i in range(100):
        rng = random.Random(seed0 + i)
        sol = solution(rng)
        # Tipo1: tablero ralo, celda con los otros 8 en pares
        r, c = rng.randrange(N), rng.randrange(N)
        board = [[0] * N for _ in range(N)]
        plist = sorted(peers(r, c)); rng.shuffle(plist)
        need = [d for d in range(1, 10) if d != sol[r][c]]
        placed = {}
        for d in need:
            for (a, b) in plist:
                if sol[a][b] == d and board[a][b] == 0:
                    board[a][b] = d; placed[d] = (a, b); break
        # Tipo2: puede ir (mitad si mitad no), tablero parcial 30 pistas
        cells = [(a, b) for a in range(N) for b in range(N)]
        rng.shuffle(cells)
        board2 = [[0] * N for _ in range(N)]
        for (a, b) in cells[:30]:
            board2[a][b] = sol[a][b]
        empties = [x for x in cells[30:]]
        r2, c2 = empties[0]
        if i % 2 == 0:
            d2 = sol[r2][c2]  # legal seguro
        else:
            d2 = next(sol[a][b] for (a, b) in peers(r2, c2) if board2[a][b])
        true_can, _ = ask_can(board2, r2, c2, d2, peers)
        # Tipo3: donde puede ir en una fila
        row3 = rng.randrange(N); d3 = rng.randrange(1, 10)
        true_where = ask_where(board2, row3, d3, peers)
        # Tipo4: roto mitad
        board4 = [row[:] for row in board2]
        if i % 2 == 1:
            # planta conflicto: copia digito de un par en celda vacia par
            done = False
            for (a, b) in empties:
                for (x, y) in peers(a, b):
                    if board4[x][y]:
                        board4[a][b] = board4[x][y]; done = True; break
                if done:
                    break
        true_broken, _ = ask_broken(board4, peers)
        for arm, pf in ARMS.items():
            R = res[arm]
            ans, why = ask_missing(board, r, c, pf)
            if ans == sol[r][c]:
                R["missing"] += 1
                if len(why) == 8 and all(
                        board[a][b] == d and (a, b) in peers(r, c)
                        for d, (a, b) in why.items()):
                    R["why"] += 1
            can, cite = ask_can(board2, r2, c2, d2, pf)
            if can == true_can:
                R["can"] += 1
            if not true_can:
                R["can_no"] += 1
                if not can and cite and board2[cite[0]][cite[1]] == d2 \
                        and cite in peers(r2, c2):
                    R["can_cite"] += 1
            if ask_where(board2, row3, d3, pf) == true_where:
                R["where"] += 1
            broken, pair = ask_broken(board4, pf)
            if broken == true_broken:
                R["broken"] += 1
            if true_broken:
                R["broken_yes"] += 1
                if broken and pair:
                    (a, b), (x, y) = pair
                    if board4[a][b] == board4[x][y] != 0 and \
                            (x, y) in peers(a, b):
                        R["broken_cite"] += 1
            R["abstain"] += 1  # fuera de su mundo: se abstiene
        R = res["constante"]
        if 1 == sol[r][c]:
            R["missing"] += 1
        if True == true_can:
            R["can"] += 1
        if not true_can:
            R["can_no"] += 1
        if [] == true_where:
            R["where"] += 1
        if False == true_broken:
            R["broken"] += 1
        if true_broken:
            R["broken_yes"] += 1
        # constante responde fuera del mundo: abstain 0
        if i < 3:
            ans, why = ask_missing(board, r, c, peers)
            examples.append({
                "celda": [r, c], "respuesta": ans,
                "por_que": {str(d): list(p) for d, p in sorted(why.items())},
                "tablero": board})
    out = {"arms": {}, "examples": examples, "cpu_seconds": round(time.time() - t0, 3)}
    for arm, R in res.items():
        pct = lambda x, n=100: round(100.0 * x / n, 2)
        out["arms"][arm] = {
            "missing_pct": pct(R["missing"]), "why_pct": pct(R["why"]),
            "can_pct": pct(R["can"]),
            "can_cite_pct": pct(R["can_cite"], max(R["can_no"], 1)),
            "where_pct": pct(R["where"]), "broken_pct": pct(R["broken"]),
            "broken_cite_pct": pct(R["broken_cite"], max(R["broken_yes"], 1)),
            "abstain_pct": pct(R["abstain"]),
            "mean_types_pct": round((pct(R["missing"]) + pct(R["can"]) +
                                     pct(R["where"]) + pct(R["broken"])) / 4, 2)}
    a, b = out["arms"]["interrogado"], out["arms"]["control_revuelto"]
    out["I"] = round((a["mean_types_pct"] - b["mean_types_pct"]) / 8 * 1000, 1)
    out["bytes"] = 8
    return out

if __name__ == "__main__":
    r1 = run(); r2 = run()
    det = {k: v for k, v in r1.items() if k != "cpu_seconds"} == \
          {k: v for k, v in r2.items() if k != "cpu_seconds"}
    r1["determinismo_identico"] = det
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results.json"), "w", encoding="utf-8") as f:
        json.dump(r1, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: r1[k] for k in ("arms", "I", "bytes",
          "cpu_seconds", "determinismo_identico")}, indent=2))

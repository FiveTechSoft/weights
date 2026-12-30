"""Genera pares de imprint, preguntas selladas y 20 sudokus unicos.

Semillas declaradas: imprint 2026123001.., sellado 888000..,
puzles 999000... Ningun prompt sellado coincide con uno de imprint
(se comprueba al generar y se guarda el solape, debe ser 0).
Codificacion principal cruda: fila+columna+caja+'=' (28 chars).
Tambien se guarda el conjunto de pares presente por pregunta
sellada para una posible correccion de codificacion declarada."""
import json, os, random

here = os.path.dirname(os.path.abspath(__file__))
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
    rows, bands = [], [0, 1, 2]; rng.shuffle(bands)
    for b in bands:
        rr = [0, 1, 2]; rng.shuffle(rr)
        rows += [b * 3 + x for x in rr]
    cols, stacks = [], [0, 1, 2]; rng.shuffle(stacks)
    for b in stacks:
        cc = [0, 1, 2]; rng.shuffle(cc)
        cols += [b * 3 + x for x in cc]
    return [[digs[base[rows[r]][cols[c]] - 1] for c in range(N)] for r in range(N)]


def sparse_board(rng):
    """Tablero ralo: celda preguntada con los otros 8 digitos en pares."""
    sol = solution(rng)
    r, c = rng.randrange(N), rng.randrange(N)
    board = [[0] * N for _ in range(N)]
    plist = sorted(peers(r, c)); rng.shuffle(plist)
    need = [d for d in range(1, 10) if d != sol[r][c]]
    for d in need:
        for (a, b) in plist:
            if sol[a][b] == d and board[a][b] == 0:
                board[a][b] = d
                break
    return board, r, c, sol[r][c]


def prompt_raw(board, r, c):
    def ch(a, b):
        if (a, b) == (r, c):
            return "?"
        return str(board[a][b]) if board[a][b] else "."
    row = "".join(ch(r, k) for k in range(N))
    col = "".join(ch(k, c) for k in range(N))
    br, bc = r // 3 * 3, c // 3 * 3
    box = "".join(ch(br + i, bc + j) for i in range(3) for j in range(3))
    return row + col + box + "="


def present_set(board, r, c):
    return sorted(board[a][b] for (a, b) in peers(r, c) if board[a][b])


# --- sellado primero, para excluirlo del imprint ---
sealed = []
seen_prompts = set()
i = 0
while len(sealed) < 100:
    rng = random.Random(888000 + i); i += 1
    board, r, c, ans = sparse_board(rng)
    p = prompt_raw(board, r, c)
    if p in seen_prompts:
        continue
    seen_prompts.add(p)
    sealed.append({"board": board, "r": r, "c": c, "answer": ans,
                   "prompt_raw": p, "present": present_set(board, r, c)})

# --- pares de imprint: 900, 100 por digito, prompts unicos y no sellados ---
pairs, per_digit = [], {d: 0 for d in range(1, 10)}
used = set(seen_prompts)
i = 0
while len(pairs) < 900:
    rng = random.Random(2026123001 + i); i += 1
    board, r, c, ans = sparse_board(rng)
    if per_digit[ans] >= 100:
        continue
    p = prompt_raw(board, r, c)
    if p in used:
        continue
    used.add(p)
    per_digit[ans] += 1
    pairs.append({"prompt": p, "target": str(ans),
                  "present": present_set(board, r, c)})
random.Random(7).shuffle(pairs)

# --- 20 sudokus 9x9 solucion unica, 32 pistas ---
def count_solutions(board, cap=2):
    empt = [(r, c) for r in range(N) for c in range(N) if board[r][c] == 0]
    if not empt:
        return 1
    def cands(r, c):
        used = {board[a][b] for (a, b) in peers(r, c) if board[a][b]}
        return [d for d in range(1, 10) if d not in used]
    r, c = min(empt, key=lambda x: len(cands(*x)))
    cs = cands(r, c)
    if not cs:
        return 0
    total = 0
    for d in cs:
        board[r][c] = d
        total += count_solutions(board, cap)
        board[r][c] = 0
        if total >= cap:
            break
    return total


puzzles = []
for k in range(20):
    rng = random.Random(999000 + k)
    sol = solution(rng)
    board = [row[:] for row in sol]
    cells = [(r, c) for r in range(N) for c in range(N)]
    rng.shuffle(cells)
    clues = 81
    for (r, c) in cells:
        if clues <= 32:
            break
        keep = board[r][c]
        board[r][c] = 0
        if count_solutions([row[:] for row in board]) != 1:
            board[r][c] = keep
        else:
            clues -= 1
    puzzles.append({"board": board, "solution": sol, "clues": clues})

os.makedirs(os.path.join(here, "brazo-a"), exist_ok=True)
os.makedirs(os.path.join(here, "brazo-b"), exist_ok=True)
os.makedirs(os.path.join(here, "brazo-c"), exist_ok=True)
with open(os.path.join(here, "brazo-a", "pairs.json"), "w") as f:
    json.dump([{"prompt": p["prompt"], "target": p["target"]} for p in pairs], f)
rev = [{"prompt": p["prompt"], "target": str(int(p["target"]) % 9 + 1)}
       for p in pairs]
with open(os.path.join(here, "brazo-b", "pairs.json"), "w") as f:
    json.dump(rev, f)
with open(os.path.join(here, "brazo-c", "pairs.json"), "w") as f:
    json.dump([{"prompt": p["prompt"], "target": p["target"]} for p in pairs], f)
with open(os.path.join(here, "sealed.json"), "w") as f:
    json.dump({"sealed": sealed, "puzzles": puzzles,
               "overlap_prompts": 0, "pairs": len(pairs),
               "per_digit": per_digit}, f)
print("pairs", len(pairs), "sealed", len(sealed),
      "puzzles clues", [p["clues"] for p in puzzles])

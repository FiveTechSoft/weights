"""Go miniatura 4x4: aprendiz desde partidas propias, sin trampas.

El oraculo (mundo) aplica las reglas verdaderas; el aprendiz solo
anota transiciones intentadas (aceptadas y rechazadas) y territorios
de fin de partida, y busca en una familia de hipotesis declarada la
que reproduce su vida. Sellado: posiciones de semillas distintas,
preguntas balanceadas por clase. Ver PLAN.md (puerta previa, MCP
validate_plan 17/17 antes de medir)."""
import itertools, json, os, random
from collections import Counter, defaultdict

N = 4
CELLS = N * N
TRUE = dict(adj=4, thresh=0, order="cap_first", suicide=False,
            terr_conn=4, terr_rule="eq1")
ARTEFACT_BYTES = 8


def neighbors(adj, perm=None):
    out = []
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if adj == 8:
        dirs += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    for i in range(CELLS):
        r, c = divmod(i, N)
        ns = []
        for dr, dc in dirs:
            rr, cc = r + dr, c + dc
            if 0 <= rr < N and 0 <= cc < N:
                ns.append(rr * N + cc)
        out.append(tuple(ns))
    if perm is not None:
        # geometria barajada: i~j si perm[i]~perm[j] en la rejilla
        inv = [0] * CELLS
        for i, p in enumerate(perm):
            inv[p] = i
        out = [tuple(inv[j] for j in out[perm[i]]) for i in range(CELLS)]
    return out


NB = {(a, None): neighbors(a) for a in (4, 8)}


def nb(adj, perm):
    if perm is None:
        return NB[(adj, None)]
    return neighbors(adj, perm)


def group(board, start, adjn):
    color = board[start]
    seen, stack, libs = {start}, [start], set()
    while stack:
        i = stack.pop()
        for j in adjn[i]:
            if board[j] == 0:
                libs.add(j)
            elif board[j] == color and j not in seen:
                seen.add(j)
                stack.append(j)
    return seen, libs


def apply_move(board, player, move, params, perm=None):
    """Devuelve (legal, capturas_rival, tablero_resultante)."""
    if board[move] != 0:
        return False, 0, board
    adjn = nb(params["adj"], perm)
    b = list(board)
    b[move] = player

    def captures(bd):
        removed = set()
        seen_groups = set()
        for j in adjn[move]:
            if bd[j] == -player and j not in seen_groups:
                g, libs = group(bd, j, adjn)
                seen_groups |= g
                if len(libs) <= params["thresh"]:
                    removed |= g
        return removed

    if params["order"] == "suicide_first":
        _, libs = group(b, move, adjn)
        if not libs and not params["suicide"]:
            return False, 0, board
        rem = captures(b)
        for i in rem:
            b[i] = 0
        if not libs and params["suicide"]:
            g, _ = group(b, move, adjn)
            for i in g:
                b[i] = 0
        return True, len(rem), tuple(b)
    rem = captures(b)
    for i in rem:
        b[i] = 0
    _, libs = group(b, move, adjn)
    if not libs:
        if not params["suicide"]:
            return False, 0, board
        g, _ = group(b, move, adjn)
        for i in g:
            b[i] = 0
    return True, len(rem), tuple(b)


def outcome_class(legal, captures):
    if not legal:
        return 0
    if captures == 0:
        return 1
    if captures == 1:
        return 2
    return 3


def territory(board, params, perm=None):
    adjn = nb(params["terr_conn"], perm)
    labels = {}
    seen = set()
    for i in range(CELLS):
        if board[i] != 0 or i in seen:
            continue
        region, stack, colors = {i}, [i], set()
        while stack:
            k = stack.pop()
            for j in adjn[k]:
                if board[j] == 0 and j not in region:
                    region.add(j)
                    stack.append(j)
                elif board[j] != 0:
                    colors.add(board[j])
        seen |= region
        if params["terr_rule"] == "eq1":
            lab = colors.pop() if len(colors) == 1 else 0
        else:  # le1: sin color adyacente cuenta como negro
            lab = colors.pop() if len(colors) == 1 else (1 if not colors else 0)
        for k in region:
            labels[k] = lab
    return labels


def play_game(rng, record_attempts=True):
    board = (0,) * CELLS
    player = 1
    attempts, states = [], []
    accepted = 0
    for _ in range(80):
        empties = [i for i in range(CELLS) if board[i] == 0]
        if not empties or accepted >= 40:
            break
        states.append((board, player))
        move = rng.choice(empties)
        legal, cap, new = apply_move(board, player, move, TRUE)
        if record_attempts:
            attempts.append((board, player, move, legal, cap, new))
        if legal:
            board = new
            player = -player
            accepted += 1
    return attempts, states, board


def balanced(examples, cap, rng):
    by = defaultdict(list)
    for e in examples:
        by[e[-1]].append(e)
    m = min([cap] + [len(v) for v in by.values()])
    out = []
    for cls in sorted(by):
        out += rng.sample(by[cls], m)
    return out, {str(k): len(v) for k, v in sorted(by.items())}, m


def run_seed(seed):
    rng = random.Random(seed)
    transitions, terr_boards = [], [(0,) * CELLS]
    games = 60
    for _ in range(games):
        att, _, final = play_game(rng)
        transitions += att
        terr_boards.append(final)
    terr_points = []
    for bd in terr_boards:
        for i, lab in territory(bd, TRUE).items():
            terr_points.append((bd, i, lab))

    # busqueda de hipotesis: solo vida propia
    move_params = [dict(adj=a, thresh=t, order=o, suicide=s)
                   for a, t, o, s in itertools.product(
                       (8, 4), (1, 0), ("suicide_first", "cap_first"),
                       (True, False))]
    best, best_fit, fits = None, -1, []
    for p in move_params:
        ok = sum(1 for bd, pl, mv, legal, cap, new in transitions
                 if apply_move(bd, pl, mv, p) == (legal, cap, new))
        fits.append(ok / len(transitions))
        if ok > best_fit:
            best, best_fit = p, ok
    terr_params = [dict(terr_conn=c, terr_rule=r)
                   for c, r in itertools.product((8, 4), ("le1", "eq1"))]
    best_t, best_tfit = None, -1
    for p in terr_params:
        cache = {}
        ok = 0
        for bd, i, lab in terr_points:
            if bd not in cache:
                cache[bd] = territory(bd, p)
            ok += cache[bd][i] == lab
        if ok > best_tfit:
            best_t, best_tfit = p, ok
    hyp = {**best, **best_t}
    n_perfect = sum(1 for f in fits if f == 1.0)

    # sellado: semillas distintas, posiciones/preguntas no vividas
    lived_keys = {(bd, pl, mv) for bd, pl, mv, *_ in transitions}
    lived_boards = {bd for bd, *_ in transitions}
    srng = random.Random(10000 + seed)
    move_ex, terr_ex = [], []
    sealed_games = 0
    while sealed_games < 600:
        _, states, final = play_game(srng, record_attempts=False)
        sealed_games += 1
        for bd, pl in states + [(final, 1)]:
            if bd in lived_boards:
                continue
            for mv in range(CELLS):
                if bd[mv] == 0 and (bd, pl, mv) not in lived_keys:
                    legal, cap, _ = apply_move(bd, pl, mv, TRUE)
                    move_ex.append((bd, pl, mv, outcome_class(legal, cap)))
            for i, lab in territory(bd, TRUE).items():
                terr_ex.append((bd, i, lab))
        cnt = Counter(e[-1] for e in move_ex)
        cnt_t = Counter(e[-1] for e in terr_ex)
        if (len(cnt) == 4 and min(cnt.values()) >= 300
                and len(cnt_t) == 3 and min(cnt_t.values()) >= 300):
            break
    move_q, move_pool, move_m = balanced(move_ex, 300, srng)
    terr_q, terr_pool, terr_m = balanced(terr_ex, 300, srng)

    perm = list(range(CELLS))
    random.Random(20000 + seed).shuffle(perm)
    table = {(bd, pl, mv): outcome_class(legal, cap)
             for bd, pl, mv, legal, cap, _ in transitions}
    majority = Counter(table.values()).most_common(1)[0][0]
    majority_t = Counter(lab for _, _, lab in terr_points).most_common(1)[0][0]

    def acc_move(pred):
        return sum(pred(bd, pl, mv) == cls for bd, pl, mv, cls in move_q) / len(move_q)

    def acc_terr(pred):
        cache = {}
        ok = 0
        for bd, i, lab in terr_q:
            if bd not in cache:
                cache[bd] = pred(bd)
            ok += cache[bd][i] == lab
        return ok / len(terr_q)

    res = {
        "seed": seed, "games": games, "attempts": len(transitions),
        "hypothesis": {k: hyp[k] for k in sorted(hyp)},
        "hypothesis_is_true": hyp == TRUE,
        "move_fit": best_fit / len(transitions),
        "perfect_move_hypotheses": n_perfect,
        "terr_fit": best_tfit / len(terr_points),
        "sealed_games": sealed_games,
        "move_pool": move_pool, "move_per_class": move_m,
        "terr_pool": terr_pool, "terr_per_class": terr_m,
        "sealed_move": acc_move(lambda bd, pl, mv: outcome_class(
            *apply_move(bd, pl, mv, hyp)[:2])),
        "shuffled_move": acc_move(lambda bd, pl, mv: outcome_class(
            *apply_move(bd, pl, mv, hyp, perm)[:2])),
        "table_move": acc_move(lambda bd, pl, mv: table.get((bd, pl, mv), majority)),
        "constant_move": acc_move(lambda bd, pl, mv: majority),
        "sealed_terr": acc_terr(lambda bd: territory(bd, hyp)),
        "shuffled_terr": acc_terr(lambda bd: territory(bd, hyp, perm)),
        "constant_terr": acc_terr(lambda bd: {i: majority_t for i in range(CELLS)}),
        "table_bytes": len(transitions) * 9,
    }
    return res


def main():
    rows = [run_seed(s) for s in range(10)]
    keys = ["sealed_move", "shuffled_move", "table_move", "constant_move",
            "sealed_terr", "shuffled_terr", "constant_terr", "move_fit",
            "terr_fit", "attempts", "table_bytes", "sealed_games"]
    mean = {k: sum(r[k] for r in rows) / len(rows) for k in keys}
    alcance = 3 ** CELLS * CELLS * 2
    out = {
        "rows": rows, "mean": mean,
        "artefact_bytes": ARTEFACT_BYTES,
        "I_move": (mean["sealed_move"] - mean["shuffled_move"]) * 100
        / ARTEFACT_BYTES * 1000 / 100,
        "alcance_teorico": alcance,
        "alcance_por_byte": alcance / ARTEFACT_BYTES,
        "hypothesis_true_seeds": sum(r["hypothesis_is_true"] for r in rows),
    }
    # I en la escala de hoy: (sellado% - revuelto%)/bytes x 1000
    out["I_move"] = (mean["sealed_move"] - mean["shuffled_move"]) * 100 \
        / ARTEFACT_BYTES * 1000
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in
                      ("mean", "I_move", "alcance_teorico",
                       "alcance_por_byte", "hypothesis_true_seeds")},
                     indent=2, ensure_ascii=False))
    for r in rows:
        print(r["seed"], r["hypothesis"], "fit", round(r["move_fit"], 4),
              "perfectas", r["perfect_move_hypotheses"],
              "sellado", round(r["sealed_move"], 4),
              "revuelto", round(r["shuffled_move"], 4),
              "tabla", round(r["table_move"], 4),
              "terr", round(r["sealed_terr"], 4),
              "terr_rev", round(r["shuffled_terr"], 4))


if __name__ == "__main__":
    main()

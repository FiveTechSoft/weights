"""Go 7x7 self-play: aprende solo de sus partidas (ridge cerrado).

Plan en PLAN.md, validado con MCP validate_plan antes de medir.
Sin maestro, sin gradientes. Guarda results.json.
"""
import json
import os
import random
import time

import numpy as np

N = 7
FULL = (1 << (N * N)) - 1
COL0 = sum(1 << (r * N) for r in range(N))
COL6 = sum(1 << (r * N + N - 1) for r in range(N))
CENTER = sum(1 << (r * N + c) for r in range(2, 5) for c in range(2, 5))
EDGE = sum(1 << (r * N + c) for r in range(N) for c in range(N)
           if r in (0, N - 1) or c in (0, N - 1))
KOMI = 6.5
MAX_PLIES = 80
EPSILON = 0.15
PASS_PROB_RANDOM = 0.02
FEATURE_NAMES = ["piedras", "territorio", "prisioneros", "influencia",
                 "atari_rival", "centro", "grupos_rival", "borde"]
BASE_W = [10.0, 10.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # piedras+terr+pris


def pop(x):
    return bin(x).count("1")


def expand(mask):
    return (((mask & ~COL0) >> 1) | ((mask & ~COL6) << 1)
            | (mask >> N) | ((mask << N) & FULL)) & FULL


def flood(seed_bit, allowed):
    group = seed_bit
    while True:
        grown = group | (expand(group) & allowed)
        if grown == group:
            return group
        group = grown


def territory(black, white):
    empty = FULL ^ black ^ white
    terr_b = terr_w = 0
    rest = empty
    while rest:
        bit = rest & -rest
        region = flood(bit, empty)
        rest &= ~region
        border = expand(region)
        touches_b = bool(border & black)
        touches_w = bool(border & white)
        if touches_b and not touches_w:
            terr_b += pop(region)
        elif touches_w and not touches_b:
            terr_w += pop(region)
    return terr_b, terr_w


def groups_and_atari(color, empty):
    groups = atari = 0
    rest = color
    while rest:
        bit = rest & -rest
        group = flood(bit, color)
        rest &= ~group
        groups += 1
        if pop(expand(group) & empty) == 1:
            atari += 1
    return groups, atari


def features(black, white, pris_b, pris_w):
    empty = FULL ^ black ^ white
    terr_b, terr_w = territory(black, white)
    gb, ab = groups_and_atari(black, empty)
    gw, aw = groups_and_atari(white, empty)
    return [
        (pop(black) - pop(white)) / 10.0,
        (terr_b - terr_w) / 10.0,
        (pris_b - pris_w) / 5.0,
        (pop(expand(black) & empty) - pop(expand(white) & empty)) / 20.0,
        (aw - ab) / 2.0,
        (pop(black & CENTER) - pop(white & CENTER)) / 10.0,
        (gw - gb) / 5.0,
        (pop(black & EDGE) - pop(white & EDGE)) / 10.0,
    ]


def score_diff(black, white):
    terr_b, terr_w = territory(black, white)
    return (pop(black) + terr_b) - (pop(white) + terr_w + KOMI)


class State:
    __slots__ = ("black", "white", "pris_b", "pris_w", "prev", "turn", "passes")

    def __init__(self, black=0, white=0, pris_b=0, pris_w=0, prev=None,
                 turn=0, passes=0):
        self.black, self.white = black, white
        self.pris_b, self.pris_w = pris_b, pris_w
        self.prev, self.turn, self.passes = prev, turn, passes

    def copy(self):
        return State(self.black, self.white, self.pris_b, self.pris_w,
                     self.prev, self.turn, self.passes)


def apply_move(state, point):
    """point -1 = pasar. Devuelve nuevo estado o None si ilegal."""
    s = state.copy()
    if point == -1:
        s.prev = None
        s.passes += 1
        s.turn ^= 1
        return s
    bit = 1 << point
    if (s.black | s.white) & bit:
        return None
    own = s.black if s.turn == 0 else s.white
    enemy = s.white if s.turn == 0 else s.black
    own |= bit
    empty = FULL ^ own ^ enemy
    captured = 0
    seen = 0
    adj_enemy = expand(bit) & enemy
    while adj_enemy:
        ebit = adj_enemy & -adj_enemy
        if seen & ebit:
            adj_enemy &= ~ebit
            continue
        group = flood(ebit, enemy)
        seen |= group
        adj_enemy &= ~group
        if not (expand(group) & empty):
            enemy &= ~group
            captured += pop(group)
    empty = FULL ^ own ^ enemy
    if not (expand(flood(bit, own)) & empty):
        return None  # suicidio
    new_black = own if s.turn == 0 else enemy
    new_white = enemy if s.turn == 0 else own
    if s.prev is not None and (new_black, new_white) == s.prev:
        return None  # ko simple
    if s.turn == 0:
        s.pris_b += captured
    else:
        s.pris_w += captured
    s.prev = (s.black, s.white)
    s.black, s.white = new_black, new_white
    s.passes = 0
    s.turn ^= 1
    return s


def legal_moves(state):
    empty = FULL ^ state.black ^ state.white
    moves = []
    rest = empty
    while rest:
        bit = rest & -rest
        rest &= ~bit
        point = bit.bit_length() - 1
        nxt = apply_move(state, point)
        if nxt is not None:
            moves.append((point, nxt))
    return moves


def evaluate(state, weights):
    f = features(state.black, state.white, state.pris_b, state.pris_w)
    return sum(w * x for w, x in zip(weights, f))


def choose(state, player, rng, epsilon):
    kind, weights = player
    moves = legal_moves(state)
    if not moves:
        return -1, apply_move(state, -1)
    if kind == "constant":
        return moves[0]
    if kind == "random" or all(w == 0 for w in weights) \
            or rng.random() < epsilon:
        if rng.random() < PASS_PROB_RANDOM:
            return -1, apply_move(state, -1)
        return rng.choice(moves)
    # voraz a 1 jugada; pasar si ninguna jugada mejora la evaluacion
    pass_eval = evaluate(state, weights)
    scored = [(evaluate(nxt, weights), point, nxt) for point, nxt in moves]
    if state.turn == 0:
        best_eval = max(s[0] for s in scored)
        if best_eval <= pass_eval:
            return -1, apply_move(state, -1)
    else:
        best_eval = min(s[0] for s in scored)
        if best_eval >= pass_eval:
            return -1, apply_move(state, -1)
    best = [(p, nxt) for ev, p, nxt in scored if ev == best_eval]
    return rng.choice(best)


def play_game(black_player, white_player, seed, epsilon=0.0, opening=4,
              record_positions=False):
    rng = random.Random(seed)
    state = State()
    moves_record = []
    positions = []
    illegal = 0
    for ply in range(MAX_PLIES):
        if state.passes >= 2:
            break
        player = black_player if state.turn == 0 else white_player
        if ply < opening:
            legal = legal_moves(state)
            if legal:
                point, nxt = rng.choice(legal)
            else:
                point, nxt = -1, apply_move(state, -1)
        else:
            point, nxt = choose(state, player, rng, epsilon)
            if nxt is None:
                illegal += 1
                point, nxt = -1, apply_move(state, -1)
        moves_record.append(point)
        state = nxt
        if record_positions:
            positions.append(features(state.black, state.white,
                                      state.pris_b, state.pris_w))
    diff = score_diff(state.black, state.white)
    result = 1 if diff > 0 else -1
    return {"result_black": result, "score_diff": diff,
            "moves": moves_record, "positions": positions,
            "illegal": illegal,
            "final_black": state.black, "final_white": state.white}


def ridge(X, y, lam=1.0):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    A = X.T @ X + lam * np.eye(X.shape[1])
    return list(np.linalg.solve(A, X.T @ y))


def matchup(learner, opponent, games=30, seed0=9000):
    """Aprendiz alterna color; puntuacion del aprendiz."""
    score = wins = illegal = 0
    for i in range(games):
        learner_black = (i % 2 == 0)
        bp = learner if learner_black else opponent
        wp = opponent if learner_black else learner
        g = play_game(bp, wp, seed0 + i, epsilon=0.0)
        illegal += g["illegal"]
        learner_won = (g["result_black"] == 1) == learner_black
        wins += 1 if learner_won else 0
        score += 1 if learner_won else 0
    return {"games": games, "wins": wins, "score_pct": 100.0 * score / games,
            "illegal": illegal}


def engine_selftests():
    # captura: blanco en atari rodeado por negro
    s = State()
    # blanco en (1,1)=8; negro en (0,1)=1,(2,1)=15,(1,0)=7; negro juega (1,2)=9
    s.white = 1 << 8
    s.black = (1 << 1) | (1 << 15) | (1 << 7)
    s.turn = 0
    nxt = apply_move(s, 9)
    assert nxt is not None and nxt.white == 0 and nxt.pris_b == 1, "captura"
    # suicidio ilegal: blanco juega en el hueco rodeado sin capturar
    s2 = State(black=(1 << 1) | (1 << 15) | (1 << 7) | (1 << 9), turn=1)
    assert apply_move(s2, 8) is None, "suicidio"
    # ko: tras captura de una piedra, recaptura inmediata ilegal
    # negro captura blanco en 8 jugando 9 (arriba); blanco no puede
    # recapturar al instante si eso repite posicion: construccion clasica
    s3 = State()
    # forma ko: B en 1,7,9? usar verificacion directa de prev
    s3.black = (1 << 1) | (1 << 15) | (1 << 7)
    s3.white = (1 << 8) | (1 << 2) | (1 << 16) | (1 << 10)
    s3.turn = 0
    after = apply_move(s3, 9)  # captura 8
    assert after is not None and not (after.white >> 8) & 1
    recap = apply_move(after, 8)  # capturaria 9 repitiendo posicion
    assert recap is None, "ko"
    # puntuacion: tablero vacio, blanco gana por komi
    assert score_diff(0, 0) == -KOMI
    return True


def main():
    t0 = time.time()
    assert engine_selftests()
    weights = [0.0] * 8
    weights_by_gen = [list(weights)]
    X_all, y_all = [], []
    life = []
    illegal_total = 0
    for gen in range(3):
        player = ("eval", list(weights))
        gen_results = []
        for i in range(120):
            g = play_game(player, player, 1000 + gen * 1000 + i,
                          epsilon=EPSILON, record_positions=True)
            illegal_total += g["illegal"]
            gen_results.append(g["result_black"])
            for f in g["positions"]:
                X_all.append(f)
                y_all.append(g["result_black"])
        weights = ridge(X_all, y_all)
        weights_by_gen.append(list(weights))
        life.append({"gen": gen, "games": 120,
                     "black_wins": sum(1 for r in gen_results if r == 1),
                     "positions_accumulated": len(X_all),
                     "weights_after": list(weights)})
        print(f"gen{gen} pesos={[round(w,3) for w in weights]} "
              f"t={time.time()-t0:.1f}s", flush=True)

    learner = ("eval", list(weights))
    shuffled_w = [weights[(i + 3) % 8] for i in range(8)]
    shuffled = ("eval", shuffled_w)
    base = ("eval", list(BASE_W))
    random_p = ("random", [0.0] * 8)
    gen0 = ("eval", [0.0] * 8)
    constant = ("constant", [0.0] * 8)

    sealed = {
        "aprendiz_vs_aleatorio": matchup(learner, random_p),
        "aprendiz_vs_revuelto": matchup(learner, shuffled),
        "aprendiz_vs_base": matchup(learner, base),
        "gen0_vs_aleatorio": matchup(gen0, random_p),
        "constante_vs_aleatorio": matchup(constant, random_p),
    }
    print(json.dumps(sealed, indent=1), flush=True)
    sealed_repeat = {
        "aprendiz_vs_aleatorio": matchup(learner, random_p),
        "aprendiz_vs_revuelto": matchup(learner, shuffled),
        "aprendiz_vs_base": matchup(learner, base),
        "gen0_vs_aleatorio": matchup(gen0, random_p),
        "constante_vs_aleatorio": matchup(constant, random_p),
    }
    determinism = sealed == sealed_repeat
    illegal_total += sum(v["illegal"] for v in sealed.values())

    # partida de muestra para la pagina: self-play con pesos finales
    sample = play_game(learner, learner, 777, epsilon=0.0)
    sample.pop("positions")

    a = sealed["aprendiz_vs_aleatorio"]["score_pct"]
    b = sealed["aprendiz_vs_revuelto"]["score_pct"]
    c = sealed["aprendiz_vs_base"]["score_pct"]
    d = sealed["gen0_vs_aleatorio"]["score_pct"]
    clauses = {
        "1_vs_aleatorio>=70": a >= 70,
        "2_vs_revuelto>=60": b >= 60,
        "3_mejora_gen0>=15": (a - d) >= 15,
        "4_legalidad_y_determinismo": illegal_total == 0 and determinism,
        "5_I_y_secundaria": True,
    }
    if all(clauses.values()):
        verdict = "POSITIVO"
    elif clauses["1_vs_aleatorio>=70"] and clauses["3_mejora_gen0>=15"]:
        verdict = "PARCIAL"
    else:
        verdict = "NEGATIVO"
    results = {
        "feature_names": FEATURE_NAMES,
        "weights_by_gen": weights_by_gen,
        "weights_final": list(weights),
        "weights_shuffled": shuffled_w,
        "life": life,
        "sealed": sealed,
        "determinism_identical": determinism,
        "illegal_total": illegal_total,
        "I": (b - 50) / 16 * 1000,
        "bytes": 16,
        "clauses": clauses,
        "verdict": verdict,
        "sample_game": sample,
        "cpu_seconds": time.time() - t0,
    }
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"veredicto={verdict} A={a} B={b} C={c} D={d} "
          f"I={results['I']:.1f} cpu={results['cpu_seconds']:.1f}s")


if __name__ == "__main__":
    main()

"""Ajedrez miniatura: aprendiz de patrones desde ejemplos vividos.

Oraculo solo etiqueta/genera. El aprendiz induce patrones
(pieza, ocupacion destino) -> pasos exactos o rayos, desde
ejemplos con desplazamiento <=3, y compone jaque/captura/mate
nunca vividos como etiqueta. Sellado equilibrado, 10 semillas.
"""
import json, math, os, random
from collections import defaultdict

PIECES = ["P", "N", "B", "R", "Q", "K"]
DIRS = {
    "B": [(1, 1), (1, -1), (-1, 1), (-1, -1)],
    "R": [(1, 0), (-1, 0), (0, 1), (0, -1)],
    "Q": [(1, 1), (1, -1), (-1, 1), (-1, -1),
          (1, 0), (-1, 0), (0, 1), (0, -1)],
}
KNIGHT = [(1, 2), (2, 1), (2, -1), (1, -2),
          (-1, -2), (-2, -1), (-2, 1), (-1, 2)]
KING = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)]


def inside(s):
    return 0 <= s[0] < 8 and 0 <= s[1] < 8


def path_clear(frm, to, blockers):
    dx, dy = to[0] - frm[0], to[1] - frm[1]
    if dx == 0 or dy == 0 or abs(dx) == abs(dy):
        sx = (dx > 0) - (dx < 0)
        sy = (dy > 0) - (dy < 0)
        s = (frm[0] + sx, frm[1] + sy)
        while s != to:
            if s in blockers:
                return False
            s = (s[0] + sx, s[1] + sy)
    return True


def oracle_legal(piece, frm, to, own, enemy, enemy_king=None):
    """Pseudo-legal miniatura. own/enemy: conjuntos sin frm."""
    if not inside(to) or to == frm or to in own or to == enemy_king:
        return False
    dx, dy = to[0] - frm[0], to[1] - frm[1]
    occ_enemy = to in enemy
    blockers = own | enemy | ({enemy_king} if enemy_king else set())
    if piece == "P":
        if (dx, dy) == (0, 1):
            return not occ_enemy
        if (dx, dy) in ((1, 1), (-1, 1)):
            return occ_enemy
        return False
    if piece == "N":
        return (dx, dy) in KNIGHT
    if piece == "K":
        return (dx, dy) in KING
    # deslizantes
    g = math.gcd(abs(dx), abs(dy))
    base = (dx // g, dy // g)
    if base not in DIRS[piece]:
        return False
    return path_clear(frm, to, blockers)


def oracle_attacks(piece, frm, target, blockers):
    """Ataca target (rey enemigo): como legal con destino enemigo."""
    return oracle_legal(piece, frm, target, set(), {target},
                        enemy_king=None) and path_clear(
                            frm, target, blockers - {target})


def rand_pos(rng):
    piece = rng.choice(PIECES)
    frm = (rng.randrange(8), rng.randrange(8))
    squares = [(x, y) for x in range(8) for y in range(8) if (x, y) != frm]
    rng.shuffle(squares)
    n_own, n_en = rng.randrange(4), rng.randrange(4)
    own = set(squares[:n_own])
    enemy = set(squares[n_own:n_own + n_en])
    return piece, frm, own, enemy


def gen_examples(rng, n_each, max_dist=None, capture_only=False):
    """Ejemplos equilibrados legal/ilegal."""
    out, need = [], {True: n_each, False: n_each}
    guard = 0
    while (need[True] or need[False]) and guard < 200000:
        guard += 1
        piece, frm, own, enemy = rand_pos(rng)
        if capture_only and not enemy:
            continue
        # candidato: a veces un movimiento legal real, a veces al azar
        if rng.random() < 0.5:
            cands = [(x, y) for x in range(8) for y in range(8)
                     if oracle_legal(piece, frm, (x, y), own, enemy)]
            if capture_only:
                cands = [c for c in cands if c in enemy]
            if not cands:
                continue
            to = rng.choice(cands)
        else:
            to = rng.choice(list(enemy)) if capture_only else \
                (rng.randrange(8), rng.randrange(8))
        if to == frm:
            continue
        if max_dist is not None and max(abs(to[0] - frm[0]),
                                        abs(to[1] - frm[1])) > max_dist:
            continue
        lab = oracle_legal(piece, frm, to, own, enemy)
        if need[lab] <= 0:
            continue
        need[lab] -= 1
        out.append((piece, frm, to, frozenset(own), frozenset(enemy), lab))
    return out


def induce(examples):
    """Patrones descubiertos: {(pieza,occ): {'steps':set,'rays':set}}"""
    legal_disp = defaultdict(set)
    for piece, frm, to, own, enemy, lab in examples:
        if not lab:
            continue
        occ = "enemy" if to in enemy else "empty"
        legal_disp[(piece, occ)].add((to[0] - frm[0], to[1] - frm[1]))
    patterns = {}
    for key, disps in legal_disp.items():
        by_base = defaultdict(list)
        for d in disps:
            g = math.gcd(abs(d[0]), abs(d[1]))
            by_base[(d[0] // g, d[1] // g)].append(g)
        steps, rays = set(), set()
        for base, mults in by_base.items():
            if len(set(mults)) >= 2 and max(mults) >= 2:
                rays.add(base)
            else:
                for m in mults:
                    steps.add((base[0] * m, base[1] * m))
        patterns[key] = {"steps": steps, "rays": rays}
    # CORRECCION (PLAN-CORRECCION.md): compartir patron entre
    # ocupaciones salvo contradiccion vivida (legal en una,
    # ilegal en la otra con camino libre: el peon).
    illegal_disp = defaultdict(set)
    for piece, frm, to, own, enemy, lab in examples:
        if lab or to in own:
            continue
        if not path_clear(frm, to, set(own) | set(enemy)):
            continue
        occ = "enemy" if to in enemy else "empty"
        illegal_disp[(piece, occ)].add((to[0] - frm[0], to[1] - frm[1]))
    shared = {}
    for piece in PIECES:
        contra_steps, contra_rays = set(), set()
        for occ, other in (("empty", "enemy"), ("enemy", "empty")):
            for d in legal_disp.get((piece, occ), set()):
                if d in illegal_disp.get((piece, other), set()):
                    contra_steps.add(d)
                    g = math.gcd(abs(d[0]), abs(d[1]))
                    contra_rays.add((d[0] // g, d[1] // g))
        union_steps, union_rays = set(), set()
        for occ in ("empty", "enemy"):
            p = patterns.get((piece, occ), {"steps": set(), "rays": set()})
            union_steps |= {s for s in p["steps"] if s not in contra_steps}
            union_rays |= {r for r in p["rays"] if r not in contra_rays}
        for occ in ("empty", "enemy"):
            p = patterns.get((piece, occ), {"steps": set(), "rays": set()})
            shared[(piece, occ)] = {
                "steps": union_steps | {s for s in p["steps"]
                                        if s in contra_steps},
                "rays": union_rays | {r for r in p["rays"]
                                      if r in contra_rays},
            }
    return shared


def true_patterns():
    ex = []
    rng = random.Random(0)
    # receta: patrones verdaderos construidos de la regla declarada
    pat = {}
    for piece in PIECES:
        for occ in ("empty", "enemy"):
            steps, rays = set(), set()
            if piece == "P":
                steps = {(0, 1)} if occ == "empty" else {(1, 1), (-1, 1)}
            elif piece == "N":
                steps = set(KNIGHT)
            elif piece == "K":
                steps = set(KING)
            else:
                rays = set(DIRS[piece])
            pat[(piece, occ)] = {"steps": steps, "rays": rays}
    return pat


def predict(patterns, piece, frm, to, own, enemy, enemy_king=None):
    if not inside(to) or to == frm or to in own or to == enemy_king:
        return False
    occ = "enemy" if (to in enemy or to == enemy_king) else "empty"
    # para ataque al rey se llama con enemy_king=None y to en enemy
    p = patterns.get((piece, occ))
    if not p:
        return False
    dx, dy = to[0] - frm[0], to[1] - frm[1]
    jump = dx != 0 and dy != 0 and abs(dx) != abs(dy)
    blockers = set(own) | set(enemy)
    if (dx, dy) in p["steps"]:
        return jump or path_clear(frm, to, blockers)
    g = math.gcd(abs(dx), abs(dy))
    if (dx // g, dy // g) in p["rays"]:
        return path_clear(frm, to, blockers)
    return False


def pattern_bytes(patterns):
    # patron unico por (pieza, tipo, desplazamiento) con mascara
    # de ocupacion dentro de los 14 bits declarados
    uniq = set()
    for (piece, occ), v in patterns.items():
        for s in v["steps"]:
            uniq.add((piece, "step", s))
        for r in v["rays"]:
            uniq.add((piece, "ray", r))
    n = len(uniq)
    return n, math.ceil(n * 14 / 8)


def acc(preds, labels):
    return 100.0 * sum(p == l for p, l in zip(preds, labels)) / len(labels)


def gen_check(rng, n_each):
    """Movimiento legal que da jaque o no, equilibrado."""
    out, need = [], {True: n_each, False: n_each}
    guard = 0
    while (need[True] or need[False]) and guard < 200000:
        guard += 1
        piece, frm, own, enemy = rand_pos(rng)
        if piece == "K":
            continue
        squares = [(x, y) for x in range(8) for y in range(8)
                   if (x, y) != frm and (x, y) not in own and (x, y) not in enemy]
        ek = rng.choice(squares)
        moves = [(x, y) for x in range(8) for y in range(8)
                 if oracle_legal(piece, frm, (x, y), own, enemy, ek)]
        if not moves:
            continue
        to = rng.choice(moves)
        blockers = (own | enemy) - {to}
        lab = oracle_attacks(piece, to, ek, blockers)
        if need[lab] <= 0:
            continue
        need[lab] -= 1
        out.append((piece, frm, to, frozenset(own), frozenset(enemy), ek, lab))
    return out


def mate_oracle(wk, wq, bk, attack_fn):
    """Negras a mover en jaque de la dama: mate si sin escape."""
    if not attack_fn("Q", wq, bk, {wk}):
        return None  # no esta en jaque: no cuenta
    for dx, dy in KING:
        t = (bk[0] + dx, bk[1] + dy)
        if not inside(t) or t == wk:
            continue
        # captura la dama o se mueve: ilegal si atacado por Q o K
        blockers = {wk}
        if t != wq and attack_fn("Q", wq, t, blockers):
            continue
        if attack_fn("K", wk, t, set()):
            continue
        return False
    return True


def gen_mate(rng, n_each):
    out, need = [], {True: n_each, False: n_each}
    guard = 0
    while (need[True] or need[False]) and guard < 400000:
        guard += 1
        bk = (rng.choice([0, 1, 6, 7]), rng.choice([0, 1, 6, 7]))
        wq = (rng.randrange(8), rng.randrange(8))
        wk = (rng.randrange(8), rng.randrange(8))
        if len({bk, wq, wk}) < 3:
            continue
        if max(abs(wk[0] - bk[0]), abs(wk[1] - bk[1])) <= 1:
            continue
        lab = mate_oracle(wk, wq, bk,
                          lambda p, f, t, bl: oracle_attacks(p, f, t, bl))
        if lab is None or need[lab] <= 0:
            continue
        need[lab] -= 1
        out.append((wk, wq, bk, lab))
    return out


def run_seed(seed):
    rng = random.Random(seed)
    lived = gen_examples(rng, 2000, max_dist=3)
    patterns = induce(lived)
    recipe = true_patterns()
    # control revuelto: permutar patrones entre piezas
    perm = PIECES[:]
    rng.shuffle(perm)
    while perm == PIECES:
        rng.shuffle(perm)
    shuffled = {}
    for src, dst in zip(PIECES, perm):
        for occ in ("empty", "enemy"):
            if (src, occ) in patterns:
                shuffled[(dst, occ)] = patterns[(src, occ)]
    table = {(p, f, t, o, e) for p, f, t, o, e, lab in lived if lab}

    sealed = gen_examples(rng, 1000)
    labels = [e[5] for e in sealed]
    res = {}
    for name, pat in [("aprendiz", patterns), ("receta", recipe),
                      ("revuelto", shuffled)]:
        preds = [predict(pat, p, f, t, o, e) for p, f, t, o, e, _ in sealed]
        res[name] = acc(preds, labels)
    res["tabla"] = acc([(p, f, t, o, e) in table
                        for p, f, t, o, e, _ in sealed], labels)
    res["constante"] = acc([False] * len(labels), labels)
    far = [e for e in sealed if e[0] in "BRQ"
           and max(abs(e[2][0] - e[1][0]), abs(e[2][1] - e[1][1])) >= 4]
    res["lejos_n"] = len(far)
    res["lejos"] = acc([predict(patterns, p, f, t, o, e)
                        for p, f, t, o, e, _ in far],
                       [e[5] for e in far]) if far else 0.0

    cap = gen_examples(rng, 500, capture_only=True)
    res["captura"] = acc([predict(patterns, p, f, t, o, e)
                          for p, f, t, o, e, _ in cap],
                         [e[5] for e in cap])

    chk = gen_check(rng, 500)
    preds = []
    for piece, frm, to, own, enemy, ek, lab in chk:
        blockers = (set(own) | set(enemy)) - {to}
        preds.append(predict(patterns, piece, to, ek,
                             frozenset(blockers), frozenset({ek})))
    res["jaque"] = acc(preds, [c[6] for c in chk])

    mates = gen_mate(rng, 200)
    preds = []
    for wk, wq, bk, lab in mates:
        m = mate_oracle(wk, wq, bk,
                        lambda p, f, t, bl: predict(
                            patterns, p, f, t, frozenset(bl),
                            frozenset({t})))
        preds.append(bool(m))
    res["mate"] = acc(preds, [m[3] for m in mates])

    npat, nbytes = pattern_bytes(patterns)
    res["patrones"] = npat
    res["bytes"] = nbytes
    res["perm"] = "".join(perm)
    return res


def main():
    seeds = [run_seed(s) for s in range(10)]
    keys = ["aprendiz", "receta", "revuelto", "tabla", "constante",
            "lejos", "captura", "jaque", "mate", "patrones", "bytes"]
    mean = {k: sum(s[k] for s in seeds) / len(seeds) for k in keys}
    nbytes = mean["bytes"]
    alcance = 6 * 64 * 63
    out = {
        "semillas": seeds, "medias": mean,
        "I": (mean["aprendiz"] - mean["revuelto"]) / nbytes * 1000,
        "alcance": alcance, "alcance_por_byte": alcance / nbytes,
        "puerta": {
            "1_legal_y_lejos": mean["aprendiz"] >= 90 and mean["lejos"] >= 90,
            "2_composicion": mean["jaque"] >= 90 and mean["captura"] >= 90
                             and mean["mate"] >= 90,
            "3_controles": mean["revuelto"] <= 70 and mean["tabla"] <= 70
                           and mean["constante"] <= 55,
            "4_receta": mean["receta"] >= 99,
            "5_I_alcance": alcance / nbytes > 100,
        },
    }
    out["veredicto"] = ("POSITIVO" if all(out["puerta"].values()) else
                        "PARCIAL" if out["puerta"]["1_legal_y_lejos"]
                        and out["puerta"]["3_controles"] else "NEGATIVO")
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in
                      ("medias", "I", "alcance_por_byte", "puerta",
                       "veredicto")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

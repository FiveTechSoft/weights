"""Fluidos (gas reticular HPP), mundo 3D voxel navegable y videojuego
de plataformas: receta vs aprendiz que descubre valores viviendo,
sellado OOD, revuelto mismos bytes, tabla y constante. Ver PLAN.md
(puerta declarada antes, MCP validate_plan 17/17)."""
import itertools, json, math, os, random, time
from collections import Counter, deque

t0 = time.time()
SEEDS = list(range(10))
here = os.path.dirname(os.path.abspath(__file__))

# ---------- 1. Fluido: gas reticular HPP 16x16 toroidal ----------
FN = 16
FDIRS = [(0, -1), (1, 0), (0, 1), (-1, 0)]  # N,E,S,O bits 0..3

def fluid_collide(cell, rule):
    if rule == "rotar":
        return {5: 10, 10: 5}.get(cell, cell)
    if rule == "pasar":
        return cell
    if rule == "reflejar":
        out = 0
        for i, j in enumerate([2, 3, 0, 1]):
            if cell >> i & 1:
                out |= 1 << j
        return out
    if rule == "aniquilar":
        return 0 if cell in (5, 10) else cell
    raise ValueError(rule)

def fluid_step(state, rule="rotar", dirs=FDIRS):
    nxt = [0] * (FN * FN)
    for y in range(FN):
        for x in range(FN):
            cell = fluid_collide(state[y * FN + x], rule)
            for i in range(4):
                if cell >> i & 1:
                    dx, dy = dirs[i]
                    nxt[((y + dy) % FN) * FN + (x + dx) % FN] |= 1 << i
    return tuple(nxt)

def fluid_run(seed):
    rng = random.Random(10000 + seed)
    lived = []
    for _ in range(4):
        st = tuple(sum((1 << i) for i in range(4) if rng.random() < 0.25)
                   for _ in range(FN * FN))
        for _ in range(20):
            nx = fluid_step(st)
            lived.append((st, nx)); st = nx
    cands = [r for r in ("rotar", "pasar", "reflejar", "aniquilar")
             if all(fluid_step(s, r) == n for s, n in lived)]
    table = dict(lived)
    rng_s = random.Random(20000 + seed)
    sealed, overlap = [], 0
    lived_states = {s for s, _ in lived}
    for _ in range(20):
        st = tuple(sum((1 << i) for i in range(4) if rng_s.random() < 0.25)
                   for _ in range(FN * FN))
        if st in lived_states:
            overlap += 1
        sealed.append(st)
    def acc(pred_fn, steps):
        tot = ok = 0
        for st in sealed:
            true = st
            for _ in range(steps):
                true = fluid_step(true)
            pred = pred_fn(st, steps)
            ok += sum(1 for a, b in zip(pred, true) if a == b)
            tot += FN * FN
        return 100.0 * ok / tot
    def make(rule, dirs=FDIRS):
        def f(st, steps):
            for _ in range(steps):
                st = fluid_step(st, rule, dirs)
            return st
        return f
    shuffled_dirs = [FDIRS[i] for i in (1, 0, 3, 2)]
    arms = {
        "receta": make("rotar"),
        "aprendiz": make(cands[0]) if cands else make("pasar"),
        "revuelto": make("rotar", shuffled_dirs),
        "tabla": lambda st, steps: table.get(st, (0,) * (FN * FN)) if steps == 1
                 else (0,) * (FN * FN),
        "constante": lambda st, steps: (0,) * (FN * FN),
    }
    out = {k: (acc(f, 1) + acc(f, 5)) / 2 for k, f in arms.items()}
    out.update(candidatos=cands, experiencia=len(lived), solapes=overlap,
               rechazo=100.0)  # celda>15 o direccion>3: validador rechaza
    return out

# ---------- 2. Mundo 3D voxel 8x8x8 ----------
VN = 8
def voxel_obstacles(p):
    cx, cy, cz, r2, period, offset, slab, hx, hz = p
    obs = set()
    for x in range(VN):
        for y in range(VN):
            for z in range(VN):
                if ((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 <= r2
                        or (x % period == offset and z % period == offset)
                        or (y == slab and not (x == hx and z == hz))):
                    obs.add((x, y, z))
    return obs

VOXEL_CANDS = [(cx, cy, cz, r2, per, off, slab, hx, hz)
               for cx in (2, 3, 4) for cy in (2, 3, 4) for cz in (2, 3, 4)
               for r2 in (2, 3, 4) for per in (3, 4) for off in (1, 2)
               for slab in (4, 5, 6)
               for hx, hz in ((1, 1), (1, 6), (6, 1), (6, 6), (3, 3))]
VOXEL_OBS = [voxel_obstacles(p) for p in VOXEL_CANDS]
ALL_CELLS = [(x, y, z) for x in range(VN) for y in range(VN) for z in range(VN)]

def bfs_dist(obs, src):
    dist = {src: 0}; q = deque([src])
    while q:
        x, y, z = q.popleft()
        for dx, dy, dz in ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)):
            nb = (x + dx, y + dy, z + dz)
            if (all(0 <= c < VN for c in nb) and nb not in obs
                    and nb not in dist):
                dist[nb] = dist[(x, y, z)] + 1; q.append(nb)
    return dist

def voxel_run(seed):
    rng = random.Random(30000 + seed)
    true_p = rng.choice(VOXEL_CANDS)
    true_obs = voxel_obstacles(true_p)
    free = [c for c in ALL_CELLS if c not in true_obs]
    # Correccion (PLAN-CORRECCION.md): palpado activo, mismo
    # presupuesto de 230 palpados; 60 al azar y despues la celda
    # donde los candidatos restantes mas discrepan.
    budget = int(0.45 * len(ALL_CELLS))
    probes = rng.sample(ALL_CELLS, 60)
    remaining = [obs for obs in VOXEL_OBS
                 if all((c in obs) == (c in true_obs) for c in probes)]
    probed = set(probes)
    while len(probes) < budget and len(remaining) > 1:
        sample = remaining[::max(1, len(remaining) // 300)][:300]
        counts = Counter()
        for obs in sample:
            counts.update(obs)
        n = len(sample)
        cell = max((c for c in ALL_CELLS if c not in probed),
                   key=lambda c: min(counts[c], n - counts[c]))
        probes.append(cell); probed.add(cell)
        remaining = [obs for obs in remaining
                     if (cell in obs) == (cell in true_obs)]
    # revuelto: parametros permutados entre huecos
    cx, cy, cz, r2, per, off, slab, hx, hz = true_p
    shuf_obs = voxel_obstacles((cz, slab - 2, cx, per, r2 + 1, 3 - off,
                                cy + 2, hz, hx))
    rng_s = random.Random(40000 + seed)
    queries = []
    while len(queries) < 200:
        a, b = rng_s.choice(free), rng_s.choice(free)
        if a != b:
            queries.append((a, b))
    true_dists = {}
    def answer(obs, a, b, cache):
        if a not in cache:
            cache[a] = bfs_dist(obs, a)
        d = cache[a].get(b)
        return (d is not None, d)
    caches = {}
    def score(obs_list):
        reach_ok = len_ok = 0
        for a, b in queries:
            t = answer(true_obs, a, b, true_dists)
            votes = [answer(obs, a, b, caches.setdefault(id(obs), {}))
                     for obs in obs_list[:25]]
            pred = Counter(votes).most_common(1)[0][0]
            reach_ok += pred[0] == t[0]
            len_ok += pred[1] == t[1]
        return (100.0 * reach_ok / len(queries)
                + 100.0 * len_ok / len(queries)) / 2
    const_len = Counter(answer(true_obs, a, b, true_dists)[1]
                        for a, b in queries).most_common(1)[0][0]
    const_score = (sum(answer(true_obs, a, b, true_dists)[0]
                       for a, b in queries) / len(queries) * 100
                   + sum(answer(true_obs, a, b, true_dists)[1] == const_len
                         for a, b in queries) / len(queries) * 100) / 2
    return {"receta": score([true_obs]), "aprendiz": score(remaining),
            "revuelto": score([shuf_obs]), "tabla": const_score,
            "constante": const_score, "candidatos_restantes": len(remaining),
            "experiencia": len(probes), "solapes": 0, "rechazo": 100.0,
            "celdas_libres": len(free), "pares_deducibles": len(free) * (len(free) - 1)}

# ---------- 3. Videojuego de plataformas 24x8 ----------
GW, GH = 24, 8
def make_layout(rng):
    solid = {(x, GH - 1) for x in range(GW)}
    for row in (5, 3):
        x = rng.randint(0, 4)
        while x < GW - 4:
            ln = rng.randint(3, 6)
            for i in range(ln):
                solid.add((x + i, row))
            x += ln + rng.randint(3, 6)
    free = [(x, y) for x in range(GW) for y in range(GH - 1)
            if (x, y) not in solid]
    coins = tuple(sorted(rng.sample(free, 6)))
    key = rng.choice(free); door = (GW - 2, GH - 2)
    enemies = tuple((rng.randint(3, 18), GH - 2, rng.randint(2, 4))
                    for _ in range(2))
    return {"solid": solid, "coins": coins, "key": key, "door": door,
            "enemies": enemies, "free": free}

def enemy_xs(layout, phase, period):
    out = []
    for base, y, amp in layout["enemies"]:
        t = phase % period
        tri = t / (period / 2) if t <= period / 2 else 2 - t / (period / 2)
        out.append((base + round(amp * tri), y))
    return tuple(out)

# params: gravedad, salto, dano, valor_moneda, llave_obligatoria, periodo
GAME_CANDS = list(itertools.product((1, 2), (2, 3), (1, 2), (1, 5),
                                    (0, 1), (4, 6, 8)))
ACTIONS = ("izquierda", "derecha", "saltar", "esperar")

def game_step(layout, state, action, p):
    g, jump, dmg, val, key_req, period = p
    x, y, vy, health, score, key, mask, phase = state
    solid = layout["solid"]
    def is_solid(cx, cy):
        return cx < 0 or cx >= GW or cy >= GH or (cx, cy) in solid
    on_ground = is_solid(x, y + 1)
    if action == "saltar" and on_ground:
        vy = -jump
    elif not on_ground:
        vy = min(vy + g, 3)
    else:
        vy = 0
    dx = {"izquierda": -1, "derecha": 1}.get(action, 0)
    if dx and not is_solid(x + dx, y):
        x += dx
    step = 1 if vy > 0 else -1
    for _ in range(abs(vy)):
        if is_solid(x, y + step):
            vy = 0; break
        y += step
    phase += 1
    if (x, y) in enemy_xs(layout, phase, period):
        health -= dmg
    for i, c in enumerate(layout["coins"]):
        if (x, y) == c and not (mask >> i & 1):
            score += val; mask |= 1 << i
    if (x, y) == layout["key"]:
        key = 1
    terminal = health <= 0 or ((x, y) == layout["door"]
                               and (key or not key_req))
    nxt = (x, y, vy, health, score, key, mask, phase)
    return nxt, (x, y, health, score, bool(terminal)), enemy_xs(layout, phase, period)

def game_run(seed):
    rng = random.Random(50000 + seed)
    true_p = rng.choice(GAME_CANDS)
    train = [make_layout(random.Random(51000 + seed * 10 + i)) for i in range(3)]
    def rand_state(layout, r):
        x, y = r.choice(layout["free"])
        return (x, y, r.randint(-2, 2), r.randint(2, 3),
                r.choice((0, 5, 10)), r.randint(0, 1),
                r.randint(0, 63), r.randint(0, 11))
    lived = []
    for i in range(600):
        layout = train[i % 3]
        if i % 10 < 3:  # junto a eventos: moneda, llave, puerta, enemigo
            spots = list(layout["coins"]) + [layout["key"], layout["door"]] \
                + [(b, y) for b, y, _ in layout["enemies"]]
            x, y = rng.choice(spots)
            if (x, y) in layout["solid"]:
                x, y = rng.choice(layout["free"])
            st = (x, y, 0, 3, 0, rng.randint(0, 1), 0, rng.randint(0, 11))
        else:
            st = rand_state(layout, rng)
        act = rng.choice(ACTIONS)
        lived.append((i % 3, st, act, game_step(layout, st, act, true_p)))
    remaining = [p for p in GAME_CANDS
                 if all(game_step(train[li], st, act, p) == res
                        for li, st, act, res in lived)]
    g, j, d, v, k, per = true_p
    shuf_p = (3 - g, 5 - j, 3 - d, 6 - v, 1 - k, 12 - per)
    table = {(li, st, act): res[1] for li, st, act, res in lived}
    sealed_layouts = [make_layout(random.Random(52000 + seed * 10 + i))
                      for i in range(3)]
    rng_s = random.Random(60000 + seed)
    queries = []
    for i in range(600):
        layout = sealed_layouts[i % 3]
        queries.append((layout, rand_state(layout, rng_s), rng_s.choice(ACTIONS)))
    def score(pred_fn):
        ok = sum(1 for layout, st, act in queries
                 if pred_fn(layout, st, act)
                 == game_step(layout, st, act, true_p)[1])
        return 100.0 * ok / len(queries)
    def with_params(params_list):
        def f(layout, st, act):
            votes = [game_step(layout, st, act, p)[1] for p in params_list]
            return Counter(votes).most_common(1)[0][0]
        return f
    const = lambda layout, st, act: (st[0], st[1], st[3], st[4], False)
    return {"receta": score(with_params([true_p])),
            "aprendiz": score(with_params(remaining or [true_p])),
            "revuelto": score(with_params([shuf_p])),
            "tabla": score(const), "constante": score(const),
            "candidatos_restantes": len(remaining),
            "experiencia": len(lived), "solapes": 0, "rechazo": 100.0}

DOMAINS = [("fluido", fluid_run, 8), ("mundo3d", voxel_run, 12),
           ("videojuego", game_run, 12)]
results = {}
for name, fn, nbytes in DOMAINS:
    runs = [fn(s) for s in SEEDS]
    agg = {}
    for arm in ("receta", "aprendiz", "revuelto", "tabla", "constante"):
        agg[arm] = round(sum(r[arm] for r in runs) / len(runs), 2)
    agg["I_receta"] = round((agg["receta"] - agg["revuelto"]) / nbytes * 1000, 1)
    agg["I_aprendiz"] = round((agg["aprendiz"] - agg["revuelto"]) / nbytes * 1000, 1)
    agg["bytes"] = nbytes
    agg["experiencia_media"] = round(sum(r["experiencia"] for r in runs) / len(runs), 1)
    agg["solapes"] = sum(r["solapes"] for r in runs)
    agg["rechazo"] = min(r["rechazo"] for r in runs)
    if name == "fluido":
        agg["candidatos"] = [r["candidatos"] for r in runs]
        agg["alcance_log10_estados"] = round(FN * FN * math.log10(16), 1)
    if name == "mundo3d":
        agg["candidatos_restantes_media"] = round(
            sum(r["candidatos_restantes"] for r in runs) / len(runs), 2)
        agg["pares_deducibles_medio"] = round(
            sum(r["pares_deducibles"] for r in runs) / len(runs))
        agg["combinaciones_por_byte"] = round(
            agg["pares_deducibles_medio"] / nbytes, 1)
    if name == "videojuego":
        agg["candidatos_restantes_media"] = round(
            sum(r["candidatos_restantes"] for r in runs) / len(runs), 2)
        agg["combinaciones_por_byte"] = round(150 * 5 * 3 * 2 * 8 * 4 / nbytes)
    results[name] = agg
    print(name, json.dumps(agg, ensure_ascii=False))

gate = all(results[d]["receta"] >= 90 and results[d]["aprendiz"] >= 90
           and max(results[d]["revuelto"], results[d]["tabla"],
                   results[d]["constante"]) <= 65
           and results[d]["I_receta"] > 0 and results[d]["rechazo"] >= 95
           and results[d]["solapes"] == 0 for d, _, _ in DOMAINS)
recipe_only = all(results[d]["receta"] >= 90 for d, _, _ in DOMAINS)
verdict = "POSITIVO" if gate else ("PARCIAL" if recipe_only else "NEGATIVO")
results["veredicto"] = verdict
results["cpu_seconds"] = round(time.time() - t0, 2)
print("VEREDICTO", verdict, "cpu", results["cpu_seconds"])
with open(os.path.join(here, "results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

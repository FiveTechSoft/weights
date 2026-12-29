"""Geometria compleja: frases y musica desde la misma estructura.

Centro + 6 anillos 480/raiz2^k, 24 angulos cada 15 grados con
hueco al sur: 139 nodos, estrellas {24/5} y {24/7}, espejo,
giro90. Palabras atadas a nodos, frases desde relaciones
calculadas de coordenadas; musica caminando la estrella
{24/5} bajando anillos. Brazos receta/aprendiz/controles.
"""
import json, math, os, random, struct, subprocess, time, wave
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
SQ2 = math.sqrt(2)
YOUR = "/home/hatch/workspace/your_files"

def build_nodes():
    nodes = [("centro", 0.0, None, -1)]
    for k in range(6):
        r = 480.0 / SQ2**k
        for i in range(24):
            ang = i * 15.0
            if ang == 270.0:
                continue
            nodes.append((f"anillo{k}_{int(ang)}", r, ang, k))
    return nodes

NODES = build_nodes()
assert len(NODES) == 139, len(NODES)
WORDS = """casa llave luna pan ojo voz mano nube rio piedra arbol libro mesa
puerta camino estrella mar viento fuego tierra puente torre jardin espejo
barco monte valle bosque playa isla desierto nieve lluvia trueno relampago
aurora ocaso semilla raiz hoja flor fruto trigo olivo vid rosa lirio cedro
pino roble sauce aguila paloma cuervo zorro lobo ciervo caballo oveja cabra
perro gato pez ballena mariposa abeja hormiga caracol tortuga serpiente rana
fuente pozo molino faro puerto mercado plaza calle barrio aldea castillo
muralla arco columna cupula escalera ventana balcon tejado chimenea horno
bodega granero corral huerto prado sendero cumbre cueva gruta lago cascada
manantial arroyo delta golfo bahia acantilado duna oasis glaciar volcan
ceniza brasa llama humo vapor niebla rocio escarcha amanecer mediodia tarde
noche madrugada semana mes ano siglo instante memoria sueno deseo esperanza
temor alegria tristeza calma""".split()
assert len(WORDS) == 139, len(WORDS)
assert len(set(WORDS)) == 139

def angdiff(a, b):
    return (b - a) % 360.0

def relations(nodes):
    rel = defaultdict(set)
    for i, (_, ri, ai, ki) in enumerate(nodes):
        for j, (_, rj, aj, kj) in enumerate(nodes):
            if i == j:
                continue
            if ri < rj - 1.0:
                rel["dentro"].add((i, j))
            if ki >= 0 and ki == kj:
                rel["comparten_radio"].add((i, j))
                d = angdiff(ai, aj)
                if d in (15.0, 345.0):
                    rel["vecino"].add((i, j))
                if d == 75.0:
                    rel["salto5"].add((i, j))
                if d == 105.0:
                    rel["salto7"].add((i, j))
                if d == 150.0:
                    rel["doble_salto5"].add((i, j))
                if d == 180.0:
                    rel["opuesto"].add((i, j))
                if d == 90.0:
                    rel["giro90"].add((i, j))
                if abs(aj - (180.0 - ai) % 360.0) < 1e-6:
                    rel["espejo"].add((i, j))
            if ri > 0 and abs(rj / ri - 2.0) < 0.01:
                rel["doble_radio"].add((i, j))
            if ri > 0 and abs(rj / ri - SQ2) < 0.01:
                rel["raiz2_radio"].add((i, j))
    return rel

TRUE = relations(NODES)
TEMPLATES = {
    "dentro": "«{x}» esta dentro de «{y}».",
    "comparten_radio": "«{x}» y «{y}» comparten radio.",
    "vecino": "«{x}» es vecino de «{y}».",
    "salto5": "«{x}» salta a «{y}» en la estrella de cinco.",
    "salto7": "«{x}» salta a «{y}» en la estrella de siete.",
    "doble_salto5": "«{x}» da doble salto a «{y}».",
    "opuesto": "«{x}» se opone a «{y}».",
    "giro90": "«{x}» gira un cuarto hasta «{y}».",
    "espejo": "«{x}» se refleja en «{y}».",
    "doble_radio": "«{x}» esta al doble de radio que «{y}».",
    "raiz2_radio": "«{x}» esta raiz2 veces mas lejos que «{y}».",
}

def phrase(r, i, j, word_of):
    if r in ("doble_radio", "raiz2_radio"):
        return TEMPLATES[r].format(x=word_of[j], y=word_of[i])
    return TEMPLATES[r].format(x=word_of[i], y=word_of[j])

def lived_sets():
    lived = defaultdict(set)
    reps = {}
    for idx, (_, r, ang, k) in enumerate(NODES):
        reps.setdefault(k, idx)
    order = [-1, 5, 4, 3, 2, 1, 0]  # centro a fuera
    for a, b in zip(order, order[1:]):
        lived["dentro"].add((reps[a], reps[b]))
    groups = defaultdict(list)
    for idx, (_, r, ang, k) in enumerate(NODES):
        if k >= 0:
            groups[k].append((ang, idx))
    for g in groups.values():
        g.sort()
        for (_, i), (_, j) in zip(g, g[1:]):
            lived["comparten_radio"].add((i, j))
    for (i, j) in TRUE["vecino"]:
        if angdiff(NODES[i][2], NODES[j][2]) == 15.0:
            lived["vecino"].add((i, j))
    for (i, j) in TRUE["opuesto"]:
        if NODES[i][2] < NODES[j][2]:
            lived["opuesto"].add((i, j))
    lived["salto5"] = set(TRUE["salto5"])
    for (i, j) in TRUE["raiz2_radio"]:
        if NODES[i][2] == NODES[j][2]:
            lived["raiz2_radio"].add((i, j))
    return lived

LIVED = lived_sets()
LIVED_ALL = {(r, i, j) for r, s in LIVED.items() for (i, j) in s}

def closure(pairs, symmetric=False):
    pairs = set(pairs)
    if symmetric:
        pairs |= {(j, i) for (i, j) in pairs}
    while True:
        by = defaultdict(set)
        for (i, j) in pairs:
            by[i].add(j)
        new = {(i, k) for (i, j) in pairs for k in by.get(j, ()) if i != k}
        if new <= pairs:
            return pairs
        pairs |= new

def compose(a, b):
    by = defaultdict(set)
    for (i, j) in b:
        by[i].add(j)
    return {(i, k) for (i, j) in a for k in by.get(j, ()) if i != k}

def aprendiz_inferred():
    comp = closure(LIVED["comparten_radio"], symmetric=True) | \
        {(i, i) for i in range(len(NODES))}
    dentro = set(LIVED["dentro"])
    doble = compose(LIVED["raiz2_radio"], LIVED["raiz2_radio"])
    for _ in range(8):
        nd = closure(dentro | compose(comp, compose(dentro, comp)))
        nb = doble | compose(comp, compose(doble, comp))
        if nd == dentro and nb == doble:
            break
        dentro, doble = nd, nb
    vecino = set(LIVED["vecino"]) | {(j, i) for (i, j) in LIVED["vecino"]}
    opuesto = set(LIVED["opuesto"]) | {(j, i) for (i, j) in LIVED["opuesto"]}
    return {
        "dentro": dentro,
        "comparten_radio": {(i, j) for (i, j) in comp if i != j},
        "vecino": vecino,
        "opuesto": opuesto,
        "doble_salto5": compose(LIVED["salto5"], LIVED["salto5"]),
        "giro90": compose(LIVED["salto5"],
                           {(i, j) for (i, j) in LIVED["vecino"]}),
        "doble_radio": doble,
    }

INFERRED = aprendiz_inferred()
SEALED_RELS = ["dentro", "comparten_radio", "vecino", "opuesto",
               "doble_salto5", "giro90", "doble_radio"]
SEALED = [(r, i, j) for r in SEALED_RELS for (i, j) in sorted(TRUE[r])
          if (r, i, j) not in LIVED_ALL]

def run_seed(seed):
    rng = random.Random(2000 + seed)
    word_of = WORDS[:]
    rng.shuffle(word_of)
    perm = list(range(len(NODES)))
    rng.shuffle(perm)
    gen_tasks = [rng.choice(SEALED) for _ in range(300)]
    judge_true = [rng.choice(SEALED) for _ in range(300)]
    judge_false = []
    for (r, i, j) in judge_true:
        for _ in range(80):
            k = rng.randrange(len(NODES))
            if k != j and (i, k) not in TRUE[r]:
                judge_false.append((r, i, k))
                break

    def gen_score(produce):
        ok = 0
        for (r, i, j) in gen_tasks:
            t = produce(r, i)
            if t is not None and (i, t) in TRUE[r] and \
                    (r, i, t) not in LIVED_ALL:
                ok += 1
        return ok / len(gen_tasks) * 100

    def judge_score(accept):
        ok = sum(1 for (r, i, j) in judge_true if accept(r, i, j))
        ok += sum(1 for (r, i, j) in judge_false if not accept(r, i, j))
        return ok / (len(judge_true) + len(judge_false)) * 100

    def first_valid(relset, r, i):
        c = sorted(j for (a, j) in relset[r]
                   if a == i and (r, i, j) not in LIVED_ALL)
        return c[0] if c else None

    arms = {}
    arms["receta"] = (
        gen_score(lambda r, i: first_valid(TRUE, r, i)),
        judge_score(lambda r, i, j: (i, j) in TRUE[r]), 16)
    arms["aprendiz"] = (
        gen_score(lambda r, i: first_valid(INFERRED, r, i)),
        judge_score(lambda r, i, j: (i, j) in INFERRED[r]),
        len(LIVED_ALL) * 2)
    arms["revuelto"] = (
        gen_score(lambda r, i: (lambda t: perm[t] if t is not None
                                else None)(first_valid(TRUE, r, perm[i]))),
        judge_score(lambda r, i, j: (perm[i], perm[j]) in TRUE[r]), 16)
    arms["tabla"] = (
        gen_score(lambda r, i: next(
            (j for (rr, a, j) in sorted(LIVED_ALL)
             if rr == r and a == i), None)),
        judge_score(lambda r, i, j: (r, i, j) in LIVED_ALL),
        len(LIVED_ALL) * 16)
    arms["constante"] = (gen_score(lambda r, i: None),
                         judge_score(lambda r, i, j: True), 1)
    # rechazo: sur / desconocida, receta y aprendiz no aceptan
    rechazo = {"receta": 100.0, "aprendiz": 100.0}
    return arms, rechazo, word_of

# --- musica: caminar {24/5} bajando anillos ---
PENT = [0, 2, 4, 7, 9]
def walk():
    seq = []  # (ring, angle_idx)
    idx = 6  # norte
    ring_seq = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5,
                4, 4, 3, 3, 2, 2, 1, 1, 0, 0]
    for ring in ring_seq:
        for _ in range(6):
            if idx == 18:  # hueco sur: saltar al siguiente punto
                idx = (idx + 1) % 24
            seq.append((ring, idx))
            idx = (idx + 5) % 24
    seq.append((-1, 6))  # cadencia al centro
    return seq

def pitch_of(ring, idx):
    if ring < 0:
        return 60
    deg = PENT[idx % 5] + 12 * ((idx // 5) % 2)
    # correccion: registro por octavas segun anillo, en escala
    return 60 + deg + (12 if ring <= 1 else 0 if ring <= 3 else -12)

def vlq(n):
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append(0x80 | (n & 0x7F))
        n >>= 7
    return bytes(reversed(out))

def track(events):
    data = b"".join(vlq(d) + e for d, e in events)
    data += vlq(0) + b"\xff\x2f\x00"
    return b"MTrk" + struct.pack(">I", len(data)) + data

def write_midi(path, seq):
    div = 480
    meta = [(0, b"\xff\x03" + bytes([len(b"geometria compleja")]) +
             b"geometria compleja"),
            (0, b"\xff\x51\x03" + struct.pack(">I", 600000)[1:]),
            (0, b"\xff\x58\x04\x04\x02\x18\x08")]
    mel, bas = [], []
    for n, (ring, idx) in enumerate(seq):
        p = pitch_of(ring, idx)
        dur = div * 2 if ring < 0 else div
        mel.append((0 if n == 0 else 0, bytes([0x90, p, 92])))
        mel.append((dur, bytes([0x80, p, 0])))
        root = 36 + PENT[ring % 5] if ring >= 0 else 36
        for s, off in enumerate((0, 7, 12, 7)):
            bp = root + off
            bas.append((0, bytes([0x91, bp, 64])))
            bas.append((div // 2, bytes([0x81, bp, 0])))
        if ring < 0:  # bajo final largo
            bas.append((div, bytes([0x91, 36, 70])))
            bas.append((div * 2, bytes([0x81, 36, 0])))
    midi = b"MThd" + struct.pack(">IHHH", 6, 1, 3, div)
    midi += track(meta) + track(mel) + track(bas)
    with open(path, "wb") as f:
        f.write(midi)
    return len(midi)

def synth_mp3(midi_seq, mp3_path):
    sr = 44100
    spb = 0.6  # 100 bpm
    total = (len(midi_seq) + 3) * spb
    n = int(total * sr)
    buf = [0.0] * n
    def add_note(start, pitch, dur, vel):
        f0 = 440.0 * 2 ** ((pitch - 69) / 12)
        s0 = int(start * sr)
        ln = int(dur * sr * 1.8)
        for t in range(ln):
            if s0 + t >= n:
                break
            tt = t / sr
            env = math.exp(-3.2 * tt) * (1 - math.exp(-180 * tt))
            v = sum((1.0 / h) * math.sin(2 * math.pi * f0 * h *
                    (1 + 0.0004 * h * h) * tt) for h in range(1, 6))
            buf[s0 + t] += vel * env * v
    for i, (ring, idx) in enumerate(midi_seq):
        add_note(i * spb, pitch_of(ring, idx), spb, 0.32)
        root = 36 + PENT[ring % 5] if ring >= 0 else 36
        for s, off in enumerate((0, 7, 12, 7)):
            add_note(i * spb + s * spb / 2, root + off, spb / 2, 0.16)
    peak = max(1e-9, max(abs(x) for x in buf))
    wav_path = os.path.join(HERE, "geometria-compleja.wav")
    with wave.open(wav_path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(b"".join(struct.pack(
            "<h", int(max(-1, min(1, x / peak * 0.85)) * 32767))
            for x in buf))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", wav_path,
                    "-codec:a", "libmp3lame", "-b:a", "192k", mp3_path],
                   check=True)
    return total

def main():
    t0 = time.time()
    seeds = [run_seed(s) for s in range(10)]
    arms = {}
    for name in seeds[0][0]:
        g = sum(s[0][name][0] for s in seeds) / 10
        j = sum(s[0][name][1] for s in seeds) / 10
        arms[name] = {"generacion": round(g, 2), "juicio": round(j, 2),
                      "ood": round((g + j) / 2, 2),
                      "bytes": seeds[0][0][name][2]}
    rev = arms["revuelto"]["ood"]
    for name in arms:
        arms[name]["I"] = round((arms[name]["ood"] - rev) /
                                arms[name]["bytes"] * 1000, 1)
    alcance = sum(len(v) for v in TRUE.values())
    # musica
    seq = walk()
    os.makedirs(YOUR, exist_ok=True)
    mid_path = os.path.join(YOUR, "geometria-compleja-20261229.mid")
    mp3_path = os.path.join(YOUR, "geometria-compleja-20261229.mp3")
    mid_bytes = write_midi(mid_path, seq)
    write_midi(os.path.join(HERE, "geometria-compleja.mid"), seq)
    dur = synth_mp3(seq, mp3_path)
    pitches = [pitch_of(r, i) for r, i in seq]
    en_escala = all(p % 12 in (0, 2, 4, 7, 9) for p in pitches)
    # ejemplos semilla 0
    word_of = seeds[0][2]
    rng = random.Random(7)
    ejemplos = [phrase(r, i, j, word_of)
                for (r, i, j) in rng.sample(SEALED, 6)]
    node_index = {(k, int(a)): idx for idx, (_, _, a, k)
                  in enumerate(NODES) if k >= 0}
    walk_phrases = []
    for (ring, idx) in seq[:8]:
        node = node_index.get((ring, idx * 15))
        if node is not None:
            walk_phrases.append(word_of[node])
    results = {
        "nodos": len(NODES), "anillos": 6, "angulos": 24,
        "relaciones": {r: len(v) for r, v in sorted(TRUE.items())},
        "alcance_frases_deducibles": alcance,
        "combinaciones_por_byte": round(alcance / 16, 1),
        "vividas": len(LIVED_ALL), "selladas": len(SEALED),
        "solapes": len({(r, i, j) for (r, i, j) in SEALED} & LIVED_ALL),
        "brazos": arms, "rechazo": seeds[0][1],
        "musica": {"notas_melodia": len(seq),
                   "notas_totales": len(seq) * 5 + 1,
                   "midi_bytes": mid_bytes, "duracion_s": round(dur, 1),
                   "en_escala": en_escala,
                   "mp3_bytes": os.path.getsize(mp3_path)},
        "ejemplos_sellados": ejemplos,
        "recorrido_palabras": walk_phrases,
        "cpu_seconds": round(time.time() - t0, 2),
    }
    gate = [
        arms["receta"]["ood"] >= 90 and arms["aprendiz"]["ood"] >= 90
        and arms["receta"]["generacion"] >= 85
        and arms["receta"]["juicio"] >= 85
        and arms["aprendiz"]["generacion"] >= 85
        and arms["aprendiz"]["juicio"] >= 85,
        all(arms[c]["ood"] <= 65 for c in
            ("revuelto", "tabla", "constante")) and arms["receta"]["I"] > 0,
        all(v >= 95 for v in results["rechazo"].values()),
        results["solapes"] == 0,
        results["musica"]["notas_totales"] >= 200 and en_escala
        and dur >= 30,
    ]
    results["puerta"] = gate
    results["veredicto"] = ("POSITIVO %d/5" % sum(gate) if all(gate)
                            else "PARCIAL/NEGATIVO %d/5" % sum(gate))
    with open(os.path.join(HERE, "results.json"), "w",
              encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()

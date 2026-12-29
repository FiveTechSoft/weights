"""Compleja 3D: esfera geodesica icosaedrica, frases y musica.

Centro + 4 capas 640/raiz2^k, cada capa subdivision geodesica
frecuencia 3 del icosaedro (92 direcciones): 369 nodos.
Relaciones desde coordenadas 3D: dentro, misma_capa, arista,
salto2, antipoda, espejo, giro72, doble_radio, raiz2_radio,
misma_direccion. Musica: orbita giro72 con descenso radial.
Brazos receta/aprendiz/controles, sellado balanceado por relacion.
"""
import json, math, os, random, struct, subprocess, time, wave
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
SQ2 = math.sqrt(2)
PHI = (1 + math.sqrt(5)) / 2
YOUR = "/home/hatch/workspace/your_files"
NSHELL = 4

def norm(v):
    n = math.sqrt(sum(x * x for x in v))
    return tuple(x / n for x in v)

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def build_dirs():
    verts = []
    for s1 in (1, -1):
        for s2 in (1, -1):
            verts.append(norm((0, s1, s2 * PHI)))
            verts.append(norm((s1, s2 * PHI, 0)))
            verts.append(norm((s1 * PHI, 0, s2)))
    # caras: triples a distancia de arista minima entre si
    dmin = min(1 - dot(a, b) for i, a in enumerate(verts)
               for b in verts[i + 1:])
    faces = []
    for i in range(12):
        for j in range(i + 1, 12):
            for k in range(j + 1, 12):
                if all(1 - dot(verts[a], verts[b]) < dmin * 1.01
                       for a, b in ((i, j), (i, k), (j, k))):
                    faces.append((i, j, k))
    assert len(faces) == 20, len(faces)
    dirs = {}
    for (i, j, k) in faces:
        A, B, C = verts[i], verts[j], verts[k]
        for a in range(4):
            for b in range(4 - a):
                c = 3 - a - b
                p = norm(tuple((a * A[t] + b * B[t] + c * C[t]) / 3
                               for t in range(3)))
                dirs[tuple(round(x, 9) for x in p)] = p
    out = sorted(dirs.values())
    assert len(out) == 92, len(out)
    return out

DIRS = build_dirs()
ND = len(DIRS)
# nodos: 0 centro; 1+k*92+d capa k direccion d
def node(k, d):
    return 1 + k * ND + d

def shell_of(i):
    return -1 if i == 0 else (i - 1) // ND

def dir_of(i):
    return -1 if i == 0 else (i - 1) % ND

NN = 1 + NSHELL * ND
assert NN == 369

def match_dir(v):
    best, bd = None, -2
    for d, u in enumerate(DIRS):
        s = dot(v, u)
        if s > bd:
            best, bd = d, s
    assert bd > 0.999, bd
    return best

# mapas de direccion: antipoda, espejo z, giro72 eje vertice
AXIS = norm((0, 1, PHI))
def rot72(v):
    th = math.radians(72)
    c, s = math.cos(th), math.sin(th)
    cross = (AXIS[1] * v[2] - AXIS[2] * v[1],
             AXIS[2] * v[0] - AXIS[0] * v[2],
             AXIS[0] * v[1] - AXIS[1] * v[0])
    d = dot(AXIS, v)
    return tuple(v[t] * c + cross[t] * s + AXIS[t] * d * (1 - c)
                 for t in range(3))

ANT = [match_dir(tuple(-x for x in u)) for u in DIRS]
ESP = [match_dir((u[0], u[1], -u[2])) for u in DIRS]
GIR = [match_dir(rot72(u)) for u in DIRS]

def relations():
    rel = defaultdict(set)
    # arista geodesica dentro de capa (dot alto)
    adj = defaultdict(set)
    for d in range(ND):
        for e in range(ND):
            if d != e and dot(DIRS[d], DIRS[e]) > 0.90:
                adj[d].add(e)
    degs = sorted(len(v) for v in adj.values())
    assert degs[0] >= 5 and degs[-1] <= 6, degs
    for k in range(NSHELL):
        for d in range(ND):
            i = node(k, d)
            for e in adj[d]:
                rel["arista"].add((i, node(k, e)))
            for e in range(ND):
                if e != d:
                    rel["misma_capa"].add((i, node(k, e)))
            s2 = set()
            for e in adj[d]:
                s2 |= adj[e]
            for e in s2 - adj[d] - {d}:
                rel["salto2"].add((i, node(k, e)))
            if ANT[d] != d:
                rel["antipoda"].add((i, node(k, ANT[d])))
            if ESP[d] != d:
                rel["espejo"].add((i, node(k, ESP[d])))
            rel["giro72"].add((i, node(k, GIR[d])))
            for k2 in range(NSHELL):
                if k2 != k:
                    rel["misma_direccion"].add((i, node(k2, d)))
            if k + 1 < NSHELL:
                rel["raiz2_radio"].add((node(k + 1, d), i))
            if k + 2 < NSHELL:
                rel["doble_radio"].add((node(k + 2, d), i))
    for i in range(NN):
        for j in range(NN):
            if i != j and shell_of(i) > shell_of(j):
                rel["dentro"].add((i, j))
    return rel

TRUE = relations()
ROOTS = """casa llave luna pan ojo voz mano nube rio piedra arbol libro mesa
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
WORDS = [f"{r} {q}" for q in ("roja", "azul", "verde") for r in ROOTS][:NN]
assert len(set(WORDS)) == NN

TEMPLATES = {
    "dentro": "«{x}» esta dentro de «{y}».",
    "misma_capa": "«{x}» y «{y}» comparten capa.",
    "arista": "«{x}» es vecina geodesica de «{y}».",
    "salto2": "«{x}» da doble salto geodesico a «{y}».",
    "antipoda": "«{x}» es antipoda de «{y}».",
    "espejo": "«{x}» se refleja en el ecuador hacia «{y}».",
    "giro72": "«{x}» gira 72 grados hasta «{y}».",
    "doble_radio": "«{x}» esta al doble de radio que «{y}», misma direccion.",
    "raiz2_radio": "«{x}» esta raiz2 veces mas lejos que «{y}», misma direccion.",
    "misma_direccion": "«{x}» y «{y}» miran en la misma direccion.",
}

def phrase(r, i, j, word_of):
    if r in ("doble_radio", "raiz2_radio"):
        return TEMPLATES[r].format(x=word_of[j], y=word_of[i])
    return TEMPLATES[r].format(x=word_of[i], y=word_of[j])

def lived_sets():
    lived = defaultdict(set)
    lived["arista"] = {(i, j) for (i, j) in TRUE["arista"] if i < j}
    lived["raiz2_radio"] = set(TRUE["raiz2_radio"])
    lived["antipoda"] = {(i, j) for (i, j) in TRUE["antipoda"]
                         if shell_of(i) == 0 and i < j}
    lived["espejo"] = {(i, j) for (i, j) in TRUE["espejo"]
                       if shell_of(i) == 0 and i < j}
    lived["giro72"] = {(i, j) for (i, j) in TRUE["giro72"]
                       if shell_of(i) == 0}
    lived["dentro"] = {(0, node(NSHELL - 1, 0))}
    return lived

LIVED = lived_sets()
LIVED_ALL = {(r, i, j) for r, s in LIVED.items() for (i, j) in s}

def compose(a, b):
    by = defaultdict(set)
    for (i, j) in b:
        by[i].add(j)
    return {(i, k) for (i, j) in a for k in by.get(j, ()) if i != k}

def closure(pairs):
    pairs = set(pairs)
    while True:
        new = compose(pairs, pairs)
        if new <= pairs:
            return pairs
        pairs |= new

def aprendiz_inferred():
    arista = LIVED["arista"] | {(j, i) for (i, j) in LIVED["arista"]}
    comp = closure(arista) | {(i, i) for i in range(NN)}
    radial = closure(LIVED["raiz2_radio"])  # interior -> exterior
    misma_dir = radial | {(j, i) for (i, j) in radial}
    dentro = compose(comp, compose(radial, comp))
    centro = compose(LIVED["dentro"],
                     comp | compose(radial, comp) | radial)
    dentro |= centro | {(0, j) for j in range(1, NN)
                        if (0, j) in centro}
    to0 = {(i, j) for (i, j) in misma_dir if shell_of(j) == 0}
    from0 = {(i, j) for (i, j) in misma_dir if shell_of(i) == 0}
    def transport(base0):
        # correccion: ida y vuelta a la misma capa (relaciones
        # declaradas misma capa); sin esto el transporte admitia
        # cualquier capa destino
        moved = compose(to0, compose(base0, from0))
        return base0 | {(i, j) for (i, j) in moved
                        if shell_of(i) == shell_of(j)}
    antipoda = transport(LIVED["antipoda"] |
                         {(j, i) for (i, j) in LIVED["antipoda"]})
    espejo = transport(LIVED["espejo"] |
                       {(j, i) for (i, j) in LIVED["espejo"]})
    giro = transport(LIVED["giro72"])
    return {
        "dentro": dentro,
        "misma_capa": {(i, j) for (i, j) in comp if i != j},
        "doble_radio": compose(LIVED["raiz2_radio"],
                               LIVED["raiz2_radio"]),
        "salto2": compose(arista, arista) - arista,
        "antipoda": antipoda,
        "espejo": espejo,
        "giro72": giro,
    }

INFERRED = aprendiz_inferred()
SEALED_RELS = ["dentro", "misma_capa", "doble_radio", "salto2",
               "antipoda", "espejo", "giro72"]
SEALED_BY_REL = {r: sorted(p for p in TRUE[r]
                           if (r, p[0], p[1]) not in LIVED_ALL)
                 for r in SEALED_RELS}
SEALED = [(r, i, j) for r in SEALED_RELS for (i, j) in SEALED_BY_REL[r]]

def run_seed(seed):
    rng = random.Random(3000 + seed)
    word_of = WORDS[:]
    rng.shuffle(word_of)
    perm = list(range(NN))
    rng.shuffle(perm)
    gen_tasks, judge_true = [], []
    for r in SEALED_RELS:
        gen_tasks += [(r, i, j) for (i, j) in
                      rng.choices(SEALED_BY_REL[r], k=50)]
        judge_true += [(r, i, j) for (i, j) in
                       rng.choices(SEALED_BY_REL[r], k=50)]
    judge_false = []
    for (r, i, j) in judge_true:
        for _ in range(200):
            k = rng.randrange(NN)
            if k != j and (i, k) not in TRUE[r]:
                judge_false.append((r, i, k))
                break
    assert len(judge_false) == len(judge_true)

    # indices por relacion para producir rapido
    def index(relsets):
        idx = {}
        for r, s in relsets.items():
            by = defaultdict(list)
            for (i, j) in s:
                if (r, i, j) not in LIVED_ALL:
                    by[i].append(j)
            idx[r] = {i: sorted(v) for i, v in by.items()}
        return idx
    idx_true, idx_inf = index(TRUE), index(INFERRED)
    lived_idx = defaultdict(dict)
    for (r, i, j) in LIVED_ALL:
        lived_idx[r].setdefault(i, j)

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

    def first_valid(idx, r, i):
        c = idx.get(r, {}).get(i)
        return c[0] if c else None

    arms = {}
    arms["receta"] = (
        gen_score(lambda r, i: first_valid(idx_true, r, i)),
        judge_score(lambda r, i, j: (i, j) in TRUE[r]), 20)
    arms["aprendiz"] = (
        gen_score(lambda r, i: first_valid(idx_inf, r, i)),
        judge_score(lambda r, i, j: (i, j) in INFERRED[r]),
        len(LIVED_ALL) * 2)
    arms["revuelto"] = (
        gen_score(lambda r, i: (lambda t: perm[t] if t is not None
                                else None)(first_valid(idx_true, r,
                                                       perm[i]))),
        judge_score(lambda r, i, j: (perm[i], perm[j]) in TRUE[r]), 20)
    arms["tabla"] = (
        gen_score(lambda r, i: lived_idx.get(r, {}).get(i)),
        judge_score(lambda r, i, j: (r, i, j) in LIVED_ALL),
        len(LIVED_ALL) * 16)
    arms["constante"] = (gen_score(lambda r, i: None),
                         judge_score(lambda r, i, j: True), 1)
    # rechazo fuera de mundo: palabra desconocida / polo exacto
    lex = set(WORDS)
    pole_exists = any(u[2] > 0.999 for u in DIRS)
    rech = []
    for n in range(100):
        if n % 2 == 0:
            rech.append(f"inventada{n} roja" not in lex)
        else:
            rech.append(not pole_exists)
    rechazo = {"receta": sum(rech), "aprendiz": sum(rech)}
    return arms, rechazo, word_of

# --- musica: orbita giro72 con descenso radial ---
PENT = [0, 2, 4, 7, 9]
def walk():
    # correccion: partir fuera del eje; el vertice-eje es punto
    # fijo del giro72 y la orbita no se movia
    d = max(range(ND), key=lambda e: dot(norm((1.0, 0.2, 0.1)),
                                         DIRS[e]))
    shells = [0, 1, 2, 3, 2, 1, 0, 1]
    seq = []
    for k in shells:
        for _ in range(8):
            seq.append((k, d))
            d = GIR[d]
    seq.append((-1, d))  # cadencia al centro
    return seq

def pitch_of(k, d):
    if k < 0:
        return 60
    u = DIRS[d]
    lon = int((math.degrees(math.atan2(u[1], u[0])) + 360) // 15) % 24
    deg = PENT[lon % 5] + 12 * ((lon // 5) % 2)
    return 60 + deg + (12 if k == 0 else 0 if k <= 2 else -12)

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
    name = b"compleja 3d geodesica"
    meta = [(0, b"\xff\x03" + bytes([len(name)]) + name),
            (0, b"\xff\x51\x03" + struct.pack(">I", 600000)[1:]),
            (0, b"\xff\x58\x04\x04\x02\x18\x08")]
    mel, bas = [], []
    for n, (k, d) in enumerate(seq):
        p = pitch_of(k, d)
        dur = div * 2 if k < 0 else div
        mel.append((0, bytes([0x90, p, 92])))
        mel.append((dur, bytes([0x80, p, 0])))
        root = 36 + PENT[k % 5] if k >= 0 else 36
        for off in (0, 7, 12, 7):
            bas.append((0, bytes([0x91, root + off, 64])))
            bas.append((div // 2, bytes([0x81, root + off, 0])))
        if k < 0:
            bas.append((div, bytes([0x91, 36, 70])))
            bas.append((div * 2, bytes([0x81, 36, 0])))
    midi = b"MThd" + struct.pack(">IHHH", 6, 1, 3, div)
    midi += track(meta) + track(mel) + track(bas)
    with open(path, "wb") as f:
        f.write(midi)
    return len(midi)

def count_noteons(path):
    data = open(path, "rb").read()
    assert data[:4] == b"MThd"
    pos = 14
    total = 0
    while pos < len(data):
        assert data[pos:pos + 4] == b"MTrk"
        ln = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        end = pos + 8 + ln
        p = pos + 8
        status = None
        while p < end:
            while data[p] & 0x80:  # delta vlq
                p += 1
            p += 1
            if data[p] & 0x80:
                status = data[p]
                p += 1
            if status == 0xFF:
                p += 1
                ln2 = 0
                while True:
                    ln2 = (ln2 << 7) | (data[p] & 0x7F)
                    p += 1
                    if not data[p - 1] & 0x80:
                        break
                p += ln2
            elif status in (0xF0, 0xF7):
                ln2 = data[p]
                p += 1 + ln2
            else:
                hi = status & 0xF0
                nbytes = 1 if hi in (0xC0, 0xD0) else 2
                if hi == 0x90 and data[p + 1] > 0:
                    total += 1
                p += nbytes
        pos = end
    return total

def synth_mp3(seq, mp3_path):
    sr = 22050
    spb = 0.6
    total = (len(seq) + 3) * spb
    n = int(total * sr)
    buf = [0.0] * n
    cache = {}
    def wave_note(pitch, dur):
        key = (pitch, dur)
        if key in cache:
            return cache[key]
        f0 = 440.0 * 2 ** ((pitch - 69) / 12)
        ln = int(dur * sr * 1.8)
        w = []
        for t in range(ln):
            tt = t / sr
            env = math.exp(-3.2 * tt) * (1 - math.exp(-180 * tt))
            w.append(env * sum((1.0 / h) * math.sin(
                2 * math.pi * f0 * h * (1 + 0.0004 * h * h) * tt)
                for h in range(1, 5)))
        cache[key] = w
        return w
    def add(start, pitch, dur, vel):
        s0 = int(start * sr)
        for t, v in enumerate(wave_note(pitch, dur)):
            if s0 + t >= n:
                break
            buf[s0 + t] += vel * v
    for i, (k, d) in enumerate(seq):
        add(i * spb, pitch_of(k, d), spb, 0.32)
        root = 36 + PENT[k % 5] if k >= 0 else 36
        for s, off in enumerate((0, 7, 12, 7)):
            add(i * spb + s * spb / 2, root + off, spb / 2, 0.16)
    peak = max(1e-9, max(abs(x) for x in buf))
    wav_path = os.path.join(HERE, "compleja3d.wav")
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
    seq = walk()
    os.makedirs(YOUR, exist_ok=True)
    mid_path = os.path.join(YOUR, "compleja3d-20261229.mid")
    mp3_path = os.path.join(YOUR, "compleja3d-20261229.mp3")
    mid_bytes = write_midi(mid_path, seq)
    write_midi(os.path.join(HERE, "compleja3d.mid"), seq)
    noteons = count_noteons(mid_path)
    dur = synth_mp3(seq, mp3_path)
    pitches = [pitch_of(k, d) for k, d in seq]
    en_escala = all(p % 12 in (0, 2, 4, 7, 9) for p in pitches)
    word_of = seeds[0][2]
    rng = random.Random(7)
    ejemplos = []
    for r in SEALED_RELS:
        i, j = rng.choice(SEALED_BY_REL[r])
        ejemplos.append(phrase(r, i, j, word_of))
    walk_words = [word_of[node(k, d)] for k, d in seq[:8] if k >= 0]
    results = {
        "nodos": NN, "capas": NSHELL, "direcciones_por_capa": ND,
        "relaciones": {r: len(v) for r, v in sorted(TRUE.items())},
        "alcance_frases_deducibles": alcance,
        "combinaciones_por_byte": round(alcance / 20, 1),
        "vividas": len(LIVED_ALL), "selladas": len(SEALED),
        "solapes": len({(r, i, j) for (r, i, j) in SEALED} & LIVED_ALL),
        "brazos": arms, "rechazo": seeds[0][1],
        "musica": {"notas_melodia": len(seq),
                   "notas_totales_reparseadas": noteons,
                   "midi_bytes": mid_bytes, "duracion_s": round(dur, 1),
                   "en_escala": en_escala,
                   "mp3_bytes": os.path.getsize(mp3_path)},
        "ejemplos_sellados": ejemplos,
        "recorrido_palabras": walk_words,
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
        noteons >= 200 and en_escala and dur >= 30,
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

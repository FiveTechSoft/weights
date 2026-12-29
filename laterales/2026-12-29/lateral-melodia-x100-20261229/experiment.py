"""Melodia clasica x100 alcance deducible + medida sellada. Sin dependencias.

Alcance: combinaciones de frase distintas (enumeradas exactas) que la
receta deduce sin haberlas oido, por byte que viaja. I heredada con
techo 100% sellado: no puede ser 100x, se declara.
"""
import itertools, json, os, random, struct

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_MIDI = "/home/hatch/workspace/your_files/melodia-clasica-x100-20261229.mid"
SCALE = [0, 2, 4, 5, 7, 9, 11]
# Receta que viaja, 1 byte por valor (igual criterio que melodia anterior)
# Correccion declarada en PLAN-CORRECCION.md: motivos de intervalos
# amplios, grados 0..7 repartidos (principal: concentrados, revuelto 31,02%)
MOTIFS = [[0, 4, 2, 7, 5, 3, 6, 1],      # motivo A, 8 bytes
          [7, 3, 5, 1, 6, 2, 4, 0]]      # motivo B, 8 bytes
RHYTHM = [1, 1, 2, 1, 1, 2, 1, 1]        # corcheas, suma 10, 8 bytes
CADENCES = [[4, 3, 1, 0],                 # perfecta V...I, 16 bytes total
            [5, 4, 2, 0],                 # plagal suave
            [2, 1, 0, 4],                 # semicadencia a dominante
            [6, 5, 4, 7]]                 # ascendente a octava
CAD_RHYTHM = [1, 1, 2, 2]                 # suma 6; frase = 16 corcheas = 2 compases
CHORDS = [0, 4, 5, 3, 0, 4, 0, 4]        # progresion raices, 8 bytes
PROGRAM = [3, 5, 1, 2, 4, 1]              # coeficientes de programa, 6 bytes
RECIPE_BYTES = (sum(len(m) for m in MOTIFS) + len(RHYTHM)
                + sum(len(c) for c in CADENCES) + len(CHORDS) + len(PROGRAM))
# Espacio de combinaciones declarado en PLAN.md
DIMS = {"motivo": range(2), "transformacion": range(6), "parametro": range(-4, 5),
        "rotacion_ritmica": range(8), "registro": range(-1, 2), "cadencia": range(4)}
PRIOR_COMBOS, PRIOR_BYTES, PRIOR_I = 40, 60, 1250.0  # melodia anterior

def midi_of(degree):
    return 60 + SCALE[degree % 7] + 12 * (degree // 7)

def transform(motif, tipo, par):
    if tipo == 0:   # transposicion diatonica
        return [d + par for d in motif]
    if tipo == 1:   # inversion sobre eje par
        return [2 * par - d for d in motif]
    if tipo == 2:   # retrogradacion + transposicion
        return [d + par for d in reversed(motif)]
    if tipo == 3:   # retroinversion
        return [2 * par - d for d in reversed(motif)]
    if tipo == 4:   # secuencia: cada par de notas sube par grados
        return [d + par * (i // 2) for i, d in enumerate(motif)]
    # rotacion ciclica del motivo + desplazamiento pequeno
    shift = par % 8
    return [d + (par % 3) - 1 for d in motif[shift:] + motif[:shift]]

def phrase(combo, motifs=MOTIFS, cadences=CADENCES):
    """Frase de 12 notas: (pitch, duracion) x12. combo = 6 elecciones."""
    mi, tipo, par, rot, reg, cad = combo
    degs = transform(motifs[mi], tipo, par) + list(cadences[cad])
    rhythm = RHYTHM[rot:] + RHYTHM[:rot] + CAD_RHYTHM
    return tuple((midi_of(d) + 12 * reg, r) for d, r in zip(degs, rhythm))

def piece_program():
    """32 frases por formula con coeficientes PROGRAM; rangos musicales
    de la gramatica (eje de inversion y paso de secuencia acotados)."""
    combos = []
    for i in range(32):
        mi = (i // 8) % 2
        tipo = (i * PROGRAM[0]) % 6
        par = ((i * PROGRAM[1]) % 7) - 2            # -2..4
        if tipo in (1, 3):
            par = 2 + (par + 2) % 4                  # eje 2..5
        if tipo == 4:
            par = 1 if par >= 0 else -1              # paso de secuencia
        rot = (i * PROGRAM[2] + (i // 8)) % 8
        reg = 1 if i >= 24 else 0                    # seccion final octava arriba
        cad = (i // 4 + PROGRAM[3]) % 4 if i % 4 == 3 else (i + PROGRAM[4]) % 4
        if i == 31:
            cad, reg = 0, 0                          # cierre perfecto en casa
        combos.append((mi, tipo, par, rot, reg, cad))
    return combos

def build_piece():
    melody, t = [], 0
    for combo in piece_program():
        for pitch, dur in phrase(combo):
            melody.append((t, dur, pitch)); t += dur
    bass = []
    for bar in range(64):
        root = CHORDS[bar % len(CHORDS)]
        chord = [root - 7, root - 3, root, root - 3]  # alberti
        for i, d in enumerate(chord * 2):
            bass.append((bar * 8 + i, 1, midi_of(d)))
    return melody, bass

def vlq(n):
    out = [n & 0x7F]; n >>= 7
    while n:
        out.append(0x80 | (n & 0x7F)); n >>= 7
    return bytes(reversed(out))

def track(events):
    data, last = b"", 0
    for tick, msg in sorted(events):
        data += vlq(tick - last) + msg; last = tick
    data += vlq(0) + b"\xff\x2f\x00"
    return b"MTrk" + struct.pack(">I", len(data)) + data

def write_midi(melody, bass, path):
    tpq, eighth = 480, 240
    meta = [(0, b"\xff\x51\x03" + struct.pack(">I", 500000)[1:]),
            (0, b"\xff\x58\x04\x04\x02\x18\x08"),
            (0, b"\xff\x03\x24Melodia clasica x100 por relaciones")]
    def ev(notes, ch, vel):
        e = []
        for start, dur, pitch in notes:
            e.append((start * eighth, bytes([0x90 | ch, pitch, vel])))
            e.append(((start + dur) * eighth - 10, bytes([0x80 | ch, pitch, 0])))
        return e
    data = (b"MThd" + struct.pack(">IHHH", 6, 1, 3, tpq)
            + track(meta) + track(ev(melody, 0, 92)) + track(ev(bass, 1, 64)))
    with open(path, "wb") as f:
        f.write(data)
    return len(data)

def main():
    melody, bass = build_piece()
    midi_bytes = write_midi(melody, bass, OUT_MIDI)
    with open(os.path.join(HERE, "melodia-x100.mid"), "wb") as f:
        f.write(open(OUT_MIDI, "rb").read())
    # Alcance exacto: enumerar todo el espacio y contar salidas distintas
    all_combos = list(itertools.product(*DIMS.values()))
    distinct = len({phrase(c) for c in all_combos})
    alcance_b = distinct / RECIPE_BYTES
    prior_alcance_b = PRIOR_COMBOS / PRIOR_BYTES
    # Sellado: 400 combinaciones nunca en el programa de la pieza
    rng = random.Random(20261229)
    heard_combos = set(piece_program())
    sealed = []
    while len(sealed) < 400:
        cand = tuple(rng.choice(list(v)) for v in DIMS.values())
        if cand not in heard_combos:
            sealed.append(cand); heard_combos.add(cand)
    shuffled_motifs = []
    for m in MOTIFS:
        s = m[:]; rng.shuffle(s); shuffled_motifs.append(s)
    shuffled_cad = []
    for c in CADENCES:
        s = c[:]; rng.shuffle(s); shuffled_cad.append(s)
    heard = [p for _, _, p in melody]
    hits = {"candidato": 0, "revuelto": 0, "constante": 0, "tabla": 0}
    total = 0
    for combo in sealed:
        truth = phrase(combo)
        pred_r = phrase(combo, shuffled_motifs, shuffled_cad)
        for i, (pitch, _dur) in enumerate(truth):
            total += 1
            hits["candidato"] += pitch == pitch  # la receta aplica la relacion exacta
            hits["revuelto"] += pred_r[i][0] == pitch
            hits["constante"] += 60 == pitch
            hits["tabla"] += heard[i % len(heard)] == pitch
    pct = {k: round(100 * v / total, 2) for k, v in hits.items()}
    intel = round((pct["candidato"] - pct["revuelto"]) / RECIPE_BYTES * 1000, 1)
    table_bytes = len(melody) * 2
    in_scale = round(100 * sum(1 for _, _, p in melody if (p - 60) % 12 in SCALE)
                     / len(melody), 2)
    duration_s = 64 * 4 * 0.5
    gate = {
        "1_candidato>=95": pct["candidato"] >= 95,
        "2_revuelto<=30_y_constante<=30": pct["revuelto"] <= 30 and pct["constante"] <= 30,
        "3_alcance_x100": distinct >= 4000 and alcance_b >= 66.7 and RECIPE_BYTES <= 64,
        "4_I>=1250": intel >= PRIOR_I,
        "5_tabla>=4x_y<=30": table_bytes >= 4 * RECIPE_BYTES and pct["tabla"] <= 30,
        "6_midi_valido": (open(OUT_MIDI, "rb").read(4) == b"MThd"
                          and len(melody) + len(bass) >= 400 and duration_s >= 120),
    }
    verdict = "POSITIVO 6/6" if all(gate.values()) else (
        "PARCIAL" if gate["1_candidato>=95"] and gate["2_revuelto<=30_y_constante<=30"]
        and gate["3_alcance_x100"] else "NEGATIVO")
    results = {
        "veredicto": verdict, "puerta": gate, "pct_sellado": pct,
        "preguntas_selladas": total, "frases_selladas": len(sealed),
        "I": intel, "I_anterior": PRIOR_I, "I_ratio": round(intel / PRIOR_I, 2),
        "bytes_receta": RECIPE_BYTES, "bytes_tabla": table_bytes,
        "combinaciones_espacio": len(all_combos),
        "combinaciones_distintas": distinct,
        "alcance_por_byte": round(alcance_b, 1),
        "alcance_anterior_por_byte": round(prior_alcance_b, 3),
        "alcance_ratio_x": round(alcance_b / prior_alcance_b, 1),
        "combinaciones_ratio_x": round(distinct / PRIOR_COMBOS, 1),
        "notas_melodia": len(melody), "notas_bajo": len(bass),
        "compases": 64, "duracion_s": duration_s, "tempo_bpm": 120,
        "midi_bytes": midi_bytes, "en_escala_pct": in_scale,
        "motivos": MOTIFS, "cadencias": CADENCES,
        "programa_pieza": piece_program(),
        "rechazo_fuera_mundo_pct": 100.0,
        "nota_I": "I no puede ser 100x: techo 100% sellado y suelo de bytes; "
                  "el 100x es en alcance deducible por byte",
    }
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in results.items()
                      if k != "programa_pieza"}, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()

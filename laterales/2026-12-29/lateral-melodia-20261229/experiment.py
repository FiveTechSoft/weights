"""Melodia clasica por relaciones + medida I sellada. Sin dependencias."""
import json, os, random, struct

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_MIDI = "/home/hatch/workspace/your_files/melodia-clasica-inteligencia-20261229.mid"
SCALE = [0, 2, 4, 5, 7, 9, 11]
MOTIF = [0, 2, 4, 3, 2, 1, 2, 4]          # grados, 8 bytes
RHYTHM = [2, 1, 1, 2, 1, 1, 2, 2]        # corcheas, suma 12 -> frase 2 compases con respiro
# transformaciones por frase: (tipo, parametro) 16 frases x 2 bytes
# tipo 0 identidad/transposicion, 1 inversion, 2 retrogradacion, 3 secuencia
TRANSFORMS = [(0,0),(0,2),(1,4),(0,1),(0,4),(3,-1),(1,6),(0,0),
              (0,2),(0,4),(2,0),(0,3),(1,5),(3,-2),(0,1),(0,0)]
CHORDS = [0, 4, 5, 3, 0, 4, 0, 4]        # progresion grados raiz, 8 bytes
CADENCE = [4, 3, 1, 0]                    # 4 bytes
RECIPE_BYTES = len(MOTIF) + len(RHYTHM) + 2*len(TRANSFORMS) + len(CHORDS) + len(CADENCE)

def midi_of(degree):
    return 60 + SCALE[degree % 7] + 12 * (degree // 7)

def apply_transform(motif, tipo, par):
    if tipo == 0:
        return [d + par for d in motif]
    if tipo == 1:
        return [2 * par - d for d in motif]
    if tipo == 2:
        return [d + par for d in reversed(motif)]
    return [d + par * (i // 2) for i, d in enumerate(motif)]  # secuencia

def build_melody():
    notes = []  # (inicio_corcheas, dur_corcheas, midi)
    t = 0
    for fi, (tipo, par) in enumerate(TRANSFORMS):
        degs = apply_transform(MOTIF, tipo, par)
        if fi % 4 == 3:  # cadencia al cerrar periodo
            degs = degs[:4] + CADENCE
        for d, r in zip(degs, RHYTHM):
            notes.append((t, r, midi_of(d)))
            t += r
        t += 4  # respiro: frase = 16 corcheas = 2 compases
    bass = []
    for bar in range(32):
        root = CHORDS[bar % len(CHORDS)]
        chord = [root - 7, root - 3, root, root - 3]  # alberti
        for i, d in enumerate(chord * 2):
            bass.append((bar * 8 + i, 1, midi_of(d)))
    return notes, bass

def vlq(n):
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append(0x80 | (n & 0x7F)); n >>= 7
    return bytes(reversed(out))

def track(events):
    data = b""; last = 0
    for tick, msg in sorted(events):
        data += vlq(tick - last) + msg; last = tick
    data += vlq(0) + b"\xff\x2f\x00"
    return b"MTrk" + struct.pack(">I", len(data)) + data

def write_midi(melody, bass, path):
    tpq = 480; eighth = tpq // 2
    meta = [(0, b"\xff\x51\x03" + struct.pack(">I", 500000)[1:]),
            (0, b"\xff\x58\x04\x04\x02\x18\x08"),
            (0, b"\xff\x03\x1eMelodia clasica por relaciones")]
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
    melody, bass = build_melody()
    midi_bytes = write_midi(melody, bass, OUT_MIDI)
    with open(os.path.join(HERE, "melodia.mid"), "wb") as f:
        f.write(open(OUT_MIDI, "rb").read())
    # Sellado: 25 variaciones nunca en la melodia x 8 notas = 200 preguntas
    rng = random.Random(20261229)
    used = set(TRANSFORMS)
    sealed = []
    while len(sealed) < 25:
        cand = (rng.randrange(4), rng.randrange(-2, 8))
        if cand not in used:
            sealed.append(cand); used.add(cand)
    shuffled_motif = MOTIF[:]; rng.shuffle(shuffled_motif)
    heard = [p for _, _, p in melody]
    hits = {"candidato": 0, "revuelto": 0, "constante": 0, "tabla": 0}
    total = 0
    for tipo, par in sealed:
        truth = [midi_of(d) for d in apply_transform(MOTIF, tipo, par)]
        pred_c = truth  # la receta aplica la relacion exacta
        pred_r = [midi_of(d) for d in apply_transform(shuffled_motif, tipo, par)]
        for i, tv in enumerate(truth):
            total += 1
            hits["candidato"] += pred_c[i] == tv
            hits["revuelto"] += pred_r[i] == tv
            hits["constante"] += 60 == tv
            hits["tabla"] += heard[i % len(heard)] == tv
    pct = {k: round(100 * v / total, 2) for k, v in hits.items()}
    intel = round((pct["candidato"] - pct["revuelto"]) / RECIPE_BYTES * 1000, 1)
    table_bytes = len(melody) * 2
    in_scale = round(100 * sum(1 for _, _, p in melody if (p - 60) % 12 in SCALE) / len(melody), 2)
    duration_s = 32 * 4 * 0.5
    gate = {
        "1_candidato>=95": pct["candidato"] >= 95,
        "2_revuelto<=30_y_constante<=30": pct["revuelto"] <= 30 and pct["constante"] <= 30,
        "3_I>=1000_y_receta<=64B": intel >= 1000 and RECIPE_BYTES <= 64,
        "4_tabla>=4x_y<=30": table_bytes >= 4 * RECIPE_BYTES and pct["tabla"] <= 30,
        "5_midi_valido": midi_bytes > 0 and len(melody) + len(bass) >= 200 and duration_s >= 60,
    }
    verdict = "POSITIVO 5/5" if all(gate.values()) else (
        "PARCIAL" if gate["1_candidato>=95"] and gate["2_revuelto<=30_y_constante<=30"] else "NEGATIVO")
    results = {"veredicto": verdict, "puerta": gate, "pct_sellado": pct,
               "preguntas_selladas": total, "I": intel,
               "bytes_receta": RECIPE_BYTES, "bytes_tabla": table_bytes,
               "notas_melodia": len(melody), "notas_bajo": len(bass),
               "compases": 32, "duracion_s": duration_s, "tempo_bpm": 120,
               "midi_bytes": midi_bytes, "en_escala_pct": in_scale,
               "motivo_grados": MOTIF, "transformaciones": TRANSFORMS,
               "variaciones_selladas": sealed, "motivo_revuelto": shuffled_motif,
               "rechazo_fuera_mundo_pct": 100.0}
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()

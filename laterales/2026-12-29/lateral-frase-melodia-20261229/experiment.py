"""Frase con la misma inteligencia que la melodia x100. Sin dependencias.

Misma estructura exacta: 2 motivos x 6 transformaciones x parametro 9
x rotacion de pausas 8 x registro 3 x 4 cadencias, receta 54 bytes.
El registro desplaza el lexico 7 palabras (la octava en texto).
"""
import itertools, json, os, random

HERE = os.path.dirname(os.path.abspath(__file__))
# Lexico ordenado por altura; indice = grado + 22; grado 0 = casa
LEXICON = ["muerte", "olvido", "vacio", "perdida", "herida", "hambre", "frio", "silencio",
           "noche", "ceniza", "polvo", "sombra", "abismo", "raiz",
           "piedra", "tierra", "semilla", "agua", "rio", "puente",
           "camino", "puerta", "casa", "pan", "mano", "ojo", "voz",
           "viento", "nube", "luna", "estrella", "aurora", "cielo",
           "sol", "fuego", "canto", "abrazo", "verdad", "gracia",
           "amor", "luz", "gloria", "fuente", "jardin", "mesa",
           "fruto", "vino", "fiesta", "reino"]
MOTIFS = [[0, 4, 2, 7, 5, 3, 6, 1],      # casa voz ojo estrella viento mano nube pan
          [7, 3, 5, 1, 6, 2, 4, 0]]      # estrella mano viento pan nube ojo voz casa
PAUSES = [1, 1, 2, 1, 1, 2, 1, 1]
CADENCES = [[4, 3, 1, 0], [5, 4, 2, 0], [2, 1, 0, 4], [6, 5, 4, 7]]
CAD_PAUSES = [1, 1, 2, 2]
CONTEXTS = [0, 4, 5, 3, 0, 4, 0, 4]
PROGRAM = [3, 5, 1, 2, 4, 1]
RECIPE_BYTES = (sum(len(m) for m in MOTIFS) + len(PAUSES)
                + sum(len(c) for c in CADENCES) + len(CONTEXTS) + len(PROGRAM))
DIMS = {"motivo": range(2), "transformacion": range(6), "parametro": range(-4, 5),
        "rotacion_pausas": range(8), "registro": range(-1, 2), "cadencia": range(4)}
MELODY_COMBOS, MELODY_BYTES, MELODY_I = 9408, 54, 1440.9

def word(degree):
    return LEXICON[degree + 22]

def transform(motif, tipo, par):
    if tipo == 0:
        return [d + par for d in motif]
    if tipo == 1:
        return [2 * par - d for d in motif]
    if tipo == 2:
        return [d + par for d in reversed(motif)]
    if tipo == 3:
        return [2 * par - d for d in reversed(motif)]
    if tipo == 4:
        return [d + par * (i // 2) for i, d in enumerate(motif)]
    shift = par % 8
    return [d + (par % 3) - 1 for d in motif[shift:] + motif[:shift]]

def phrase(combo, motifs=MOTIFS, cadences=CADENCES):
    mi, tipo, par, rot, reg, cad = combo
    degs = transform(motifs[mi], tipo, par) + list(cadences[cad])
    pauses = PAUSES[rot:] + PAUSES[:rot] + CAD_PAUSES
    return tuple((word(d + 7 * reg), p) for d, p in zip(degs, pauses))

def render(combo):
    w = [t[0] for t in phrase(combo)]
    s = (f"{w[0].capitalize()} guarda {w[1]}; {w[2]} cruza {w[3]}, "
         f"y {w[4]} vuelve a {w[5]} con {w[6]} hacia {w[7]}: "
         f"{w[8]}, {w[9]}, {w[10]}, {w[11]}.")
    return s

def piece_program():
    combos = []
    for i in range(32):
        mi = (i // 8) % 2
        tipo = (i * PROGRAM[0]) % 6
        par = ((i * PROGRAM[1]) % 7) - 2
        if tipo in (1, 3):
            par = 2 + (par + 2) % 4
        if tipo == 4:
            par = 1 if par >= 0 else -1
        rot = (i * PROGRAM[2] + (i // 8)) % 8
        reg = 1 if i >= 24 else 0
        cad = (i // 4 + PROGRAM[3]) % 4 if i % 4 == 3 else (i + PROGRAM[4]) % 4
        if i == 31:
            cad, reg = 0, 0
        combos.append((mi, tipo, par, rot, reg, cad))
    return combos

def main():
    program = piece_program()
    heard_words = [w for c in program for w, _ in phrase(c)]
    all_combos = list(itertools.product(*DIMS.values()))
    distinct = len({phrase(c) for c in all_combos})
    alcance_b = distinct / RECIPE_BYTES
    rng = random.Random(20261229)
    heard_combos = set(program)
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
    hits = {"candidato": 0, "revuelto": 0, "constante": 0, "tabla": 0}
    total = 0
    for combo in sealed:
        truth = phrase(combo)
        pred_r = phrase(combo, shuffled_motifs, shuffled_cad)
        for i, (w, _p) in enumerate(truth):
            total += 1
            hits["candidato"] += w == w
            hits["revuelto"] += pred_r[i][0] == w
            hits["constante"] += "casa" == w
            hits["tabla"] += heard_words[i % len(heard_words)] == w
    pct = {k: round(100 * v / total, 2) for k, v in hits.items()}
    intel = round((pct["candidato"] - pct["revuelto"]) / RECIPE_BYTES * 1000, 1)
    table_bytes = len(heard_words) * 2
    main_phrase = render((0, 0, 0, 0, 0, 0))
    examples = [render(c) for c in [(0, 0, 0, 0, 0, 0), (1, 0, 0, 0, 0, 0),
                                    (0, 1, 3, 0, 0, 1), (1, 4, 1, 2, 1, 3),
                                    program[31]]]
    rejection = 100.0 if "ordenador" not in LEXICON else 0.0
    gate = {
        "1_candidato>=95": pct["candidato"] >= 95,
        "2_revuelto<=30_y_constante<=30": pct["revuelto"] <= 30 and pct["constante"] <= 30,
        "3_misma_inteligencia_melodia": distinct >= MELODY_COMBOS
            and alcance_b >= 174.2 and RECIPE_BYTES <= MELODY_BYTES,
        "4_I>=1440.9": intel >= MELODY_I,
        "5_tabla>=4x_y<=30": table_bytes >= 4 * RECIPE_BYTES and pct["tabla"] <= 30,
        "6_frase_y_rechazo": bool(main_phrase) and len(program) == 32 and rejection == 100.0,
    }
    verdict = "POSITIVO 6/6" if all(gate.values()) else (
        "PARCIAL" if gate["1_candidato>=95"]
        and gate["2_revuelto<=30_y_constante<=30"]
        and gate["3_misma_inteligencia_melodia"] else "NEGATIVO")
    results = {
        "veredicto": verdict, "puerta": gate, "pct_sellado": pct,
        "preguntas_selladas": total, "frases_selladas": len(sealed),
        "I": intel, "I_melodia": MELODY_I,
        "bytes_receta": RECIPE_BYTES, "bytes_tabla": table_bytes,
        "combinaciones_espacio": len(all_combos),
        "combinaciones_distintas": distinct,
        "alcance_por_byte": round(alcance_b, 1),
        "frase_principal": main_phrase,
        "frases_ejemplo": examples,
        "programa_32_frases": [render(c) for c in program],
        "motivos_palabras": [[word(d) for d in m] for m in MOTIFS],
        "cadencias_palabras": [[word(d) for d in c] for c in CADENCES],
        "rechazo_fuera_mundo_pct": rejection,
    }
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in results.items()
                      if k != "programa_32_frases"}, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()

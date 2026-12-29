"""Frase e inteligencia en paralelo con el nano. I=(OOD%-revuelto%)/bytes*1000.
Lector determinista declarado: lee solo el texto de la frase.
Ver PLAN.md (puerta MCP validate_plan antes de medir)."""
import importlib.util, json, os, random, re, time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "esc", os.path.join(HERE, "..", "lateral-escalera-inteligencia-20261229",
                        "experiment.py"))
esc = importlib.util.module_from_spec(spec); spec.loader.exec_module(esc)
acc, clase = esc.acc, esc.clase

F0 = "Dos símbolos y un contexto dan una clase."
POEMA = ("Oh símbolos errantes bajo la luna de las clases, danzad en "
         "círculos de plata mientras el contexto, río antiguo, murmura "
         "nombres sin número y la clase, estrella lejana, promete un "
         "orden que ningún ojo ha medido todavía en la noche serena. ")

def frases(val, rng):
    lista = ",".join(str(v) for v in val)
    f1 = F0 + f" Valores de s0 a s47: {lista}."
    f2 = f1 + " La relación es clase=(v[x]+v[y]) mod 12."
    f3 = f1 + " La relación es clase=(v[x]+(1+z)v[y]) mod 12."
    f4 = f3 + " Y componiendo dos parejas, clase2=(c1+2c2) mod 12."
    relleno = (POEMA * 4)[:len(f4.encode())]
    f5 = f4 + " " + relleno
    contra = (POEMA * 4)
    while len(contra.encode()) < len(f3.encode()):
        contra += POEMA
    return {"F0": F0, "F1": f1, "F2": f2, "F3": f3, "F4": f4, "F5": f5,
            "contraejemplo": contra}

def revuelta(frase, rng):
    m = re.search(r"Valores de s0 a s47: ([0-9,]+)\.", frase)
    if not m:
        return frase
    vals = m.group(1).split(",")
    rng.shuffle(vals)
    return frase[:m.start(1)] + ",".join(vals) + frase[m.end(1):]

def lector(frase):
    """Devuelve (valores|None, ley|None, compone). Solo lee el texto."""
    m = re.search(r"Valores de s0 a s47: ([0-9,]+)\.", frase)
    val = [int(t) for t in m.group(1).split(",")] if m else None
    if val is not None and len(val) != 48:
        val = None
    ley = ("contexto" if "clase=(v[x]+(1+z)v[y]) mod 12" in frase else
           "simple" if "clase=(v[x]+v[y]) mod 12" in frase else None)
    return val, ley, "clase2=(c1+2c2) mod 12" in frase

def responde_frase(frase, x, y, z, reserva=0):
    if not (0 <= x < 48 and 0 <= y < 48 and 0 <= z < 4):
        return None
    val, ley, _ = lector(frase)
    if val is None or ley is None:
        return reserva
    if ley == "contexto":
        return (val[x] + (1 + z) * val[y]) % 12
    return (val[x] + val[y]) % 12

def responde_frase2(frase, q, reserva=0):
    val, ley, compone = lector(frase)
    if val is None or ley != "contexto" or not compone:
        return reserva
    c1 = (val[q[0]] + (1 + q[2]) * val[q[1]]) % 12
    c2 = (val[q[3]] + (1 + q[5]) * val[q[4]]) % 12
    return (c1 + 2 * c2) % 12

def una_semilla(seed):
    rng, val, retenidas, vivibles = esc.mundo(seed)
    pruebas = [(x, y, z) for (x, y) in retenidas for z in range(4)]
    verdad = [clase(val, x, y, z) for x, y, z in pruebas]
    quads = esc.quadruplas(rng, retenidas, 2000)
    verdad2 = esc.verdad_l2(val, quads, 2)
    r, bytes_ = {}, {}
    fr = frases(val, rng)
    for nombre, frase in fr.items():
        bytes_[nombre] = len(frase.encode())
        r[nombre + "_l1"] = acc(
            [responde_frase(frase, x, y, z) for x, y, z in pruebas], verdad)
        r[nombre + "_l2"] = acc(
            [responde_frase2(frase, q) for q in quads], verdad2)
        rev = revuelta(frase, rng)
        assert len(rev.encode()) == bytes_[nombre]
        r[nombre + "_revuelto_l1"] = acc(
            [responde_frase(rev, x, y, z) for x, y, z in pruebas], verdad)
        r[nombre + "_revuelto_l2"] = acc(
            [responde_frase2(rev, q) for q in quads], verdad2)
    r["constante"] = acc([0] * len(verdad), verdad)
    fuera = [(48, 1, 0), (1, 99, 0), (1, 2, 4), (-1, 2, 0), (1, 2, -1)]
    r["rechazo"] = 100 * sum(
        1 for f in fuera if responde_frase(fr["F4"], *f) is None) / len(fuera)

    # brazo nano en paralelo: misma vida y preguntas de la escalera
    vida = esc.vida_l1(rng, vivibles, 2400, val)
    reserva = Counter(c for *_, c in vida).most_common(1)[0][0]
    memoria = defaultdict(Counter)
    for x, y, z, c in vida:
        memoria[(x, y, z)][c] += 1
    tabla = {k: cnt.most_common(1)[0][0] for k, cnt in memoria.items()}
    claves = list(tabla); valores = [tabla[k] for k in claves]
    rng.shuffle(valores)
    tabla_rev = dict(zip(claves, valores))
    r["N0_l1"] = acc([tabla.get(p, reserva) for p in pruebas], verdad)
    r["N0_revuelto_l1"] = acc([tabla_rev.get(p, reserva) for p in pruebas],
                              verdad)
    cod_s = esc.ajustar_codigos(vida, [1, 1, 1, 1], rng)
    r["N1_l1"] = acc([(cod_s[x] + cod_s[y]) % 12 for x, y, z in pruebas],
                     verdad)
    bar = cod_s[:]; rng.shuffle(bar)
    r["N1_revuelto_l1"] = acc([(bar[x] + bar[y]) % 12
                               for x, y, z in pruebas], verdad)
    cod = esc.ajustar_codigos(vida, [1, 2, 3, 4], rng)
    r["N2_l1"] = acc([esc.c1_de(cod, x, y, z) for x, y, z in pruebas],
                     verdad)
    bar = cod[:]; rng.shuffle(bar)
    r["N2_revuelto_l1"] = acc([esc.c1_de(bar, x, y, z)
                               for x, y, z in pruebas], verdad)
    vida2 = esc.quadruplas(rng, vivibles, 600)
    verdad2_vida = esc.verdad_l2(val, vida2, 2)
    mapa = defaultdict(Counter)
    for q, t in zip(vida2, verdad2_vida):
        c = t if rng.random() >= 0.02 else rng.randrange(12)
        mapa[(esc.c1_de(cod, q[0], q[1], q[2]),
              esc.c1_de(cod, q[3], q[4], q[5]))][c] += 1
    tabla_comp = {k: cnt.most_common(1)[0][0] for k, cnt in mapa.items()}
    reserva2 = Counter(verdad2_vida).most_common(1)[0][0]
    r["N3_l2"] = acc(esc.pred_l2(cod, tabla_comp, quads, reserva2), verdad2)
    claves = list(tabla_comp); valores = [tabla_comp[k] for k in claves]
    rng.shuffle(valores)
    r["N3_revuelto_l2"] = acc(
        esc.pred_l2(cod, dict(zip(claves, valores)), quads, reserva2),
        verdad2)
    return r, bytes_, fr

def main():
    t0 = time.time()
    corridas = [[una_semilla(s) for s in range(10)] for _ in range(2)]
    assert [c[0] for c in corridas[0]] == [c[0] for c in corridas[1]], \
        "determinismo"
    semillas = corridas[0]
    medias = {k: round(sum(s[0][k] for s in semillas) / 10, 2)
              for k in semillas[0][0]}
    bytes_med = {k: round(sum(s[1][k] for s in semillas) / 10, 1)
                 for k in semillas[0][1]}
    bytes_med.update({"N0": 4608, "N1": 28, "N2": 32, "N3": 104})
    def I(nombre, nivel):
        return round((medias[f"{nombre}_{nivel}"]
                      - medias[f"{nombre}_revuelto_{nivel}"])
                     / bytes_med[nombre] * 1000, 2)
    intel = {f: I(f, "l1") for f in
             ["F0", "F1", "F2", "F3", "contraejemplo", "N0", "N1", "N2"]}
    intel["F4"] = I("F4", "l2"); intel["F5"] = I("F5", "l2")
    intel["N3"] = I("N3", "l2")
    puerta = {
        "1_datos_sin_relacion": medias["F0_l1"] <= 25
            and medias["F1_l1"] <= 25 and medias["F2_l1"] >= 25
            and medias["F2_l1"] >= medias["F1_l1"] + 15,
        "2_relacion_contexto": medias["F3_l1"] >= 90
            and medias["F3_l1"] >= medias["F2_l1"] + 30
            and medias["F3_revuelto_l1"] <= 25
            and medias["constante"] <= 25
            and intel["F3"] > intel["F2"] > intel["F1"],
        "3_composicion": medias["F3_l2"] <= 25
            and medias["F4_l2"] >= 90 and medias["rechazo"] == 100,
        "4_contraejemplo": medias["contraejemplo_l1"] <= 25
            and bytes_med["contraejemplo"] >= bytes_med["F3"],
        "5_elaborada_redundante": medias["F5_l2"] - medias["F4_l2"] <= 2
            and intel["F5"] < intel["F4"],
        "6_paralelo_nano": medias["N0_l1"] <= 25
            and medias["N2_l1"] >= 90 and medias["N3_l2"] >= 90
            and intel["N2"] > intel["N1"]
            and intel["N0"] == min(intel["N0"], intel["N1"], intel["N2"]),
    }
    veredicto = ("POSITIVO" if all(puerta.values()) else
                 "PARCIAL" if puerta["1_datos_sin_relacion"]
                 and puerta["2_relacion_contexto"]
                 and puerta["4_contraejemplo"] else "NEGATIVO")
    out = {"medias_10_semillas": medias, "bytes_medios": bytes_med,
           "inteligencia_I": intel, "azar": round(100 / 12, 2),
           "puerta": puerta,
           "veredicto": f"{veredicto} {sum(puerta.values())}/6",
           "determinismo": True,
           "frases_semilla0": semillas[0][2],
           "cpu_seconds": round(time.time() - t0, 2)}
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items()
                      if k != "frases_semilla0"}, indent=2,
                     ensure_ascii=False))

if __name__ == "__main__":
    main()

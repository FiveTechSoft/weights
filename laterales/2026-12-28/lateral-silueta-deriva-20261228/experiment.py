"""Silueta de la deriva sin etiquetas emparejadas, desde el positivo
etiquetas minimas (main 78b62f0). Peldano nivel4: A,B 0..11 uniformes,
heredada A+2B mod12, ruido 5%. Solo N salidas sueltas, cero pares.
(1) Alarma chi-cuadrado vs silueta heredada. (2) Identificacion por
maxima verosimilitud entre las 47 siluetas esperadas de la biblioteca.
Prediccion PLAN.md: A+g(B) o g(A)+B => salida exactamente uniforme
(coeficiente/intercambio/umbral invisibles); producto/xor visibles.
Puerta PLAN.md validada MCP 17/17 antes de medir. Fuera de cadena,
ronda 187 intacta, sin commit ni push."""
import json, re, time
import numpy as np

MOD = 12
NOISE = 0.05
BYTES = 544 + 47 * 12  # tabla heredada + siluetas cuantizadas
CHI2_99_DF11 = 24.725  # cuantil 99% chi2 11 gl, falsa alarma nominal 1%
NS = (12, 24, 48, 96, 192, 384, 768, 1536)
TRIALS = 2000
GRID_A, GRID_B = np.meshgrid(np.arange(MOD), np.arange(MOD), indexing="ij")
GRID_A, GRID_B = GRID_A.ravel(), GRID_B.ravel()


def marginal(fn):
    """Silueta exacta: distribucion de salida sobre 144 celdas + ruido."""
    y = fn(GRID_A, GRID_B)
    p = np.bincount(y, minlength=MOD) / len(y)
    return (1 - NOISE) * p + NOISE / MOD


def library():
    """Las 47 candidatas del positivo; la primera es la heredada."""
    cands = [("heredada A+2B", lambda a, b: (a + 2 * b) % MOD)]
    for c in range(MOD):
        if c != 2:
            cands.append((f"A+{c}B", lambda a, b, c=c: (a + c * b) % MOD))
    for c in range(MOD):
        cands.append((f"{c}A+B", lambda a, b, c=c: (c * a + b) % MOD))
    for e in range(MOD):
        if e != 0:
            cands.append((f"A+2B+{e}AB",
                          lambda a, b, e=e: (a + 2 * b + e * a * b) % MOD))
    for t in range(1, MOD):
        cands.append((f"A+2B+6[B>={t}]",
                      lambda a, b, t=t: (a + 2 * b + 6 * (b >= t)) % MOD))
    return cands


FORMS = {
    "sin_cambio": lambda a, b: (a + 2 * b) % MOD,
    "coeficiente_A+3B": lambda a, b: (a + 3 * b) % MOD,
    "intercambio_2A+B": lambda a, b: (2 * a + b) % MOD,
    "umbral_B>=6": lambda a, b: (a + 2 * b + 6 * (b >= 6)) % MOD,
    "producto_A+2B+AB": lambda a, b: (a + 2 * b + a * b) % MOD,
    "fuera_xor": lambda a, b: (a + 2 * b + (a ^ b)) % MOD,
    "constante_0": lambda a, b: np.zeros_like(a),
    "uniforme_nula": None,  # salidas uniformes puras, sin ley
}
# nombre exacto en biblioteca para acierto exacto (None = no esta)
EXACT_NAME = {
    "sin_cambio": "heredada A+2B",
    "coeficiente_A+3B": "A+3B",
    "intercambio_2A+B": "2A+B",
    "umbral_B>=6": "A+2B+6[B>=6]",
    "producto_A+2B+AB": "A+2B+1AB",
    "fuera_xor": None,
    "constante_0": None,
    "uniforme_nula": None,
}


def run():
    cands = library()
    names = [n for n, _ in cands]
    lib_p = np.array([marginal(fn) for _, fn in cands])  # 47 x 12
    log_lib = np.log(lib_p)
    # clases de silueta: marginal identica (redondeo 1e-12)
    keys = [tuple(np.round(p, 12)) for p in lib_p]
    class_of = {}
    for i, k in enumerate(keys):
        class_of.setdefault(k, []).append(names[i])
    classes = sorted(class_of.values(), key=lambda v: -len(v))
    uniform = np.full(MOD, 1 / MOD)

    forms = {}
    for fi, (name, fn) in enumerate(FORMS.items()):
        p_true = uniform.copy() if fn is None else marginal(fn)
        tv = float(0.5 * np.abs(p_true - uniform).sum())
        # clase verdadera: candidatas con la misma silueta exacta
        true_key = tuple(np.round(p_true, 12))
        class_names = class_of.get(true_key, [])
        rows = []
        for n in NS:
            rng = np.random.default_rng(30_000 + fi * 1000 + n)
            counts = rng.multinomial(n, p_true, size=TRIALS)  # ensayos x 12
            expected = n / MOD
            chi2 = ((counts - expected) ** 2 / expected).sum(axis=1)
            alarm = float((chi2 > CHI2_99_DF11).mean())
            ll = counts @ log_lib.T  # ensayos x 47
            # empate prefiere heredada: argmax devuelve el primero
            chosen = np.argmax(ll, axis=1)
            chosen_names = [names[i] for i in chosen]
            class_ok = float(np.mean([c in class_names
                                      for c in chosen_names])) \
                if class_names else 0.0
            exact = EXACT_NAME[name]
            exact_ok = float(np.mean([c == exact for c in chosen_names])) \
                if exact else 0.0
            top = max(set(chosen_names), key=chosen_names.count)
            rows.append({"n": n, "alarma": alarm, "clase_ok": class_ok,
                         "exacta_ok": exact_ok, "elegida_top": top,
                         "elegida_top_frac":
                             chosen_names.count(top) / TRIALS})
        forms[name] = {
            "marginal": [round(float(x), 6) for x in p_true],
            "tv_a_uniforme": tv,
            "clase_silueta_tamano": len(class_names),
            "clase_silueta": class_names,
            "por_n": rows}
        print(name, "TV=%.4f" % tv, "clase=%d" % len(class_names),
              [(r["n"], round(r["alarma"], 3), round(r["clase_ok"], 3),
                round(r["exacta_ok"], 3)) for r in rows])
    return forms, classes, names


def rechazo():
    leaf = r"\(s(\d+),s(\d+),z=(\d+)\)"
    def ask(prompt):
        if not prompt.endswith(" -> ?"):
            return "RECHAZADO"
        body = prompt[:-5]
        found = re.findall(leaf, body)
        rest = re.sub(leaf, "", body)
        if not found or set(rest) - set("(),"):
            return "RECHAZADO"
        if any(int(x) >= 96 or int(y) >= 96 or int(z) >= 4
               for x, y, z in found):
            return "RECHAZADO"
        return "clase ?"
    fuera = ["¿Cuál es la capital de España?", "2+2 -> ?",
             "(s999,s1,z=0) -> ?", "(s1,s2,z=9) -> ?",
             "Escribe un poema sobre el mar"]
    return float(np.mean([ask(p) == "RECHAZADO" for p in fuera]))


def first_n(rows, key, thr, n_max):
    for r in rows:
        if r["n"] <= n_max and r[key] >= thr:
            return r["n"]
    return None


def main():
    t0 = time.time()
    forms, classes, names = run()
    rech = rechazo()
    forms2, _, _ = run()
    det = forms == forms2

    inv = ["coeficiente_A+3B", "intercambio_2A+B", "umbral_B>=6"]
    fa = {r["n"]: r["alarma"] for r in forms["sin_cambio"]["por_n"]}
    gate1 = all(forms[k]["tv_a_uniforme"] <= 1e-9
                for k in ["sin_cambio"] + inv) and all(
        r["alarma"] <= fa[r["n"]] + 0.03 and r["exacta_ok"] <= 0.10
        for k in inv for r in forms[k]["por_n"])
    vis = ["producto_A+2B+AB", "fuera_xor"]
    min_alarm = {k: first_n(forms[k]["por_n"], "alarma", 0.90, 384)
                 for k in vis}
    min_class = {k: first_n(forms[k]["por_n"], "clase_ok", 0.90, 768)
                 for k in vis}
    gate2 = all(min_alarm[k] is not None and fa[min_alarm[k]] <= 0.05
                and min_class[k] is not None for k in vis)
    const96 = next(r for r in forms["constante_0"]["por_n"] if r["n"] == 96)
    gate3 = const96["alarma"] >= 0.99 and const96["clase_ok"] <= 0.10
    gate4 = all(r["alarma"] <= 0.05
                for r in forms["uniforme_nula"]["por_n"]) \
        and BYTES <= 1536 and rech == 1.0 and det
    gate = {"1_invisibles_exactos": bool(gate1),
            "2_visibles_alarma_e_identificacion": bool(gate2),
            "3_constante_alarma_no_identifica": bool(gate3),
            "4_uniforme_bytes_rechazo_determinismo": bool(gate4)}
    one_visible = any(min_alarm[k] is not None and min_class[k] is not None
                      for k in vis)
    if all(gate.values()):
        verdict = "POSITIVO"
    elif gate1 and one_visible and rech == 1.0:
        verdict = "PARCIAL"
    else:
        verdict = "NEGATIVO"
    results = {
        "formas": forms,
        "clases_silueta_biblioteca": classes,
        "n_clases": len(classes),
        "falsa_alarma_sin_cambio": fa,
        "min_n_alarma90": min_alarm,
        "min_n_clase90": min_class,
        "rechazo_fuera": rech, "bytes": BYTES,
        "gate": gate, "verdict": verdict,
        "determinismo_ok": bool(det),
        "cpu_seconds": time.time() - t0}
    print(json.dumps({"gate": gate, "verdict": verdict,
                      "min_n_alarma90": min_alarm,
                      "min_n_clase90": min_class, "rechazo": rech,
                      "determinismo": det, "n_clases": len(classes),
                      "cpu_seconds": results["cpu_seconds"]},
                     ensure_ascii=False))
    with open(__file__.rsplit("/", 1)[0] + "/results.json", "w",
              encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()

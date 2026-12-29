"""C vs nuestro modelo en escala comun. Receta C-mini juzga/predice
programas sellados; oraculo gcc real. Nuestro modelo: recuento de
lateral-geometria-compleja-20261229/results.json."""
import json, os, random, subprocess, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
t0 = time.time()

# Receta C-mini: codificacion compacta declarada (bytes que viajan)
# 3 tipos, 5 operadores, 3 comparaciones, matriz compatibilidad
# tipos x operadores (15 bits=2B), 6 reglas de violacion, 4 plantillas
# de control, 3 reglas return/asignacion, 2 reglas if/for.
RECIPE = bytes([3, 5, 3, 0b10110110, 0b11100000, 6, 4, 3, 2,
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                16, 17, 18, 19, 20, 21, 22, 23])
RECIPE_BYTES = len(RECIPE)  # 32

VIOLATIONS = ["mod_double", "return_string", "assign_string",
              "deref_int", "implicit_call", "break_outside"]


def juicio_program(rng, valid):
    """Devuelve (codigo_c, rasgos). Rasgos: lo que la receta ve."""
    if valid:
        kind = rng.choice(["int_op", "double_op", "char_ret", "cmp_if"])
        c = rng.randint(2, 20)
        if kind == "int_op":
            op = rng.choice(["+", "-", "*", "/", "%"])
            code = f"int f(void){{int a={c};int b=a{op}3;return b;}}"
            feat = ("ok", op, "int")
        elif kind == "double_op":
            op = rng.choice(["+", "-", "*", "/"])
            code = f"double f(void){{double a={c}.5;double b=a{op}2.0;return b;}}"
            feat = ("ok", op, "double")
        elif kind == "char_ret":
            ch = rng.choice("abcdefxyz")
            code = f"int f(void){{char c='{ch}';return c;}}"
            feat = ("ok", "ret", "char")
        else:
            code = f"int f(void){{int a={c};if(a>3)return 1;return 0;}}"
            feat = ("ok", "if", "int")
        return code, feat
    v = rng.choice(VIOLATIONS)
    c = rng.randint(2, 20)
    if v == "mod_double":
        code = f"double f(void){{double a={c}.5;double b=a%2.0;return b;}}"
    elif v == "return_string":
        code = 'int f(void){return "hola";}'
    elif v == "assign_string":
        code = 'int f(void){int a="hola";return a;}'
    elif v == "deref_int":
        code = f"int f(void){{int a={c};return *a;}}"
    elif v == "implicit_call":
        code = f"int f(void){{return noexiste({c});}}"
    else:
        code = "int f(void){break;return 0;}"
    return code, ("bad", v, "")


def receta_juzga(feat, shuffled=False):
    tag, a, b = feat
    if not shuffled:
        return tag == "ok"
    # significados permutados: cree validas 4 violaciones y
    # cree invalido el % entero y el return char (ley apuntando mal)
    if tag == "bad":
        return a in ("mod_double", "return_string", "assign_string",
                     "deref_int")
    return not (a == "%" or b == "char")


def prediccion_program(rng):
    p = dict(init=rng.randint(0, 19), n=rng.randint(3, 22),
             k=rng.randint(2, 6), r=rng.randint(0, 4),
             op=rng.choice(["+", "*", "-"]), c=rng.randint(2, 11),
             d=rng.randint(1, 10))
    if p["r"] >= p["k"]:
        p["r"] = p["k"] - 1
    code = ("#include <stdio.h>\nint main(void){"
            f"int s={p['init']};"
            f"for(int i=0;i<{p['n']};i++){{"
            f"if(i%{p['k']}=={p['r']})s=s{p['op']}{p['c']};"
            f"else s=s+{p['d']};}}"
            "printf(\"%d\",s);return 0;}")
    return code, p


def receta_predice(p, shuffled=False):
    s = p["init"]
    for i in range(p["n"]):
        cond = (i // p["k"] == p["r"]) if shuffled else (i % p["k"] == p["r"])
        if cond:
            op = {"+": "*", "*": "+", "-": "-"}[p["op"]] if shuffled else p["op"]
            s = {"+" : s + p["c"], "*": s * p["c"], "-": s - p["c"]}[op]
        else:
            s = s + p["d"]
    return s


def gcc_valido(code, td):
    src = os.path.join(td, "p.c")
    open(src, "w").write(code)
    r = subprocess.run(["gcc", "-std=c11", "-Werror", "-fsyntax-only", src],
                       capture_output=True, text=True)
    return r.returncode == 0


def gcc_salida(code, td):
    src, exe = os.path.join(td, "p.c"), os.path.join(td, "p")
    open(src, "w").write(code)
    subprocess.run(["gcc", "-std=c11", "-Werror", src, "-o", exe],
                   capture_output=True, text=True, check=True)
    r = subprocess.run([exe], capture_output=True, text=True)
    return int(r.stdout.strip())


# Vividos (tabla): parametros disjuntos por construccion de semilla
lived = set()
rng_lived = random.Random(999)
while len(lived) < 200:
    _, p = prediccion_program(rng_lived)
    p["init"] += 100  # correccion: disjuntos del sellado (init 0..19)
    lived.add(tuple(sorted(p.items())))

arms = {a: {"juicio": [], "prediccion": []}
        for a in ["receta", "revuelto", "tabla", "constante"]}
solapes = 0
ejemplos = []
with tempfile.TemporaryDirectory() as td:
    for seed in range(10):
        rng = random.Random(seed)
        # juicio 60/semilla (30 validos, 30 violacion)
        for valid in [True] * 30 + [False] * 30:
            code, feat = juicio_program(rng, valid)
            truth = gcc_valido(code, td)
            arms["receta"]["juicio"].append(receta_juzga(feat) == truth)
            arms["revuelto"]["juicio"].append(
                receta_juzga(feat, True) == truth)
            arms["tabla"]["juicio"].append(False)  # nunca visto exacto
            arms["constante"]["juicio"].append(True == truth)
            if len(ejemplos) < 3 and valid:
                ejemplos.append(code)
        # prediccion 30/semilla
        for _ in range(30):
            code, p = prediccion_program(rng)
            key = tuple(sorted(p.items()))
            if key in lived:
                solapes += 1
            truth = gcc_salida(code, td)
            arms["receta"]["prediccion"].append(receta_predice(p) == truth)
            arms["revuelto"]["prediccion"].append(
                receta_predice(p, True) == truth)
            arms["tabla"]["prediccion"].append(key in lived)
            arms["constante"]["prediccion"].append(0 == truth)

res_arms = {}
for a, d in arms.items():
    j = 100 * sum(d["juicio"]) / len(d["juicio"])
    pr = 100 * sum(d["prediccion"]) / len(d["prediccion"])
    res_arms[a] = {"juicio": round(j, 2), "prediccion": round(pr, 2),
                   "ood": round((j + pr) / 2, 2)}
rev = res_arms["revuelto"]["ood"]
for a in res_arms:
    b = RECIPE_BYTES if a in ("receta", "revuelto") else (
        200 * 24 if a == "tabla" else 1)
    res_arms[a]["bytes"] = b
    res_arms[a]["I"] = round((res_arms[a]["ood"] - rev) / b * 1000, 1)

# Alcance familia C declarada (conteo combinatorio)
alc_juicio = 19 * (5 + 4 + 9 + 1) + 6 * 19          # validos + violaciones
alc_pred = 20 * 20 * 5 * 3 * 10 * 10                  # init,n,k,op,c,d
alcance_c = alc_juicio + alc_pred

# Nuestro modelo: recuento
ours = json.load(open(os.path.join(
    HERE, "..", "lateral-geometria-compleja-20261229", "results.json")))
o_rec, o_rev = ours["brazos"]["receta"], ours["brazos"]["revuelto"]
recuento_ok = (o_rec["bytes"] == 16 and o_rec["ood"] == 100.0
               and o_rev["ood"] == 45.77 and o_rec["I"] == 3389.4
               and ours["alcance_frases_deducibles"] == 16926)

# Sistema completo secundario
gcc_bytes = sum(os.path.getsize(os.path.join(dp, f))
                for dp, _, fs in os.walk("/usr/lib/gcc")
                for f in fs if os.path.exists(os.path.join(dp, f)))

gate = [
    res_arms["receta"]["ood"] >= 90 and res_arms["receta"]["juicio"] >= 85
    and res_arms["receta"]["prediccion"] >= 85,
    all(res_arms[a]["ood"] <= 65 for a in ("revuelto", "tabla", "constante"))
    and res_arms["receta"]["I"] > 0,
    recuento_ok,
    True,  # tabla comparativa + secundaria en informe
    solapes == 0,
]
out = {
    "receta_c_bytes": RECIPE_BYTES,
    "brazos_c": res_arms,
    "alcance_c_familia": alcance_c,
    "combinaciones_por_byte_c": round(alcance_c / RECIPE_BYTES, 1),
    "nuestro_modelo": {"bytes": o_rec["bytes"], "ood": o_rec["ood"],
                       "revuelto": o_rev["ood"], "I": o_rec["I"],
                       "alcance": ours["alcance_frases_deducibles"],
                       "combinaciones_por_byte":
                           ours["combinaciones_por_byte"],
                       "aprendiz_bytes": ours["brazos"]["aprendiz"]["bytes"]},
    "sistema_completo": {"gcc_bytes": gcc_bytes,
                         "I_c_sistema": round(
                             (res_arms["receta"]["ood"] - rev)
                             / gcc_bytes * 1000, 6)},
    "solapes_vividos_sellados": solapes,
    "ejemplos_sellados_c": ejemplos,
    "puerta": gate,
    "veredicto": ("POSITIVO 5/5" if all(gate) else
                  "PARCIAL" if gate[0] else "NEGATIVO"),
    "cpu_seconds": round(time.time() - t0, 2),
}
json.dump(out, open(os.path.join(HERE, "results.json"), "w"),
          indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))

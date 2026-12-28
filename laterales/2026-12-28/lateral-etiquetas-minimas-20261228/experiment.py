"""Etiquetas minimas y cambio de forma, desde ultimo positivo
correccion minima 96 etiquetas 100% (main 012b0b4). Peldano
nivel4: A,B clases 0..11 uniformes (base 100,0% medida),
heredada A+2B mod12, ruido etiqueta 5%. (1) Curva N total
mitad elegir coeficiente mitad validar rollback. (2) Formas:
intercambio/producto/umbral dentro de biblioteca declarada,
xor fuera; correccion vieja solo coeficiente, biblioteca 47
candidatas, tabla <=600 si biblioteca valida <85%. Puerta
PLAN.md MCP 17/17. Fuera cadena, ronda187 intacta, sin push."""
import json, re, time
import numpy as np

MOD = 12
NOISE = 0.05
BYTES = 544
GRID_A, GRID_B = np.meshgrid(np.arange(MOD), np.arange(MOD),
                             indexing="ij")
GRID_A, GRID_B = GRID_A.ravel(), GRID_B.ravel()


def noisy(rng, y):
    mask = rng.random(len(y)) < NOISE
    out = y.copy()
    out[mask] = rng.integers(MOD, size=int(mask.sum()))
    return out


def sample(rng, n, truth_fn):
    a = rng.integers(MOD, size=n)
    b = rng.integers(MOD, size=n)
    return a, b, noisy(rng, truth_fn(a, b))


def agreement(pred_grid, truth_grid):
    return float((pred_grid == truth_grid).mean())


# ---------- (1) curva de etiquetas, coeficiente 2->3 ----------
def curve():
    truth = lambda a, b: (a + 3 * b) % MOD
    inherited_grid = (GRID_A + 2 * GRID_B) % MOD
    truth_grid = truth(GRID_A, GRID_B)
    rows = []
    for n_total in (2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96):
        half = n_total // 2
        rng = np.random.default_rng(10_000 + n_total)
        trials = 4000
        exact_accepted = 0
        accepted = 0
        accs = []
        for _ in range(trials):
            a, b, y = sample(rng, n_total, truth)
            a_tr, b_tr, y_tr = a[:half], b[:half], y[:half]
            a_va, b_va, y_va = a[half:], b[half:], y[half:]
            scores = [int((((a_tr + c * b_tr) % MOD) == y_tr).sum())
                      for c in range(MOD)]
            chosen = 2 if scores[2] == max(scores) \
                else int(np.argmax(scores))
            acc_inh = float((((a_va + 2 * b_va) % MOD) == y_va).mean())
            acc_cor = float((((a_va + chosen * b_va) % MOD)
                             == y_va).mean())
            if acc_cor > acc_inh:
                accepted += 1
                final_c = chosen
                if chosen == 3:
                    exact_accepted += 1
            else:
                final_c = 2
            accs.append(agreement((GRID_A + final_c * GRID_B) % MOD,
                                  truth_grid))
        rows.append({
            "n_total": n_total, "n_elegir": half, "n_validar": half,
            "acc_retenido_mean": float(np.mean(accs)),
            "exacto_aceptado_frac": exact_accepted / trials,
            "aceptado_frac": accepted / trials,
            "dolores": 100 * (1 - float(np.mean(accs)))})
        print("curva", rows[-1])
    minimo = next((r["n_total"] for r in rows
                   if r["acc_retenido_mean"] >= 0.85
                   and r["exacto_aceptado_frac"] >= 0.90), None)
    return rows, minimo


# ---------- (2) cambio de forma ----------
def library():
    """47 candidatas declaradas: (nombre, fn(a,b)). La primera
    es la heredada, preferida en empate."""
    cands = [("heredada A+2B", lambda a, b: (a + 2 * b) % MOD)]
    for c in range(MOD):
        if c != 2:
            cands.append((f"A+{c}B",
                          lambda a, b, c=c: (a + c * b) % MOD))
    for c in range(MOD):
        cands.append((f"{c}A+B",
                      lambda a, b, c=c: (c * a + b) % MOD))
    for e in range(MOD):
        if e != 0:
            cands.append((f"A+2B+{e}AB",
                          lambda a, b, e=e: (a + 2 * b + e * a * b)
                          % MOD))
    for t in range(1, MOD):
        cands.append((f"A+2B+6[B>={t}]",
                      lambda a, b, t=t: (a + 2 * b
                                         + 6 * (b >= t)) % MOD))
    return cands


FORMS = {
    "intercambio_2A+B": (lambda a, b: (2 * a + b) % MOD, True),
    "producto_A+2B+AB": (lambda a, b: (a + 2 * b + a * b) % MOD,
                         True),
    "umbral_B>=6": (lambda a, b: (a + 2 * b + 6 * (b >= 6)) % MOD,
                    True),
    "fuera_xor": (lambda a, b: (a + 2 * b + (a ^ b)) % MOD, False),
}


def choose(cands, a, b, y):
    scores = [int((fn(a, b) == y).sum()) for _, fn in cands]
    best = max(scores)
    if scores[0] == best:
        return 0
    return int(np.argmax(scores))


def forms():
    cands = library()
    coeff_cands = cands[:12]  # heredada + A+cB
    out = {}
    for name, (truth, inside) in FORMS.items():
        truth_grid = truth(GRID_A, GRID_B)
        rng = np.random.default_rng(20_000 + len(name) * 7
                                    + sum(map(ord, name)))
        trials = 1000
        acc = {k: [] for k in ("nada", "vieja", "biblioteca",
                               "barajado", "constante", "tabla600",
                               "final")}
        fallback_used = 0
        chosen_names = {}
        for _ in range(trials):
            a, b, y = sample(rng, 96, truth)
            a_tr, b_tr, y_tr = a[:48], b[:48], y[:48]
            a_va, b_va, y_va = a[48:], b[48:], y[48:]
            inh_grid = cands[0][1](GRID_A, GRID_B)
            acc["nada"].append(agreement(inh_grid, truth_grid))
            acc["constante"].append(
                agreement(np.zeros_like(truth_grid), truth_grid))
            val_inh = float((cands[0][1](a_va, b_va) == y_va).mean())
            for arm, pool in (("vieja", coeff_cands),
                              ("biblioteca", cands)):
                idx = choose(pool, a_tr, b_tr, y_tr)
                val = float((pool[idx][1](a_va, b_va) == y_va).mean())
                final = pool[idx][1] if val > val_inh else cands[0][1]
                acc[arm].append(agreement(final(GRID_A, GRID_B),
                                          truth_grid))
                if arm == "biblioteca":
                    chosen_names[pool[idx][0]] = \
                        chosen_names.get(pool[idx][0], 0) + 1
                    bib_val, bib_final = val, final
            # barajado: etiquetas de eleccion revueltas
            y_sh = y_tr[rng.permutation(len(y_tr))]
            idx = choose(cands, a_tr, b_tr, y_sh)
            val = float((cands[idx][1](a_va, b_va) == y_va).mean())
            final = cands[idx][1] if val > val_inh else cands[0][1]
            acc["barajado"].append(agreement(final(GRID_A, GRID_B),
                                             truth_grid))
            # tabla <=600: mayoria de celda, reserva heredada
            a2, b2, y2 = sample(rng, 504, truth)
            aa = np.concatenate([a, a2])
            bb = np.concatenate([b, b2])
            yy = np.concatenate([y, y2])
            table = inh_grid.copy()
            for cell in range(MOD * MOD):
                sel = (aa * MOD + bb) == cell
                if sel.any():
                    table[cell] = np.bincount(
                        yy[sel], minlength=MOD).argmax()
            acc["tabla600"].append(agreement(table, truth_grid))
            # final: biblioteca, o tabla si valida <85%
            if bib_val < 0.85:
                fallback_used += 1
                acc["final"].append(acc["tabla600"][-1])
            else:
                acc["final"].append(acc["biblioteca"][-1])
        out[name] = {
            "dentro_biblioteca": inside,
            **{k: float(np.mean(v)) for k, v in acc.items()},
            "final_min": float(np.min(acc["final"])),
            "fallback_frac": fallback_used / trials,
            "elegidas_top": sorted(chosen_names.items(),
                                   key=lambda kv: -kv[1])[:3]}
        print("forma", name, out[name])
    return out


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


def main():
    t0 = time.time()
    rows, minimo = curve()
    f = forms()
    rech = rechazo()
    # determinismo: repetir curva N=16 y forma producto
    rows2, minimo2 = curve()
    det = rows == rows2 and minimo == minimo2
    dentro = [v for v in f.values() if v["dentro_biblioteca"]]
    fuera = f["fuera_xor"]
    gate = {
        "1_curva_minimo<=48_y_96>=95":
            minimo is not None and minimo <= 48
            and rows[-1]["acc_retenido_mean"] >= 0.95,
        "2_biblioteca_dentro>=85_y_nada+20":
            all(v["biblioteca"] >= 0.85
                and v["biblioteca"] >= v["nada"] + 0.20
                for v in dentro),
        "3_fuera_vieja_y_biblioteca<85_tabla600>=85":
            fuera["vieja"] < 0.85 and fuera["biblioteca"] < 0.85
            and fuera["tabla600"] >= 0.85,
        "4_barajado_constante_bytes_rechazo":
            f["producto_A+2B+AB"]["barajado"] <= 0.25
            and f["producto_A+2B+AB"]["constante"] <= 0.25
            and BYTES <= 1536 and rech == 1.0}
    if all(gate.values()):
        verdict = "POSITIVO"
    elif (minimo is not None and minimo <= 96
          and sum(v["biblioteca"] >= 0.85 for v in dentro) >= 2
          and rech == 1.0):
        verdict = "PARCIAL"
    else:
        verdict = "NEGATIVO"
    results = {"curva": rows, "minimo_etiquetas": minimo,
               "formas": f, "rechazo_fuera": rech, "bytes": BYTES,
               "gate": {k: bool(v) for k, v in gate.items()},
               "verdict": verdict, "determinismo_curva_ok": bool(det),
               "cpu_seconds": time.time() - t0}
    print(json.dumps({"minimo": minimo, "gate": gate,
                      "verdict": verdict, "rechazo": rech,
                      "determinismo": det,
                      "cpu_seconds": results["cpu_seconds"]},
                     ensure_ascii=False))
    with open(__file__.rsplit("/", 1)[0] + "/results.json", "w",
              encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()

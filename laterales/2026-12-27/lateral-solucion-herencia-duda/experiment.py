"""Lateral solucion herencia con duda anotada: el heredero
nace con las cuentas lado x clase mezcladas con la clase
contraria del mismo lado segun posterior de regimen q=0,25,
sin capa en vida ni bytes nuevos, sobre el organismo 186,
en scratch. Repo solo lectura. Puerta en PLAN.md, validada
MCP 17/17 antes de medir. Las ablaciones veto/escritura/
graduada reutilizan la envoltura exacta de la lateral de
accion graduada de hoy (importada, sin tocarla) para que
reproduzcan sus cifras."""
import json, os, sys, time
from multiprocessing import Pool

sys.path.insert(0, "/home/hatch/workspace/weights-improvement/weights")
sys.path.insert(0, "/home/hatch/workspace/weights-improvement/round186")
sys.path.insert(0, "/home/hatch/workspace/weights-improvement/"
                   "lateral-accion-graduada-semilla")
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "demo186", "/home/hatch/workspace/weights-improvement/round186/demo186.py")
demo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(demo)
_spec2 = importlib.util.spec_from_file_location(
    "graduada", "/home/hatch/workspace/weights-improvement/"
    "lateral-accion-graduada-semilla/experiment.py")
grad = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(grad)

from engine.nano_heir_repeat_hurt_bonus_bit import (
    HeirRepeatHurtBonusBitIdentityStoreOrganism as Org)

HERE = os.path.dirname(os.path.abspath(__file__))
Q = 0.25
WORLDS = grad.WORLDS
live = grad.live
summ = grad.summ
mean = grad.mean


def shares(osc):
    out = []
    for side in osc:
        for eat, hurt in side:
            tot = eat + hurt
            out.append(abs(eat - hurt) / tot if tot else 0.0)
    return mean(out)


def blend(osc, mode):
    """Duda al nacer sobre las cuentas heredadas.
    cand: mezcla q con clase contraria mismo lado.
    revuelto: mezcla q con lado contrario misma clase.
    const: cuota cero, mismo total por celda."""
    new = [[list(c) for c in side] for side in osc]
    for side in range(2):
        for kind in range(2):
            cell = osc[side][kind]
            if mode == "const":
                tot = cell[0] + cell[1]
                new[side][kind] = [tot // 2, tot - tot // 2]
            else:
                other = (osc[side][1 - kind] if mode == "cand"
                         else osc[1 - side][kind])
                new[side][kind] = [
                    round((1 - Q) * cell[i] + Q * other[i])
                    for i in range(2)]
    return new


def heir_birth(data, seed, mode):
    org = Org.from_bytes(data, seed=seed, epsilon=0.02)
    before = shares(org.own_side_counts)
    if mode != "off":
        org.own_side_counts = blend(org.own_side_counts, mode)
    return org, before, shares(org.own_side_counts)


def run_seed(seed):
    org = Org(seed=seed, epsilon=0.1)
    deaths = demo.train(org, seed)
    data = org.to_bytes()
    out = {"seed": seed, "train_deaths": deaths,
           "train_meals": org.meals, "train_pains": org.pains,
           "base_bytes": len(data), "arms": {}, "dose": {}}
    for wname in ("berry", "drift", "long_drift", "level5"):
        o, before, after = heir_birth(data, seed, "cand")
        out["arms"].setdefault("cand_heir", {})[wname] = live(
            o, WORLDS[wname](seed))
        out["dose"]["share_before"] = round(before, 4)
        out["dose"]["share_after_cand"] = round(after, 4)
    # fresh: sin herencia, la pieza no entra
    out["arms"].setdefault("cand_fresh", {})["long_drift"] = live(
        Org(seed=seed, epsilon=0.02), WORLDS["long_drift"](seed))
    for wname in ("berry", "long_drift"):
        o, _, _ = heir_birth(data, seed, "off")
        out["arms"].setdefault("apagada_heir", {})[wname] = live(
            o, WORLDS[wname](seed))
    for arm, mode in (("const_heir", "const"),
                      ("revuelto_heir", "revuelto")):
        o, _, after = heir_birth(data, seed, mode)
        out["dose"]["share_after_" + mode] = round(after, 4)
        out["arms"].setdefault(arm, {})["long_drift"] = live(
            o, WORLDS["long_drift"](seed))
    # ablaciones adultas de hoy, envoltura exacta importada
    for arm, mode in (("veto_heir", "veto"),
                      ("escritura_heir", "escritura"),
                      ("graduada_heir", "cand")):
        w, layer, _ = grad.heir_org(data, seed, mode)
        r = live(w, WORLDS["long_drift"](seed))
        r["writes"] = layer.writes
        r["vetoes"] = layer.vetoes
        out["arms"].setdefault(arm, {})["long_drift"] = r
    # bytes: la duda reescribe los 8 bytes de cuentas ya
    # heredados, sin bytes nuevos sobre el artefacto base
    o, _, _ = heir_birth(data, seed, "cand")
    counts = bytes(min(255, c) for side in o.own_side_counts
                   for pair in side for c in pair)
    out["cand_bytes"] = len(data[:-8] + counts)
    out["cand_counts_max"] = max(
        c for side in o.own_side_counts for pair in side for c in pair)
    return out


def main():
    t0 = time.time()
    ckpt_path = os.path.join(HERE, "ckpt.json")
    done = json.load(open(ckpt_path)) if os.path.exists(ckpt_path) else {}
    rows = done.get("rows", [])
    with Pool(4) as pool:
        while len(rows) < 60:
            lo = len(rows)
            rows += pool.map(run_seed, range(lo, min(lo + 5, 60)))
            json.dump({"rows": rows}, open(ckpt_path, "w"))
            print("seeds", len(rows), round(time.time() - t0), "s", flush=True)
    rows.sort(key=lambda r: r["seed"])

    ck186 = json.load(open("/home/hatch/workspace/weights-improvement/"
                           "round186/ckpt186.json"))["seed_results"]
    base = {}
    for arm186, arm in (("candidato", "base_heir"), ("fresh", "base_fresh")):
        for w in ("berry", "drift", "long_drift"):
            base.setdefault(arm, {})[w] = [
                {"alive": bool(r[w][arm186]["alive"]),
                 "meals": r[w][arm186]["meals"],
                 "pains": r[w][arm186]["pains"],
                 "meals200": r[w][arm186]["meals200"],
                 "pains200": r[w][arm186]["pains200"]}
                for r in ck186]
    base["base_heir"]["level5"] = [
        {"alive": bool(r["levels"]["5"]["candidato"]["alive"]),
         "meals": r["levels"]["5"]["candidato"]["meals"],
         "pains": r["levels"]["5"]["candidato"]["pains"],
         "meals200": r["levels"]["5"]["candidato"]["meals200"],
         "pains200": r["levels"]["5"]["candidato"]["pains200"]}
        for r in ck186]

    summary = {}
    for arm, worlds in base.items():
        summary[arm] = {w: summ(rs) for w, rs in worlds.items()}
    for arm in rows[0]["arms"]:
        summary[arm] = {}
        for w in rows[0]["arms"][arm]:
            summary[arm][w] = summ([r["arms"][arm][w] for r in rows])

    def exact(arm, w, base_arm):
        return sum(
            1 for i, r in enumerate(rows)
            if r["arms"][arm][w]["alive"] == base[base_arm][w][i]["alive"]
            and r["arms"][arm][w]["meals"] == base[base_arm][w][i]["meals"]
            and r["arms"][arm][w]["pains"] == base[base_arm][w][i]["pains"])

    results = {
        "cpu_wall_s": round(time.time() - t0, 1),
        "train": {"deaths_mean": round(mean([r["train_deaths"] for r in rows]), 3),
                  "meals_mean": round(mean([r["train_meals"] for r in rows]), 2),
                  "pains_mean": round(mean([r["train_pains"] for r in rows]), 2),
                  "base_bytes_mean": round(mean([r["base_bytes"] for r in rows]), 1),
                  "base_bytes_max": max(r["base_bytes"] for r in rows),
                  "cand_bytes_max": max(r["cand_bytes"] for r in rows),
                  "cand_counts_max": max(r["cand_counts_max"] for r in rows)},
        "dose_share_abs_mean": {
            k: round(mean([r["dose"][k] for r in rows]), 4)
            for k in rows[0]["dose"]},
        "repro_apagada_vs_186_exact_seeds": {
            w: exact("apagada_heir", w, "base_heir")
            for w in ("berry", "long_drift")},
        "repro_fresh_vs_186_exact_seeds":
            exact("cand_fresh", "long_drift", "base_fresh"),
        "summary": summary,
    }
    json.dump(results, open(os.path.join(HERE, "results.json"), "w"),
              indent=1, ensure_ascii=False)
    print(json.dumps(results, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

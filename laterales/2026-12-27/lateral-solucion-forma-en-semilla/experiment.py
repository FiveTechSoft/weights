"""Lateral forma compilada con desconfianza en la semilla:
la forma de la ley (regimenes relacionados por permutacion
de celdas) escrita como estructura del artefacto heredado,
valores un solo conjunto elaborado viviendo, posterior
sobre familia de 4 formas con prior 0,97 a la escrita.
Bonus de clase reescalado por share_forma/share_clase
(capado a [-1,1], enmienda pre-puerta en PLAN.md),
sin vetar ni reescribir cuentas. Sobre el
organismo 186, en scratch. Repo solo lectura. Puerta en
PLAN.md, validada MCP 17/17 antes de medir."""
import json, os, sys, time
from multiprocessing import Pool

sys.path.insert(0, "/home/hatch/workspace/weights-improvement/weights")
sys.path.insert(0, "/home/hatch/workspace/weights-improvement/round186")
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "demo186", "/home/hatch/workspace/weights-improvement/round186/demo186.py")
demo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(demo)

from engine.nano_identity import IdentityWorld
from engine.nano_no_exit_bit import DriftingSideKindWorld
from engine.nano_halved_counts_bit import LongDriftingSideKindWorld
from engine.nano_heir_repeat_hurt_bonus_bit import (
    HeirRepeatHurtBonusBitIdentityStoreOrganism as Org)
from engine.seed_organism import World
from engine.nano_inheritance import inheritance_value

HERE = os.path.dirname(os.path.abspath(__file__))
TRANSITION = 0.02
CAP = 40.0
WEIGHT = 0.3
# formas: permutacion de celdas c=side*2+kind
FORMS = {
    "identidad": [0, 1, 2, 3],
    "clase": [1, 0, 3, 2],      # intercambiar clase dentro de lado
    "lado": [2, 3, 0, 1],       # intercambiar lado dentro de clase
    "ambas": [3, 2, 1, 0],
}
FORM_NAMES = list(FORMS)


class Layer:
    """Forma escrita + valores elaborados + desconfianza.
    mode: cand|off|const|barajado|err_sin|err_con.
    cand: escrita 'clase' prior 0,97 familia 4.
    err_sin: escrita 'lado' bloqueada. err_con: 'lado'
    prior 0,97 familia 4. const: congelada al nacer.
    barajado: actualiza con celda permutada."""

    def __init__(self, mode="cand", heir_counts=None):
        self.mode = mode
        written = "lado" if mode in ("err_sin", "err_con") else "clase"
        self.written = written
        if mode == "err_sin":
            self.post_f = {written: 1.0}
        else:
            self.post_f = {f: (0.97 if f == written else 0.01)
                           for f in FORM_NAMES}
        # posterior conjunta (forma, regimen)
        reg = [0.9, 0.1] if heir_counts is not None else [0.5, 0.5]
        self.joint = {(f, z): self.post_f[f] * reg[z]
                      for f in self.post_f for z in range(2)}
        self.values = []
        for c in range(4):
            if heir_counts is not None:
                side, kind = divmod(c, 2)
                eat, hurt = heir_counts[side][kind]
                tot = float(eat + hurt)
                s = 10.0 / tot if tot > 10.0 else 1.0
                self.values.append([eat * s, hurt * s])
            else:
                self.values.append([1.0, 1.0])
        self.decisive = 0
        self.dose_steps = 0
        self.abs_share_sum = 0.0
        self.sign_diff = 0

    def cell(self, sense):
        side = 1 if sense[0] > 0 else 0
        kind = 1 if sense[1] else 0
        if self.mode == "barajado":
            return kind * 2 + side
        return side * 2 + kind

    def _source(self, f, z, c):
        return FORMS[f][c] if z else c

    def p_hurt(self, c):
        p = 0.0
        for (f, z), w in self.joint.items():
            eat, hurt = self.values[self._source(f, z, c)]
            p += w * (hurt + 1.0) / (eat + hurt + 2.0)
        return p

    def share(self, sense):
        return 1.0 - 2.0 * self.p_hurt(self.cell(sense))

    def update(self, sense, ate):
        if self.mode in ("off", "const"):
            return
        self.decisive += 1
        c = self.cell(sense)
        # transicion de regimen, forma estatica
        prior = {}
        for (f, z), w in self.joint.items():
            prior[(f, z)] = prior.get((f, z), 0.0) + w * (1 - TRANSITION)
            prior[(f, 1 - z)] = prior.get((f, 1 - z), 0.0) + w * TRANSITION
        lik = {}
        for (f, z) in prior:
            eat, hurt = self.values[self._source(f, z, c)]
            lik[(f, z)] = ((eat + 1.0) if ate else (hurt + 1.0)) \
                / (eat + hurt + 2.0)
        denom = sum(prior[k] * lik[k] for k in prior)
        self.joint = {k: prior[k] * lik[k] / denom for k in prior}
        # valores elaborados viviendo, suaves por posterior
        for (f, z), w in self.joint.items():
            src = self._source(f, z, c)
            self.values[src][0 if ate else 1] += w
        for c2 in range(4):
            tot = sum(self.values[c2])
            if tot > CAP:
                s = CAP / tot
                self.values[c2] = [v * s for v in self.values[c2]]

    def post_written(self):
        return sum(w for (f, z), w in self.joint.items()
                   if f == self.written)

    def post_contrary(self):
        return sum(w for (f, z), w in self.joint.items() if z == 1)

    def artefact_bytes(self):
        out = [FORM_NAMES.index(self.written)]
        for c in range(4):
            out += [min(255, round(v)) for v in self.values[c]]
        for f in FORM_NAMES:
            pf = sum(w for (ff, z), w in self.joint.items() if ff == f)
            out.append(min(255, round(pf * 255)))
        out.append(min(255, round(self.post_contrary() * 255)))
        return bytes(out)


class Wrapped:
    def __init__(self, org, layer):
        object.__setattr__(self, "_org", org)
        object.__setattr__(self, "_layer", layer)
        object.__setattr__(self, "_sense", None)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_org"), name)

    def __setattr__(self, name, value):
        if name in ("_org", "_layer", "_sense"):
            object.__setattr__(self, name, value)
        else:
            setattr(object.__getattribute__(self, "_org"), name, value)

    def act(self, sense):
        org, layer = self._org, self._layer
        object.__setattr__(self, "_sense", sense)
        if layer.mode != "off" and sense[2] == 0 and sense[0] != 0:
            sh = layer.share(sense)
            layer.dose_steps += 1
            layer.abs_share_sum += abs(sh)
            try:
                kind_share = org.kind_shares()[1 if sense[1] else 0]
            except Exception:
                kind_share = 0.0
            if sh * kind_share < 0:
                layer.sign_diff += 1
        return org.act(sense)

    def live_one_step(self, sense, action, ate, hurt, approach=0):
        org = self._org
        org.live_one_step(sense, action, ate, hurt, approach)
        if (sense[2] == 0 and sense[0] != 0 and action == sense[0]
                and (ate or hurt)):
            self._layer.update(sense, bool(ate))


def live(org, world):
    r = demo.live_world(org, world, 1000)
    return {"alive": bool(r["alive"]), "meals": r["meals"],
            "pains": r["pains"], "meals200": r["meals200"],
            "pains200": r["pains200"]}


def _patch_bonus(org, layer, wrapped_ref):
    if layer.mode == "off":
        return
    orig = org.kind_bit_bonus

    def bonus(action, o=orig, l=layer, w=wrapped_ref):
        b = o(action)
        sense = w[0]._sense if w[0] is not None else None
        if sense is None or sense[2] != 0 or sense[0] == 0 or action == 0:
            return b
        sh = l.share(sense)
        try:
            kind_share = o.__self__.kind_shares()[
                1 if sense[1] else 0]
        except Exception:
            kind_share = 0.0
        if kind_share == 0.0:
            return b
        ratio = max(-1.0, min(1.0, sh / kind_share))
        return b * ratio
    org.kind_bit_bonus = bonus


def heir_org(data, seed, mode):
    org = Org.from_bytes(data, seed=seed, epsilon=0.02)
    layer = Layer(mode=mode, heir_counts=org.own_side_counts)
    ref = [None]
    w = Wrapped(org, layer)
    ref[0] = w
    _patch_bonus(org, layer, ref)
    return w, layer


def fresh_org(seed, mode):
    org = Org(seed=seed, epsilon=0.02)
    layer = Layer(mode=mode, heir_counts=None)
    ref = [None]
    w = Wrapped(org, layer)
    ref[0] = w
    _patch_bonus(org, layer, ref)
    return w, layer


WORLDS = {
    "berry": lambda s: IdentityWorld(seed=86000 + s),
    "drift": lambda s: DriftingSideKindWorld(seed=86000 + s),
    "long_drift": lambda s: LongDriftingSideKindWorld(seed=86000 + s),
    "level5": lambda s: World(level=5, seed=50000 + 5000 + s),
}


def arm_result(w, layer, world):
    r = live(w, world)
    r["decisive"] = layer.decisive
    r["abs_share_mean"] = round(
        layer.abs_share_sum / layer.dose_steps, 4) \
        if layer.dose_steps else 0.0
    r["sign_diff"] = layer.sign_diff
    r["post_written_end"] = round(layer.post_written(), 4)
    r["post_contrary_end"] = round(layer.post_contrary(), 4)
    return r


def run_seed(seed):
    org = Org(seed=seed, epsilon=0.1)
    deaths = demo.train(org, seed)
    data = org.to_bytes()
    out = {"seed": seed, "train_deaths": deaths,
           "train_meals": org.meals, "train_pains": org.pains,
           "base_bytes": len(data), "arms": {}}
    for wname in ("berry", "drift", "long_drift", "level5"):
        w, layer = heir_org(data, seed, "cand")
        out["arms"].setdefault("cand_heir", {})[wname] = \
            arm_result(w, layer, WORLDS[wname](seed))
    w, layer = fresh_org(seed, "cand")
    out["arms"].setdefault("cand_fresh", {})["long_drift"] = \
        arm_result(w, layer, WORLDS["long_drift"](seed))
    for wname in ("berry", "long_drift"):
        w, layer = heir_org(data, seed, "off")
        out["arms"].setdefault("apagada_heir", {})[wname] = \
            live(w, WORLDS[wname](seed))
    plan = {"const_heir": "const", "barajado_heir": "barajado",
            "err_sin_heir": "err_sin", "err_con_heir": "err_con"}
    for arm, mode in plan.items():
        w, layer = heir_org(data, seed, mode)
        out["arms"].setdefault(arm, {})["long_drift"] = \
            arm_result(w, layer, WORLDS["long_drift"](seed))
    _, layer0 = heir_org(data, seed, "cand")
    out["cand_bytes"] = len(data) + len(layer0.artefact_bytes())
    return out


def mean(xs):
    return sum(xs) / len(xs)


def summ(rows):
    return {"alive_pct": round(100 * mean([r["alive"] for r in rows]), 1),
            "meals": round(mean([r["meals"] for r in rows]), 2),
            "pains": round(mean([r["pains"] for r in rows]), 2),
            "meals200": round(mean([r["meals200"] for r in rows]), 3),
            "pains200": round(mean([r["pains200"] for r in rows]), 3),
            "value200": round(mean([inheritance_value(
                r["meals200"], r["pains200"]) for r in rows]), 3),
            "abs_share_mean": round(mean(
                [r.get("abs_share_mean", 0.0) for r in rows]), 4),
            "sign_diff": round(mean(
                [r.get("sign_diff", 0) for r in rows]), 2),
            "post_written_end": round(mean(
                [r.get("post_written_end", 0.0) for r in rows]), 4),
            "post_contrary_end": round(mean(
                [r.get("post_contrary_end", 0.0) for r in rows]), 4)}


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
            print("seeds", len(rows), round(time.time() - t0), "s",
                  flush=True)
    rows.sort(key=lambda r: r["seed"])

    ck186 = json.load(open("/home/hatch/workspace/weights-improvement/"
                           "round186/ckpt186.json"))["seed_results"]
    base = {}
    for arm186, arm in (("candidato", "base_heir"),
                        ("fresh", "base_fresh")):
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

    repro = {}
    for w in ("berry", "long_drift"):
        repro[w] = sum(
            1 for i, r in enumerate(rows)
            if r["arms"]["apagada_heir"][w]["alive"]
            == base["base_heir"][w][i]["alive"]
            and r["arms"]["apagada_heir"][w]["meals"]
            == base["base_heir"][w][i]["meals"]
            and r["arms"]["apagada_heir"][w]["pains"]
            == base["base_heir"][w][i]["pains"])

    results = {
        "cpu_wall_s": round(time.time() - t0, 1),
        "train": {"deaths_mean": round(
                      mean([r["train_deaths"] for r in rows]), 3),
                  "meals_mean": round(
                      mean([r["train_meals"] for r in rows]), 2),
                  "pains_mean": round(
                      mean([r["train_pains"] for r in rows]), 2),
                  "base_bytes_mean": round(
                      mean([r["base_bytes"] for r in rows]), 1),
                  "base_bytes_max": max(r["base_bytes"] for r in rows),
                  "cand_bytes_max": max(r["cand_bytes"] for r in rows)},
        "repro_apagada_vs_186_exact_seeds": repro,
        "summary": summary,
    }
    json.dump(results, open(os.path.join(HERE, "results.json"), "w"),
              indent=1, ensure_ascii=False)
    print(json.dumps(results, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Lateral elaboracion en la semilla: capa de dos codigos
latentes + anotar la duda sobre el organismo 186, en scratch.
Repo solo lectura. Puerta en PLAN.md, validada MCP 17/17."""
import json, math, os, sys, time
from multiprocessing import Pool

sys.path.insert(0, "/home/hatch/workspace/weights-improvement/weights")
sys.path.insert(0, "/home/hatch/workspace/weights-improvement/round186")
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "demo186", "/home/hatch/workspace/weights-improvement/round186/demo186.py")
demo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(demo)

from engine.nano_identity import IdentityWorld
from engine.nano_side_kind_bit import SideKindWorld
from engine.nano_changing_law_bit import ChangingSideKindWorld
from engine.nano_written_inversion_bit import TwiceChangingSideKindWorld
from engine.nano_no_exit_bit import DriftingSideKindWorld
from engine.nano_halved_counts_bit import LongDriftingSideKindWorld
from engine.nano_heir_repeat_hurt_bonus_bit import (
    HeirRepeatHurtBonusBitIdentityStoreOrganism as Org)
from engine.seed_organism import World
from engine.nano_inheritance import inheritance_value

HERE = os.path.dirname(os.path.abspath(__file__))
VETO_P = 0.65
HUNGER_MAX = 0.90
TRANSITION = 0.02
CAP = 40.0


class Layer:
    """Dos codigos latentes, cuentas suaves por celda,
    posterior anotando la duda. mode: cand|off|const|
    revuelto|sin_inferencia|sin_contexto."""

    def __init__(self, mode="cand", heir_counts=None):
        self.mode = mode
        self.ncells = 2 if mode == "sin_contexto" else 4
        self.nz = 1 if mode == "sin_inferencia" else 2
        self.post = [1.0] if self.nz == 1 else [0.9, 0.1]
        self.counts = []
        for z in range(self.nz):
            cells = []
            for c in range(self.ncells):
                if z == 0 and heir_counts is not None:
                    if self.ncells == 2:
                        eat = heir_counts[0][c][0] + heir_counts[1][c][0]
                        hurt = heir_counts[0][c][1] + heir_counts[1][c][1]
                    else:
                        side, kind = divmod(c, 2)
                        eat, hurt = heir_counts[side][kind]
                    tot = float(eat + hurt)
                    s = 10.0 / tot if tot > 10.0 else 1.0
                    cells.append([eat * s, hurt * s])
                elif heir_counts is not None:
                    cells.append([2.0, 2.0])
                else:
                    cells.append([1.0, 1.0])
            self.counts.append(cells)
        self.vetoes = 0
        self.decisive = 0

    def cell(self, sense):
        side = 1 if sense[0] > 0 else 0
        kind = 1 if sense[1] else 0
        if self.mode == "sin_contexto":
            return kind
        if self.mode == "revuelto":
            return kind * 2 + side
        return side * 2 + kind

    def p_hurt_cell(self, c):
        p = 0.0
        for z in range(self.nz):
            eat, hurt = self.counts[z][c]
            p += self.post[z] * (hurt + 1.0) / (eat + hurt + 2.0)
        return p

    def p_hurt(self, sense):
        if self.mode == "const":
            return 0.9
        return self.p_hurt_cell(self.cell(sense))

    def veto(self, sense):
        """Enmienda pre-puerta: rodear solo si el otro lado
        se predice mas seguro por margen >= 0,30."""
        if self.mode == "const":
            return True
        p = self.p_hurt(sense)
        if p < VETO_P:
            return False
        if self.mode == "sin_contexto":
            return True
        side = 1 if sense[0] > 0 else 0
        kind = 1 if sense[1] else 0
        if self.mode == "revuelto":
            opp = kind * 2 + (1 - side)
        else:
            opp = (1 - side) * 2 + kind
        return p - self.p_hurt_cell(opp) >= 0.25

    def update(self, sense, ate, hurt):
        if self.mode in ("off", "const"):
            return
        self.decisive += 1
        c = self.cell(sense)
        if self.nz == 2:
            prior = [self.post[0] * (1 - TRANSITION) + self.post[1] * TRANSITION,
                     self.post[1] * (1 - TRANSITION) + self.post[0] * TRANSITION]
        else:
            prior = [1.0]
        lik = []
        for z in range(self.nz):
            eat, h = self.counts[z][c]
            lik.append(((eat + 1.0) if ate else (h + 1.0)) / (eat + h + 2.0))
        denom = sum(prior[z] * lik[z] for z in range(self.nz))
        self.post = [prior[z] * lik[z] / denom for z in range(self.nz)]
        for z in range(self.nz):
            self.counts[z][c][0 if ate else 1] += self.post[z]
            tot = sum(self.counts[z][c])
            if tot > CAP:
                s = CAP / tot
                self.counts[z][c] = [v * s for v in self.counts[z][c]]

    def artefact_bytes(self):
        out = []
        for z in range(2):
            for c in range(4):
                if z < self.nz and c < self.ncells:
                    out += [min(255, round(v)) for v in self.counts[z][c]]
                else:
                    out += [0, 0]
        out.append(min(255, round(self.post[0] * 255)))
        return bytes(out)


class Wrapped:
    def __init__(self, org, layer):
        object.__setattr__(self, "_org", org)
        object.__setattr__(self, "_layer", layer)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_org"), name)

    def __setattr__(self, name, value):
        if name in ("_org", "_layer"):
            object.__setattr__(self, name, value)
        else:
            setattr(object.__getattribute__(self, "_org"), name, value)

    def act(self, sense):
        org, layer = self._org, self._layer
        action = org.act(sense)
        if (layer.mode != "off" and sense[2] == 0 and sense[0] != 0
                and org.hunger <= HUNGER_MAX
                and layer.veto(sense)):
            layer.vetoes += 1
            return -sense[0]
        return action

    def live_one_step(self, sense, action, ate, hurt, approach=0):
        if (sense[2] == 0 and sense[0] != 0 and action == sense[0]
                and (ate or hurt)):
            self._layer.update(sense, ate, hurt)
        self._org.live_one_step(sense, action, ate, hurt, approach)


def live(org, world):
    r = demo.live_world(org, world, 1000)
    return {"alive": bool(r["alive"]), "meals": r["meals"],
            "pains": r["pains"], "meals200": r["meals200"],
            "pains200": r["pains200"]}


def heir_org(data, seed, mode):
    org = Org.from_bytes(data, seed=seed, epsilon=0.02)
    layer = Layer(mode=mode, heir_counts=org.own_side_counts)
    return Wrapped(org, layer), layer


def fresh_org(seed, mode):
    org = Org(seed=seed, epsilon=0.02)
    layer = Layer(mode=mode, heir_counts=None)
    return Wrapped(org, layer), layer


WORLDS_HEIR = {
    "berry": lambda s: IdentityWorld(seed=86000 + s),
    "side": lambda s: SideKindWorld(seed=86000 + s),
    "changing": lambda s: ChangingSideKindWorld(seed=86000 + s),
    "twice": lambda s: TwiceChangingSideKindWorld(seed=86000 + s),
    "drift": lambda s: DriftingSideKindWorld(seed=86000 + s),
    "long_drift": lambda s: LongDriftingSideKindWorld(seed=86000 + s),
    "level4": lambda s: World(level=4, seed=50000 + 4000 + s),
    "level5": lambda s: World(level=5, seed=50000 + 5000 + s),
}


def run_seed(seed):
    org = Org(seed=seed, epsilon=0.1)
    deaths = demo.train(org, seed)
    data = org.to_bytes()
    out = {"seed": seed, "train_deaths": deaths,
           "train_meals": org.meals, "train_pains": org.pains,
           "base_bytes": len(data), "arms": {}}
    # candidato heredero, 8 mundos
    for wname, make_world in WORLDS_HEIR.items():
        w, layer = heir_org(data, seed, "cand")
        r = live(w, make_world(seed))
        r["vetoes"] = layer.vetoes
        r["decisive"] = layer.decisive
        r["post0_end"] = round(layer.post[0], 4)
        out["arms"].setdefault("cand_heir", {})[wname] = r
    # candidato fresh, 3 mundos
    for wname in ("berry", "drift", "long_drift"):
        w, layer = fresh_org(seed, "cand")
        r = live(w, WORLDS_HEIR[wname](seed))
        r["vetoes"] = layer.vetoes
        r["decisive"] = layer.decisive
        out["arms"].setdefault("cand_fresh", {})[wname] = r
    # pieza apagada heredero bayas + larga (reproduccion base)
    for wname in ("berry", "long_drift"):
        w, layer = heir_org(data, seed, "off")
        out["arms"].setdefault("apagada_heir", {})[wname] = live(
            w, WORLDS_HEIR[wname](seed))
    # controles y ablaciones heredero
    plan = {"const_heir": ("const", ("long_drift", "level5")),
            "revuelto_heir": ("revuelto", ("long_drift", "level5")),
            "sininf_heir": ("sin_inferencia", ("drift", "long_drift")),
            "sinctx_heir": ("sin_contexto", ("drift", "long_drift"))}
    for arm, (mode, worlds) in plan.items():
        for wname in worlds:
            w, layer = heir_org(data, seed, mode)
            r = live(w, WORLDS_HEIR[wname](seed))
            r["vetoes"] = layer.vetoes
            out["arms"].setdefault(arm, {})[wname] = r
    # bytes artefacto candidato al nacer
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
            "vetoes": round(mean([r.get("vetoes", 0) for r in rows]), 2)}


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

    # base por semilla desde checkpoint ronda 186
    ck186 = json.load(open("/home/hatch/workspace/weights-improvement/"
                           "round186/ckpt186.json"))["seed_results"]
    base = {}
    for arm186, arm in (("candidato", "base_heir"), ("fresh", "base_fresh")):
        for w186, w in (("berry", "berry"), ("side", "side"),
                        ("changing", "changing"), ("twice", "twice"),
                        ("drift", "drift"), ("long_drift", "long_drift")):
            base.setdefault(arm, {})[w] = [
                {"alive": bool(r[w186][arm186]["alive"]),
                 "meals": r[w186][arm186]["meals"],
                 "pains": r[w186][arm186]["pains"],
                 "meals200": r[w186][arm186]["meals200"],
                 "pains200": r[w186][arm186]["pains200"]}
                for r in ck186]
    for lv in (4, 5):
        base["base_heir"]["level%d" % lv] = [
            {"alive": bool(r["levels"][str(lv)]["candidato"]["alive"]),
             "meals": r["levels"][str(lv)]["candidato"]["meals"],
             "pains": r["levels"][str(lv)]["candidato"]["pains"],
             "meals200": r["levels"][str(lv)]["candidato"]["meals200"],
             "pains200": r["levels"][str(lv)]["candidato"]["pains200"]}
            for r in ck186]

    summary = {}
    for arm, worlds in base.items():
        summary[arm] = {w: summ(rs) for w, rs in worlds.items()}
    for arm in rows[0]["arms"]:
        summary[arm] = {}
        for w in rows[0]["arms"][arm]:
            summary[arm][w] = summ([r["arms"][arm][w] for r in rows])

    # reproduccion cifra a cifra apagada vs base 186
    repro = {}
    for w in ("berry", "long_drift"):
        exact = sum(1 for i, r in enumerate(rows)
                    if r["arms"]["apagada_heir"][w]["alive"] == base["base_heir"][w][i]["alive"]
                    and r["arms"]["apagada_heir"][w]["meals"] == base["base_heir"][w][i]["meals"]
                    and r["arms"]["apagada_heir"][w]["pains"] == base["base_heir"][w][i]["pains"])
        repro[w] = exact

    results = {
        "cpu_wall_s": round(time.time() - t0, 1),
        "train": {"deaths_mean": round(mean([r["train_deaths"] for r in rows]), 3),
                  "meals_mean": round(mean([r["train_meals"] for r in rows]), 2),
                  "pains_mean": round(mean([r["train_pains"] for r in rows]), 2),
                  "base_bytes_mean": round(mean([r["base_bytes"] for r in rows]), 1),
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

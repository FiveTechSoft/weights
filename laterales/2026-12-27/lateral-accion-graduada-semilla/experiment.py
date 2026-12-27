"""Lateral accion graduada en la semilla: misma posterior de
secuencia de hoy, accion graduada y reversible sobre la
decision (factor 1-0,3*post_contraria sobre kind_bit_bonus),
sin vetar ni reescribir cuentas, sobre el organismo 186, en
scratch. Repo solo lectura. Puerta en PLAN.md, validada MCP
antes de medir."""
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
from engine.nano_no_exit_bit import DriftingSideKindWorld
from engine.nano_halved_counts_bit import LongDriftingSideKindWorld
from engine.nano_heir_repeat_hurt_bonus_bit import (
    HeirRepeatHurtBonusBitIdentityStoreOrganism as Org)
from engine.seed_organism import World
from engine.nano_inheritance import inheritance_value

HERE = os.path.dirname(os.path.abspath(__file__))
WRITE_P = 0.85
COOLDOWN = 20
TRANSITION = 0.02
CAP = 40.0
VETO_P = 0.65
HUNGER_MAX = 0.90


class Layer:
    """Dos codigos latentes, cuentas suaves por celda,
    posterior sobre la secuencia decisiva. mode:
    cand|off|const|revuelto|veto|escritura|olvido."""

    def __init__(self, mode="cand", heir_counts=None):
        self.mode = mode
        self.post = [0.9, 0.1]
        self.counts = []
        for z in range(2):
            cells = []
            for c in range(4):
                if z == 0 and heir_counts is not None:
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
        self.totals = [[0, 0] for _ in range(4)]
        self.writes = 0
        self.vetoes = 0
        self.decisive = 0
        self.since_write = COOLDOWN
        self.factor_steps = 0
        self.factor_sum = 0.0
        self.factor_low = 0

    def cell(self, sense):
        side = 1 if sense[0] > 0 else 0
        kind = 1 if sense[1] else 0
        if self.mode == "revuelto":
            return kind * 2 + side
        return side * 2 + kind

    def factor(self):
        if self.mode == "const":
            return 0.85
        if self.mode in ("cand", "revuelto"):
            return 1.0 - 0.3 * self.post[1]
        return 1.0

    def p_hurt_cell(self, c):
        p = 0.0
        for z in range(2):
            eat, hurt = self.counts[z][c]
            p += self.post[z] * (hurt + 1.0) / (eat + hurt + 2.0)
        return p

    def veto(self, sense):
        side = 1 if sense[0] > 0 else 0
        kind = 1 if sense[1] else 0
        p = self.p_hurt_cell(side * 2 + kind)
        if p < VETO_P:
            return False
        opp = (1 - side) * 2 + kind
        return p - self.p_hurt_cell(opp) >= 0.25

    def _posterior_update(self, c, ate):
        prior = [self.post[0] * (1 - TRANSITION) + self.post[1] * TRANSITION,
                 self.post[1] * (1 - TRANSITION) + self.post[0] * TRANSITION]
        lik = []
        for z in range(2):
            eat, h = self.counts[z][c]
            lik.append(((eat + 1.0) if ate else (h + 1.0)) / (eat + h + 2.0))
        denom = sum(prior[z] * lik[z] for z in range(2))
        self.post = [prior[z] * lik[z] / denom for z in range(2)]

    def _posterior_sin_orden(self):
        # verosimilitud desde los totales acumulativos por celda,
        # sin secuencia: mismo conjunto de desenlaces en otro
        # orden daria la misma posterior (salvo cuentas de codigo)
        loglik = [math.log(0.9), math.log(0.1)]
        for z in range(2):
            for c in range(4):
                eat, h = self.counts[z][c]
                tot = eat + h + 2.0
                loglik[z] += (self.totals[c][0] * math.log((eat + 1.0) / tot)
                              + self.totals[c][1] * math.log((h + 1.0) / tot))
        m = max(loglik)
        ex = [math.exp(v - m) for v in loglik]
        self.post = [ex[0] / sum(ex), ex[1] / sum(ex)]

    def update(self, sense, ate, hurt):
        """Devuelve True si toca escribir el regimen en la base."""
        if self.mode == "off":
            return False
        self.decisive += 1
        self.since_write += 1
        c = self.cell(sense)
        self.totals[c][0 if ate else 1] += 1
        if self.mode == "const":
            return False
        self._posterior_update(c, ate)
        for z in range(2):
            self.counts[z][c][0 if ate else 1] += self.post[z]
            tot = sum(self.counts[z][c])
            if tot > CAP:
                s = CAP / tot
                self.counts[z][c] = [v * s for v in self.counts[z][c]]
        if self.mode in ("cand", "revuelto", "veto"):
            return False
        if self.post[1] >= WRITE_P and self.since_write >= COOLDOWN:
            # el codigo contrario manda: pasa a ser el vigente
            self.counts = [self.counts[1], self.counts[0]]
            self.post = [WRITE_P, 1.0 - WRITE_P]
            self.since_write = 0
            self.writes += 1
            return self.mode  # escritura | olvido
        return False

    def artefact_bytes(self):
        out = []
        for z in range(2):
            for c in range(4):
                out += [min(255, round(v)) for v in self.counts[z][c]]
        out.append(min(255, round(self.post[0] * 255)))
        return bytes(out)


class Wrapped:
    def __init__(self, org, layer, record=False):
        object.__setattr__(self, "_org", org)
        object.__setattr__(self, "_layer", layer)
        object.__setattr__(self, "_record", record)
        object.__setattr__(self, "sequence", [])

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_org"), name)

    def __setattr__(self, name, value):
        if name in ("_org", "_layer", "_record", "sequence"):
            object.__setattr__(self, name, value)
        else:
            setattr(object.__getattribute__(self, "_org"), name, value)

    def act(self, sense):
        org, layer = self._org, self._layer
        if sense[2] == 0 and sense[0] != 0:
            f = layer.factor()
            layer.factor_steps += 1
            layer.factor_sum += f
            layer.factor_low += int(f < 0.9)
        action = org.act(sense)
        if (layer.mode == "veto" and sense[2] == 0 and sense[0] != 0
                and org.hunger <= HUNGER_MAX and layer.veto(sense)):
            layer.vetoes += 1
            return -sense[0]
        return action

    def live_one_step(self, sense, action, ate, hurt, approach=0):
        org = self._org
        org.live_one_step(sense, action, ate, hurt, approach)
        if (sense[2] == 0 and sense[0] != 0 and action == sense[0]
                and (ate or hurt)):
            if self._record:
                side = 1 if sense[0] > 0 else 0
                kind = 1 if sense[1] else 0
                self.sequence.append([side * 2 + kind, 1 if ate else 0])
            act_layer = self._layer.update(sense, ate, hurt)
            if act_layer == "escritura":
                # intercambiar clase dentro de cada lado y mitad
                osc = org.own_side_counts
                for side in range(2):
                    osc[side] = [[v // 2 for v in osc[side][1]],
                                 [v // 2 for v in osc[side][0]]]
            elif act_layer == "olvido":
                # solo olvidar: mitad sin intercambiar
                osc = org.own_side_counts
                for side in range(2):
                    osc[side] = [[v // 2 for v in osc[side][k]]
                                 for k in range(2)]


def live(org, world):
    r = demo.live_world(org, world, 1000)
    return {"alive": bool(r["alive"]), "meals": r["meals"],
            "pains": r["pains"], "meals200": r["meals200"],
            "pains200": r["pains200"]}


def _patch_bonus(org, layer):
    if layer.mode in ("cand", "const", "revuelto"):
        orig = org.kind_bit_bonus
        org.kind_bit_bonus = (
            lambda action, o=orig, l=layer: o(action) * l.factor())


def heir_org(data, seed, mode, record=False):
    org = Org.from_bytes(data, seed=seed, epsilon=0.02)
    layer = Layer(mode=mode, heir_counts=org.own_side_counts)
    _patch_bonus(org, layer)
    return Wrapped(org, layer, record=record), layer, org


def fresh_org(seed, mode):
    org = Org(seed=seed, epsilon=0.02)
    layer = Layer(mode=mode, heir_counts=None)
    _patch_bonus(org, layer)
    return Wrapped(org, layer), layer


WORLDS = {
    "berry": lambda s: IdentityWorld(seed=86000 + s),
    "drift": lambda s: DriftingSideKindWorld(seed=86000 + s),
    "long_drift": lambda s: LongDriftingSideKindWorld(seed=86000 + s),
    "level5": lambda s: World(level=5, seed=50000 + 5000 + s),
}


def run_seed(seed):
    org = Org(seed=seed, epsilon=0.1)
    deaths = demo.train(org, seed)
    data = org.to_bytes()
    out = {"seed": seed, "train_deaths": deaths,
           "train_meals": org.meals, "train_pains": org.pains,
           "base_bytes": len(data), "arms": {}}
    for wname in ("berry", "drift", "long_drift", "level5"):
        w, layer, _ = heir_org(data, seed, "cand")
        r = live(w, WORLDS[wname](seed))
        r["writes"] = layer.writes
        r["decisive"] = layer.decisive
        r["factor_mean"] = round(
            layer.factor_sum / layer.factor_steps, 4) \
            if layer.factor_steps else 1.0
        r["factor_low"] = layer.factor_low
        r["post0_end"] = round(layer.post[0], 4)
        out["arms"].setdefault("cand_heir", {})[wname] = r
    w, layer = fresh_org(seed, "cand")
    r = live(w, WORLDS["long_drift"](seed))
    r["writes"] = layer.writes
    r["decisive"] = layer.decisive
    r["factor_mean"] = round(
        layer.factor_sum / layer.factor_steps, 4) \
        if layer.factor_steps else 1.0
    r["factor_low"] = layer.factor_low
    out["arms"].setdefault("cand_fresh", {})["long_drift"] = r
    for wname in ("berry", "long_drift"):
        w, layer, o = heir_org(data, seed, "off",
                               record=(wname == "long_drift"))
        if wname == "long_drift":
            out["heir_counts"] = [[list(c) for c in side]
                                  for side in o.own_side_counts]
        out["arms"].setdefault("apagada_heir", {})[wname] = live(
            w, WORLDS[wname](seed))
        if wname == "long_drift":
            out["sequence"] = w.sequence
    plan = {"const_heir": "const", "revuelto_heir": "revuelto",
            "veto_heir": "veto", "escritura_heir": "escritura",
            "olvido_heir": "olvido"}
    for arm, mode in plan.items():
        w, layer, _ = heir_org(data, seed, mode)
        r = live(w, WORLDS["long_drift"](seed))
        r["writes"] = layer.writes
        r["vetoes"] = layer.vetoes
        r["decisive"] = layer.decisive
        r["factor_mean"] = round(
            layer.factor_sum / layer.factor_steps, 4) \
            if layer.factor_steps else 1.0
        r["factor_low"] = layer.factor_low
        out["arms"].setdefault(arm, {})["long_drift"] = r
    _, layer0, _ = heir_org(data, seed, "cand")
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
            "writes": round(mean([r.get("writes", 0) for r in rows]), 2),
            "vetoes": round(mean([r.get("vetoes", 0) for r in rows]), 2),
            "factor_mean": round(mean(
                [r.get("factor_mean", 1.0) for r in rows]), 4),
            "factor_low": round(mean(
                [r.get("factor_low", 0) for r in rows]), 2)}


def diagnostic(rows):
    """Prequential sobre la secuencia de la base (pieza apagada):
    celda acumulativa sin orden vs posterior de secuencia."""
    ll_a = ll_b = 0.0
    acc_a = acc_b = n = 0
    for r in rows:
        hc = r["heir_counts"]
        totals = []
        for c in range(4):
            side, kind = divmod(c, 2)
            totals.append([float(hc[side][kind][0]),
                           float(hc[side][kind][1])])
        layer = Layer(mode="cand", heir_counts=hc)
        for c, ate in r["sequence"]:
            eat, hurt = totals[c]
            pa = (hurt + 1.0) / (eat + hurt + 2.0)
            pb = layer.p_hurt_cell(c)
            y = 0 if ate else 1
            for p, is_b in ((pa, False), (pb, True)):
                p = min(max(p, 1e-9), 1 - 1e-9)
                ll = -(y * math.log(p) + (1 - y) * math.log(1 - p))
                if is_b:
                    ll_b += ll
                    acc_b += int((p >= 0.5) == bool(y))
                else:
                    ll_a += ll
                    acc_a += int((p >= 0.5) == bool(y))
            n += 1
            totals[c][0 if ate else 1] += 1
            sense = (1 if c // 2 else -1, c % 2, 0)
            layer.update(sense, bool(ate), not ate)
    return {"decisive_total": n,
            "logloss_celda_acumulativa": round(ll_a / n, 4),
            "logloss_posterior_secuencia": round(ll_b / n, 4),
            "acc_celda_acumulativa": round(acc_a / n, 4),
            "acc_posterior_secuencia": round(acc_b / n, 4)}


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

    repro = {}
    for w in ("berry", "long_drift"):
        repro[w] = sum(
            1 for i, r in enumerate(rows)
            if r["arms"]["apagada_heir"][w]["alive"] == base["base_heir"][w][i]["alive"]
            and r["arms"]["apagada_heir"][w]["meals"] == base["base_heir"][w][i]["meals"]
            and r["arms"]["apagada_heir"][w]["pains"] == base["base_heir"][w][i]["pains"])

    results = {
        "cpu_wall_s": round(time.time() - t0, 1),
        "train": {"deaths_mean": round(mean([r["train_deaths"] for r in rows]), 3),
                  "meals_mean": round(mean([r["train_meals"] for r in rows]), 2),
                  "pains_mean": round(mean([r["train_pains"] for r in rows]), 2),
                  "base_bytes_mean": round(mean([r["base_bytes"] for r in rows]), 1),
                  "base_bytes_max": max(r["base_bytes"] for r in rows),
                  "cand_bytes_max": max(r["cand_bytes"] for r in rows)},
        "repro_apagada_vs_186_exact_seeds": repro,
        "diagnostico_informacion": diagnostic(rows),
        "summary": summary,
    }
    json.dump(results, open(os.path.join(HERE, "results.json"), "w"),
              indent=1, ensure_ascii=False)
    print(json.dumps(results, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

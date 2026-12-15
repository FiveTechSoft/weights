"""Compartir estadistica: una relacion entre simbolos.

Una frase: en vez de una fila por par, una relacion aprendida
con todas las visitas anuncia el siguiente simbolo.

La ronda 105 cerro negativa: la fila tabular por pares no
escala a alfabeto 32 (suma3 heredero 5,107 con cero filas de
par sobre el umbral de regla, soporte medio 4,0; en markov2
113,1 filas pasan y cobran, herencia +0,204). Este almacen,
sobre el de la 104 y sin la mirada de pares de la 105, sin
tocar las clases 69-105 y sin op nuevo, anade una relacion:

- familia simple declarada en round106/PLAN.md antes de
  medir: anunciado = (c1*s1 + c2*s2 + c3*s3 + gamma) mod
  alfabeto, s1/s2/s3 los simbolos de hace 1/2/3, cada
  coeficiente en {-2, -1, 0, 1, 2} y no todos cero, gamma en
  el alfabeto. Es la relacion mas simple que comparte
  estadistica entre todos los pares y triples a la vez: una
  sola relacion se estima con todas las visitas agregadas,
  no 1024 filas hambrientas. El aprendiz no sabe que
  relacion busca: enumera la familia entera y anota la de
  mayor precision, con empate por menor suma de
  |coeficientes|, orden lexicografico y gamma menor.
- estimacion: contador vivo por (s1, s2, s3, siguiente) con
  incremento 1 al observar, sin reeducacion ni decaimiento
  de conteos propios (declarado, como la 103). La busqueda
  se hace al escribir reglas, al cerrar learn, sobre todas
  las visitas agregadas; la relacion anotada (coeficientes,
  gamma, soporte, aciertos) queda en el almacen aunque no
  pase el umbral, como diario de lo descubierto. El
  contador vivo no se serializa: el heredero lleva la
  relacion anotada y su contador de epoca nueva empieza
  vacio (declarado).
- voto como regla, misma disciplina que la 103/104: solo
  vota si pasa el umbral de regla de siempre (soporte >= 20,
  precision >= 0,8), voto confianza x 20 con confianza
  min(0,95, precision), mezclada con la mezcla de la 104
  segun su peso total. La edicion manual manda absoluta y
  la calla. Sin constantes nuevas fuera de la familia.
- confianza que decae, espejo de la 104: desmentida la
  relacion, su confianza se parte por la mitad antes de que
  el simbolo entre en los conteos; al escribir reglas se
  restaura segun la precision medida de la relacion
  rebuscada. Estado vivo, no se serializa: el heredero la
  reconstruye de la precision guardada.
- guardar: solo se serializa si pasa el umbral, en seccion
  NANO13 tras el cuerpo NANO11 de la 104, coste exacto
  reservado en el presupuesto 150 x alfabeto antes de
  elegir filas contiguas. La que no pasa no se hereda.

Atribuciones: relation="row" vota la mejor relacion siempre
como fila (peso 2 x min(1, soporte/16), distribucion de
regla con su precision, sin umbral ni confianza que
decaiga); serialize_relation=False deja la relacion viva
pero fuera de los bytes; relation_lags=2 es la misma familia
con solo dos simbolos recientes.

Medido en la ronda 106 (5960 pruebas, escala 98, puerta 77,
eco5 y suma3 repetidas sin mover ninguna): la relacion ve la
ley de tres. Suma3 heredero 1,018 bits frente a 5,107 de
base104 reproducida y puerta 2,00, con la relacion anotada
(1, 2, 1) gamma 0 en las 40 semillas, precision media 0,903
sobre 3997 visitas; en las demas familias de escala ninguna
relacion pasa el umbral (precision media markov2 0,093,
motivo12 0,284, roles 0,061, eco5 0,044, azar 0,042) y el
eco queda en 1,023. Escala entera: estructurada 1,870
frente a completa6 2,918, herencia +0,069 (vivo 1,801),
bytes 4446 media y 4800 maximo, azar 5,105, edicion
100 %/0 en 80, vueltas 5,077/5,038 como base104. Sin
umbral el vivo de suma3 solo llega a 1,965 y cobra donde la
relacion no es la ley (markov2 vivo 1,943 frente a 1,776,
roles 3,993, eco5 1,122): el umbral compra. Sin guardar el
heredero vuelve a 5,107 con el vivo del candidato: lo ganado
se hereda porque se guarda. La relacion de dos simbolos no
ve suma3 (precision 0,042, heredero 5,107): el tercer
simbolo es el que anuncia. En alfabeto 10 la puerta de la
77 pasa entera y mejora: estructurada 0,934 frente a 0,996
de base104 (rec_ruido 1,007 frente a 1,402 y rec2 0,131
frente a 0,178, con la relacion (1, 1, 0) anotada; cambio
empeora apenas, 0,224 frente a 0,217), bytes 924 y 1500
maximo, azar 3,381, edicion 100 %/0 en 360, vueltas
0,458/0,186 frente a puerta 0,561/0,246. Veredicto positivo
bajo la puerta pre-declarada: compartir estadistica con una
relacion aprendida con todas las visitas ve la ley de tres
sin perder eco, escala ni la 77. Limite declarado: la
familia es combinaciones enteras pequenas modulo el
alfabeto de los tres simbolos recientes; una ley fuera de
esa familia sigue sin verse.
"""

from __future__ import annotations

import struct
from collections import Counter
from itertools import product

import numpy as np

from engine.nano_skip_decay import DecayingSkipMixtureBudgetedNanoStore

MAGIC = b"NANO13"
COEFFICIENTS = (-2, -1, 0, 1, 2)


class RelationMixtureBudgetedNanoStore(
        DecayingSkipMixtureBudgetedNanoStore):
    """La 104 mas una relacion entera pequena entre simbolos."""

    def __init__(self, *args, relation="rule", relation_lags=3,
                 serialize_relation=True, **kwargs):
        if relation not in ("rule", "row"):
            raise ValueError(f"relacion desconocida: {relation!r}")
        if relation_lags not in (2, 3):
            raise ValueError(
                f"simbolos de la relacion: {relation_lags!r}")
        super().__init__(*args, **kwargs)
        self.relation = relation
        self.relation_lags = min(relation_lags, self.max_context)
        self.serialize_relation = serialize_relation
        # (s1, ..., siguiente) -> visitas, incremento 1
        self.relation_counts = Counter()
        # (coeficientes, gamma, soporte, aciertos) o None
        self.relation_found = None
        self.relation_confidence = None  # confianza viva
        self.relation_decays = 0  # desmentidas que partieron voto

    # -- la relacion anotada ------------------------------------------
    def _relation_precision(self):
        if not self.relation_found:
            return 0.0
        _coeffs, _gamma, support, hits = self.relation_found
        return hits / support if support else 0.0

    def _relation_passes(self):
        if not self.relation_found:
            return False
        _coeffs, _gamma, support, _hits = self.relation_found
        return (support >= self.rule_support
                and self._relation_precision()
                >= self.rule_precision)

    def _relation_announced(self, context):
        """Simbolo que la relacion anuncia dado el contexto."""
        coeffs, gamma, _support, _hits = self.relation_found
        total = gamma
        for lag, coeff in enumerate(coeffs, start=1):
            total += coeff * context[-lag]
        return total % self.alphabet

    def _search_relation(self):
        """La relacion de mayor precision sobre todas las visitas."""
        if not self.relation_counts:
            self.relation_found = None
            self.relation_confidence = None
            return
        lags = self.relation_lags
        keys = np.array(list(self.relation_counts), dtype=np.int64)
        weights = np.array(
            list(self.relation_counts.values()), dtype=np.int64)
        support = int(weights.sum())
        recent = keys[:, :lags]
        nxt = keys[:, lags]
        combos = [coeffs for coeffs in product(
            COEFFICIENTS, repeat=lags) if any(coeffs)]
        combos.sort(key=lambda c: (sum(abs(x) for x in c), c))
        best = None  # (aciertos, coeficientes, gamma)
        for coeffs in combos:
            residual = (nxt - recent @ np.array(coeffs)) % self.alphabet
            tally = np.bincount(
                residual, weights=weights, minlength=self.alphabet)
            gamma = int(np.argmax(tally))
            hits = int(tally[gamma])
            if best is None or hits > best[0]:
                best = (hits, coeffs, gamma)
        hits, coeffs, gamma = best
        self.relation_found = (coeffs, gamma, support, hits)
        self.relation_confidence = (
            min(0.95, hits / support)
            if self._relation_passes() else None)

    def _write_rules(self):
        super()._write_rules()
        self._search_relation()

    # -- aprender: desmentir antes de que el simbolo entre ------------
    def observe(self, symbol):
        lags = self.relation_lags
        if len(self.history) >= lags:
            seen = tuple(self.history[-lag]
                         for lag in range(1, lags + 1))
            if (self.relation == "rule" and self._relation_passes()
                    and self._relation_announced(
                        self.history[-lags:]) != symbol):
                conf = self.relation_confidence
                if conf is None:
                    conf = min(0.95, self._relation_precision())
                self.relation_confidence = conf / 2
                self.relation_decays += 1
            self.relation_counts[seen + (symbol,)] += 1
        super().observe(symbol)

    # -- predecir: la mezcla de la 104 mas el voto de la relacion -----
    def _skip_weight(self, context):
        """Peso del voto con hueco de un simbolo en context (104)."""
        total = 0.0
        for lag in range(2, min(self.max_context, len(context)) + 1):
            seen = context[-lag]
            row = self.skip_counts[lag].get(seen)
            if not row or sum(row) == 0:
                continue
            rule = self._skip_rule(row)
            if rule is None:
                continue
            _best, conf = rule
            conf = self.skip_confidence.get((lag, seen), conf)
            total += conf * 20.0
        return total

    def predict(self, context):
        context = tuple(context)
        if (not self.relation_found
                or len(context) < self.relation_lags):
            return super().predict(context)
        for length in range(min(self.max_context, len(context)), 0, -1):
            ctx = context[-length:]
            if ctx in self.manual_rules and ctx in self.rules:
                return super().predict(context)
        _coeffs, _gamma, support, _hits = self.relation_found
        precision = self._relation_precision()
        if self.relation == "rule":
            if not self._relation_passes():
                return super().predict(context)
            conf = self.relation_confidence
            if conf is None:
                conf = min(0.95, precision)
            vote = conf * 20.0
        else:
            conf = precision
            vote = 2.0 * min(1.0, support / 16.0)
        best = self._relation_announced(context)
        dist = [vote * ((1 - conf) / self.alphabet
                        + (conf if sym == best else 0))
                for sym in range(self.alphabet)]
        base = super().predict(context)
        base_weight = self._base_weight(context) + self._skip_weight(
            context)
        total = base_weight + vote
        return [(base_weight * base[s] + dist[s]) / total
                for s in range(self.alphabet)]

    # -- guardar: seccion NANO13 dentro del presupuesto ---------------
    def _relation_section_size(self):
        if not self.serialize_relation:
            return 0
        size = 1 + 4
        if self._relation_passes():
            size += 1 + self.relation_lags + 1 + 2 + 2
        return size

    def _overhead(self):
        return super()._overhead() + self._relation_section_size()

    def to_bytes(self):
        base = super().to_bytes()
        if not self.serialize_relation:
            return base
        if self._relation_passes():
            coeffs, gamma, support, hits = self.relation_found
            section = struct.pack(">BB", 1, len(coeffs))
            section += struct.pack(
                ">" + "b" * len(coeffs), *coeffs)
            section += struct.pack(
                ">BHH", gamma, min(65535, support),
                min(65535, hits))
        else:
            section = struct.pack(">B", 0)
        return MAGIC + base[6:] + section + struct.pack(
            ">I", len(section))

    @classmethod
    def from_bytes(cls, data, **kwargs):
        if data[:6] == b"NANO11":
            # guardado sin la seccion de relacion: nace sin ella
            return super().from_bytes(data, **kwargs)
        assert data[:6] == MAGIC, "no es un almacen nano de relacion"
        (section_len,) = struct.unpack_from(">I", data, len(data) - 4)
        section = data[len(data) - 4 - section_len:len(data) - 4]
        base = b"NANO11" + data[6:len(data) - 4 - section_len]
        store = super().from_bytes(base, **kwargs)
        if section[0]:
            lags = section[1]
            coeffs = struct.unpack_from(
                ">" + "b" * lags, section, 2)
            gamma, support, hits = struct.unpack_from(
                ">BHH", section, 2 + lags)
            store.relation_lags = lags
            store.relation_found = (coeffs, gamma, support, hits)
            store.relation_confidence = (
                min(0.95, hits / support) if support else None)
        return store

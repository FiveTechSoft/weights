"""Valorar la fila contra la mezcla que predict haria sin ella.

Una frase: una fila vale la sorpresa que ahorra dentro de la
mezcla, no lo que anuncia de mas sobre su sufijo.

La ronda 101 dejo medido que el presupuesto de bytes con
ganancia visitas x KL(fila || sufijo) por byte cabe almacen
a almacen y casi hereda en escala (+0,117 frente a puerta
+0,10), pero gasta sobre todo en filas de longitud 2: la
ganancia contra el sufijo infravalora el contexto largo
frente a lo que el vivo mezcla. Este almacen, sobre el
presupuestado de la 101 y sin tocar las clases 69-101,
cambia solo el valor de una fila elegible de longitud >= 1:

- en el contexto exacto de la fila, q es la mezcla que
  predict haria sin ella: la regla aprendida mas larga que
  aplique a un sufijo y las filas de conteos de las demas
  longitudes cuyo contexto es sufijo del suyo, cada votante
  con su peso de predict (confianza por longitud incluida)
  y su distribucion suavizada. Si una regla manual manda
  en un sufijo, la fila vale 0, como en predict. Si no hay
  mas votantes, q es uniforme;
- con la fila la mezcla seria (W q + w p_fila) / (W + w),
  con w su peso de predict y W el peso de lo demas;
- valor = visitas x suma p_fila log2(mezcla / q), en bits:
  la sorpresa que ahorra por visita si el siguiente simbolo
  se reparte como ella anuncia, contando que en la mezcla
  solo manda w/(W+w). Solo con lo aprendido, sin mirar el
  test. Aproximaciones declaradas: se valora en el contexto
  exacto (en un historial mas largo votarian tambien filas
  mas largas), los demas votantes se suponen guardados
  aunque el presupuesto pueda tirarlos, y p_fila es la fila
  viva suavizada, no la cuantizada que hereda el recien
  nacido.

Elegibles, presupuesto 150 x alfabeto contando el almacen
entero, coste exacto NANO10, seleccion voraz por valor/byte
saltando la que no cabe, reglas, edicion y formato quedan
como la 101; la longitud 0 se guarda siempre primero.
Atribuciones: select="suffix" es la ganancia contra el
sufijo de la 101; select="reserve" es la otra via que dejo
la 101, la mitad del sitio para filas ofrecida primero solo
a longitudes > 3 con la ganancia de la 101 y el resto
despues con todas (la mitad es la unica constante
declarada; en contexto 3 es la 101 fila a fila).

Medido en la ronda 102 (4080 pruebas, escala de la 98 y
puerta de la 77 repetidas): la herencia en escala cruza,
+0,093 frente a puerta +0,10 (heredero 2,963, vivo 2,870;
base101 reproducida +0,117 y 2,987, alfabeto sin
presupuesto +0,056 con 9378 bytes), con bytes 4273 media
estructurada y maximo 4800 por almacen. En markov2 compra
filas de longitud 3 (14,7 guardadas frente a 0,8 de
base101, a costa de unas 10 de longitud 2) y la sorpresa
baja de 2,194 a 2,091; roles empeora apenas (3,776 frente
a 3,771) y el resto queda como base101. Reservar la mitad
a longitudes > 3 compra contexto largo (markov2 guarda
131 filas de longitud >= 4) pero deja la pareja sin sitio
(68,7 de longitud 2 frente a 223,2) y la herencia se va a
+0,253: la reserva ciega no era la via. En alfabeto 10 la
puerta de la 77 pasa entera y mejor que base101
(estructurada 1,024 frente a 1,045, rec_ruido 1,402 frente
a 1,551, bytes 870 media y 1500 maximo, azar 3,381,
edicion 100 % y 0 dano en 360, vueltas 0,442/0,181).
Veredicto positivo bajo la puerta pre-declarada: valorar
contra la mezcla cierra la herencia cabiendo, en ambas
escalas.
"""

from __future__ import annotations

import math

from engine.nano_budget import BudgetedScaledPruneNanoStore
from engine.nano_scaled_prune import ScaledPruneSparseNanoStore


class MixtureBudgetedNanoStore(BudgetedScaledPruneNanoStore):
    """Presupuesto de la 101 valorando contra la mezcla sin la fila."""

    def __init__(self, *args, select="mixture", **kwargs):
        if select not in ("mixture", "suffix", "reserve"):
            raise ValueError(f"seleccion desconocida: {select!r}")
        super().__init__(*args, select="gain", **kwargs)
        self.select = select

    def _row_weight(self, length, row):
        support = sum(row)
        weight = (length + 1) * min(1.0, support / 16.0)
        if any(t != 1.0 for t in self.length_trust):
            weight *= self.length_trust[length]
        return weight

    def _mixture_without(self, length, ctx):
        """(peso total, mezcla) de predict en ctx sin la fila dada."""
        for rule_length in range(length, 0, -1):
            suffix = ctx[-rule_length:]
            if suffix in self.manual_rules and suffix in self.rules:
                return None, None
        dist = [0.0] * self.alphabet
        total_weight = 0.0
        trusted = any(t != 1.0 for t in self.length_trust)
        for rule_length in range(length, 0, -1):
            suffix = ctx[-rule_length:]
            if suffix in self.rules:
                conf = self.rule_confidence.get(suffix, 0.95)
                vote = conf * 20.0
                if trusted:
                    vote *= self.length_trust[rule_length]
                for sym in range(self.alphabet):
                    dist[sym] += vote * (
                        (1 - conf) / self.alphabet
                        + (conf if sym == self.rules[suffix] else 0))
                total_weight += vote
                break
        for other in range(length + 1):
            if other == length:
                continue
            suffix = ctx[-other:] if other else ()
            row = self.counts[other].get(suffix)
            if not row or sum(row) == 0:
                continue
            weight = self._row_weight(other, row)
            p = self._smoothed(row)
            for sym in range(self.alphabet):
                dist[sym] += weight * p[sym]
            total_weight += weight
        if total_weight == 0:
            return 0.0, [1.0 / self.alphabet] * self.alphabet
        return total_weight, [d / total_weight for d in dist]

    def _gain(self, length, ctx, row, cache=None):
        if self.select != "mixture":
            return super()._gain(length, ctx, row, cache)
        if length == 0:
            return super()._gain(length, ctx, row, cache)
        total_weight, q = self._mixture_without(length, ctx)
        if q is None:
            return 0.0
        p = self._smoothed(row)
        weight = self._row_weight(length, row)
        denom = total_weight + weight
        saved = sum(
            pi * math.log2(((total_weight * qi + weight * pi) / denom)
                           / qi)
            for pi, qi in zip(p, q))
        visits = self.visits[length].get(ctx, sum(row))
        return visits * max(0.0, saved)

    def _kept_rows(self):
        if self._kept_cache is not None:
            return list(self._kept_cache)
        rows = ScaledPruneSparseNanoStore._kept_rows(self)
        room = self.byte_budget - self._overhead()
        kept, rest = [], []
        for length, ctx, row in rows:
            if length == 0:
                kept.append((length, ctx, row))
                room -= self._row_cost(length, row)
            else:
                rest.append((length, ctx, row))
        cache = {}
        scored = []
        for length, ctx, row in rest:
            cost = self._row_cost(length, row)
            value = self._gain(length, ctx, row, cache)
            scored.append((-(value / cost), length, ctx, row, cost))
        scored.sort(key=lambda item: item[:3])
        if self.select == "reserve":
            reserve_room = room // 2
            chosen = set()
            for _rank, length, ctx, row, cost in scored:
                if length > 3 and cost <= reserve_room:
                    kept.append((length, ctx, row))
                    chosen.add((length, ctx))
                    reserve_room -= cost
                    room -= cost
            scored = [item for item in scored
                      if (item[1], item[2]) not in chosen]
        for _rank, length, ctx, row, cost in scored:
            if cost <= room:
                kept.append((length, ctx, row))
                room -= cost
        kept = sorted(kept)
        self._kept_cache = kept
        return list(kept)

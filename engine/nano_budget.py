"""Escalar por alfabeto con presupuesto: la fila que mas compra, primero.

Una frase: si no caben todas las filas elegibles, se guardan
las que mas herencia compran por byte hasta llenar la puerta.

La ronda 100 dejo medido que escalar el umbral de poda por
alfabeto cruza la herencia en escala (+0,056) pero con 9378
bytes frente a puerta 5000, y que escalar por longitud compra
menos herencia por byte. Este almacen, sobre el de umbral
escalado de la 100 con prune_scale="alphabet" y sin tocar las
clases 69-100, anade solo un presupuesto al serializar:

- elegibles: las filas de la 100-alfabeto (visitas >=
  ceil(16 x 10/alfabeto), o >= ceil(8 x 10/alfabeto) con
  precision >= 0,6; longitud 0 siempre);
- presupuesto byte_budget, por defecto 150 x alfabeto (la
  puerta de la 77, 1500 con alfabeto 10, escalada por
  alfabeto: 4800 con alfabeto 32, bajo la puerta 5000 de la
  escala). Cuenta el almacen entero: cabecera, reglas y
  confianza se reservan primero; la fila de longitud 0 se
  guarda siempre primero;
- valor de una fila: visitas x KL(p_fila || p_sufijo) en
  bits, estimado solo con lo aprendido, sin mirar el test.
  p suavizada como en predict; p_sufijo es la fila del
  contexto sin el simbolo mas viejo, o la de longitud 0, o
  uniforme. Es lo que la fila anuncia de mas sobre la mirada
  mas corta, por las veces que el mundo la ha mostrado. Se
  declara la aproximacion: la mezcla de predict reparte
  pesos entre longitudes y el sufijo puede no guardarse;
- coste: los bytes exactos de la fila en NANO10, escape
  denso incluido. Seleccion voraz por ganancia/byte,
  saltando la que no cabe. Si todo cabe, es la 100-alfabeto
  fila a fila.

Atribuciones: select="visits" ordena por visitas/byte con el
mismo presupuesto; select="dense_skip" es la otra via que
dejo la 100, sin presupuesto pero sin guardar filas densas de
longitud > 3. Aprender, reeducar, reglas, edicion y formato
NANO10 quedan tal cual. La seleccion se cachea y se invalida
al aprender o editar: velocidad, mismo resultado.

Medido en la ronda 101 (4400 pruebas, escala de la 98 y
puerta de la 77 repetidas): los bytes caben almacen a
almacen (escala media estructurada 4272, maximo 4800;
alfabeto 10 media 870, maximo 1500) y el orden por ganancia
compra mucho sobre visitas (estructurada en escala 2,987
frente a 3,152; markov2 2,194 frente a 2,830), pero la
herencia en escala queda en +0,117 frente a puerta +0,10
(vivo 2,870, alfabeto sin presupuesto +0,056 con 9378
bytes): el presupuesto compra casi toda la herencia de la
100-alfabeto con menos de la mitad de sitio, y no basta.
El presupuesto gasta sobre todo en filas de longitud 2
(markov2 guarda 223 de 295 elegibles y casi ninguna larga:
la ganancia KL contra el sufijo premia el salto de la
mirada corta a la pareja, no el contexto largo). densa_fuera
es cifra a cifra la 100-alfabeto: bajo umbral por alfabeto
casi no hay filas densas largas que tirar, las densas son
de longitud 2. En alfabeto 10 la puerta de la 77 pasa
entera (estructurada 1,045 frente a 1,024 sin presupuesto,
azar 3,381, edicion 100 % y 0 dano, vueltas 0,442/0,181),
aunque el tope por almacen cobra en rec_ruido (1,551
frente a 1,422). Veredicto parcial bajo la puerta
pre-declarada: cabe y casi hereda; falta herencia.
"""

from __future__ import annotations

import math

from engine.nano_scaled_prune import ScaledPruneSparseNanoStore


class BudgetedScaledPruneNanoStore(ScaledPruneSparseNanoStore):
    """Umbral por alfabeto y presupuesto de bytes al guardar."""

    def __init__(self, *args, byte_budget=None, select="gain",
                 prune_scale="alphabet", **kwargs):
        if select not in ("gain", "visits", "dense_skip"):
            raise ValueError(f"seleccion desconocida: {select!r}")
        if byte_budget is not None and byte_budget <= 0:
            raise ValueError(f"presupuesto no positivo: {byte_budget!r}")
        super().__init__(*args, prune_scale=prune_scale, **kwargs)
        self.select = select
        self.byte_budget = (150 * self.alphabet
                            if byte_budget is None else byte_budget)
        self._kept_cache = None

    # la seleccion solo depende de conteos, visitas y reglas:
    # se cachea y se invalida al aprender o editar (velocidad,
    # mismo resultado fila a fila)
    def observe(self, symbol):
        self._kept_cache = None
        super().observe(symbol)

    def _write_rules(self):
        self._kept_cache = None
        super()._write_rules()

    def edit_rule(self, context, symbol):
        self._kept_cache = None
        super().edit_rule(context, symbol)

    def delete_rule(self, context):
        self._kept_cache = None
        super().delete_rule(context)

    def _row_cost(self, length, row):
        quant = self._quantized(row)
        nnz = sum(1 for q in quant if q > 0)
        body = (self.alphabet
                if self.sparse_escape and 1 + 2 * nnz >= self.alphabet
                else 2 * nnz)
        return 1 + length + 2 + 1 + body

    def _is_dense(self, row):
        nnz = sum(1 for q in self._quantized(row) if q > 0)
        return self.sparse_escape and 1 + 2 * nnz >= self.alphabet

    def _overhead(self):
        # cabecera NANO10 + contador y filas de reglas + confianza
        return (14 + 4
                + sum(3 + len(ctx) for ctx in self.rules)
                + self.max_context)

    def _smoothed(self, row):
        support = sum(row)
        return [(c + 0.1) / (support + 0.1 * self.alphabet) for c in row]

    def _gain(self, length, ctx, row, cache=None):
        """Bits que la fila anuncia de mas, por visita, x visitas."""
        if length == 0:
            suffix = None
            key = None
        else:
            suffix = self.counts[length - 1].get(ctx[1:])
            key = (length - 1, ctx[1:])
            if not suffix or sum(suffix) == 0:
                suffix = self.counts[0].get(())
                key = (0, ())
        p = self._smoothed(row)
        if cache is not None and key in cache:
            q = cache[key]
        else:
            q = (self._smoothed(suffix) if suffix and sum(suffix)
                 else [1.0 / self.alphabet] * self.alphabet)
            if cache is not None:
                cache[key] = q
        kl = sum(pi * math.log2(pi / qi) for pi, qi in zip(p, q))
        visits = self.visits[length].get(ctx, sum(row))
        return visits * max(0.0, kl)

    def _kept_rows(self):
        if self._kept_cache is not None:
            return list(self._kept_cache)
        rows = super()._kept_rows()
        if self.select == "dense_skip":
            kept = [(length, ctx, row) for length, ctx, row in rows
                    if length <= 3 or not self._is_dense(row)]
            self._kept_cache = kept
            return list(kept)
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
            if self.select == "visits":
                value = self.visits[length].get(ctx, sum(row))
            else:
                value = self._gain(length, ctx, row, cache)
            scored.append((-(value / cost), length, ctx, row, cost))
        for _rank, length, ctx, row, cost in sorted(
                scored, key=lambda item: item[:3]):
            if cost <= room:
                kept.append((length, ctx, row))
                room -= cost
        kept = sorted(kept)
        self._kept_cache = kept
        return list(kept)

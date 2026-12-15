"""El umbral de poda escala con la longitud del contexto.

Una frase: a una fila larga no se le exige que el mundo la
repita como si fuera corta.

La ronda 99 cerro los bytes en ambas escalas guardando cada
fila dispersa, pero la herencia en escala siguio en +0,176
frente a puerta +0,10: la poda por visitas con umbrales de
alfabeto 10 y contexto 3 (visitas >= 16, o >= 8 con
precision >= 0,6) tira las filas largas, que en contexto 6
casi nunca se visitan 16 veces. Este almacen, sobre el
disperso de la 99 y sin tocar las clases 69-99, cambia solo
el umbral segun la longitud:

- longitud <= 3: umbrales de siempre. En alfabeto 10
  contexto 3 es la 99 fila a fila.
- por cada simbolo de contexto mas alla de 3, el umbral de
  visitas se parte por la mitad, con suelo 2 en ambas
  clausulas: longitud 4 pide 8 (4 con precision), 5 pide 4
  (2 con precision), 6 pide 2 (2 con precision). Una fila
  vista una sola vez no se guarda: su precision seria 1
  por construccion.

Partir por la mitad es la operacion de decaimiento de
siempre; el suelo 2 es la unica constante declarada.
Atribuciones: prune_scale="strong" parte en cuartos por
simbolo extra sin suelo util; prune_scale="alphabet"
escala los umbrales por 10/alfabeto en todas las
longitudes. Formato NANO10 de la 99 tal cual; aprender,
reeducar, reglas y edicion quedan tal cual.

Medido en la ronda 100 (4160 pruebas, escala de la 98 y
puerta de la 77 repetidas): la herencia en escala mejora de
+0,176 a +0,127 (estructurada 2,996 frente a 3,045 de la
99, markov2 2,201 frente a 2,385) pero no cruza la puerta
+0,10, y los bytes suben a 7334 frente a puerta 5000: las
filas largas rescatadas en suma3 y motivo12 son densas
(nnz ~31, escape denso) y caras. Fuerte llega a herencia
+0,085 pero con 64335 bytes; alfabeto a +0,056 con 9378.
En alfabeto 10 identico a la 99 cifra a cifra, puerta de
la 77 entera. Veredicto negativo bajo la puerta
pre-declarada: bajar el umbral por longitud compra
herencia a precio de sitio, y no basta en ninguna de las
dos clausulas.
"""

from __future__ import annotations

import math

from engine.nano_sparse import SparsePrunedNanoStore


class ScaledPruneSparseNanoStore(SparsePrunedNanoStore):
    """El disperso de la 99 con umbral de poda segun longitud."""

    def __init__(self, *args, prune_scale="halve", **kwargs):
        if prune_scale not in ("halve", "strong", "alphabet"):
            raise ValueError(f"escala de poda desconocida: {prune_scale!r}")
        super().__init__(*args, **kwargs)
        self.prune_scale = prune_scale

    def _thresholds(self, length):
        """(visitas, visitas con precision) exigidas a esa longitud."""
        if self.prune_scale == "alphabet":
            factor = 10 / self.alphabet
            return (max(1, math.ceil(self.prune_support * factor)),
                    max(1, math.ceil(8 * factor)))
        extra = max(0, length - 3)
        if self.prune_scale == "strong":
            return (max(1, self.prune_support >> (2 * extra)),
                    max(1, 8 >> (2 * extra)))
        return (max(2, self.prune_support >> extra) if extra
                else self.prune_support,
                max(2, 8 >> extra) if extra else 8)

    def _kept_rows(self):
        rows = []
        for length in range(self.max_context + 1):
            need, need_precise = self._thresholds(length)
            for ctx, row in sorted(self.counts[length].items()):
                support = sum(row)
                if support == 0:
                    continue
                visits = self.visits[length].get(ctx, support)
                precision = max(row) / support
                if (length == 0 or visits >= need
                        or (not self.prune_strict
                            and visits >= need_precise
                            and precision >= self.prune_precision)):
                    rows.append((length, ctx, row))
        return rows

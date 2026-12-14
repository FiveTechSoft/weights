"""Podar por visitas: el peso acelera, no compra sitio en el almacen.

Una frase: sobre fast_all de la ronda 76, una fila se guarda por
las veces que el mundo la ha mostrado, no por el soporte pesado
que le dimos al reeducarla.

La ronda 76 dejo medido que reeducar en todas las longitudes
funciona de sobra en la vuelta (otra ley 0,442, verdadera 0,181,
estructurada 1,015) pero el soporte inflado guarda filas que
antes se podaban y los bytes suben a 1657, sobre la puerta 1500.
Este almacen, sobre el que reeduca en todas las longitudes y sin
tocar las clases 69-76, anade una sola pieza:

- cada fila cuenta sus visitas de verdad (1 por simbolo observado
  en ese contexto, pese lo que pese el incremento de conteo);
- al serializar, la poda usa las visitas con los umbrales de
  siempre (visitas >= 16, o visitas >= 8 y precision >= 0,6;
  longitud 0 siempre), no el soporte pesado.

Lo demas es fast_all tal cual: confianza por longitud sin ancla,
decaimiento sostenido de conteos, reglas escritas con su umbral
sobre los conteos pesados y ediciones manuales absolutas. Las
visitas son estado vivo y no se serializan (como las rachas de la
73, declarado): al reconstruir desde bytes, visitas = soporte
guardado, que conserva las filas guardadas al re-serializar.
Serializacion NANO9, mismo formato que NANO8. Atribucion
prune_strict: podar solo por visitas >= 16, sin clausula de
precision.

Medido en la ronda 77 (4980 pruebas, protocolo 69-76): el
candidato pasa la puerta entera. Vuelta viva con otra ley 0,442
(puerta 0,561) y verdadera 0,181 (puerta 0,246), identicas a
fast_all porque la poda solo actua al serializar; azar 3,381 sin
inventar orden; bytes estructurada 1408 frente a 1657 de fast_all
y puerta 1500; edicion 100 % y 0 dano en 360 ediciones;
estructurada congelada 1,024 frente a 1,015 de fast_all y 1,040
sin ancla (coste estable dentro de puerta, con familias ruidosas
algo peores al podar filas que el peso habia guardado). La
atribucion prune_strict baja a 944 bytes pero estructurada sube
a 1,197: la clausula de precision si compra. Veredicto positivo
bajo la puerta pre-declarada.
"""

from __future__ import annotations

import struct
from collections import defaultdict

from engine.nano_relearn import RelearnNanoStore

MAGIC = b"NANO9"


class PrunedRelearnNanoStore(RelearnNanoStore):
    """fast_all que poda por visitas, no por soporte pesado."""

    def __init__(self, *args, prune_strict=False, **kwargs):
        kwargs.setdefault("fast_lengths", (1, 2, 3))
        super().__init__(*args, **kwargs)
        self.prune_strict = prune_strict
        # visits[length][context tuple] -> veces mostrada de verdad
        self.visits = [defaultdict(int)
                       for _ in range(self.max_context + 1)]

    def observe(self, symbol):
        self._update_trust(symbol)
        self._contradicted(symbol)
        for length in range(self.max_context + 1):
            if len(self.history) >= length:
                ctx = tuple(self.history[-length:]) if length else ()
                step = self._increment(length)
                self.counts[length][ctx][symbol] += step
                self.fast_extra += step - 1
                self.visits[length][ctx] += 1
        self._update_rules(symbol)
        self.history.append(symbol)
        if len(self.history) > 64:
            self.history = self.history[-64:]

    def _kept_rows(self):
        rows = []
        for length in range(self.max_context + 1):
            for ctx, row in sorted(self.counts[length].items()):
                support = sum(row)
                if support == 0:
                    continue
                # visitas de verdad; tras reconstruir desde bytes
                # no hay visitas vivas y manda el soporte guardado
                visits = self.visits[length].get(ctx, support)
                precision = max(row) / support
                if (length == 0 or visits >= self.prune_support
                        or (not self.prune_strict and visits >= 8
                            and precision >= self.prune_precision)):
                    rows.append((length, ctx, row))
        return rows

    # -- serializar: NANO9, mismo formato que NANO8 --------------------
    def to_bytes(self):
        rows = self._kept_rows()
        out = [MAGIC, struct.pack(">BBBB", self.alphabet,
                                  self.max_context, 0, 0),
               struct.pack(">I", len(rows))]
        for length, ctx, row in rows:
            out.append(struct.pack(">B", length))
            out.append(bytes(ctx))
            peak = max(row) or 1
            out.append(struct.pack(">H", min(65535, sum(row))))
            out.append(bytes(min(127, round(127 * c / peak)) for c in row))
        out.append(struct.pack(">I", len(self.rules)))
        for ctx, symbol in sorted(self.rules.items()):
            out.append(struct.pack(">B", len(ctx)))
            out.append(bytes(ctx))
            out.append(struct.pack(">B", symbol))
            out.append(struct.pack(
                ">B", round(100 * self.rule_confidence.get(ctx, 0.95))))
        out.append(bytes(round(100 * t)
                         for t in self.length_trust[1:]))
        return b"".join(out)

    @classmethod
    def from_bytes(cls, data, **kwargs):
        assert data[:5] == MAGIC, "no es un almacen nano que poda"
        alphabet, max_context = data[5], data[6]
        store = cls(alphabet=alphabet, max_context=max_context, **kwargs)
        pos = 9
        (n_rows,) = struct.unpack_from(">I", data, pos)
        pos += 4
        for _ in range(n_rows):
            length = data[pos]
            pos += 1
            ctx = tuple(data[pos:pos + length])
            pos += length
            (support,) = struct.unpack_from(">H", data, pos)
            pos += 2
            quant = data[pos:pos + alphabet]
            pos += alphabet
            total_q = sum(quant) or 1
            store.counts[length][ctx] = [
                round(support * q / total_q) for q in quant]
            store.visits[length][ctx] = support
        (n_rules,) = struct.unpack_from(">I", data, pos)
        pos += 4
        for _ in range(n_rules):
            length = data[pos]
            pos += 1
            ctx = tuple(data[pos:pos + length])
            pos += length
            store.rules[ctx] = data[pos]
            pos += 1
            store.rule_confidence[ctx] = data[pos] / 100.0
            pos += 1
        for length in range(1, max_context + 1):
            store.length_trust[length] = max(
                store.trust_floor, data[pos] / 100.0)
            pos += 1
        return store

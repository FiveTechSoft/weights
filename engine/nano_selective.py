"""Olvido selectivo: solo decae lo que el mundo desmiente.

Una frase: la fila segura que el mundo contradice se parte por la
mitad, la regla desmentida pierde la mitad de su confianza, y lo no
contradicho se conserva entero.

La ronda 71 mostro el intercambio de olvidar en bloque: el reinicio
por sorpresa cura la confianza erronea cuando la familia vuelve con
otra ley (0,559 bits) pero borra tambien lo que el mundo nuevo no
contradijo y cuesta la vuelta verdadera (0,522 frente a 0,146), y el
techo por fila afila filas espurias en el azar (3,482). Este almacen
ataca lo mismo sin bloque, sobre el nano de la ronda 69 y sin tocar
sus clases:

- fila desmentida: soporte >= 20 y precision >= 0,8 (los umbrales con
  que la 69 escribe una regla) y llega otro simbolo: la fila se parte
  por la mitad. La distribucion se conserva, la confianza baja; si la
  precision cae bajo 0,8 ya no hay ley segura que desmentir y el
  decaimiento se detiene solo.
- regla desmentida: su confianza se parte por la mitad, sin borrar la
  fila; vota cada vez menos hasta que la evidencia la borra o el
  mundo la vuelve a confirmar. Las ediciones manuales no decaen.

En el azar ninguna fila llega a precision 0,8 con soporte 20: nada
decae y nada se afila. Serializacion NANO4 como la NANO3 de la 71
(soporte uint16). Sin contradiccion confidente, predice como la 69.
"""

from __future__ import annotations

import math
import struct

from engine.nano_store import NanoStore

MAGIC = b"NANO4"


class SelectiveNanoStore(NanoStore):
    """NanoStore que olvida solo lo desmentido, fila a fila."""

    def __init__(self, alphabet=10, max_context=3, decay_rows=True,
                 decay_confidence=True, **kwargs):
        super().__init__(alphabet=alphabet, max_context=max_context,
                         **kwargs)
        self.decay_rows = decay_rows
        self.decay_confidence = decay_confidence
        self.decays = 0  # filas/reglas desmentidas que decayeron

    # -- olvidar solo lo desmentido -----------------------------------
    def _contradicted(self, symbol):
        for length in range(1, self.max_context + 1):
            if len(self.history) < length:
                continue
            ctx = tuple(self.history[-length:])
            if self.decay_rows:
                row = self.counts[length].get(ctx)
                if row:
                    support = sum(row)
                    best = max(range(self.alphabet), key=lambda s: row[s])
                    if (support >= self.rule_support
                            and row[best] / support >= self.rule_precision
                            and best != symbol):
                        self.counts[length][ctx] = [c // 2 for c in row]
                        self.decays += 1
            if (self.decay_confidence and ctx in self.rules
                    and ctx not in self.manual_rules
                    and self.rules[ctx] != symbol):
                self.rule_confidence[ctx] = (
                    self.rule_confidence.get(ctx, 0.95) / 2)
                self.decays += 1

    def observe(self, symbol):
        self._contradicted(symbol)
        super().observe(symbol)

    def live_surprise_bits(self, stream):
        """Vivir un flujo: predice cada simbolo y luego lo observa."""
        total = 0.0
        for symbol in stream:
            dist = self.predict(self.history[-self.max_context:])
            total += -math.log2(max(dist[symbol], 1e-12))
            self.observe(symbol)
        self._write_rules()
        return total / max(1, len(stream))

    # -- serializar compacto: soporte uint16, como la 71 --------------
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
        return b"".join(out)

    @classmethod
    def from_bytes(cls, data):
        assert data[:5] == MAGIC, "no es un almacen nano selectivo"
        alphabet, max_context = data[5], data[6]
        store = cls(alphabet=alphabet, max_context=max_context)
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
        return store

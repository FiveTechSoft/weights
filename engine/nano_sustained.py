"""Decaer lo mezclado cuando la sorpresa se sostiene en el contexto.

Una frase: lo seguro desmentido decae como en la ronda 72, y lo
mezclado tambien, pero solo cuando la contradiccion se sostiene.

La ronda 72 mostro el limite del olvido selectivo: cura el azar y casi
conserva la vuelta verdadera, pero adapta despacio cuando la familia
vuelve con otra ley (0,665 bits frente a puerta 0,561), porque la
confianza erronea de dos epocas mezcladas ya no es segura (precision
< 0,8) y por eso no decae, justo donde duele. Este almacen, sobre el
selectivo y sin tocar las clases 69-72, anade una sola pieza:

- fila mezclada: soporte >= 20 y precision en [0,5, 0,8), hay un
  simbolo que manda pero ya no es ley. Si el simbolo que llega lo
  contradice en visitas seguidas a ese contexto (racha >= 2), el
  conteo del simbolo anunciado se parte por la mitad en cada
  contradiccion. Solo ese conteo: los demas simbolos de la fila, la
  otra epoca, se conservan enteros para que volver no cueste lo que
  costo decaer filas enteras en la 72 (vuelta verdadera 0,249 frente
  a 0,157 decaer solo confianza). Una confirmacion reinicia la racha:
  sorpresa aislada es ruido, sorpresa sostenida es cambio de mundo.
- precision < 0,5: no hay simbolo que mande y nada decae. En el azar
  ninguna fila con soporte >= 20 llega a 0,5: nada decae ni se afila.

Lo demas es la 72: fila segura desmentida se parte por la mitad, regla
desmentida pierde la mitad de su confianza, ediciones manuales no
decaen. Serializacion NANO5, mismo formato que NANO4 (soporte
uint16); las rachas son estado vivo y no se serializan. Sin
contradiccion sostenida, predice como la 72.
"""

from __future__ import annotations

import struct

from engine.nano_selective import SelectiveNanoStore

MAGIC = b"NANO5"


class SustainedNanoStore(SelectiveNanoStore):
    """Selectivo que tambien decae lo mezclado si la sorpresa sostiene."""

    def __init__(self, *args, streak=2, mixed_floor=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.streak = streak          # contradicciones seguidas que arman
        self.mixed_floor = mixed_floor  # precision minima de lo mezclado
        self._streaks = {}            # contexto -> contradicciones seguidas
        self.mixed_decays = 0         # conteos anunciados partidos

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
                    precision = row[best] / support if support else 0.0
                    if support >= self.rule_support and best == symbol:
                        self._streaks.pop(ctx, None)  # confirmado: ruido
                    elif (support >= self.rule_support
                            and precision >= self.rule_precision):
                        # fila segura desmentida: como la 72
                        self.counts[length][ctx] = [c // 2 for c in row]
                        self.decays += 1
                        self._streaks.pop(ctx, None)
                    elif (support >= self.rule_support
                            and precision >= self.mixed_floor):
                        # fila mezclada: solo si la sorpresa se sostiene
                        seen = self._streaks.get(ctx, 0) + 1
                        self._streaks[ctx] = seen
                        if seen >= self.streak:
                            row[best] //= 2
                            self.decays += 1
                            self.mixed_decays += 1
            if (self.decay_confidence and ctx in self.rules
                    and ctx not in self.manual_rules
                    and self.rules[ctx] != symbol):
                self.rule_confidence[ctx] = (
                    self.rule_confidence.get(ctx, 0.95) / 2)
                self.decays += 1

    # -- serializar: NANO5, mismo formato que NANO4 --------------------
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
        assert data[:5] == MAGIC, "no es un almacen nano sostenido"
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

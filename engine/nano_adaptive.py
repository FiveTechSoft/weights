"""Decaer mas fuerte con la racha, o que decaiga el voto de la fila.

Una frase: si la contradiccion se sostiene, o el conteo anunciado
cae cada vez mas fuerte, o la fila vota cada vez menos sin perder
sus conteos.

La ronda 73 mostro que decaer lo mezclado sostenido mueve ambas
vueltas bien (otra ley 0,629, verdadera 0,220) pero adaptar sigue
lento frente a la puerta 0,561: el conteo anunciado partido por dos
sigue votando varias visitas y la mezcla de longitudes reparte la
confianza erronea. Este almacen, sobre el sostenido y sin tocar las
clases 69-73, prueba las dos vias sugeridas como interruptores:

- strong: en fila mezclada con racha >= 2, el conteo anunciado se
  divide por 2^(racha-1) en vez de por 2. Solo ese conteo.
- row_confidence: cada fila vota con una confianza (1 al nacer) que
  se parte por la mitad en cada contradiccion sostenida de fila
  mezclada, sin tocar conteos; una confirmacion la duplica hasta 1.
  Lo que el mundo vuelve a confirmar recupera su voto, y los conteos
  intactos hacen la vuelta verdadera recuperable. Se serializa con
  1 byte por fila guardada, contado en bytes.

Lo demas es la 73: fila segura desmentida se parte por la mitad,
regla desmentida pierde mitad de confianza, ediciones manuales no
decaen ni pierden voto, precision < 0,5 nada decae. Serializacion
NANO6 como NANO5 mas bandera y, si aplica, confianza por fila.
"""

from __future__ import annotations

import struct

from engine.nano_sustained import SustainedNanoStore

MAGIC = b"NANO6"


class AdaptiveNanoStore(SustainedNanoStore):
    """Sostenido con decaimiento fuerte y/o confianza de fila."""

    def __init__(self, *args, strong=False, row_confidence=False,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.strong = strong
        self.row_confidence = row_confidence
        self._row_conf = {}   # contexto -> confianza de voto (0, 1]
        self.conf_decays = 0  # filas que perdieron voto

    def row_conf(self, ctx):
        return self._row_conf.get(ctx, 1.0)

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
                        if self.row_confidence and ctx in self._row_conf:
                            conf = min(1.0, self._row_conf[ctx] * 2)
                            if conf >= 1.0:
                                del self._row_conf[ctx]
                            else:
                                self._row_conf[ctx] = conf
                    elif (support >= self.rule_support
                            and precision >= self.rule_precision):
                        self.counts[length][ctx] = [c // 2 for c in row]
                        self.decays += 1
                        self._streaks.pop(ctx, None)
                    elif (support >= self.rule_support
                            and precision >= self.mixed_floor):
                        seen = self._streaks.get(ctx, 0) + 1
                        self._streaks[ctx] = seen
                        if seen >= self.streak:
                            if self.strong:
                                row[best] //= 2 ** (seen - 1)
                            elif not self.row_confidence:
                                row[best] //= 2  # como la 73
                            if self.row_confidence:
                                self._row_conf[ctx] = (
                                    self.row_conf(ctx) / 2)
                                self.conf_decays += 1
                            self.decays += 1
                            self.mixed_decays += 1
            if (self.decay_confidence and ctx in self.rules
                    and ctx not in self.manual_rules
                    and self.rules[ctx] != symbol):
                self.rule_confidence[ctx] = (
                    self.rule_confidence.get(ctx, 0.95) / 2)
                self.decays += 1

    def predict(self, context):
        if not self.row_confidence or not self._row_conf:
            return super().predict(context)
        context = tuple(context)
        for length in range(min(self.max_context, len(context)), 0, -1):
            ctx = context[-length:]
            if ctx in self.manual_rules and ctx in self.rules:
                dist = [0.05 / self.alphabet] * self.alphabet
                dist[self.rules[ctx]] += 0.95
                return dist
        dist = [0.0] * self.alphabet
        total_weight = 0.0
        for length in range(min(self.max_context, len(context)), 0, -1):
            ctx = context[-length:]
            if ctx in self.rules:
                conf = self.rule_confidence.get(ctx, 0.95)
                vote = conf * 20.0
                for sym in range(self.alphabet):
                    dist[sym] += vote * ((1 - conf) / self.alphabet
                                           + (conf if sym == self.rules[ctx]
                                              else 0))
                total_weight += vote
                break
        for length in range(self.max_context + 1):
            if len(context) < length:
                continue
            ctx = context[-length:] if length else ()
            row = self.counts[length].get(ctx)
            if not row:
                continue
            support = sum(row)
            if support == 0:
                continue
            weight = (length + 1) * min(1.0, support / 16.0)
            weight *= self.row_conf(ctx)
            for s in range(self.alphabet):
                dist[s] += weight * (row[s] + 0.1) / (
                    support + 0.1 * self.alphabet)
            total_weight += weight
        if total_weight == 0:
            return [1.0 / self.alphabet] * self.alphabet
        return [d / total_weight for d in dist]

    # -- serializar: NANO6, confianza de fila contada ------------------
    def to_bytes(self):
        rows = self._kept_rows()
        flag = 1 if self.row_confidence else 0
        out = [MAGIC, struct.pack(">BBBB", self.alphabet,
                                  self.max_context, flag, 0),
               struct.pack(">I", len(rows))]
        for length, ctx, row in rows:
            out.append(struct.pack(">B", length))
            out.append(bytes(ctx))
            peak = max(row) or 1
            out.append(struct.pack(">H", min(65535, sum(row))))
            out.append(bytes(min(127, round(127 * c / peak)) for c in row))
            if flag:
                out.append(struct.pack(
                    ">B", round(100 * self.row_conf(ctx))))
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
        assert data[:5] == MAGIC, "no es un almacen nano adaptativo"
        alphabet, max_context, flag = data[5], data[6], data[7]
        store = cls(alphabet=alphabet, max_context=max_context,
                    row_confidence=bool(flag))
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
            if flag:
                conf = data[pos] / 100.0
                pos += 1
                if conf < 1.0:
                    store._row_conf[ctx] = conf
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

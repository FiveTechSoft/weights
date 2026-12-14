"""Confianza por longitud: la mirada larga desmentida deja de repartir.

Una frase: cada longitud larga vota segun lo bien que ha anunciado
ultimamente, y la mirada corta es el ancla que nunca pierde el voto.

La ronda 74 mostro que decaer mas fuerte no era el cuello y que bajar
el voto de una fila no sustituye decaer conteos viviendo la vuelta:
las visitas a cada contexto largo son pocas y la mezcla de longitudes
reparte la confianza erronea entre miradas cortas y largas. Pero la
longitud entera recibe una visita por simbolo. Este almacen, sobre el
sostenido y sin tocar las clases 69-74, anade confianza por longitud:

- longitudes 2 y 3 tienen confianza (1 al nacer, suelo 1/16). Antes
  de observar cada simbolo, si la fila de esa longitud tiene soporte
  >= 20 y precision >= 0,5: si anuncia el simbolo que llega, la
  confianza se duplica hasta 1; si lo contradice, se parte por la
  mitad. El peso de conteos y el voto de regla de esa longitud se
  multiplican por ella. Sorpresa sostenida en la mirada larga la
  calla en pocos simbolos, no en visitas a cada contexto.
- longitudes 0 y 1 son el ancla: siempre valen 1. Cuando el mundo
  cambia, la mirada corta, que se visita siempre y se corrige
  pronto, sostiene la prediccion mientras la larga se reeduca.
- precision < 0,5: nada cambia. En el azar las filas largas casi
  nunca llegan a soporte 20 con precision 0,5: nada se afila.

Medido en la ronda 75, el ancla resulto ser el error: la mirada
corta tambien es de la epoca vieja y, protegida, vota mal con fuerza
mientras las largas callan (vuelta con otra ley 0,725 frente a 0,629
del sostenido). Sin ancla (anchor=False) todas las longitudes pierden
voto, la mezcla se reequilibra y la vuelta baja a 0,588, aun sin
pasar la puerta 0,561. El reinicio selectivo por contexto da 0,601.

Lo demas es la 73, decaimiento sostenido de conteos incluido: bajar
el voto no sustituye decaer, se suma. Ediciones manuales mandan
absolutas. Serializacion NANO7 como NANO5 mas 2 bytes de confianza
por longitud, contados. Interruptores de atribucion: anchor=False
tambien castiga la longitud 1; context_reset reinicia la fila
mezclada sostenida en vez de partir el conteo anunciado.
"""

from __future__ import annotations

import struct

from engine.nano_sustained import SustainedNanoStore

MAGIC = b"NANO7"


class LengthTrustNanoStore(SustainedNanoStore):
    """Sostenido con confianza por longitud y ancla corta."""

    def __init__(self, *args, anchor=True, context_reset=False,
                 trust_floor=1 / 16, **kwargs):
        super().__init__(*args, **kwargs)
        self.anchor = anchor
        self.context_reset = context_reset
        self.trust_floor = trust_floor
        # confianza por longitud; 0 y 1 ancla si anchor
        self.length_trust = [1.0] * (self.max_context + 1)
        self.trust_drops = 0   # veces que una longitud perdio voto
        self.resets = 0        # filas reiniciadas (context_reset)

    def _trusted_lengths(self):
        first = 2 if self.anchor else 1
        return range(first, self.max_context + 1)

    def _update_trust(self, symbol):
        for length in self._trusted_lengths():
            if len(self.history) < length:
                continue
            ctx = tuple(self.history[-length:])
            row = self.counts[length].get(ctx)
            if not row:
                continue
            support = sum(row)
            if support < self.rule_support:
                continue
            best = max(range(self.alphabet), key=lambda s: row[s])
            if row[best] / support < self.mixed_floor:
                continue
            if best == symbol:
                self.length_trust[length] = min(
                    1.0, self.length_trust[length] * 2)
            else:
                self.length_trust[length] = max(
                    self.trust_floor, self.length_trust[length] / 2)
                self.trust_drops += 1

    def _contradicted(self, symbol):
        if not self.context_reset:
            super()._contradicted(symbol)
            return
        # como la 73, pero la fila mezclada sostenida se reinicia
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
                        self._streaks.pop(ctx, None)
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
                            self.counts[length][ctx] = [0] * self.alphabet
                            if ctx not in self.manual_rules:
                                self.rules.pop(ctx, None)
                                self.rule_confidence.pop(ctx, None)
                            self.decays += 1
                            self.mixed_decays += 1
                            self.resets += 1
            if (self.decay_confidence and ctx in self.rules
                    and ctx not in self.manual_rules
                    and self.rules[ctx] != symbol):
                self.rule_confidence[ctx] = (
                    self.rule_confidence.get(ctx, 0.95) / 2)
                self.decays += 1

    def observe(self, symbol):
        if not self.context_reset:
            self._update_trust(symbol)
        super().observe(symbol)

    def predict(self, context):
        if self.context_reset or all(
                t == 1.0 for t in self.length_trust):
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
                vote = conf * 20.0 * self.length_trust[length]
                for sym in range(self.alphabet):
                    dist[sym] += vote * (
                        (1 - conf) / self.alphabet
                        + (conf if sym == self.rules[ctx] else 0))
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
            weight *= self.length_trust[length]
            for s in range(self.alphabet):
                dist[s] += weight * (row[s] + 0.1) / (
                    support + 0.1 * self.alphabet)
            total_weight += weight
        if total_weight == 0:
            return [1.0 / self.alphabet] * self.alphabet
        return [d / total_weight for d in dist]

    # -- serializar: NANO7, confianza por longitud contada ------------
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
        assert data[:5] == MAGIC, "no es un almacen nano por longitud"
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

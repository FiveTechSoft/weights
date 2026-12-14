"""Olvido que cura: decaimiento de conteos y reinicio por sorpresa.

Una frase: la huella vieja decae, y si la sorpresa se sostiene, el
mundo cambio y toca empezar de nuevo.

La ronda 70 mostro que el cuello de botella no era olvidar la epoca
anterior (la vuelta verdadera ya se recordaba), era la confianza
erronea cuando la familia vuelve con otra ley y los conteos de dos
epocas votando a la vez. Este almacen ataca eso con dos mecanismos
simples sobre el nano de la ronda 69, sin tocar sus clases:

- decaimiento por fila con techo: cuando una fila supera `decay_cap`
  de soporte se parte por la mitad. Confianza acotada por contexto:
  dos epocas ya no votan con fuerza ilimitada y las filas se conservan.
- reinicio por sorpresa: predice cada simbolo antes de observarlo;
  si la sorpresa media de los ultimos `reset_window` supera
  `reset_bits`, borra conteos y reglas aprendidas y reaprende.
  Solo se arma tras `reset_maturity` simbolos desde el inicio o el
  ultimo reinicio: sorpresa sin haber aprendido es ignorancia, no
  cambio de mundo. Las ediciones manuales se conservan.

Serializacion NANO3: como la de la ronda 69 pero soporte uint16.
"""

from __future__ import annotations

import math
import struct
from collections import defaultdict, deque

from engine.nano_store import NanoStore

MAGIC = b"NANO3"


class ForgettingNanoStore(NanoStore):
    """NanoStore que olvida: decae la huella y reinicia si el mundo cambia."""

    def __init__(self, alphabet=10, max_context=3, decay_cap=32,
                 reset_window=24, reset_bits=4.0,
                 reset_maturity=200, **kwargs):
        super().__init__(alphabet=alphabet, max_context=max_context,
                         **kwargs)
        self.decay_cap = decay_cap          # 0 = sin decaimiento
        self.reset_window = reset_window    # 0 = sin reinicio
        self.reset_bits = reset_bits
        self.reset_maturity = reset_maturity
        self._since_reset = 0
        self._surprises = deque(maxlen=reset_window) if reset_window else None
        self.resets = 0

    # -- olvidar ------------------------------------------------------
    def _decay_touched(self, contexts):
        for length, ctx in contexts:
            row = self.counts[length].get(ctx)
            if row and sum(row) > self.decay_cap:
                self.counts[length][ctx] = [c // 2 for c in row]

    def _reset(self):
        manual = {ctx: self.rules[ctx] for ctx in self.manual_rules
                  if ctx in self.rules}
        manual_conf = {ctx: self.rule_confidence.get(ctx, 0.95)
                       for ctx in manual}
        self.counts = [defaultdict(lambda: [0] * self.alphabet)
                       for _ in range(self.max_context + 1)]
        self.rules = dict(manual)
        self.rule_confidence = dict(manual_conf)
        self._rule_evidence = {ctx: [0, 0] for ctx in manual}
        self._surprises.clear()
        self._since_reset = 0
        self.resets += 1

    # -- aprender observando la propia sorpresa -----------------------
    def observe(self, symbol):
        if self._surprises is not None and self.history:
            dist = self.predict(self.history[-self.max_context:])
            self._surprises.append(
                -math.log2(max(dist[symbol], 1e-12)))
            if (self._since_reset >= self.reset_maturity
                    and len(self._surprises) == self.reset_window
                    and sum(self._surprises) / self.reset_window
                    > self.reset_bits):
                self._reset()
        contexts = [(length, tuple(self.history[-length:])
                     if length else ())
                    for length in range(self.max_context + 1)
                    if len(self.history) >= length]
        super().observe(symbol)
        self._since_reset += 1
        if self.decay_cap:
            self._decay_touched(contexts)

    def live_surprise_bits(self, stream):
        """Vivir un flujo: predice cada simbolo y luego lo observa.

        Es la vuelta viva: el olvido puede actuar mientras vuelve.
        Al final reescribe reglas desde la huella ya adaptada.
        """
        total = 0.0
        for symbol in stream:
            dist = self.predict(self.history[-self.max_context:])
            total += -math.log2(max(dist[symbol], 1e-12))
            self.observe(symbol)
        self._write_rules()
        return total / max(1, len(stream))

    # -- serializar compacto: soporte uint16 --------------------------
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
        assert data[:5] == MAGIC, "no es un almacen nano con olvido"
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

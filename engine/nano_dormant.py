"""El almacen dormido: no borrar lo desmentido, aparcarlo (ronda 70).

Una frase: cuando el mundo desmiente una regla, no se borra; duerme con
su firma de contexto, y si el mundo vuelve, vota otra vez.

Es la variante dormida de la biologia (persisters) probada en el almacen
de la ronda 69, no en la poblacion. El cuello de botella medido en la 69
no era aprender ni guardar: era volver. La regla desmentida decaia y se
borraba, y al volver al mundo anterior habia que reaprenderla.

- aparcar: mismo criterio de desmentido que la 69 (precision < 0.5 con
  evidencia nueva >= 10), pero la regla pasa a dormant_rules con su
  confianza medida, en vez de desaparecer.
- firma: la dormida solo vota si su contexto tiene longitud >= 2 y casa
  exactamente con el sufijo reciente. Un contexto de longitud 1 casa
  siempre y no es firma de epoca; un par que vuelve, si.
- voto: distribucion con su confianza, mezclada al 50 % con la
  prediccion activa. Sin dormidas, predice identico a la 69.
- bytes: la seccion dormida se serializa y cuenta en size_bytes, igual
  que todo lo demas. Dormir no es gratis; si paga bytes sin salvar la
  vuelta, la analogia se retira (puerta declarada en round70/PLAN.md).
"""

from __future__ import annotations

import struct

from engine.nano_store import NanoStore

MAGIC = b"NANO2"


class DormantNanoStore(NanoStore):
    """NanoStore con almacen dormido para las reglas desmentidas."""

    def __init__(self, *args, dormant_weight=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.dormant_weight = dormant_weight
        self.dormant_rules = {}  # context tuple -> (symbol, confidence)

    # -- aparcar en vez de borrar -------------------------------------
    def _update_rules(self, symbol):
        for length in range(1, self.max_context + 1):
            if len(self.history) < length:
                continue
            ctx = tuple(self.history[-length:])
            if ctx in self.rules and ctx not in self.manual_rules:
                ev = self._rule_evidence.setdefault(ctx, [0, 0])
                ev[0 if self.rules[ctx] == symbol else 1] += 1
                total = ev[0] + ev[1]
                if total >= 10 and ev[0] / total < 0.5:
                    # no se borra: duerme con su firma y su confianza, y
                    # con ella sus extensiones de epoca (longitud mayor
                    # terminadas en este contexto), que si no seguirian
                    # votando como activas en el mundo nuevo
                    epoch = [c for c in list(self.rules)
                             if len(c) >= len(ctx)
                             and c[-len(ctx):] == ctx
                             and c not in self.manual_rules]
                    for c in epoch:
                        self.dormant_rules.setdefault(c, (
                            self.rules[c],
                            self.rule_confidence.get(c, 0.95),
                        ))
                        del self.rules[c]
                        self._rule_evidence.pop(c, None)

    def _write_rules(self):
        # lo dormido no se reescribe desde conteos viejos: si la evidencia
        # acumulada diria el mismo simbolo que duerme, la fila sigue
        # dormida y solo despierta votando por su firma o por edicion.
        # Si escribe otro simbolo, activa y dormida coexisten: dos epocas.
        for length in range(1, self.max_context + 1):
            for ctx, row in self.counts[length].items():
                support = sum(row)
                best = max(range(self.alphabet), key=lambda s: row[s])
                if (support >= self.rule_support
                        and row[best] / support >= self.rule_precision):
                    if self.dormant_rules.get(ctx, (None,))[0] == best:
                        continue
                    if self.rules.get(ctx) != best:
                        self.rules[ctx] = best
                        self._rule_evidence[ctx] = [0, 0]
                    self.rule_confidence[ctx] = min(
                        0.95, row[best] / support)

    # -- predecir: la dormida vota si su firma vuelve ------------------
    def predict(self, context):
        context = tuple(context)
        dist = super().predict(context)
        # la edicion manual manda absoluta: la dormida calla
        for length in range(min(self.max_context, len(context)), 0, -1):
            ctx = context[-length:]
            if ctx in self.manual_rules and ctx in self.rules:
                return dist
        for length in range(min(self.max_context, len(context)), 1, -1):
            ctx = context[-length:]
            if ctx in self.dormant_rules:
                symbol, conf = self.dormant_rules[ctx]
                if self.rules.get(ctx) == symbol:
                    break  # activa y dormida dicen lo mismo: nada que anadir
                w = self.dormant_weight
                return [
                    (1 - w) * dist[s]
                    + w * ((1 - conf) / self.alphabet
                           + (conf if s == symbol else 0))
                    for s in range(self.alphabet)
                ]
        return dist

    # -- serializar: conteos podados int8 + reglas + dormidas ---------
    def to_bytes(self):
        rows = self._kept_rows()
        out = [MAGIC, struct.pack(">BBBB", self.alphabet, self.max_context,
                                  0, 0), struct.pack(">I", len(rows))]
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
        out.append(struct.pack(">I", len(self.dormant_rules)))
        for ctx, (symbol, conf) in sorted(self.dormant_rules.items()):
            out.append(struct.pack(">B", len(ctx)))
            out.append(bytes(ctx))
            out.append(struct.pack(">B", symbol))
            out.append(struct.pack(">B", round(100 * conf)))
        return b"".join(out)

    @classmethod
    def from_bytes(cls, data):
        assert data[:5] == MAGIC, "no es un almacen nano dormido"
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
        (n_dormant,) = struct.unpack_from(">I", data, pos)
        pos += 4
        for _ in range(n_dormant):
            length = data[pos]
            pos += 1
            ctx = tuple(data[pos:pos + length])
            pos += length
            symbol = data[pos]
            pos += 1
            store.dormant_rules[ctx] = (symbol, data[pos] / 100.0)
            pos += 1
        return store

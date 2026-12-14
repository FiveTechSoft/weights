"""El primer nano LLM de la semilla: un almacen que se cuenta entero.

Una frase: guarda conteos podados en int8 de contextos hasta 3 atras,
mas una capa de reglas editables, y predice solo desde el almacen.

Lo aprendido jugando (mezcla de contextos) y lo medido almacenando
(91.352 pruebas) dijeron: conteos podados int8 conservan en ~712 bytes
por mundo y no inventan orden; la tabla de reglas es lo unico que se
edita sin romper. Este almacen junta las dos capas:

- conteos: filas dispersas contexto -> distribucion, podadas al
  serializar (soporte >= 16 o precision >= 0.6), cuantizadas a int8.
- reglas: fila contexto -> siguiente, escrita solo cuando la evidencia
  pasa el umbral (soporte >= 20, precision >= 0.8), borrada cuando el
  mundo la desmiente. Editar es anadir o cambiar una fila de regla:
  manda sobre ese contexto exacto y sobre ningun otro.

Sin gradiente, sin corpus, sin donante. Escribir es anotar; borrar es
decaer; leer es mezclar miradas cortas y largas creyendo mas a la larga
cuando tiene evidencia.
"""

from __future__ import annotations

import math
import struct
from collections import defaultdict

MAGIC = b"NANO1"


class NanoStore:
    """Almacen minimo: aprende de un flujo, se serializa, predice solo."""

    def __init__(self, alphabet=10, max_context=3, rule_support=20,
                 rule_precision=0.8, prune_support=16, prune_precision=0.6):
        self.alphabet = alphabet
        self.max_context = max_context
        self.rule_support = rule_support
        self.rule_precision = rule_precision
        self.prune_support = prune_support
        self.prune_precision = prune_precision
        # counts[length][context tuple] -> list of counts per symbol
        self.counts = [defaultdict(lambda: [0] * alphabet)
                       for _ in range(max_context + 1)]
        self.rules = {}          # context tuple -> symbol (capa editable)
        self._rule_evidence = {}  # context -> [aciertos, fallos] tras escribir
        self.rule_confidence = {}  # context -> precision medida al escribir
        self.manual_rules = set()  # ediciones manuales: mandan absolutas
        self.history = []

    # -- aprender -----------------------------------------------------
    def observe(self, symbol):
        """Un simbolo llega: la huella de cada contexto se refuerza."""
        for length in range(self.max_context + 1):
            if len(self.history) >= length:
                ctx = tuple(self.history[-length:]) if length else ()
                self.counts[length][ctx][symbol] += 1
        self._update_rules(symbol)
        self.history.append(symbol)
        if len(self.history) > 64:
            self.history = self.history[-64:]

    def learn(self, stream):
        for symbol in stream:
            self.observe(symbol)
        self._write_rules()
        return self

    def _update_rules(self, symbol):
        # la regla que el mundo desmiente decae y se borra
        for length in range(1, self.max_context + 1):
            if len(self.history) < length:
                continue
            ctx = tuple(self.history[-length:])
            if ctx in self.rules:
                ev = self._rule_evidence.setdefault(ctx, [0, 0])
                ev[0 if self.rules[ctx] == symbol else 1] += 1
                total = ev[0] + ev[1]
                if total >= 10 and ev[0] / total < 0.5:
                    del self.rules[ctx]
                    del self._rule_evidence[ctx]

    def _write_rules(self):
        for length in range(1, self.max_context + 1):
            for ctx, row in self.counts[length].items():
                support = sum(row)
                best = max(range(self.alphabet), key=lambda s: row[s])
                if (support >= self.rule_support
                        and row[best] / support >= self.rule_precision):
                    if self.rules.get(ctx) != best:
                        self.rules[ctx] = best
                        self._rule_evidence[ctx] = [0, 0]
                    self.rule_confidence[ctx] = min(0.95, row[best] / support)

    # -- editar -------------------------------------------------------
    def edit_rule(self, context, symbol):
        """Correccion manual: una fila manda sobre ese contexto exacto."""
        self.rules[tuple(context)] = symbol
        self._rule_evidence[tuple(context)] = [0, 0]
        self.manual_rules.add(tuple(context))
        self.rule_confidence[tuple(context)] = 0.95

    def delete_rule(self, context):
        self.rules.pop(tuple(context), None)
        self._rule_evidence.pop(tuple(context), None)

    # -- predecir solo desde el almacen -------------------------------
    def predict(self, context):
        """Distribucion del siguiente simbolo dado el contexto reciente."""
        context = tuple(context)
        # solo la edicion manual manda absoluta
        for length in range(min(self.max_context, len(context)), 0, -1):
            ctx = context[-length:]
            if ctx in self.manual_rules and ctx in self.rules:
                dist = [0.05 / self.alphabet] * self.alphabet
                dist[self.rules[ctx]] += 0.95
                return dist
        # mezcla de miradas: mas larga, mas peso si tiene evidencia
        dist = [0.0] * self.alphabet
        total_weight = 0.0
        # la regla aprendida vota fuerte, pero la huella reciente corrige
        for length in range(min(self.max_context, len(context)), 0, -1):
            ctx = context[-length:]
            if ctx in self.rules:
                conf = self.rule_confidence.get(ctx, 0.95)
                vote = conf * 20.0
                for sym in range(self.alphabet):
                    dist[sym] += vote * ((1 - conf) / self.alphabet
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
            for s in range(self.alphabet):
                dist[s] += weight * (row[s] + 0.1) / (support + 0.1 * self.alphabet)
            total_weight += weight
        if total_weight == 0:
            return [1.0 / self.alphabet] * self.alphabet
        return [d / total_weight for d in dist]

    def surprise_bits(self, stream, context=()):
        """Sorpresa media (bits/simbolo) leyendo solo desde el almacen."""
        hist = list(context)
        total = 0.0
        for symbol in stream:
            dist = self.predict(hist[-self.max_context:])
            total += -math.log2(max(dist[symbol], 1e-12))
            hist.append(symbol)
        return total / max(1, len(stream))

    # -- serializar: conteos podados int8 + reglas --------------------
    def _kept_rows(self):
        rows = []
        for length in range(self.max_context + 1):
            for ctx, row in sorted(self.counts[length].items()):
                support = sum(row)
                if support == 0:
                    continue
                precision = max(row) / support
                if (length == 0 or support >= self.prune_support
                        or (support >= 8 and precision >= self.prune_precision)):
                    rows.append((length, ctx, row))
        return rows

    def to_bytes(self):
        rows = self._kept_rows()
        out = [MAGIC, struct.pack(">BBBB", self.alphabet, self.max_context,
                                  0, 0), struct.pack(">I", len(rows))]
        for length, ctx, row in rows:
            out.append(struct.pack(">B", length))
            out.append(bytes(ctx))
            peak = max(row) or 1
            out.append(struct.pack(">I", sum(row)))
            out.append(bytes(min(127, round(127 * c / peak)) for c in row))
        out.append(struct.pack(">I", len(self.rules)))
        for ctx, symbol in sorted(self.rules.items()):
            out.append(struct.pack(">B", len(ctx)))
            out.append(bytes(ctx))
            out.append(struct.pack(">B", symbol))
            out.append(struct.pack(">B", round(100 * self.rule_confidence.get(ctx, 0.95))))
        return b"".join(out)

    @classmethod
    def from_bytes(cls, data):
        assert data[:5] == MAGIC, "no es un almacen nano"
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
            (support,) = struct.unpack_from(">I", data, pos)
            pos += 4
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

    def size_bytes(self):
        return len(self.to_bytes())


class RulesOnlyStore(NanoStore):
    """Comparacion: solo la capa de reglas, sin conteos."""

    def predict(self, context):
        context = tuple(context)
        for length in range(min(self.max_context, len(context)), 0, -1):
            ctx = context[-length:]
            if ctx in self.rules:
                conf = self.rule_confidence.get(ctx, 0.95)
                dist = [(1 - conf) / self.alphabet] * self.alphabet
                dist[self.rules[ctx]] += conf
                return dist
        row = self.counts[0].get((), [0] * self.alphabet)
        support = sum(row) or 1
        return [(c + 0.1) / (support + 0.1 * self.alphabet) for c in row]


class FullMemoryStore(NanoStore):
    """Comparacion: memoria completa, contextos 0-5, sin podar ni reglas."""

    def __init__(self, alphabet=10):
        super().__init__(alphabet=alphabet, max_context=5,
                         rule_support=10 ** 9)

    def to_bytes(self):  # no se serializa: es la referencia sin almacen
        raise NotImplementedError

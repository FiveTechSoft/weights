"""La mirada con hueco: un simbolo lejano, sin el contexto entero.

Una frase: para ver el eco no hace falta que se repita el
contexto contiguo entero; basta una fila por distancia.

La ronda 102 cerro guardar y heredar en ambas escalas, y
dejo el limite de la 98: eco5 (el siguiente es una
permutacion del simbolo de hace 5) y suma3 no se aprenden
ni con memoria completa contigua (eco5 5,118 bits, completa
5,139, azar 5,087), porque la fila contigua exige que se
repita el contexto entero de 5-6 simbolos y con 4000 datos
y alfabeto 32 eso casi nunca pasa. Este almacen, sobre el
de la 102 y sin tocar las clases 69-102, anade una mirada:

- filas con hueco: para cada distancia d = 2..max_context
  y cada simbolo s, conteos del siguiente simbolo dado solo
  el simbolo de hace d. Incremento 1 al observar, sin
  reeducacion ni decaimiento propios (declarado). Como
  mucho (max_context-1) x alfabeto filas. La distancia 1
  ya es la fila contigua de longitud 1.
- voto como regla: una fila con hueco solo vota si pasa el
  umbral de regla de siempre (soporte >= 20, precision
  >= 0,8), con voto confianza x 20 como una regla
  aprendida, confianza min(0,95, precision). Sin constantes
  nuevas. La edicion manual manda absoluta y la calla.
- guardar: solo se serializan las filas que pasan el
  umbral, en una seccion NANO11 tras el cuerpo NANO10 de
  la 102, dispersas o con escape denso como la 99, y su
  coste exacto se reserva en el presupuesto de la 101/102
  antes de elegir filas contiguas: el almacen entero sigue
  en 150 x alfabeto. Las que no pasaban el umbral no se
  heredan, como las reglas.

Atribuciones: skip="row" vota cada fila como fila de un
simbolo (peso 2 x min(1, soporte/16), distribucion
suavizada) sin umbral; serialize_skip=False deja la mirada
viva pero fuera de los bytes, para aislar lo heredado.
Suma3, que depende de tres simbolos a la vez, no se promete:
una mirada de un simbolo no la ve entera.

Medido en la ronda 103 (3680 pruebas, escala de la 98 y
puerta de la 77 repetidas): el eco se aprende y se hereda,
eco5 heredero 1,023 bits frente a 5,118 de base102
reproducida y 5,139 de memoria completa contigua, con las
32 filas guardadas todas a distancia 5 y ninguna otra en
suma3, markov2, roles ni azar; motivo12 baja de 0,875 a
0,591 con filas a todas las distancias. Votar como fila sin
umbral aprende menos (eco5 1,847) y sin guardar el heredero
vuelve a 5,118: lo ganado se hereda porque se guarda.
Escala: estructurada 2,892 frente a completa 2,918,
herencia +0,087, bytes 4445 media y 4800 maximo, azar
5,105, edicion 100 % y 0 dano, vueltas 5,077/5,038; suma3
queda en 5,107, como se declaro. En alfabeto 10 la
estructurada mejora a 0,996 (base102 1,024) con bytes 918,
pero la vuelta viva con otra ley se va a 0,660 frente a
0,442 de base102 y puerta completa +0,10 = 0,561: las filas
con hueco no decaen y la epoca vieja sigue votando como
regla al volver. Veredicto parcial bajo la puerta
pre-declarada: ve el simbolo lejano sin perder la escala,
y cobra en la vuelta de la 77. Siguiente: que la fila con
hueco decaiga o pierda voto cuando el mundo la desmiente,
como las reglas contiguas.
"""

from __future__ import annotations

import struct
from collections import defaultdict

from engine.nano_mixture_budget import MixtureBudgetedNanoStore

MAGIC = b"NANO11"
DENSE = 255


class SkipMixtureBudgetedNanoStore(MixtureBudgetedNanoStore):
    """La 102 mas filas de un simbolo a distancia, voto de regla."""

    def __init__(self, *args, skip="rule", serialize_skip=True, **kwargs):
        if skip not in ("rule", "row"):
            raise ValueError(f"mirada con hueco desconocida: {skip!r}")
        super().__init__(*args, **kwargs)
        self.skip = skip
        self.serialize_skip = serialize_skip
        # skip_counts[distancia][simbolo] -> conteos del siguiente
        self.skip_counts = {
            d: defaultdict(lambda: [0] * self.alphabet)
            for d in range(2, self.max_context + 1)}
        self.skip_visits = {
            d: defaultdict(int)
            for d in range(2, self.max_context + 1)}

    # -- aprender -----------------------------------------------------
    def observe(self, symbol):
        for lag in range(2, self.max_context + 1):
            if len(self.history) >= lag:
                seen = self.history[-lag]
                self.skip_counts[lag][seen][symbol] += 1
                self.skip_visits[lag][seen] += 1
        super().observe(symbol)

    def _skip_rule(self, row):
        """(simbolo, confianza) si la fila pasa el umbral de regla."""
        support = sum(row)
        if support < self.rule_support:
            return None
        best = max(range(self.alphabet), key=lambda s: row[s])
        precision = row[best] / support
        if precision < self.rule_precision:
            return None
        return best, min(0.95, precision)

    def _skip_rows(self):
        """Filas con hueco que se guardan: las que pasan el umbral."""
        rows = []
        for lag in range(2, self.max_context + 1):
            for symbol in sorted(self.skip_counts[lag]):
                row = self.skip_counts[lag][symbol]
                if self._skip_rule(row) is not None:
                    rows.append((lag, symbol, row))
        return rows

    # -- predecir: la mezcla de la 102 mas el voto con hueco ----------
    def _base_weight(self, context):
        """Peso total con que predict mezcla lo contiguo en context."""
        trusted = any(t != 1.0 for t in self.length_trust)
        total = 0.0
        for length in range(min(self.max_context, len(context)), 0, -1):
            ctx = context[-length:]
            if ctx in self.rules:
                vote = self.rule_confidence.get(ctx, 0.95) * 20.0
                if trusted:
                    vote *= self.length_trust[length]
                total += vote
                break
        for length in range(self.max_context + 1):
            if len(context) < length:
                continue
            ctx = context[-length:] if length else ()
            row = self.counts[length].get(ctx)
            if not row or sum(row) == 0:
                continue
            weight = (length + 1) * min(1.0, sum(row) / 16.0)
            if trusted:
                weight *= self.length_trust[length]
            total += weight
        return total

    def predict(self, context):
        context = tuple(context)
        for length in range(min(self.max_context, len(context)), 0, -1):
            ctx = context[-length:]
            if ctx in self.manual_rules and ctx in self.rules:
                return super().predict(context)
        dist = [0.0] * self.alphabet
        skip_weight = 0.0
        for lag in range(2, min(self.max_context, len(context)) + 1):
            row = self.skip_counts[lag].get(context[-lag])
            if not row or sum(row) == 0:
                continue
            if self.skip == "rule":
                rule = self._skip_rule(row)
                if rule is None:
                    continue
                best, conf = rule
                vote = conf * 20.0
                for sym in range(self.alphabet):
                    dist[sym] += vote * (
                        (1 - conf) / self.alphabet
                        + (conf if sym == best else 0))
                skip_weight += vote
            else:
                vote = 2.0 * min(1.0, sum(row) / 16.0)
                p = self._smoothed(row)
                for sym in range(self.alphabet):
                    dist[sym] += vote * p[sym]
                skip_weight += vote
        if skip_weight == 0:
            return super().predict(context)
        base = super().predict(context)
        base_weight = self._base_weight(context)
        total = base_weight + skip_weight
        return [(base_weight * base[s] + dist[s]) / total
                for s in range(self.alphabet)]

    # -- guardar: seccion NANO11 dentro del presupuesto ---------------
    def _skip_row_cost(self, row):
        quant = self._quantized(row)
        nnz = sum(1 for q in quant if q > 0)
        body = (self.alphabet
                if self.sparse_escape and 1 + 2 * nnz >= self.alphabet
                else 2 * nnz)
        return 1 + 1 + 2 + 1 + body

    def _skip_section_size(self):
        if not self.serialize_skip:
            return 0
        return 4 + sum(self._skip_row_cost(row)
                       for _lag, _sym, row in self._skip_rows()) + 4

    def _overhead(self):
        return super()._overhead() + self._skip_section_size()

    def to_bytes(self):
        base = super().to_bytes()
        if not self.serialize_skip:
            return base
        rows = self._skip_rows()
        out = [struct.pack(">I", len(rows))]
        for lag, symbol, row in rows:
            quant = self._quantized(row)
            pairs = [(s, q) for s, q in enumerate(quant) if q > 0]
            out.append(struct.pack(">BB", lag, symbol))
            out.append(struct.pack(">H", min(65535, sum(row))))
            if self.sparse_escape and 1 + 2 * len(pairs) >= self.alphabet:
                out.append(struct.pack(">B", DENSE))
                out.append(bytes(quant))
            else:
                out.append(struct.pack(">B", len(pairs)))
                for sym, q in pairs:
                    out.append(struct.pack(">BB", sym, q))
        section = b"".join(out)
        return MAGIC + base[6:] + section + struct.pack(">I", len(section))

    @classmethod
    def from_bytes(cls, data, **kwargs):
        assert data[:6] == MAGIC, "no es un almacen nano con hueco"
        (section_len,) = struct.unpack_from(">I", data, len(data) - 4)
        section = data[len(data) - 4 - section_len:len(data) - 4]
        base = b"NANO10" + data[6:len(data) - 4 - section_len]
        store = super().from_bytes(base, **kwargs)
        alphabet = store.alphabet
        (n_rows,) = struct.unpack_from(">I", section, 0)
        pos = 4
        for _ in range(n_rows):
            lag, symbol = section[pos], section[pos + 1]
            pos += 2
            (support,) = struct.unpack_from(">H", section, pos)
            pos += 2
            nnz = section[pos]
            pos += 1
            if nnz == DENSE:
                quant = list(section[pos:pos + alphabet])
                pos += alphabet
            else:
                quant = [0] * alphabet
                for _ in range(nnz):
                    quant[section[pos]] = section[pos + 1]
                    pos += 2
            total_q = sum(quant) or 1
            store.skip_counts[lag][symbol] = [
                round(support * q / total_q) for q in quant]
            store.skip_visits[lag][symbol] = support
        return store

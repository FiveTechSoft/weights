"""La mirada con hueco de dos simbolos.

Una frase: dos simbolos lejanos juntos, con la misma
disciplina de regla que un simbolo lejano solo.

La ronda 104 cerro positiva (la fila con hueco pierde voto
al ser desmentida, vuelta de la 77 en 0,456, eco5 heredero
1,023) y dejo la ley que depende de tres simbolos a la vez:
suma3, recurrencia de orden 3 mod 32 con ruido 10 %, sigue
sin aprenderse ni por memoria completa contigua (5,107
bits, azar 5). Este almacen, sobre el de la 104 y sin tocar
las clases 69-104, anade una mirada:

- filas por pares: para cada par de distancias (d1, d2) con
  2 <= d1 < d2 <= max_context y cada par de simbolos visto a
  esas distancias, conteos del siguiente dado solo ese par.
  Incremento 1 al observar, sin reeducacion ni decaimiento
  de conteos propios (declarado, como la 103). Todos los
  pares de distancias >= 2: la distancia 1 ya es la fila
  contigua de longitud 1 y el par (1, 2) la de longitud 2.
- voto como regla, misma disciplina que la 103/104: solo
  vota la fila que pasa el umbral de regla de siempre
  (soporte >= 20, precision >= 0,8), voto confianza x 20 con
  confianza min(0,95, precision), sin constantes nuevas. La
  edicion manual manda absoluta y la calla.
- confianza que decae, espejo de la 104: desmentida la fila,
  su confianza se parte por la mitad antes de que el simbolo
  entre en los conteos; al escribir reglas se restaura segun
  la precision medida. Estado vivo, no se serializa.
- guardar: solo las filas que pasan el umbral, en seccion
  NANO12 tras el cuerpo NANO11, dispersas o con escape denso
  como la 99/103, coste exacto reservado en el presupuesto
  150 x alfabeto antes de elegir filas contiguas. Si no caben
  todas, se serializan vorazmente por soporte descendente
  hasta llenar el sitio disponible: reservar no es caber.

Atribuciones: pair="row" vota cada fila de par como fila
(peso 2 x min(1, soporte/16), distribucion suavizada) sin
umbral ni confianza que decaiga; serialize_pair=False deja
la mirada viva pero fuera de los bytes.

Riesgo declarado en round105/PLAN.md antes de medir: un par
son dos de los tres simbolos que suma3 necesita, y con
alfabeto 32 cada par de simbolos se visita unas 4 veces en
4000 datos, lejos del soporte 20 del umbral de regla.

Medido en la ronda 105 (5040 pruebas, escala 98, puerta 77
y clausula eco5 repetidas, mas suma3 heredero <= 2,00 con
suelo de ruido 0,939): el riesgo cobro entero. Suma3
heredero 5,107 como base104 reproducida, cero filas de par
que pasen el umbral (9992 vivas, soporte medio 4,0, maximo
medio 14,0), y sin umbral el vivo empeora a 5,183: dos
simbolos no anuncian al tercero. Donde el par determina
ayuda (motivo12 0,551 frente a 0,591; rec2 0,136 frente a
0,178), pero en markov2 pasan 113,1 filas por almacen y
cobran: vivo 1,887 frente a 1,776, heredero 2,665 frente a
2,092, herencia en escala +0,204 frente a puerta +0,10,
porque hasta diez votos redundantes a confianza x 20 ahogan
la mezcla y la seccion desplaza filas contiguas; sin
guardar reproduce base104 en el heredero. Eco5 1,023,
bytes 4786/4800, azar 5,105, edicion 100 %/0, vueltas
5,111/5,071, y la 77 pasa entera mejorando (estructurada
0,993, vueltas 0,454/0,164). Veredicto negativo bajo la
puerta pre-declarada: la fila tabular por pares no escala;
siguiente, compartir estadistica entre pares con una
relacion aprendida, o valorar su voto contra la mezcla.
"""

from __future__ import annotations

import struct
from collections import defaultdict

from engine.nano_skip_decay import DecayingSkipMixtureBudgetedNanoStore

MAGIC = b"NANO12"
DENSE = 255


class PairSkipMixtureBudgetedNanoStore(
        DecayingSkipMixtureBudgetedNanoStore):
    """La 104 mas filas de dos simbolos a distancia, voto de regla."""

    def __init__(self, *args, pair="rule", serialize_pair=True,
                 **kwargs):
        if pair not in ("rule", "row"):
            raise ValueError(f"mirada de pares desconocida: {pair!r}")
        super().__init__(*args, **kwargs)
        self.pair = pair
        self.serialize_pair = serialize_pair
        self.pair_lags = [
            (d1, d2)
            for d1 in range(2, self.max_context + 1)
            for d2 in range(d1 + 1, self.max_context + 1)]
        # pair_counts[(d1, d2)][(s1, s2)] -> conteos del siguiente
        self.pair_counts = {
            lags: defaultdict(lambda: [0] * self.alphabet)
            for lags in self.pair_lags}
        self.pair_support = {
            lags: defaultdict(int) for lags in self.pair_lags}
        # ((d1, d2), (s1, s2)) -> confianza viva de la fila
        self.pair_confidence = {}
        self.pair_decays = 0  # desmentidas que partieron voto

    # -- aprender: desmentir antes de que el simbolo entre ------------
    def observe(self, symbol):
        for lags in self.pair_lags:
            d1, d2 = lags
            if len(self.history) < d2:
                continue
            seen = (self.history[-d1], self.history[-d2])
            support = self.pair_support[lags].get(seen, 0)
            if support >= self.rule_support and self.pair == "rule":
                row = self.pair_counts[lags][seen]
                best = max(range(self.alphabet), key=lambda s: row[s])
                precision = row[best] / support
                if precision >= self.rule_precision and best != symbol:
                    key = (lags, seen)
                    conf = self.pair_confidence.get(
                        key, min(0.95, precision))
                    self.pair_confidence[key] = conf / 2
                    self.pair_decays += 1
            self.pair_counts[lags][seen][symbol] += 1
            self.pair_support[lags][seen] = support + 1
        super().observe(symbol)

    def _pair_rule(self, row, support):
        """(simbolo, confianza) si la fila pasa el umbral de regla."""
        if support < self.rule_support:
            return None
        best = max(range(self.alphabet), key=lambda s: row[s])
        precision = row[best] / support
        if precision < self.rule_precision:
            return None
        return best, min(0.95, precision)

    def _pair_rows(self):
        """Filas de par que se guardan: las que pasan el umbral."""
        rows = []
        for lags in self.pair_lags:
            for seen in sorted(self.pair_counts[lags]):
                support = self.pair_support[lags][seen]
                row = self.pair_counts[lags][seen]
                if self._pair_rule(row, support) is not None:
                    rows.append((lags, seen, row, support))
        return rows

    def _write_rules(self):
        super()._write_rules()
        if self.pair == "rule":
            self.pair_confidence = {}
            for lags, seen, row, support in self._pair_rows():
                best = max(range(self.alphabet), key=lambda s: row[s])
                self.pair_confidence[(lags, seen)] = min(
                    0.95, row[best] / support)

    # -- predecir: la mezcla de la 104 mas el voto de pares -----------
    def _skip_weight(self, context):
        """Peso del voto con hueco de un simbolo en context (104)."""
        total = 0.0
        for lag in range(2, min(self.max_context, len(context)) + 1):
            seen = context[-lag]
            row = self.skip_counts[lag].get(seen)
            if not row or sum(row) == 0:
                continue
            rule = self._skip_rule(row)
            if rule is None:
                continue
            _best, conf = rule
            conf = self.skip_confidence.get((lag, seen), conf)
            total += conf * 20.0
        return total

    def predict(self, context):
        context = tuple(context)
        for length in range(min(self.max_context, len(context)), 0, -1):
            ctx = context[-length:]
            if ctx in self.manual_rules and ctx in self.rules:
                return super().predict(context)
        dist = [0.0] * self.alphabet
        pair_weight = 0.0
        for lags in self.pair_lags:
            d1, d2 = lags
            if len(context) < d2:
                continue
            seen = (context[-d1], context[-d2])
            row = self.pair_counts[lags].get(seen)
            if row is None:
                continue
            support = self.pair_support[lags].get(seen, 0)
            if support == 0:
                continue
            if self.pair == "rule":
                rule = self._pair_rule(row, support)
                if rule is None:
                    continue
                best, conf = rule
                conf = self.pair_confidence.get((lags, seen), conf)
                vote = conf * 20.0
                for sym in range(self.alphabet):
                    dist[sym] += vote * (
                        (1 - conf) / self.alphabet
                        + (conf if sym == best else 0))
                pair_weight += vote
            else:
                vote = 2.0 * min(1.0, support / 16.0)
                p = self._smoothed(row)
                for sym in range(self.alphabet):
                    dist[sym] += vote * p[sym]
                pair_weight += vote
        if pair_weight == 0:
            return super().predict(context)
        base = super().predict(context)
        base_weight = self._base_weight(context) + self._skip_weight(
            context)
        total = base_weight + pair_weight
        return [(base_weight * base[s] + dist[s]) / total
                for s in range(self.alphabet)]

    # -- guardar: seccion NANO12 dentro del presupuesto ---------------
    def _pair_row_cost(self, row):
        quant = self._quantized(row)
        nnz = sum(1 for q in quant if q > 0)
        body = (self.alphabet
                if self.sparse_escape and 1 + 2 * nnz >= self.alphabet
                else 2 * nnz)
        return 2 + 2 + 2 + 1 + body

    def _selected_pair_rows(self):
        """Filas de par que caben en el presupuesto, por soporte."""
        if not self.serialize_pair:
            return []
        rows = self._pair_rows()
        zero = self.counts[0].get(())
        zero_cost = (self._row_cost(0, zero)
                     if zero and sum(zero) > 0 else 0)
        room = (self.byte_budget - super()._overhead()
                - 8 - zero_cost)
        selected = []
        for lags, seen, row, support in sorted(
                rows, key=lambda item: (-item[3], item[0], item[1])):
            cost = self._pair_row_cost(row)
            if cost <= room:
                selected.append((lags, seen, row, support))
                room -= cost
        return sorted(selected)

    def _pair_section_size(self):
        if not self.serialize_pair:
            return 0
        return 4 + sum(self._pair_row_cost(row)
                       for _lags, _seen, row, _sup
                       in self._selected_pair_rows()) + 4

    def _overhead(self):
        return super()._overhead() + self._pair_section_size()

    def to_bytes(self):
        base = super().to_bytes()
        if not self.serialize_pair:
            return base
        rows = self._selected_pair_rows()
        out = [struct.pack(">I", len(rows))]
        for lags, seen, row, support in rows:
            quant = self._quantized(row)
            pairs = [(s, q) for s, q in enumerate(quant) if q > 0]
            out.append(struct.pack(">BBBB", lags[0], lags[1],
                                   seen[0], seen[1]))
            out.append(struct.pack(">H", min(65535, support)))
            if self.sparse_escape and 1 + 2 * len(pairs) >= self.alphabet:
                out.append(struct.pack(">B", DENSE))
                out.append(bytes(quant))
            else:
                out.append(struct.pack(">B", len(pairs)))
                for sym, q in pairs:
                    out.append(struct.pack(">BB", sym, q))
        section = b"".join(out)
        return MAGIC + base[6:] + section + struct.pack(
            ">I", len(section))

    @classmethod
    def from_bytes(cls, data, **kwargs):
        if data[:6] == b"NANO11":
            # guardado sin la seccion de pares: nace sin la mirada
            return super().from_bytes(data, **kwargs)
        assert data[:6] == MAGIC, "no es un almacen nano de pares"
        (section_len,) = struct.unpack_from(">I", data, len(data) - 4)
        section = data[len(data) - 4 - section_len:len(data) - 4]
        base = b"NANO11" + data[6:len(data) - 4 - section_len]
        store = super().from_bytes(base, **kwargs)
        alphabet = store.alphabet
        (n_rows,) = struct.unpack_from(">I", section, 0)
        pos = 4
        for _ in range(n_rows):
            lags = (section[pos], section[pos + 1])
            seen = (section[pos + 2], section[pos + 3])
            pos += 4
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
            store.pair_counts[lags][seen] = [
                round(support * q / total_q) for q in quant]
            store.pair_support[lags][seen] = support
        return store

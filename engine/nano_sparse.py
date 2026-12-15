"""La fila se guarda dispersa: solo los simbolos que sobrevivieron.

Una frase: sobre el almacen de la 77, una fila guardada cuesta
los simbolos que tiene, no el alfabeto entero.

La prueba de escala de la ronda 98 dejo medido que aprender y
editar generalizan a alfabeto 32 y contexto 6, pero guardar
se rompe: bytes 8448 frente a puerta 5000, porque cada fila
guardada cuesta 32 bytes de distribucion aunque la fila sea
dispersa (markov2 25680). Este almacen, sobre el que poda por
visitas y sin tocar las clases 69-98, cambia solo como se
escribe una fila:

- formato NANO10: cabecera, reglas y confianza como NANO9;
  cada fila guarda longitud, contexto, soporte y pares
  (simbolo, cuantizado) solo de los simbolos cuyo cuantizado
  int8 es > 0, exactamente los que sobreviven en la fila
  densa de la 77. La reconstruccion es identica a la densa
  simbolo a simbolo: la pieza promete sitio, no otra
  sorpresa, y la herencia de la 98 (+0,176) queda donde
  estaba hasta que la poda cambie.
- escape denso: si 1 + 2*nnz >= alfabeto, la fila se escribe
  densa con nnz=255 centinela. Dispersa cuando dispersa
  ahorra; nunca peor que densa salvo el byte nnz por fila.
  Sin constantes nuevas: el umbral es la igualdad de coste.
- atribucion pura (sparse_escape=False): siempre dispersa,
  sin escape, para medir cuanto compra el escape en
  alfabeto 10, donde nnz >= 5 ya cuesta mas dispersa.

Aprender, podar por visitas, reeducar en todas las
longitudes, reglas y edicion manual quedan tal cual. Los
bytes de una forma no se leen con otra, declarado.

Medido en la ronda 99 (4160 pruebas, escala de la 98 y
puerta de la 77 repetidas): bytes estructurada en escala
3867 frente a 8448 densa y puerta 5000 (markov2 10052
frente a 25680, nnz medio 3,33 por fila; pura sin escape
4207); sorpresa identica a la densa cifra a cifra en las
dos escalas, como promete la reconstruccion; en alfabeto
10 bytes 1093 frente a 1408 y la puerta de la 77 pasa
entera (estructurada 1,024, azar 3,381, edicion 100 % y
0 dano, vueltas 0,442/0,181). La herencia en escala sigue
en +0,176 frente a puerta +0,10: el sitio se cierra, la
poda que tira filas largas queda como siguiente pieza.
Veredicto parcial bajo la puerta pre-declarada.
"""

from __future__ import annotations

import struct

from engine.nano_pruned import PrunedRelearnNanoStore

MAGIC = b"NANO10"
DENSE = 255


class SparsePrunedNanoStore(PrunedRelearnNanoStore):
    """El almacen de la 77 guardando cada fila dispersa."""

    def __init__(self, *args, sparse_escape=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.sparse_escape = sparse_escape

    def _quantized(self, row):
        peak = max(row) or 1
        return [min(127, round(127 * c / peak)) for c in row]

    def to_bytes(self):
        rows = self._kept_rows()
        out = [MAGIC, struct.pack(">BBBB", self.alphabet,
                                  self.max_context, 0, 0),
               struct.pack(">I", len(rows))]
        for length, ctx, row in rows:
            quant = self._quantized(row)
            pairs = [(s, q) for s, q in enumerate(quant) if q > 0]
            out.append(struct.pack(">B", length))
            out.append(bytes(ctx))
            out.append(struct.pack(">H", min(65535, sum(row))))
            if self.sparse_escape and 1 + 2 * len(pairs) >= self.alphabet:
                out.append(struct.pack(">B", DENSE))
                out.append(bytes(quant))
            else:
                out.append(struct.pack(">B", len(pairs)))
                for symbol, q in pairs:
                    out.append(struct.pack(">BB", symbol, q))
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
        assert data[:6] == MAGIC, "no es un almacen nano disperso"
        alphabet, max_context = data[6], data[7]
        store = cls(alphabet=alphabet, max_context=max_context, **kwargs)
        pos = 10
        (n_rows,) = struct.unpack_from(">I", data, pos)
        pos += 4
        for _ in range(n_rows):
            length = data[pos]
            pos += 1
            ctx = tuple(data[pos:pos + length])
            pos += length
            (support,) = struct.unpack_from(">H", data, pos)
            pos += 2
            nnz = data[pos]
            pos += 1
            if nnz == DENSE:
                quant = list(data[pos:pos + alphabet])
                pos += alphabet
            else:
                quant = [0] * alphabet
                for _ in range(nnz):
                    quant[data[pos]] = data[pos + 1]
                    pos += 2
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

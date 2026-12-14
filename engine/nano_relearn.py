"""Reeducar la mirada corta: lo nuevo pesa mas si ha sido desmentida.

Una frase: sobre la confianza por longitud sin ancla de la ronda 75,
cuando la mirada corta ha perdido confianza cada simbolo nuevo cuenta
mas en su fila, para reeducarla antes.

La ronda 75 dejo medido que el ancla era el error y que sin ancla la
vuelta con otra ley baja a 0,588 bits, aun sin pasar la puerta 0,561,
con la verdadera en 0,176. Lo que falta es velocidad de reeducacion:
la fila corta es de la epoca vieja y cada simbolo nuevo solo suma 1
contra cientos de conteos viejos. Este almacen, sobre el de longitud
sin ancla y sin tocar las clases 69-75, anade una sola pieza:

- al observar un simbolo, el incremento de conteo de la longitud 1
  es min(4, redondeo(1/confianza de esa longitud)): confianza 1 pesa
  1 como siempre, 1/2 pesa 2, 1/4 o menos pesa 4. Las demas
  longitudes pesan 1. Si la mirada corta no ha sido desmentida, nada
  cambia; en el azar ninguna fila llega a desmentirla y nada se
  afila. El peso extra no anade filas: la longitud 1 tiene como
  mucho una fila por simbolo.

Lo demas es la 75 sin ancla, decaimiento sostenido de conteos
incluido: acelerar lo nuevo se suma a decaer lo viejo, no lo
sustituye. Ediciones manuales mandan absolutas. Serializacion NANO8,
mismo formato que NANO7 con los bytes de confianza contados.
Atribuciones: fast_all aplica el peso extra tambien a las longitudes
2 y 3; fast_cap sube el techo del peso.

Medido en la ronda 76, reeducar solo la mirada corta apenas mueve la
vuelta con otra ley (0,587 frente a 0,588 sin ancla, puerta 0,561) y
cuesta en familias ruidosas estables (estructurada 1,051): la fila
corta vota poco en la mezcla frente a reglas y miradas largas. La
atribucion fast_all, peso extra en todas las longitudes, si acelera:
vuelta 0,442, verdadera 0,181, estructurada 1,015 y familia cambio
0,142, pero el soporte inflado guarda filas que antes se podaban y
los bytes suben a 1657, por encima de la puerta 1500. Reeducar en
todas las miradas funciona; falta podar por visitas y no por soporte
pesado, o contar el peso sin inflar el soporte guardado.
"""

from __future__ import annotations

import struct

from engine.nano_length import LengthTrustNanoStore

MAGIC = b"NANO8"


class RelearnNanoStore(LengthTrustNanoStore):
    """Sin ancla, y la mirada desmentida aprende mas rapido."""

    def __init__(self, *args, fast_lengths=(1,), fast_cap=4, **kwargs):
        kwargs.setdefault("anchor", False)
        super().__init__(*args, **kwargs)
        self.fast_lengths = tuple(fast_lengths)
        self.fast_cap = fast_cap
        self.fast_extra = 0  # conteo extra sumado por reeducacion

    def _increment(self, length):
        if length not in self.fast_lengths:
            return 1
        trust = self.length_trust[length]
        return max(1, min(self.fast_cap, round(1.0 / trust)))

    def observe(self, symbol):
        self._update_trust(symbol)
        self._contradicted(symbol)
        for length in range(self.max_context + 1):
            if len(self.history) >= length:
                ctx = tuple(self.history[-length:]) if length else ()
                step = self._increment(length)
                self.counts[length][ctx][symbol] += step
                self.fast_extra += step - 1
        self._update_rules(symbol)
        self.history.append(symbol)
        if len(self.history) > 64:
            self.history = self.history[-64:]

    # -- serializar: NANO8, mismo formato que NANO7 --------------------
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
        assert data[:5] == MAGIC, "no es un almacen nano que reeduca"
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

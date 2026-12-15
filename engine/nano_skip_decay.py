"""La fila con hueco pierde voto cuando el mundo la desmiente.

Una frase: la mirada lejana vota como regla, y como regla
contigua su confianza se parte por la mitad al ser desmentida.

La ronda 103 aprendio y heredo el eco (eco5 heredero 1,023
bits) y dejo una clausula sin pasar: la vuelta viva con otra
ley de la puerta de la 77 se fue a 0,660 frente a puerta
0,561, porque la fila con hueco no decaia ni perdia voto y la
epoca intermedia seguia votando como regla al volver. Este
almacen, sobre el de la 103 y sin tocar las clases 69-103,
anade el espejo exacto de lo que las reglas contiguas ya
hacen desde la 69/72:

- confianza por fila con hueco: nace en min(0,95, precision)
  como en la 103, y cuando llega un simbolo que desmiente el
  anunciado por una fila que pasa el umbral de regla, su
  confianza se parte por la mitad. El voto sigue siendo
  confianza x 20: perder confianza es perder voto en la misma
  proporcion. Sin constantes nuevas.
- restaurar al escribir reglas: cuando _write_rules restaura
  la confianza de las reglas contiguas segun su precision
  medida (al cerrar learn), la de cada fila con hueco que
  pasa el umbral se restaura igual y la de las demas se
  olvida. Dentro de una vida la contradiccion calla el voto;
  al cerrar la epoca la evidencia manda.
- la confianza es estado vivo y no se serializa: el heredero
  la reconstruye de la precision de la fila guardada, como
  nacia en la 103. Formato NANO11 y bytes intactos.

Atribuciones: skip_decay="counts" decae los conteos como las
filas contiguas (72/73: segura desmentida se parte entera,
mezclada en racha parte el conteo anunciado) sin confianza
propia; restore=False es el candidato sin restaurar al
escribir reglas.

Medido en la ronda 104 (5040 pruebas, escala de la 98 y
puerta de la 77 repetidas, clausula eco5 sin mover): la
vuelta viva con otra ley baja de 0,660 de base103 reproducida
a 0,456, bajo la puerta completa +0,10 = 0,561 y junto a la
memoria completa (0,461), con 737 desmentidas que partieron
voto por vida; la vuelta verdadera queda en 0,180. El eco no
se pierde: eco5 heredero 1,023, cifra a cifra el de la 103,
porque la confianza no se serializa y el heredero nace de la
precision guardada; escala entera como la 103 (estructurada
2,892, herencia +0,087, bytes 4445/4800, azar 5,105, edicion
100 %/0, vueltas 5,077/5,038) y estructurada de la 77 en
0,996 con bytes 918. Decaer los conteos tambien cura la
vuelta (0,481) pero cobra el eco (2,650, fuera de la clausula
2,00): la fila agregada se parte con el ruido hasta caer bajo
el umbral de guardado. Sin restaurar la vuelta es la misma
(0,456) y la verdadera empeora (0,195 frente a 0,180): el
ritmo de epoca compra la vuelta verdadera. Veredicto positivo
bajo la puerta pre-declarada: la fila con hueco pierde voto
al ser desmentida sin perder el eco ni la escala.
"""

from __future__ import annotations

from engine.nano_mixture_budget import MixtureBudgetedNanoStore
from engine.nano_skip import SkipMixtureBudgetedNanoStore


class DecayingSkipMixtureBudgetedNanoStore(SkipMixtureBudgetedNanoStore):
    """La 103 mas confianza por fila con hueco que decae."""

    def __init__(self, *args, skip_decay="confidence", restore=True,
                 **kwargs):
        if skip_decay not in ("confidence", "counts"):
            raise ValueError(
                f"decaimiento con hueco desconocido: {skip_decay!r}")
        if kwargs.get("skip", "rule") != "rule":
            raise ValueError("el decaimiento es del voto de regla")
        super().__init__(*args, **kwargs)
        self.skip_decay = skip_decay
        self.restore = restore
        # (distancia, simbolo) -> confianza viva de la fila
        self.skip_confidence = {}
        self._skip_streaks = {}
        self.skip_decays = 0  # desmentidas que partieron voto o conteos

    # -- desmentir: antes de que el simbolo entre en los conteos ------
    def observe(self, symbol):
        for lag in range(2, self.max_context + 1):
            if len(self.history) < lag:
                continue
            seen = self.history[-lag]
            row = self.skip_counts[lag].get(seen)
            if not row or sum(row) == 0:
                continue
            support = sum(row)
            best = max(range(self.alphabet), key=lambda s: row[s])
            precision = row[best] / support
            if self.skip_decay == "confidence":
                if (support >= self.rule_support
                        and precision >= self.rule_precision
                        and best != symbol):
                    key = (lag, seen)
                    conf = self.skip_confidence.get(
                        key, min(0.95, precision))
                    self.skip_confidence[key] = conf / 2
                    self.skip_decays += 1
            else:  # conteos, como las filas contiguas de la 72/73
                if support < self.rule_support:
                    continue
                key = (lag, seen)
                if best == symbol:
                    self._skip_streaks.pop(key, None)
                elif precision >= self.rule_precision:
                    self.skip_counts[lag][seen] = [c // 2 for c in row]
                    self.skip_decays += 1
                    self._skip_streaks.pop(key, None)
                elif precision >= 0.5:
                    seen_streak = self._skip_streaks.get(key, 0) + 1
                    self._skip_streaks[key] = seen_streak
                    if seen_streak >= 2:
                        row[best] //= 2
                        self.skip_decays += 1

        super().observe(symbol)

    def _write_rules(self):
        super()._write_rules()
        if self.skip_decay == "confidence" and self.restore:
            self.skip_confidence = {}
            for lag, symbol, row in self._skip_rows():
                support = sum(row)
                best = max(range(self.alphabet), key=lambda s: row[s])
                self.skip_confidence[(lag, symbol)] = min(
                    0.95, row[best] / support)

    # -- predecir: la mezcla de la 103 con la confianza viva -----------
    def predict(self, context):
        if self.skip_decay != "confidence" or not self.skip_confidence:
            return super().predict(context)
        context = tuple(context)
        for length in range(min(self.max_context, len(context)), 0, -1):
            ctx = context[-length:]
            if ctx in self.manual_rules and ctx in self.rules:
                return super().predict(context)
        dist = [0.0] * self.alphabet
        skip_weight = 0.0
        for lag in range(2, min(self.max_context, len(context)) + 1):
            seen = context[-lag]
            row = self.skip_counts[lag].get(seen)
            if not row or sum(row) == 0:
                continue
            rule = self._skip_rule(row)
            if rule is None:
                continue
            best, conf = rule
            conf = self.skip_confidence.get((lag, seen), conf)
            vote = conf * 20.0
            for sym in range(self.alphabet):
                dist[sym] += vote * (
                    (1 - conf) / self.alphabet
                    + (conf if sym == best else 0))
            skip_weight += vote
        if skip_weight == 0:
            return super().predict(context)
        # la mezcla contigua de la 102, sin el voto con hueco de la 103
        base = MixtureBudgetedNanoStore.predict(self, context)
        base_weight = self._base_weight(context)
        total = base_weight + skip_weight
        return [(base_weight * base[s] + dist[s]) / total
                for s in range(self.alphabet)]

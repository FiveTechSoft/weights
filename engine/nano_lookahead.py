"""Mirar mas alla de un paso: imaginar desde el almacen (ronda 91).

Una frase: alejarse de la venenosa anuncia alejarse este
latido y el siguiente, hasta que la buena pasa a ser la mas
cercana; el valor de un paso no ve el rodeo entero.

La 90 dejo medido que esperar cuesta compra vida solo al
evaluar sobre el almacen cauteloso de la 89
(espera_solo_eval 71,7 %, aptitud 9,05), y entrenar con
ella deja un almacen peor (candidato 63,3 %, aptitud 5,63).
La otra via que dejo la 89, aun sin probar: mirar mas alla
de un paso rodeando la venenosa hacia la buena.

La pieza, sobre el organismo de la 90 sin tocar clases
65-90, conserva entero lo de la 90 y cambia una sola cosa
al elegir: al valor de un paso de cada accion se le suma el
valor imaginado de lo que vendra despues, calculado desde
el propio almacen. El almacen ya predice el siguiente
simbolo dado el contexto; con eso se imagina el latido:
desde cada simbolo de lo sentido y cada accion anuncia la
distribucion del resultado (contexto sentido+accion) y,
dado cada resultado, la del siguiente lo sentido (contexto
sentido+accion+resultado), renormalizadas sobre resultados
y sobre sentidos, declarado. Con ese modelo imaginado se
calcula el valor de cada lo sentido repitiendo la cuenta
hasta que deja de moverse: V(sentido) = mejor accion de
[resultado esperado + 0,9 * V(siguiente sentido esperado)],
con el resultado imaginado a precio de aptitud (comer 1,
doler -2, acercarse 0,1, alejarse -0,1, nada 0; sin rebaja
en lo imaginado, declarado). El 0,9 es la unica constante
nueva, declarada: lo de dentro de unos latidos vale casi
como lo de ahora y lo lejano se apaga solo. Al actuar,
valor(accion) = valor de un paso de la 90 + 0,9 * V del
siguiente sentido esperado tras esa accion; el gradiente y
el empuje de hambre se suman fuera, como hasta ahora. La
tabla imaginada es estado vivo y no se serializa: se
recalcula desde el almacen al nacer y cada 50 latidos, el
ritmo con que ya se escriben las reglas desde la 78, asi
que el recien nacido la reconstruye de los bytes heredados
y entre recalculos puede ir hasta 50 latidos por detras.

Atribuciones declaradas: base90 (la 90, entrena aparte),
mirar_solo_eval (bytes base90 mirando), sin_mirar (bytes
del candidato sin mirar) y sin_clase (la misma pieza sin
guardar la clase).

Medido en la ronda 91 (4080 pruebas, protocolo de la
86-90 sin ablandar el mundo; protocolo de la 77 repetido):
mirar compra vida y aptitud, pero no la puerta entera. En
bayas el candidato sobrevive 81,7 % (puerta 90 %; base90
63,3 %, reproducida de la 90), come 46,55 con 36,72
dolores y aptitud 13,95, por encima del gradiente solo
(-4,77), de sin_clase (-33,15, 63,37 dolores), de
clase_revuelta (-27,85) y de sin_mirar desde los mismos
bytes (76,7 %, aptitud 11,95): el mirar es causa de parte
de la vida comprada, y entrenar mirando ya no cobra como
en la 90 (mirar_solo_eval 81,7 %, aptitud 13,55, apenas
bajo el candidato). El invertido cruza por primera vez:
supervivencia 95 %, aptitud 6,43 sobre el gradiente. Pero
la herencia completa no pasa (valor200 -8,57 frente a
-5,12 del fresh, que ademas gana en aptitud entera con
23,13; dolores200 9,60 frente a 7,67), nivel 4 queda en
96,85 comidas (puerta 100; nivel 5: 95,18, dolores
1,85/1,57, supervivencia 100 % en ambos) y bytes
entrenados 5421 (puerta 4096). No pierde la puerta de la
77 (estructurada 1,024, azar 3,381, bytes 1408, edicion
100 % y 0 dano, vueltas 0,442/0,181). Veredicto negativo
bajo la puerta pre-declarada, el mas cerca hasta ahora en
bayas: imaginar el rodeo funciona, pero el heredero se
duele pronto y el alfabeto con clase sigue costando sitio.
Siguiente pieza que pide: que la mirada nazca cautelosa
hasta que el mundo la confirme, o podar el alfabeto de
latidos como en la 79 sin perder la clase.
"""

from __future__ import annotations

from engine.nano_organism import OUTCOME_VALUE
from engine.nano_waiting import (WaitingFitnessStoreOrganism,
                                 WaitingIdentityStoreOrganism)
from engine.seed_organism import ACTIONS

# lo imaginado dentro de unos latidos vale casi como lo de
# ahora; lo lejano se apaga solo (unica constante nueva)
DISCOUNT = 0.9
# el resultado imaginado, a precio de aptitud (la 85)
IMAGINED_VALUE = (OUTCOME_VALUE[0], -2.0) + OUTCOME_VALUE[2:]


class LookaheadMixin:
    """Al valor de un paso se le suma lo imaginado despues."""

    def __init__(self, *args, lookahead: bool = True,
                 discount: float = DISCOUNT, **kwargs):
        super().__init__(*args, **kwargs)
        self.lookahead = lookahead
        self.discount = discount
        self._imagined_values = None
        self._imagined_transitions = None
        self._imagined_at_step = None

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   lookahead: bool = True,
                   discount: float = DISCOUNT, **kwargs):
        """Un recien nacido que hereda almacen, duda y mirada."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            lookahead=lookahead, discount=discount, **kwargs)

    def _renormalized(self, dist, base: int, count: int):
        """La parte de la distribucion de un papel, sumando 1."""
        part = dist[base:base + count]
        total = sum(part)
        if total <= 0:
            return [1.0 / count] * count
        return [p / total for p in part]

    def _imagine(self) -> None:
        """Valor de cada lo sentido, imaginando desde el almacen."""
        senses = self.action_base
        rewards = {}
        transitions = {}
        for sense in range(senses):
            for action in ACTIONS:
                action_symbol = self.action_base + action + 1
                outcomes = self._renormalized(
                    self.store.predict((sense, action_symbol)),
                    self.outcome_base, len(IMAGINED_VALUE))
                rewards[sense, action] = sum(
                    p * value for p, value in
                    zip(outcomes, IMAGINED_VALUE))
                row = [0.0] * senses
                for outcome, p_outcome in enumerate(outcomes):
                    if p_outcome <= 0:
                        continue
                    next_senses = self._renormalized(
                        self.store.predict(
                            (sense, action_symbol,
                             self.outcome_base + outcome)),
                        0, senses)
                    for next_sense, p_next in enumerate(next_senses):
                        row[next_sense] += p_outcome * p_next
                transitions[sense, action] = row
        values = [0.0] * senses
        for _ in range(200):
            moved = 0.0
            new_values = []
            for sense in range(senses):
                best = max(
                    rewards[sense, action] + self.discount * sum(
                        p * values[next_sense]
                        for next_sense, p in
                        enumerate(transitions[sense, action]))
                    for action in ACTIONS)
                new_values.append(best)
                moved = max(moved, abs(best - values[sense]))
            values = new_values
            if moved < 1e-4:
                break
        self._imagined_values = values
        self._imagined_transitions = transitions
        self._imagined_at_step = self.steps

    def imagined_future(self, sense: int, action: int) -> float:
        """Lo que valdra lo sentido tras esta accion, imaginado."""
        if not self.lookahead:
            return 0.0
        if self._imagined_values is None or \
                self.steps - self._imagined_at_step >= 50:
            self._imagine()
        row = self._imagined_transitions[sense, action]
        return self.discount * sum(
            p * self._imagined_values[next_sense]
            for next_sense, p in enumerate(row))

    def _action_value(self, action: int) -> float:
        value = super()._action_value(action)
        if not self.lookahead or not self.store.history:
            return value
        sense = self.store.history[-1]
        if sense >= self.action_base:
            return value
        return value + self.imagined_future(sense, action)


class LookaheadIdentityStoreOrganism(
        LookaheadMixin, WaitingIdentityStoreOrganism):
    """Identidad 86 con rebaja, espera y mirada mas alla."""


class LookaheadFitnessStoreOrganism(
        LookaheadMixin, WaitingFitnessStoreOrganism):
    """La misma mirada sin clase: atribucion sin_clase."""

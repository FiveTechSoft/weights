"""La mirada imaginada compone el estado (ronda 120).

Una frase: lo que paso en el latido anterior tambien es
parte de donde estoy, y la mirada lo compone con lo
sentido antes de imaginar el rodeo.

Los frentes del nacimiento (108-111), la imaginacion
rebajada (112-113), comer segun el hambre (114-115), el
ritmo del hambre (116 y 119) y la exploracion del
heredero (117-118) quedaron probados sin cruzar la
puerta de la 107 (supervivencia 88,3 %, puerta 90 %;
valor200 -9,68 frente a -5,62; nivel 4 96,60, puerta
100; bytes 3005/3008; invertido cruzado entero). Esta
ronda sale a otro frente: la composicion de la mirada
imaginada de la 91, sin tocar su precio ni su descuento.

Hasta ahora el valor imaginado es V(sentido), 12
estados, y la transicion imaginada anuncia el resultado
desde el contexto (sentido, accion), de longitud 2,
mientras el valor de un paso anuncia desde (resultado
anterior, sentido, accion), de longitud 3, la fase real
del latido sentido-accion-resultado. Lo que paso en el
latido anterior --comio, dolio, se acerco, se alejo,
nada-- no entraba en el estado imaginado: acercarse o
alejarse informa de como cambio la distancia a la baya
mas cercana y comer o doler de que la baya se recoloco,
y la mirada de la 91 lo tiraba.

La pieza, sin tocar clases anteriores, sin op nuevo y
sin constantes nuevas, declarada antes de medir en
round120/PLAN.md: el estado imaginado es (resultado
anterior, sentido), 5 x 12 = 60 estados. Para cada
estado y accion, la distribucion del resultado se
anuncia desde el contexto (resultado anterior, sentido,
accion) renormalizada sobre resultados, y la del
siguiente sentido desde (sentido, accion, resultado)
renormalizada sobre sentidos, como en la 91; la
transicion lleva al estado (resultado, siguiente
sentido). Recompensa imaginada a precio entero de
aptitud (comer 1, doler -2, acercarse 0,1, alejarse
-0,1, nada 0), descuento 0,9, iteracion hasta que deja
de moverse, tabla viva no serializada recalculada al
nacer y cada 50 latidos: todo lo de la 91 sin mover. Al
actuar, el resultado anterior se lee de la historia (el
simbolo antes de lo sentido); si la historia no lo trae
(al nacer), el estado es (nada, sentido), declarado.
Valor(accion) = valor de un paso de la 107 sin la
mirada vieja + 0,9 * V esperado del estado siguiente
compuesto. La pieza actua toda la vida, en el
entrenamiento del padre y en la evaluacion del
heredero: es una forma de imaginar, no una herencia.
Parametro composed_gaze: True candidato, False es la
107 tal cual (mirada de la 91 sobre solo el sentido).

Medido en la ronda 120 (4020 pruebas, protocolo 86-97;
puerta 77 repetida con el almacen de la 106): componer
cobra en el entrenamiento y compra al evaluar sobre su
propio mapa. Base107 entrenada y evaluada apagada
reproduce la 107 cifra a cifra (88,3 %, aptitud 13,72,
valor200 -9,68, nivel 4 96,60, bytes 3005/3008). El
candidato (futuro imaginado medio en valor absoluto
0,857 en bayas) sobrevive 86,7 % (puerta 90 %), come
54,35 con 42,87 dolores y aptitud 11,95 sobre el
gradiente solo (-4,77); herencia no pasa (valor200
-9,38 frente a -5,88 del fresh con la misma pieza;
dolores200 10,45 frente a 7,87; comidas200 11,52
frente a 9,85). Pieza_apagada, los bytes del candidato
evaluados con la mirada de la 91, sobrevive 76,7 % con
aptitud 5,22: el cobro viene del mapa entrenado
imaginando compuesto, y encender la pieza en el
heredero sobre esos bytes compra diez puntos de vida
sin llegar a la 107. Sin clase 63,3 % y -41,57, clase
revuelta 78,3 % y -25,53: la identidad sigue siendo la
causa. El invertido sobrevive 95,0 % pero con aptitud
-5,75, bajo el gradiente solo: no cruza entero. Nivel
4 queda en 96,95 (puerta 100; nivel 5: 95,05, dolores
1,50/0,73, supervivencia 100 % en ambos; niveles 4+5
aptitud 287,53 frente a 285,29 de base107: en niveles
ayuda). Bytes 3005/3008. La 77 entera (0,934, azar
3,381, bytes 924, edicion 100 %/0, vueltas
0,458/0,186). Veredicto negativo bajo la puerta
pre-declarada: supervivencia, herencia, nivel 4 e
invertido no cruzan; bytes y la 77 si. Componer el
estado imaginado no era gratis: el padre que imagina
con el resultado anterior deja un mapa que el hijo,
imaginando igual, no rescata entero. Siguiente: la
mirada compuesta solo en el heredero sobre el almacen
de la 107, o salir a otro frente.
"""

from __future__ import annotations

import numpy as np

from engine.nano_lookahead import IMAGINED_VALUE
from engine.nano_relation_organism import (
    RelationFitnessStoreOrganism,
    RelationIdentityStoreOrganism)
from engine.seed_organism import ACTIONS

# el resultado que no paso nada, estado al nacer
NOTHING = len(IMAGINED_VALUE) - 1


class ComposedGazeMixin:
    """V(resultado anterior, sentido) en vez de V(sentido)."""

    def __init__(self, *args, composed_gaze: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.composed_gaze = composed_gaze
        self._composed_values = None
        self._composed_transitions = None
        self._composed_at_step = None
        self._future_abs_sum = 0.0
        self._future_n = 0
        self.imagined_refreshes = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   composed_gaze: bool = True, **kwargs):
        """Un recien nacido que hereda almacen, duda y mirada."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            composed_gaze=composed_gaze, **kwargs)

    @property
    def mean_abs_imagined_future(self):
        """Cuanto pesa lo imaginado al elegir, en media."""
        if not self._future_n:
            return None
        return self._future_abs_sum / self._future_n

    def _previous_outcome(self) -> int:
        """Lo que paso en el latido anterior, segun la historia."""
        history = self.store.history
        if len(history) >= 2:
            symbol = history[-2]
            if self.outcome_base <= symbol < \
                    self.outcome_base + len(IMAGINED_VALUE):
                return symbol - self.outcome_base
        return NOTHING

    def _imagine(self) -> None:
        """Valor de cada estado compuesto, desde el almacen."""
        if not self.composed_gaze:
            super()._imagine()
            return
        senses = self.action_base
        outcomes_n = len(IMAGINED_VALUE)
        states = outcomes_n * senses
        transitions = {}
        # el siguiente sentido no depende del resultado
        # anterior: se anuncia una vez por (sentido, accion,
        # resultado) y se comparte entre estados compuestos
        next_sense_cache = {}
        for sense in range(senses):
            for action in ACTIONS:
                action_symbol = self.action_base + action + 1
                for outcome in range(outcomes_n):
                    next_sense_cache[sense, action, outcome] = \
                        self._renormalized(
                            self.store.predict(
                                (sense, action_symbol,
                                 self.outcome_base + outcome)),
                            0, senses)
        reward_rows = np.zeros((states, len(ACTIONS)))
        transition_rows = np.zeros(
            (states, len(ACTIONS), states))
        for previous in range(outcomes_n):
            for sense in range(senses):
                state = previous * senses + sense
                for index, action in enumerate(ACTIONS):
                    action_symbol = self.action_base + action + 1
                    outcomes = self._renormalized(
                        self.store.predict(
                            (self.outcome_base + previous,
                             sense, action_symbol)),
                        self.outcome_base, outcomes_n)
                    reward = sum(
                        p * value for p, value in
                        zip(outcomes, IMAGINED_VALUE))
                    reward_rows[state, index] = reward
                    row = [0.0] * states
                    for outcome, p_outcome in enumerate(outcomes):
                        if p_outcome <= 0:
                            continue
                        next_senses = next_sense_cache[
                            sense, action, outcome]
                        base = outcome * senses
                        for next_sense, p_next in \
                                enumerate(next_senses):
                            row[base + next_sense] += \
                                p_outcome * p_next
                    transitions[previous, sense, action] = row
                    transition_rows[state, index] = row
        values = np.zeros(states)
        for _ in range(200):
            new_values = np.max(
                reward_rows
                + self.discount * transition_rows @ values,
                axis=1)
            moved = float(np.max(np.abs(new_values - values)))
            values = new_values
            if moved < 1e-4:
                break
        self._composed_values = [float(v) for v in values]
        self._composed_transitions = transitions
        self._composed_at_step = self.steps
        self.imagined_refreshes += 1

    def imagined_future(self, sense: int, action: int) -> float:
        """Lo que valdra el estado tras esta accion, imaginado."""
        if not self.composed_gaze:
            return super().imagined_future(sense, action)
        if not self.lookahead:
            return 0.0
        if self._composed_values is None or \
                self.steps - self._composed_at_step >= 50:
            self._imagine()
        row = self._composed_transitions[
            self._previous_outcome(), sense, action]
        future = self.discount * sum(
            p * self._composed_values[next_state]
            for next_state, p in enumerate(row))
        self._future_abs_sum += abs(future)
        self._future_n += 1
        return future

    def _action_value(self, action: int) -> float:
        if not self.composed_gaze or not self.lookahead \
                or not self.store.history:
            return super()._action_value(action)
        sense = self.store.history[-1]
        if sense >= self.action_base:
            return super()._action_value(action)
        # el valor de un paso de la 107, sin la mirada vieja
        self.lookahead = False
        try:
            value = super()._action_value(action)
        finally:
            self.lookahead = True
        return value + self.imagined_future(sense, action)


class ComposedGazeIdentityStoreOrganism(
        ComposedGazeMixin, RelationIdentityStoreOrganism):
    """Bayas 107 imaginando desde el estado compuesto."""


class ComposedGazeFitnessStoreOrganism(
        ComposedGazeMixin, RelationFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

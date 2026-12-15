"""La mirada imaginada rebaja el dolor como el paso.

Una frase: lo imaginado cobra el dolor al precio que el
cuerpo paga ahora, no a precio entero.

La 107 dejo el organismo de bayas con el almacen de la 106
en supervivencia 88,3 % (puerta 90 %) y herencia valor200
-9,68 frente a -5,62 del fresh, nivel 4 en 96,60 comidas
(puerta 100), bytes 3005/3008 e invertido cruzado entero.
La linea de la confirmacion al nacer quedo agotada (110
primera comida, 111 balance positivo, ambas negativas),
como gastar el sitio (108) y heredar solo las reglas
(109). Esta ronda ataca la supervivencia por otro frente
que no sea el nacimiento.

La incoherencia: desde la 91 el valor de un paso cobra el
dolor rebajado por el hambre (rebaja de la 89, precio x
(1 - hambre)), pero el valor imaginado de la mirada mas
alla de un paso cobra el dolor siempre a -2, precio
entero de aptitud, tenga el hambre que tenga. El organismo
hambriento arriesga en el paso inmediato y se acobarda en
lo imaginado.

La pieza, sin tocar clases anteriores, sin op nuevo y sin
constantes nuevas: en la iteracion de valor imaginado el
valor del resultado dolor es -effective_pain_price(), el
mismo precio rebajado por el hambre de ahora que usa el
paso inmediato, en vez de -2 fijo. Todo lo demas de la
91/107 entero: descuento 0,9, cache refrescada cada 50
latidos (el precio imaginado es el del hambre al imaginar,
declarado), espera que cuesta, sorpresa de direccion,
almacen de la 106. La pieza actua toda la vida, en el
entrenamiento del padre y en la evaluacion del heredero:
es una forma de valorar, no una forma de heredar. Estado
vivo, no se serializa; los bytes son los de la 107.
Parametro imagined_discount: True candidato, False es la
107 tal cual (la pieza apagada, en el mismo almacen o
entrenada y evaluada apagada).

Medido en la ronda 112 (4020 pruebas, protocolo de la
86-97 sin ablandar el mundo; puerta de la 77 repetida):
rebajar tambien lo imaginado cobra vida en el
entrenamiento, no en la evaluacion. Base107 entrenada y
evaluada con la pieza apagada reproduce la 107 cifra a
cifra (supervivencia 88,3 %, aptitud 13,72, valor200
-9,68, nivel 4 96,60, bytes 3005/3008). El candidato
(precio imaginado medio 1,63 en bayas, 1,92 en niveles)
sobrevive menos, 83,3 % (puerta 90 %), come 47,18 con
38,52 dolores y aptitud 11,82 sobre el gradiente solo
(-4,77); herencia no pasa (valor200 -9,15 frente a -5,85
del fresh con la misma pieza; dolores200 10,15 frente a
7,92). Pieza_apagada, los bytes del candidato evaluados
apagados, sobrevive lo mismo (83,3 %, aptitud 11,67,
valor200 -9,13): el cobro ya venia en el almacen
entrenado imaginando rebajado, y en la evaluacion la
pieza es casi neutra. Sin clase 61,7 % y -40,73, clase
revuelta 76,7 % y -32,68: la identidad sigue siendo la
causa. El invertido deja de cruzar entero (81,7 %,
aptitud 0,50; en la 107 cruzaba con 91,7 %). Nivel 4
queda en 96,57 comidas (puerta 100; nivel 5: 94,55,
dolores 1,62/1,27, supervivencia 100 % en ambos; niveles
4+5 aptitud 285,35 frente a 285,29 de base107). Bytes
entrenados 3005/3008 y la 77 entera (estructurada 0,934,
azar 3,381, bytes 924, edicion 100 %/0, vueltas
0,458/0,186). Veredicto negativo bajo la puerta
pre-declarada: supervivencia, herencia, nivel 4 e
invertido no cruzan; bytes y la 77 si. La incoherencia
era real pero no era el cuello: imaginar a precio entero
ensenaba un mapa mas prudente que el cuerpo heredaba, y
rebajar la imaginacion durante el entrenamiento deja un
almacen peor. Siguiente pieza que pide: la pieza solo en
la evaluacion del heredero sobre el almacen de la 107, o
atacar la supervivencia por el hambre misma y no por el
precio del dolor.
"""

from __future__ import annotations

from engine.nano_organism import OUTCOME_VALUE
from engine.nano_relation_organism import (
    RelationFitnessStoreOrganism,
    RelationIdentityStoreOrganism)
from engine.seed_organism import ACTIONS


class ImaginedDiscountMixin:
    """Organismo 107 cuya mirada imaginada rebaja el dolor."""

    def __init__(self, *args, imagined_discount: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.imagined_discount = imagined_discount
        self.imagined_prices = []

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   imagined_discount: bool = True, **kwargs):
        """Un recien nacido que hereda almacen y duda."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            imagined_discount=imagined_discount, **kwargs)

    def imagined_pain_value(self) -> float:
        """Valor imaginado del dolor: el precio de ahora."""
        if not self.imagined_discount:
            return -2.0
        return -self.effective_pain_price()

    def _imagine(self) -> None:
        """Valor de cada lo sentido, imaginando desde el almacen.

        Como la 91, salvo el valor del dolor imaginado: el
        precio rebajado por el hambre al imaginar.
        """
        if not self.imagined_discount:
            return super()._imagine()
        price = self.effective_pain_price()
        self.imagined_prices.append(price)
        values_outcome = (OUTCOME_VALUE[0], -price) \
            + OUTCOME_VALUE[2:]
        senses = self.action_base
        rewards = {}
        transitions = {}
        for sense in range(senses):
            for action in ACTIONS:
                action_symbol = self.action_base + action + 1
                outcomes = self._renormalized(
                    self.store.predict((sense, action_symbol)),
                    self.outcome_base, len(values_outcome))
                rewards[sense, action] = sum(
                    p * value for p, value in
                    zip(outcomes, values_outcome))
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


class ImaginedDiscountIdentityStoreOrganism(
        ImaginedDiscountMixin, RelationIdentityStoreOrganism):
    """Bayas 107 con la mirada imaginada rebajada."""


class ImaginedDiscountFitnessStoreOrganism(
        ImaginedDiscountMixin, RelationFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

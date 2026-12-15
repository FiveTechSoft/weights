"""Comer vale segun el hambre (ronda 114).

Una frase: saciado comer vale 1; al limite vale el doble,
porque el alivio es el hambre que quita.

La 107 dejo el organismo de bayas con el almacen de la 106
en supervivencia 88,3 % (puerta 90 %) y herencia valor200
-9,68 frente a -5,62 del fresh, nivel 4 en 96,60 comidas
(puerta 100), bytes 3005/3008 e invertido cruzado entero.
Las lineas del nacimiento (108-111) y de la imaginacion
rebajada (112-113) quedaron agotadas. Lo que dejo la 113:
atacar la supervivencia por el hambre misma y no por el
precio del dolor.

Hasta ahora el hambre solo rebajaba el dolor (89: precio
x (1 - hambre)) y empujaba a moverse (90: hambre x 0,3),
pero comer valia siempre 1 en el valor de un paso,
saciado o al limite. En el cuerpo no es asi: comer pone
el hambre a 0, asi que el alivio es el hambre que quita,
y la huella de la 65 ya lo sabia (el evento de comer es
el hambre de antes). La pieza, sin tocar clases
anteriores, sin op nuevo y sin constantes nuevas: en el
valor de un paso comer vale 1 + hambre, es decir se suma
hambre x P(comer | contexto) al valor de cada accion. La
mirada imaginada no cambia (comer imaginado vale 1, doler
-2: imaginar entero, como dejo la 112). La pieza actua
toda la vida, en el entrenamiento del padre y en la
evaluacion del heredero: es una forma de valorar la
comida, no de heredar. Estado vivo, no se serializa.
Parametro hungry_food: True candidato, False es la 107
tal cual (la pieza apagada en el mismo almacen).

Medido en la ronda 114 (4020 pruebas, protocolo de la
86-97 sin ablandar el mundo; puerta de la 77 repetida):
comer segun el hambre cobra vida en el entrenamiento.
Base107 entrenada y evaluada apagada reproduce la 107
cifra a cifra (supervivencia 88,3 %, aptitud 13,72,
valor200 -9,68, nivel 4 96,60, bytes 3005/3008). El
candidato (bono medio hambre x P(comer) 0,0113 en bayas)
sobrevive mucho menos, 66,7 % (puerta 90 %), come 46,13
con 37,05 dolores y aptitud 5,37 sobre el gradiente solo
(-4,77); herencia no pasa (valor200 -10,83 frente a -5,80
del fresh con la misma pieza; dolores200 11,17 frente a
7,70; comidas200 11,50 frente a 9,60 si pasa).
Pieza_apagada, los bytes del candidato evaluados apagados,
sobrevive lo mismo o menos (65,0 %, aptitud 4,53,
valor200 -11,32): el cobro ya venia en el almacen
entrenado valorando la comida con hambre, y en la
evaluacion la pieza apenas compra. Sin clase 61,7 % y
-43,18, clase revuelta 70,0 % y -31,73: la identidad
sigue siendo la causa. El invertido cruza entero (93,3 %,
aptitud 3,58). Nivel 4 queda en 97,07 comidas (puerta
100; nivel 5: 95,08, dolores 1,77/1,27, supervivencia
100 % en ambos; niveles 4+5 aptitud 286,08 frente a
285,29 de base107: en niveles ayuda un poco). Bytes
entrenados 3005/3008 y la 77 entera (estructurada 0,934,
azar 3,381, bytes 924, edicion 100 %/0, vueltas
0,458/0,186). Veredicto negativo bajo la puerta
pre-declarada: supervivencia, herencia y nivel 4 no
cruzan; bytes, invertido y la 77 si. Valorar la comida
con hambre durante el entrenamiento deja un mapa peor,
como rebajar lo imaginado en la 112: lo que el padre
sobrevalora al vivir, el heredero lo paga. Siguiente
pieza que pide: la pieza solo en la evaluacion del
heredero sobre el almacen de la 107, o atacar el hambre
por su ritmo y no por su valor.
"""

from __future__ import annotations

from engine.nano_relation_organism import (
    RelationFitnessStoreOrganism,
    RelationIdentityStoreOrganism)


class HungryFoodMixin:
    """Comer vale 1 + hambre en el valor de un paso."""

    def __init__(self, *args, hungry_food: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.hungry_food = hungry_food
        self.food_bonus_sum = 0.0
        self.food_bonus_n = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   hungry_food: bool = True, **kwargs):
        """Un recien nacido que hereda almacen y duda."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            hungry_food=hungry_food, **kwargs)

    def food_value(self) -> float:
        """Cuanto vale comer con el hambre de ahora."""
        if not self.hungry_food:
            return 1.0
        return 1.0 + self.hunger

    def _action_value(self, action: int) -> float:
        value = super()._action_value(action)
        if not self.hungry_food or self.hunger <= 0.0:
            return value
        context = tuple(self.store.history[-2:]
                        + [self.action_base + action + 1])
        dist = self.store.predict(context)
        bonus = self.hunger * dist[self.outcome_base]
        self.food_bonus_sum += bonus
        self.food_bonus_n += 1
        return value + bonus

    @property
    def mean_food_bonus(self):
        if not self.food_bonus_n:
            return None
        return self.food_bonus_sum / self.food_bonus_n


class HungryFoodIdentityStoreOrganism(
        HungryFoodMixin, RelationIdentityStoreOrganism):
    """Bayas 107; comer vale segun el hambre."""


class HungryFoodFitnessStoreOrganism(
        HungryFoodMixin, RelationFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

"""Comer segun el hambre solo en el heredero (ronda 115).

Una frase: el padre valora la comida como siempre y el
hijo, con hambre, la valora por el alivio que quita.

La 114 probo comer vale 1 + hambre durante toda la vida y
fue negativa (66,7 %; pieza_apagada 65,0 %): el cobro
venia en el almacen entrenado sobrevalorando la comida.
Lo que dejo: la pieza solo en la evaluacion del heredero
sobre el almacen de la 107, o atacar el hambre por su
ritmo. Esta ronda prueba la primera salida, espejo de la
113: entrenar y guardar es la 107 tal cual, byte a byte
(padre con hungry_food apagado); al reconstruir desde
esos mismos bytes, y solo entonces, el heredero suma
hambre x P(comer | contexto) al valor de un paso,
reutilizando la pieza de la 114. Quien no nace de bytes
valora la comida como la 107. Sin constantes nuevas.
Estado vivo, no se serializa; bytes los de la 107.
Parametro eval_hungry_food: True candidato, False es la
107 tal cual desde los mismos bytes.

Medido en la ronda 115 (3960 pruebas, protocolo 86-97;
puerta 77 repetida): encender solo en el heredero cobra
vida en bayas. Base107 desde los mismos bytes reproduce
la 107 cifra a cifra (88,3 %, aptitud 13,72, valor200
-9,68, nivel 4 96,60, bytes 3005/3008). El candidato
(bono medio 0,0106) sobrevive 81,7 % (puerta 90 %), come
52,33 con 41,48 dolores, aptitud 10,20; herencia no pasa
(valor200 -9,75 frente a -5,62; dolores200 10,62 frente
a 7,82; comidas200 11,48 frente a 10,02). Sin clase
55,0 % y -39,60, clase revuelta 60,0 % y -33,50. El
invertido cruza entero (91,7 %, aptitud 0,95). Nivel 4
96,77 (puerta 100), nivel 5 93,80, aptitud 4+5 285,07
frente a 285,29. La 77 entera (0,934, azar 3,381, bytes
924, edicion 100 %/0, vueltas 0,458/0,186). Veredicto
negativo: supervivencia, herencia y nivel 4 no cruzan;
bytes, invertido y la 77 si. Comer segun el hambre queda
agotado en sus dos formas (toda la vida 66,7 %, solo
heredero 81,7 %): sobrevalorar la comida cobra siempre.
Siguiente: atacar el hambre por su ritmo, no su valor.
"""

from __future__ import annotations

from engine.nano_hungry_food import (
    HungryFoodFitnessStoreOrganism,
    HungryFoodIdentityStoreOrganism)


class EvalHungryFoodMixin:
    """Padre 107 apagado; heredero come segun el hambre."""

    def __init__(self, *args, eval_hungry_food: bool = True,
                 **kwargs):
        kwargs.pop("hungry_food", None)
        super().__init__(*args, hungry_food=False, **kwargs)
        self.eval_hungry_food = eval_hungry_food

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   eval_hungry_food: bool = True, **kwargs):
        """Un recien nacido que enciende la pieza al nacer."""
        kwargs.pop("hungry_food", None)
        heir = super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            hungry_food=eval_hungry_food, **kwargs)
        heir.eval_hungry_food = eval_hungry_food
        heir.hungry_food = eval_hungry_food
        return heir


class EvalHungryFoodIdentityStoreOrganism(
        EvalHungryFoodMixin, HungryFoodIdentityStoreOrganism):
    """Bayas 107; solo el heredero come segun el hambre."""


class EvalHungryFoodFitnessStoreOrganism(
        EvalHungryFoodMixin, HungryFoodFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

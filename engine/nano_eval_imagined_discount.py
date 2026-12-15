"""La imaginacion rebajada solo en el heredero.

Una frase: el padre imagina prudente y el hijo arriesga
con hambre sobre el mapa prudente heredado.

La 107 dejo el organismo de bayas con el almacen de la 106
en supervivencia 88,3 % (puerta 90 %) y herencia valor200
-9,68 frente a -5,62 del fresh, nivel 4 en 96,60 comidas
(puerta 100), bytes 3005/3008 e invertido cruzado entero.
La 112 probo rebajar el dolor imaginado como el paso
durante toda la vida y fue negativa (83,3 %, valor200
-9,15, invertido 81,7 %): el cobro venia en el almacen
entrenado imaginando rebajado, y los bytes del candidato
evaluados apagados sobrevivian lo mismo. Lo que dejo: la
pieza solo en la evaluacion del heredero sobre el almacen
de la 107, o atacar la supervivencia por el hambre misma.

La pieza, sin tocar clases anteriores, sin op nuevo y sin
constantes nuevas: entrenar y guardar es la 107 tal cual,
byte a byte (el padre imagina a precio entero, -2); al
reconstruir desde esos mismos bytes, y solo entonces, la
mirada imaginada del heredero cobra el dolor a
-effective_pain_price(), el precio rebajado por el hambre
de ahora, reutilizando la pieza de la 112. Quien no nace
de bytes imagina a precio entero, como la 107. Estado
vivo, no se serializa; los bytes son los de la 107.
Parametro eval_imagined_discount: True candidato (padre
apagado, heredero encendido), False es la 107 tal cual
desde los mismos bytes (la pieza apagada en el mismo
almacen).

Medido en la ronda 113 (3960 pruebas, protocolo de la
86-97 sin ablandar el mundo; puerta de la 77 repetida):
encender solo en el heredero no compra vida. Base107
desde los mismos bytes reproduce la 107 cifra a cifra
(supervivencia 88,3 %, aptitud 13,72, valor200 -9,68,
nivel 4 96,60, bytes 3005/3008).
El candidato (precio imaginado medio 1,64 en bayas)
sobrevive lo mismo, 88,3 % (puerta 90 %), come 50,32 con
40,93 dolores y aptitud 12,62 sobre el gradiente solo
(-4,77); herencia no pasa (valor200 -9,55 frente a -5,62
del fresh; dolores200 10,47 frente a 7,82; comidas200
11,38 frente a 10,02). Sin clase 65,0 % y -39,37, clase
revuelta 78,3 % y -31,50: la identidad sigue siendo la
causa. El invertido deja de cruzar entero (88,3 %,
aptitud 1,92; en la 107 cruzaba con 91,7 %). Nivel 4
queda en 96,53 comidas (puerta 100; nivel 5: 94,22,
dolores 1,67/1,20, supervivencia 100 % en ambos; niveles
4+5 aptitud 285,02 frente a 285,29 de base107). Bytes
entrenados 3005/3008 y la 77 entera (estructurada 0,934,
azar 3,381, bytes 924, edicion 100 %/0, vueltas
0,458/0,186). Veredicto negativo bajo la puerta
pre-declarada: supervivencia, herencia, nivel 4 e
invertido no cruzan; bytes y la 77 si. La linea de la
imaginacion rebajada queda agotada en sus dos formas
(toda la vida cobra en el entrenamiento, solo en el
heredero es neutra en vida y cobra aptitud e invertido).
Siguiente pieza que pide: atacar la supervivencia por el
hambre misma y no por el precio del dolor.
"""

from __future__ import annotations

from engine.nano_imagined_discount import (
    ImaginedDiscountFitnessStoreOrganism,
    ImaginedDiscountIdentityStoreOrganism)


class EvalImaginedDiscountMixin:
    """Padre 107 apagado; heredero con imaginacion rebajada."""

    def __init__(self, *args,
                 eval_imagined_discount: bool = True, **kwargs):
        kwargs.pop("imagined_discount", None)
        super().__init__(*args, imagined_discount=False, **kwargs)
        self.eval_imagined_discount = eval_imagined_discount

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   eval_imagined_discount: bool = True, **kwargs):
        """Un recien nacido que enciende la pieza al nacer."""
        kwargs.pop("imagined_discount", None)
        heir = super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            imagined_discount=eval_imagined_discount, **kwargs)
        heir.eval_imagined_discount = eval_imagined_discount
        heir.imagined_discount = eval_imagined_discount
        return heir


class EvalImaginedDiscountIdentityStoreOrganism(
        EvalImaginedDiscountMixin,
        ImaginedDiscountIdentityStoreOrganism):
    """Bayas 107; solo el heredero imagina rebajado."""


class EvalImaginedDiscountFitnessStoreOrganism(
        EvalImaginedDiscountMixin,
        ImaginedDiscountFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

"""Nacer sin la rebaja del dolor hasta que el mundo confirme.

Una frase: el heredero arriesga a precio entero hasta que
come por primera vez en su propio cuerpo.

La 107 dejo el organismo de bayas con el almacen de la 106
en supervivencia 88,3 % (puerta 90 %) y herencia valor200
-9,68 frente a -5,62 del fresh: el heredero come algo mas
que el recien nacido sin herencia y se duele mucho mas
pronto. La 108 gasto el sitio que sobra (negativa) y la
109 heredo solo las reglas (negativa, supervivencia
70,0 %). Quedaba la ultima pieza que dejo la 97: que el
recien nacido nazca sin la rebaja del dolor hasta que el
mundo lo confirme.

La pieza, sin tocar clases anteriores y sin op nuevo:
entrenar y guardar es la 107 tal cual, byte a byte, con la
rebaja de la 89 durante el entrenamiento del padre. Al
reconstruir desde los mismos bytes, el heredero elige con
el precio del dolor entero (pain_value, sin multiplicar
por 1 - hambre) hasta que el mundo lo confirma, y desde
entonces la rebaja de la 89 actua como siempre para el
resto de su vida. Confirmacion exacta, declarada antes de
medir en round110/PLAN.md: la primera comida propia del
heredero (ate=True en live_one_step tras nacer de bytes),
el primer alivio que el mundo da a este cuerpo. Hasta
comer, el mapa heredado no ha dado de comer a este cuerpo
y arriesgar duele a precio entero; tras comer, hay comida
alcanzable confirmada y la rebaja que compra riesgo con
hambre entra en vigor. Sin constantes nuevas: un hecho
binario de la experiencia, sin umbral ni contador. La
mirada imaginada de la 91 no cambia (su valor imaginado
del dolor ya era -2 sin rebaja). El estado de confirmacion
es vivo y no se serializa: cada heredero nace sin
confirmar. Quien no nace de bytes (el que entrena y el
fresh) conserva la rebaja desde el principio, como en la
107. Parametro discount_birth: "confirm" candidato,
"always" es la 107 tal cual desde los mismos bytes (la
pieza apagada en el mismo almacen), "never" heredero sin
rebaja nunca, atribucion de si confirmar compra.

Medido en la ronda 110 (3660 pruebas, protocolo de la
86-97 sin ablandar el mundo; puerta de la 77 repetida):
confirmar llega demasiado pronto para mover el dolor
temprano. Base107 desde los mismos bytes reproduce la 107
cifra a cifra (supervivencia 88,3 %, aptitud 13,72,
valor200 -9,68, nivel 4 96,60, bytes 3005/3008). El
candidato confirma en el paso 17,27 de media en bayas
(98,3 % confirma; niveles 4/5 pasos 8,43/10,12, todos
confirman) y sobrevive lo mismo, 88,3 % (puerta 90 %),
come 51,38 con 40,78 dolores y aptitud 13,98 sobre el
gradiente solo (-4,77). La herencia mejora algo y no pasa
(valor200 -9,25 frente a -5,62 del fresh y -9,68 de
base107; dolores200 10,45 frente a 7,82 y 10,63;
comidas200 11,65 frente a 10,02 si pasa). Sin rebaja
nunca, desde los mismos bytes, el heredero se duele poco
pronto (dolores200 6,98, valor200 -5,83, casi el fresh)
pero muere de hambre evitando: supervivencia 3,3 %,
aptitud -7,10, bajo el gradiente. Sin clase 46,7 % y
-36,93, clase revuelta 71,7 % y -29,47: la identidad
sigue siendo la causa. El invertido cruza entero (91,7 %,
aptitud 2,68, como base107). Nivel 4 queda en 96,60
comidas (puerta 100; nivel 5: 94,27, dolores 1,67/1,17,
supervivencia 100 % en ambos; niveles 4+5 aptitud 285,20
frente a 285,29 de base107). Bytes entrenados 3005/3008
y la 77 entera (estructurada 0,934, azar 3,381, bytes
924, edicion 100 %/0, vueltas 0,458/0,186). Veredicto
negativo bajo la puerta pre-declarada: supervivencia,
herencia y nivel 4 no cruzan; bytes, invertido y la 77
si. Con esta, las tres piezas que dejo la 97 quedan
probadas y negativas (108 sitio, 109 solo reglas, 110
rebaja confirmada): el dolor temprano del heredero no
viene de cuanto hereda ni de cuando arriesga, y la rebaja
es la causa de la vida que hay. Siguiente pieza que pide:
que la confirmacion exija mas que una comida, o atacar
la supervivencia por otro frente que no sea el nacimiento.
"""

from __future__ import annotations

from engine.nano_relation_organism import (
    RelationFitnessStoreOrganism,
    RelationIdentityStoreOrganism)

DISCOUNT_BIRTHS = ("confirm", "always", "never")


class ConfirmedDiscountMixin:
    """Organismo 107 cuyo heredero espera confirmacion."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # quien no nace de bytes vive como en la 107
        self.discount_birth = "always"
        self.discount_confirmed = True
        self.confirm_step = None

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   discount_birth: str = "confirm", **kwargs):
        """Un recien nacido que hereda sin la rebaja puesta."""
        if discount_birth not in DISCOUNT_BIRTHS:
            raise ValueError(
                f"nacimiento desconocido: {discount_birth!r}")
        org = super().from_bytes(data, seed=seed,
                                 epsilon=epsilon, learn=learn,
                                 **kwargs)
        org.discount_birth = discount_birth
        org.discount_confirmed = discount_birth == "always"
        org.confirm_step = None
        return org

    def effective_pain_price(self) -> float:
        """Precio entero hasta confirmar; luego, la 89."""
        if not self.discount_confirmed:
            return self.pain_value
        return super().effective_pain_price()

    def live_one_step(self, sense: tuple, action: int,
                      ate: bool, hurt: bool,
                      approach: int = 0) -> None:
        super().live_one_step(sense, action, ate, hurt,
                              approach)
        if ate and not self.discount_confirmed \
                and self.discount_birth == "confirm":
            # el mundo confirma: primera comida propia
            self.discount_confirmed = True
            self.confirm_step = self.steps


class ConfirmedDiscountIdentityStoreOrganism(
        ConfirmedDiscountMixin, RelationIdentityStoreOrganism):
    """Bayas 107 naciendo sin rebaja hasta confirmar."""

    keep_kind = True


class ConfirmedDiscountFitnessStoreOrganism(
        ConfirmedDiscountMixin, RelationFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

    keep_kind = False

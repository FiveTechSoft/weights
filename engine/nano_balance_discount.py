"""Confirmacion por balance: la rebaja entra en positivo.

Una frase: el heredero arriesga a precio entero hasta que
sus comidas propias pesan mas que sus dolores propios.

La 107 dejo el organismo de bayas con el almacen de la 106
en supervivencia 88,3 % (puerta 90 %) y herencia valor200
-9,68 frente a -5,62 del fresh. Las tres piezas que dejo
la 97 quedaron probadas y negativas: 108 gastar el sitio
que sobra, 109 heredar solo las reglas y 110 nacer sin la
rebaja del dolor hasta la primera comida propia, que
confirmo en el paso 17,27 de media, demasiado pronto para
mover el dolor temprano (sin rebaja nunca, valor200 -5,83
pero supervivencia 3,3 %: muere evitando). La 110 dejo
pedido que la confirmacion exigiera mas que una comida.

La pieza, sin tocar clases anteriores y sin op nuevo:
entrenar y guardar es la 107 tal cual, byte a byte, con la
rebaja de la 89 durante el entrenamiento del padre. Al
reconstruir desde los mismos bytes, el heredero elige con
el precio del dolor entero (pain_value, sin multiplicar
por 1 - hambre) hasta que su propia experiencia queda en
positivo, y desde entonces la rebaja de la 89 actua como
siempre para el resto de su vida. Confirmacion exacta,
declarada antes de medir en round111/PLAN.md: el primer
paso tras nacer de bytes en el que las comidas propias
acumuladas superan estrictamente a los dolores propios
acumulados. Una comida puede ser suerte; que el alivio
acumulado pese mas que el dolor acumulado es que este
mundo, para este cuerpo, da mas de lo que quita. Sin
constantes nuevas: el balance entre dos conteos de la
experiencia, sin umbral numerico. La mirada imaginada de
la 91 no cambia (su valor imaginado del dolor ya era -2
sin rebaja). El estado es vivo y no se serializa: cada
heredero nace sin confirmar y con el balance a cero.
Quien no nace de bytes (el que entrena y el fresh)
conserva la rebaja desde el principio, como en la 107.
Parametro discount_birth: "balance" candidato, "always"
es la 107 tal cual desde los mismos bytes (la pieza
apagada en el mismo almacen), "confirm" es la 110 tal cual
desde los mismos bytes y "never" heredero sin rebaja
nunca, atribuciones de si exigir balance compra.

Medido en la ronda 111 (3720 pruebas, protocolo de la
86-97 sin ablandar el mundo; puerta de la 77 repetida):
exigir balance retrasa la rebaja y cobra vida. Base107
desde los mismos bytes reproduce la 107 cifra a cifra
(supervivencia 88,3 %, aptitud 13,72, valor200 -9,68,
nivel 4 96,60, bytes 3005/3008) y primera_comida
reproduce la 110 (88,3 %, 13,98, valor200 -9,25, confirma
en el paso 17,27). El candidato confirma en el paso 27,37
de media en bayas y solo confirma el 90,0 % (niveles 4/5
pasos 8,50/10,32, confirman todos) y sobrevive menos,
80,0 % (puerta 90 %), come 47,45 con 37,35 dolores y
aptitud 12,75 sobre el gradiente solo (-4,77). La
herencia mejora sobre base107 y la 110 y no pasa
(valor200 -8,45 frente a -5,62 del fresh; dolores200 9,75
frente a 7,82; comidas200 11,05 frente a 10,02 si pasa):
el dolor temprano baja algo y la vida baja mas, porque
el 10 % que nunca queda en positivo vive sin rebaja y
muere evitando, como el sin_rebaja_nunca (3,3 %,
valor200 -5,83). Sin clase 50,0 % y -37,67, clase
revuelta 71,7 % y -27,65: la identidad sigue siendo la
causa. El invertido cruza entero (91,7 %, aptitud 2,85).
Nivel 4 queda en 96,60 comidas (puerta 100; nivel 5:
94,27, dolores 1,67/1,17, supervivencia 100 % en ambos;
niveles 4+5 aptitud 285,20 frente a 285,29 de base107).
Bytes entrenados 3005/3008 y la 77 entera (estructurada
0,934, azar 3,381, bytes 924, edicion 100 %/0, vueltas
0,458/0,186). Veredicto negativo bajo la puerta
pre-declarada: supervivencia, herencia y nivel 4 no
cruzan; bytes, invertido y la 77 si. Exigir mas que una
comida mueve el dolor temprano en la direccion pedida y
cobra mas vida de la que compra: la linea de la
confirmacion al nacer queda agotada en sus dos formas.
Siguiente pieza que pide: atacar la supervivencia por
otro frente que no sea el nacimiento.
"""

from __future__ import annotations

from engine.nano_relation_organism import (
    RelationFitnessStoreOrganism,
    RelationIdentityStoreOrganism)

DISCOUNT_BIRTHS = ("balance", "always", "confirm", "never")


class BalanceDiscountMixin:
    """Organismo 107 cuyo heredero espera balance positivo."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # quien no nace de bytes vive como en la 107
        self.discount_birth = "always"
        self.discount_confirmed = True
        self.confirm_step = None
        self.meals_seen = 0
        self.pains_seen = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   discount_birth: str = "balance", **kwargs):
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
        org.meals_seen = 0
        org.pains_seen = 0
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
        if ate:
            self.meals_seen += 1
        if hurt:
            self.pains_seen += 1
        if self.discount_confirmed:
            return
        if self.discount_birth == "confirm" and ate:
            # la 110: la primera comida propia confirma
            self.discount_confirmed = True
            self.confirm_step = self.steps
        elif self.discount_birth == "balance" \
                and self.meals_seen > self.pains_seen:
            # el mundo confirma: alivio acumulado en positivo
            self.discount_confirmed = True
            self.confirm_step = self.steps


class BalanceDiscountIdentityStoreOrganism(
        BalanceDiscountMixin, RelationIdentityStoreOrganism):
    """Bayas 107 naciendo sin rebaja hasta balance positivo."""

    keep_kind = True


class BalanceDiscountFitnessStoreOrganism(
        BalanceDiscountMixin, RelationFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

    keep_kind = False

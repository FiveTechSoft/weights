"""El peligro sentido separa el significado (ronda 133).

Una frase: en cuanto el peligro cruza la membrana, el
segundo hueco ya no es clase y el bit deja de mandar.

La 132 hizo viajar el conteo de la epoca en 4 bytes
contados y el heredero nacio sabiendo: supervivencia
100 %, 120,05 comidas, 0,38 dolores, aptitud 169,28,
herencia entera (valor200 23,20 frente a 17,68,
comidas200 23,90 frente a 19,68, dolores200 0,350
frente a 1,000), nivel 4 107,53, invertido 100 %
aptitud 170,40, bytes 2987/3012 y la 77 entera;
veredicto positivo, la puerta de bayas cruzada entera
por primera vez. Lo que cobra, declarado: el bit
heredado manda tambien donde "cerca" no es clase;
nivel 4 bajo de 113,12 a 107,53 y nivel 5 sigue caido
(32,08 comidas frente a 94,28 base107, aptitud 4+5
229,78 frente a 285,29). La propia 132 pidio separar
el significado del segundo hueco por mundo sentido
para que el bit que viaja no cobre en los niveles, o
subir el mundo para obligar a componer. Subir el
mundo componiendo lado y clase en el anillo resulto
letal por geometria en una comprobacion de humo: la
mas cercana de cada lado es venenosa a la vez y el
organismo oscila en el antipodo hasta morir de
hambre, tambien con los signos correctos escritos a
mano; un mundo donde ni sabiendo la ley se puede
vivir no mide composicion, y queda anotado para no
repetirlo igual.

La pieza, sobre la 132 sin tocar clases anteriores,
sin op nuevo, sin constantes nuevas y sin bytes
nuevos, separa el significado por lo sentido: en
bayas el peligro nunca cruza la membrana (siempre 0)
y el segundo hueco es clase; en los niveles 4/5 el
peligro patrulla junto a la comida y cruza la
membrana cuando esta cerca, y ahi el segundo hueco
es "cerca", no clase. Organismo de la 132 entero y
una sola cosa cambia: en cuanto el peligro se siente
en esta vida, el bit deja de mandar al elegir y de
contar desenlaces en esta vida. El cerrojo es estado
vivo y no viaja en los bytes: el heredero nace sin
cerrojo y en bayas, donde el peligro nunca se siente,
el bit manda y cuenta como la 132 entera. En el
entrenamiento mixto el peligro aparece en las fases
4/5, asi que el conteo que viaja queda congelado en
el bit limpio de bayas en vez de seguir contando
"cerca" en los niveles. Parametro
danger_silences_bit: True candidato, False es la 132
tal cual, con bytes identicos en ambos casos. Sin
clase inerte, congelado no cuenta pero el cerrojo si
silencia al elegir, fresh nace sin cerrojo. Riesgos
declarados antes de medir: el heredero en nivel 4/5
nace sin cerrojo y el bit manda hasta el primer
peligro sentido; silenciar el bit en los niveles
puede devolver el nivel 4 hacia base107 (96,60), bajo
la puerta de 100, si lo que compraba ahi era el bit
leyendo "cerca"; en un mundo de bayas con peligro de
verdad el bit se silenciaria para siempre en esa
vida, limite declarado de la pieza.

Medido en la ronda 133 (4560 pruebas, protocolo 86-97;
puerta 77 repetida): separar el significado cura el
nivel 5 y casi todo lo demas, pero el nivel 4 cae por
1,42 comidas. Base132 apagada reproduce la 132 cifra a
cifra (100 %, aptitud 169,28, valor200 23,20,
dolores200 0,350, nivel 4 107,53, nivel 5 32,08, bytes
2987/3012) y base107 la 107 (88,3 %, 13,72, -9,68,
96,60, 94,28, 3005/3008). El candidato entrena mejor
que base132 (589,73 comidas y 12,02 dolores frente a
541,00 y 14,10, muertes 3,63 frente a 3,73): el cerrojo
cierra en el latido 4005 del entrenamiento, al empezar
la fase 4, y el conteo que viaja queda congelado en el
bit limpio de bayas ([219,83, 0, 0, 1,98], heredero
nace con share [+1, -1], signos 60/60). En bayas
sobrevive 100 % (puerta 90 %), come 120,43 con 0,08
dolores y aptitud 170,27, sobre base132 y sobre el
fresh con la pieza (86,7 %, 102,57, 1,02, 143,87);
pieza_apagada desde sus bytes cae a 70,0 % y -0,80:
la regla es causa de la vida comprada. Herencia entera
y con mas margen: valor200 23,78 frente a 17,68,
comidas200 23,88 frente a 19,68 y dolores200 0,050
frente a 1,000. Invertido cruza entero e identico a la
132 (100 %, 120,47, 0,03, 170,40). Bytes 2996/3012 sin
bytes nuevos y la 77 entera (0,934, azar 3,381, bytes
924, edicion 100 %/0, vueltas 0,458/0,186). Sin clase
56,7 % y -40,33; clase revuelta 0,0 % y -1,00. Nivel 5
se cura entero: 94,08 comidas (puerta nueva 90) frente
a 32,08 base132 y 94,28 base107, supervivencia 100 %,
con solo 9,12 aplicaciones del bit antes del primer
peligro sentido en el latido 9,12; aptitud 4+5 285,56
frente a 229,78 base132 y 285,29 base107. Pero nivel 4
cae: 98,58 comidas frente a puerta 100 y 107,53
base132, con 6,40 aplicaciones antes del cerrojo en el
latido 6,40; el riesgo declarado se cumple ahi, lo que
compraba en el nivel 4 era el bit leyendo "cerca"
donde el olor dice verdad, y silenciarlo lo devuelve
hacia base107 (96,60). Veredicto negativo bajo la
puerta pre-declarada: solo el nivel 4 no cruza;
supervivencia, herencia entera, nivel 5, bytes,
invertido y la 77 si. Siguiente pieza que pide: dos
conteos por mundo sentido, bit de clase y bit de
"cerca" cada uno viajando en los bytes, para que en
los niveles mande el suyo sin cobrar en bayas; o un
cerrojo que distinga el nivel donde el olor miente.
"""

from __future__ import annotations

from engine.nano_traveling_epoch_bit import (
    TravelingEpochBitFitnessStoreOrganism,
    TravelingEpochBitIdentityStoreOrganism)


class DangerSilencedBitMixin:
    """Sentido el peligro, el bit calla en esta vida."""

    def __init__(self, *args,
                 danger_silences_bit: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.danger_silences_bit = danger_silences_bit
        # cerrojo vivo: no viaja en los bytes, el
        # heredero nace sin el
        self.danger_sensed = False
        self.first_danger_step = None

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   danger_silences_bit: bool = True,
                   **kwargs):
        """Un recien nacido: hereda el bit, no el cerrojo."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            danger_silences_bit=danger_silences_bit,
            **kwargs)

    def _latch(self, sense: tuple) -> None:
        if self.danger_silences_bit and sense[2] != 0 \
                and not self.danger_sensed:
            self.danger_sensed = True
            self.first_danger_step = self.steps

    def act(self, sense: tuple) -> int:
        self._latch(sense)
        applied = self.kind_bit_applied
        action = super().act(sense)
        if self.danger_silences_bit and self.danger_sensed:
            # silenciado no cuenta como aplicacion
            self.kind_bit_applied = applied
        return action

    def kind_bit_bonus(self, action: int) -> float:
        if self.danger_silences_bit and self.danger_sensed:
            return 0.0
        return super().kind_bit_bonus(action)

    def live_one_step(self, sense: tuple, action: int,
                      ate: bool, hurt: bool,
                      approach: int = 0) -> None:
        self._latch(sense)
        if self.danger_silences_bit and self.danger_sensed:
            # ni contar ni reiniciar la epoca donde el
            # segundo hueco no es clase
            own = self.own_kind_bit
            self.own_kind_bit = False
            try:
                super().live_one_step(
                    sense, action, ate, hurt, approach)
            finally:
                self.own_kind_bit = own
            return
        super().live_one_step(sense, action, ate, hurt,
                              approach)


class DangerSilencedBitIdentityStoreOrganism(
        DangerSilencedBitMixin,
        TravelingEpochBitIdentityStoreOrganism):
    """Bayas 132 con el bit silenciado por el peligro."""


class DangerSilencedBitFitnessStoreOrganism(
        DangerSilencedBitMixin,
        TravelingEpochBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

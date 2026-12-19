"""La ley cambia en vida: el ayuno duda tambien de lo
vivido (ronda 141).

Una frase: lo que alimentaba ayer envenena hoy, y el
ayuno sostenido es la duda sentida tambien sobre lo
confirmado.

La 140 cruzo la puerta entera tambien en el mundo
clase x lado (heredero 95,0 % y 83,20 comidas, fresh
96,7 %, bayas 100 %, herencia entera, nivel 4 108,60,
nivel 5 90,77) y pidio subir el mundo otra vez para
obligar a componer mas, con la puerta entera como
no-regresion. La cadena elige la ley que cambia en
vida: ChangingSideKindWorld es el mundo clase x lado de
la 138 sin cambio en lo sentido ni en la geometria,
pero la ley se invierte una vez en vida, a mitad de la
vida medida (latido 500 de 1000). Nadie avisa al
organismo; solo los desenlaces cambian.

La pieza, sobre la 140 sin tocar clases anteriores, sin
op nuevo, sin constantes nuevas y sin bytes nuevos,
declarada antes de medir en round141/PLAN.md: en la 140
la duda por ayuno solo callaba la celda sin confirmar,
"lo vivido manda entero tambien hambriento"; si la ley
cambia, lo vivido caduca y la celda confirmada manda
entera en contra. Aqui, en cuanto el ayuno alcanza el
ritmo ya existente (50 latidos, el de escribir reglas
desde la 78), la celda de clase x lado calla del todo
(bonus 0) este confirmada o no, hasta comer, que
reinicia el ayuno. Sin ayuno sostenido todo es la 140:
sin confirmar rebajada x(1-hambre), confirmada entera.
Tras el cerrojo de peligro manda el bit de "cerca"
(134-137) sin cambio. Parametro
fasting_doubt_confirmed: True candidato, False es la
140 tal cual con bytes identicos. Sin clase inerte,
congelado no cuenta ni ayuna. Nadie dice que la ley
cambio ni cuando: el ayuno lo siente el cuerpo. Riesgos
declarados antes de medir: la 140 tal cual puede ya
cruzar el mundo nuevo (el dolor reinicia la epoca de la
celda perseguida y rodear expone al otro lado), y si
cruza igual la pieza es neutra y se declara; callar lo
confirmado puede cobrar donde el ayuno es legitimo;
entrenando ayunar 50 latidos pasa y cambia el almacen
que viaja; comer reinicia el ayuno y la trampa puede
repetirse por episodios; un solo cambio brusco, la ley
que deriva queda fuera.

Medido en la ronda 141 (5640 pruebas, protocolo 86-97
mas clase x lado y ley cambiante; puerta 77 repetida):
la pieza compra vida en el mundo nuevo pero no cruza.
Base140 apagada reproduce la 140 cifra a cifra (bayas
100 %, 120,28 comidas, 0,05 dolores, aptitud 170,18,
valor200 23,65, dolores200 0,017, nivel 4 108,60,
nivel 5 90,77, clase x lado 95,0 % y 83,20 comidas,
bytes 3007/3024) y base107 la 107 (88,3 %, 51,22,
40,83, 13,72, -9,68, 96,60, 94,28, 3009/3012). El
candidato entrena mucho mejor (677,82 comidas, 14,98
dolores, 0 muertes frente a 550,33, 11,93 y 5,35
base140; celda confirmada callada al entrenar 4,93
latidos de media, ayuno maximo 52,85) y la puerta
vieja cruza: bayas 100 %, 120,38 comidas, 0,13
dolores, aptitud 170,12, herencia entera (valor200
23,65 frente a 8,52 del fresh, comidas200 23,85
frente a 12,88, dolores200 0,100 frente a 2,183;
declarado que el fresh en bayas cae a 75,0 % frente a
86,7 % en la 137: callar lo confirmado tambien cobra
al fresh hambriento), nivel 4 108,67, nivel 5 90,00
exactos frente a puerta 90 (90,77 base140), invertido
entero (100 %, 120,60, 0,25, 170,10), bytes
3017/3024 sin bytes nuevos, la 77 entera (0,934, azar
3,381, bytes 924, edicion 100 %/0, vueltas
0,458/0,186), clase x lado heredero 91,7 %, 81,05
comidas, 2,07 dolores (95,0 % base140: la pieza cobra
un poco donde la ley no cambia). En el mundo ley
cambiante el heredero sobrevive 76,7 % (puerta 90 %),
come 65,17 (puerta 60) con 5,62 dolores (puerta 10),
aptitud 92,27, signos de la ley ya invertida 46/60,
ayuno maximo 72,03 latidos y 33,80 latidos con la
confirmada callada; base140 muere entero (0 %, 39,08
comidas, ayuno maximo 157,5: lo confirmado caducado
atrapa hasta morir), pieza_apagada 36,7 % y 43,57
dolores, sin_clase 38,3 %, clase_revuelta 31,7 %,
gradiente 38,3 %. El fresh sobrevive 75,0 %, 66,10
comidas, 6,08 dolores, signos 45/60; ley que nace
invertida heredero 73,3 % y fresh 71,7 %. Veredicto
NEGATIVO bajo la puerta pre-declarada: solo la
supervivencia en el mundo nuevo, heredero y fresh, no
cruza; todo lo demas si. Dudar de lo vivido tras ayunar
es la causa de la vida comprada (0 % a 76,7 %), pero
50 latidos de ayuno llegan tarde para una de cada
cuatro vidas: comer reinicia el ayuno y la trampa se
repite por episodios, como se declaro. Siguiente pieza
que pide: que la confirmacion caduque sin desenlace
(la celda no probada en mucho tiempo vuelve a sin
confirmar y manda rebajada antes de ayunar), o duda
por contradiccion sentida que acorte el ayuno cuando
los desenlaces desmienten lo confirmado.
"""

from __future__ import annotations

from engine.nano_fasting_doubt_bit import (
    FASTING_DOUBT_STEPS,
    FastingDoubtBitFitnessStoreOrganism,
    FastingDoubtBitIdentityStoreOrganism)
from engine.nano_side_kind_bit import SideKindWorld
from engine.seed_organism import Organism


class ChangingSideKindWorld(SideKindWorld):
    """Clase x lado cuya ley se invierte en vida.

    Lo sentido y la geometria son los de la 138; en el
    latido flip_step la ley se invierte y sigue invertida
    el resto de la vida. Nadie avisa al organismo.
    """

    def __init__(self, seed: int = 0, size: int = 21,
                 flip: bool = False,
                 shuffle_kind: bool = False,
                 flip_step: int = 500):
        super().__init__(seed=seed, size=size, flip=flip,
                         shuffle_kind=shuffle_kind)
        self.flip_step = flip_step
        self.steps = 0

    def step(self, organism: Organism) -> None:
        self.steps += 1
        if self.steps == self.flip_step:
            self.flip = not self.flip
        super().step(organism)


class FastingDoubtConfirmedMixin:
    """El ayuno calla tambien la celda confirmada."""

    def __init__(self, *args,
                 fasting_doubt_confirmed: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.fasting_doubt_confirmed = \
            fasting_doubt_confirmed
        # latidos con celda confirmada callada por ayuno;
        # estado vivo, no viaja en los bytes
        self.fasting_confirmed_silenced = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   fasting_doubt_confirmed: bool = True,
                   **kwargs):
        """Nace sin ayuno: la duda se gana viviendo."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            fasting_doubt_confirmed=fasting_doubt_confirmed,
            **kwargs)

    def kind_bit_bonus(self, action: int) -> float:
        if not self.fasting_doubt_confirmed \
                or not self.fasting_doubt_bit \
                or self.fasting_steps < FASTING_DOUBT_STEPS:
            return super().kind_bit_bonus(action)
        if not self._side_active():
            # tras el cerrojo de peligro manda el bit de
            # "cerca" de la 134-137, como en la 138-140
            return super().kind_bit_bonus(action)
        if not self.store.history:
            return 0.0
        sense = self.store.history[-1]
        if sense >= 6:
            return super().kind_bit_bonus(action)
        direction = sense // 2 - 1
        if direction == 0 or action == 0:
            return 0.0
        side = 1 if direction > 0 else 0
        kind = sense % 2
        if not self.side_cell_confirmed[side][kind]:
            # sin confirmar ya calla en la 140
            return super().kind_bit_bonus(action)
        # ayuno sostenido: lo vivido puede haber caducado,
        # la celda confirmada calla hasta comer
        if action == direction:
            self.fasting_confirmed_silenced += 1
        return 0.0


class ChangingLawBitIdentityStoreOrganism(
        FastingDoubtConfirmedMixin,
        FastingDoubtBitIdentityStoreOrganism):
    """Bayas 140 con duda por ayuno sobre lo confirmado."""


class ChangingLawBitFitnessStoreOrganism(
        FastingDoubtConfirmedMixin,
        FastingDoubtBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

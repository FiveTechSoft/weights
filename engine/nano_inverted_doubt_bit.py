"""La duda invierte lo no probado (ronda 143).

Una frase: si la ley es una y una celda mintio, las
demas no quedan en blanco, mienten al reves.

La 142 sintio la contradiccion, perseguir la celda que
alimentaba y que duela, desconfirmo las cuatro celdas
a la vez y callo lo no probado hasta probarlo. Compro
la vida sin esperar al ayuno (ley cambiante heredero
76,7 % a 90,0 % exactos, fresh 75,0 % a 86,7 %) pero
no cruzo entero: el fresh quedo en 86,7 % frente a
puerta 90 % y el nivel 5 cayo a 89,92 por 0,08, porque
la contradiccion tambien se siente entrenando al
cambiar de fase (el segundo hueco es "cerca" en
niveles 2/3 y clase en bayas, alias de la 129) y el
almacen que viaja cambia. La propia 142 pidio separar
el significado del segundo hueco por mundo sentido o
que la confirmacion caduque sin desenlace. Una
comprobacion de humo (10 semillas, solo entrenamiento
de la 142, sin puerta medida) mostro que las
contradicciones de fase tambien son unanimes, la celda
"cerca" acumula decenas de comidas sin un dolor antes
de que en bayas esa misma celda envenene, asi que
exigir unanimidad no separa el significado. Lo que el
frente pide es otra cosa: en la 142 la duda calla lo no
probado y deja mandar al almacen y al gradiente, que
empujan hacia la baya cercana aunque envenene por ese
lado (pieza_apagada 40,0 % en ley cambiante). Callar
tira la informacion de la contradiccion; invertirla
la usa.

La pieza, sobre la 142 sin tocar clases anteriores,
sin op nuevo, sin constantes nuevas y sin bytes
nuevos, declarada antes de medir en round143/PLAN.md:
todo es la 142 hasta la contradiccion sentida, que
desconfirma las cuatro celdas a la vez y abre la duda.
Mientras dure la duda, la celda sin confirmar no
calla: manda invertida entera, bonus -0,3 por cuota
hacia lo sentido y +0,3 por cuota alejandose, la misma
dosis entera de la celda confirmada (139) con el signo
al reves. La celda probada tras la duda se confirma
con su desenlace y manda entera con su cuota ya
reiniciada por epoca (131), como en la 142; la duda se
cierra cuando las cuatro vuelven a estar confirmadas.
El ayuno sostenido sigue callando (140/141): a los 50
latidos sin comer la celda calla este confirmada o no
e invertida o no, hasta comer; la inversion no manda
hambriento sin fin. Sin contradiccion todo es la 142
cifra a cifra. Tras el cerrojo de peligro manda el bit
de "cerca" (134-137) sin cambio. Parametro
inverted_doubt_bit: True candidato, False es la 142
tal cual con bytes identicos. Sin clase inerte,
congelado no duda; estado vivo, no viaja en los bytes,
el heredero nace sin duda. Nadie dice que la ley se
invirtio: lo que alimentaba dolio, y lo demas se lee
al reves hasta probarlo. Riesgos declarados antes de
medir: si solo una celda cambio y no la ley entera,
invertir las demas las vuelve falsas, la pieza supone
que la ley es una y se invierte entera; en mundos con
ruido una contradiccion minoritaria invertiria celdas
buenas enteras, dosis mayor que callarlas, los mundos
medidos son deterministas en la celda y se declara;
entrenando, la contradiccion de fase invierte las
celdas "cerca" en bayas y puede comprar o cobrar en
el almacen que viaja, con el nivel 5 cruzando por
-0,08 en la 142; clase_revuelta invierte azar y no
debe cruzar.

Medido en la ronda 143 (5640 pruebas, protocolo 86-97
mas clase x lado y ley cambiante; puerta 77 repetida):
invertir compra donde callar dejaba mandar al almacen,
pero no cruza entero. Base142 apagada reproduce la 142
cifra a cifra (bayas 100 %, 120,43 comidas, 0,18
dolores, aptitud 170,07, valor200 23,55, nivel 4
108,75, nivel 5 89,92, clase x lado 90,0 % y 79,05
comidas, ley cambiante 90,0 % y 78,30 comidas, bytes
3016/3024) y base107 la 107 (88,3 %, 51,22, 40,83,
13,72, -9,68, 96,60, 94,28, 3009/3012). Entrenando la
inversion cobra: 3,0 contradicciones de fase y 890,12
latidos invertidos de media, entrena mucho peor que
base142 (532,53 comidas, 14,32 dolores, 0,10 muertes
frente a 671,35, 15,13 y 0), porque en bayas las
celdas "cerca" invertidas guian al reves de la clase;
aun asi el almacen que viaja no cobra en la puerta
vieja. Bayas 100 %, 119,78 comidas, 0,47 dolores,
aptitud 168,85, herencia entera (valor200 22,75 frente
a 8,52 del fresh, comidas200 23,62 frente a 12,88,
dolores200 0,433 frente a 2,183), nivel 4 108,68,
nivel 5 90,00 exactos (89,92 base142: la inversion
heala el 0,08), invertido entero (100 %, 120,57, 0,28,
170,00), bytes 3020/3024 sin bytes nuevos, la 77
entera (0,934, azar 3,381, bytes 924, edicion 100 %/0,
vueltas 0,458/0,186), clase x lado heredero 90,0 %
exactos, 80,92 comidas, 2,03 dolores, signos 54/60.
Mundo ley cambiante: heredero cruza entero, 90,0 %
exactos, 80,43 comidas, 2,93 dolores, aptitud 119,57,
0,90 contradicciones y 62,95 latidos invertidos de
media, ayuno maximo 53,10 frente a 58,87 base142;
pieza_apagada 38,3 % y 43,87 dolores, sin_clase
38,3 %, clase_revuelta 36,7 % con 6,52 contradicciones
sin ley que aprender, gradiente 38,3 %. Declarado: los
signos de celda al cerrar son 0/60, lo invertido guia
sin probarse y las cuotas guardadas nunca se reescriben
a la ley nueva, la duda queda abierta guiando al reves.
Fresh no cruza: 88,3 % (puerta 90 %, una semilla),
81,03 comidas, 3,17 dolores, 0,88 contradicciones y
64,43 latidos invertidos, desde 86,7 % en la 142; el
fresh en clase x lado sin cambio de ley tambien vive
88,3 %, muere aprendiendo antes de que la ley cambie,
no por el cambio. Ley que nace invertida heredero
91,7 % y 80,10 comidas, fresh 95,0 %. Veredicto
NEGATIVO bajo la puerta pre-declarada: solo el fresh en
ley cambiante no cruza, por una semilla; todo lo demas
si, nivel 5 y heredero exactos. Invertir lo no probado
es la causa de lo comprado (fresh 86,7 % a 88,3 %,
dolores del heredero 4,05 a 2,93, nivel 5 89,92 a
90,00) y cobra entrenando donde el hueco cambia de
significado. Siguiente pieza que pide: la contradiccion
ya manda en el cambio de ley, el ayuno que calla lo
confirmado (141) cobra al fresh aprendiendo (fresh en
clase x lado 96,7 % en la 139, 88,3 % desde la 141);
retirar o rebajar ese silencio y medir si la puerta se
mantiene, o escribir lo invertido en las cuotas para
que la duda se cierre.
"""


from __future__ import annotations

from engine.nano_contradiction_doubt_bit import (
    ContradictionDoubtBitFitnessStoreOrganism,
    ContradictionDoubtBitIdentityStoreOrganism)
from engine.nano_fasting_doubt_bit import FASTING_DOUBT_STEPS
from engine.nano_kind_bit import KIND_BIT_WEIGHT


class InvertedDoubtBitMixin:
    """La duda lee lo no probado al reves."""

    def __init__(self, *args,
                 inverted_doubt_bit: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.inverted_doubt_bit = inverted_doubt_bit
        # latidos con celda invertida por la duda;
        # estado vivo, no viaja en los bytes
        self.doubt_inverted = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   inverted_doubt_bit: bool = True,
                   **kwargs):
        """Nace sin duda: se gana sintiendo contradiccion."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            inverted_doubt_bit=inverted_doubt_bit,
            **kwargs)

    def kind_bit_bonus(self, action: int) -> float:
        if not self.inverted_doubt_bit \
                or not self.contradiction_doubt:
            return super().kind_bit_bonus(action)
        if not self._side_active():
            # tras el cerrojo de peligro manda el bit de
            # "cerca" de la 134-137, como en la 138-142
            return super().kind_bit_bonus(action)
        if self.fasting_doubt_bit \
                and self.fasting_steps >= FASTING_DOUBT_STEPS:
            # el ayuno sostenido calla tambien lo
            # invertido (140/141): hasta comer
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
        if self.side_cell_confirmed[side][kind]:
            # probada tras la duda: manda entera (139)
            return super().kind_bit_bonus(action)
        # sin probar tras la duda: la ley es una y si una
        # celda mintio esta miente al reves, dosis entera
        # de la confirmada con el signo invertido
        share = self.side_kind_shares()[side][kind]
        bonus = -KIND_BIT_WEIGHT * share
        if action == direction:
            self.doubt_inverted += 1
            return bonus
        return -bonus


class InvertedDoubtBitIdentityStoreOrganism(
        InvertedDoubtBitMixin,
        ContradictionDoubtBitIdentityStoreOrganism):
    """Bayas 142 con la duda invertida."""


class InvertedDoubtBitFitnessStoreOrganism(
        InvertedDoubtBitMixin,
        ContradictionDoubtBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

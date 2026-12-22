"""El heredero espera solo donde la clase manda (ronda 165).

Una frase: tras doler, quien nacio de bytes solo
guarda quietud donde el lado por clase esta activo;
donde hay peligro sentido, no espera.

La 164 partio lo heredado antes que lo propio y
deshizo el cobro de la 163 al heredero (larga
heredero 85,0 %/10,77 dolores, fresh 88,3 %/10,25,
nivel 5 88,82; suite 2801). Humo previo (20
semillas, variantes solo en evaluacion salvo
candidatos enteros, sin puerta medida, declarado en
round165/PLAN.md): bonus x1,05 baja dolores del
heredero en evaluacion pero entero cobra dolores y
nivel 5; partir heredero a 8/10, fresh a 20/28,
partir otra vez a 36 y dados a cero a 16 apenas
mueven o cobran; acotar la espera tras doler por
hambre o por racha cobra supervivencia; sin espera
los dolores largos suben y el nivel 5 sube; sin
raiz del hambre cobra supervivencia; dados calmados
antes del cero tarde cobran dolores del heredero;
no renovar la espera apenas mueve. Esperar solo
donde el lado esta activo deja la evaluacion cifra
a cifra como la base en deriva larga y vieja y
sube el nivel 5 de 88,95 a 89,30 con dolores de
7,05 a 2,20, pero entero tambien en entrenando
cobra supervivencia larga del heredero (75 %),
porque cambia los bytes entrenados. La cadena
elige acotar solo al heredero: entrenando y fresh
esperan como la 164, y quien nace de bytes solo
espera donde la clase por lado manda.

La pieza, sobre la 164 sin tocar clases anteriores,
sin op nuevo y sin bytes nuevos: escritura local,
escritura entera en la sostenida, prueba sostenida,
duplicado a racha 12, duplicado temprano a racha 4,
raiz del hambre, espera tras doler, dados tarde,
regla suave y partido heredado/propio intactos, y
si el organismo nacio de bytes y la espera tras
doler tocaria en un encuentro decisivo con hambre
menor que 0,5 pero el lado por clase no esta
activo, no espera ese encuentro y la espera sigue
pendiente. Parametro heir_side_wait_bit: True
candidato, False es la 164 tal cual con bytes
identicos. Sin clase inerte; congelado no espera
ni salta esperas; dosis contada en encuentros
donde el heredero no espero por peligro sentido;
nada nuevo viaja, el nacimiento no viaja en los
bytes. Riesgos declarados antes de medir: la pieza
no toca la deriva larga ni la vieja en el humo,
solo el nivel 5; nivel 5 del humo 89,30 frente a
puerta 90 y la 164 ya dio 88,82 en la demo;
heredero y fresh largos del humo 85 %/95 % con
dolores 10,60/10,45 frente a puerta 90 % y 10;
distinguir por el nacimiento es estado vivo, no
sentido; clase revuelta puede saltar esperas sobre
azar sin deber cruzar.
Medidas (demo en round165/demo165.py, 7080 pruebas;
puerta 77 repetida; reanudada desde checkpoint tras
un reinicio en la semilla 35): base164 apagada
reproduce la 164 cifra a cifra (bayas 100 %,
120,68 comidas, 0,57 dolores, aptitud 169,55,
valor200 23,05, nivel 4 107,63, nivel 5 88,82,
clase x lado 96,7 % y 86,18, ley cambiante 96,7 %
y 83,95, dos veces 96,7 % y 81,22, deriva vieja
95,0 % y 79,07, deriva larga 85,0 % y 70,70,
bytes 3021/3024) y base107 la 107 (88,3 %, 51,22,
40,83, 13,72, -9,68, 96,60, 94,28, 3009/3012).
Entrenando cifra a cifra como la 164: 0,017
muertes, 672,03 comidas, 35,38 dolores, bytes
3021/3024. Bayas 100 %, 120,68 comidas, 0,57
dolores, aptitud 169,55, herencia entera
(valor200 23,05 frente a 6,25, comidas200 24,05
frente a 9,98, dolores200 0,500 frente a 1,867;
fresh en bayas 53,3 %), nivel 4 108,17, nivel 5
89,40 (puerta 90), invertido entero (100 %,
119,60, 2,10, 165,40), la 77 entera (0,934, azar
3,381, bytes 924, edicion 100 %/0, vueltas
0,458/0,186). Clase x lado heredero 96,7 %,
86,18, 2,37, signos 58/60; fresh 100 %, 91,28.
Ley cambiante heredero 96,7 %, 83,95, 4,30; fresh
100 %, 88,93. Dos veces heredero 96,7 %, 81,22,
6,23; fresh 100 %, 86,60. Ley que nace invertida
heredero 98,3 %, 84,07, 4,40; fresh 100 %, 87,80,
4,35. Deriva vieja heredero 95,0 %, 79,07
comidas, 7,67 dolores; fresh 96,7 %, 82,55, 7,73:
la vieja cruza entera, cifra a cifra como la 164.
Deriva larga 350-650: heredero 85,0 % (puerta
90 %), 70,70 comidas, 10,77 dolores (puerta 10),
aptitud 91,67, 0 esperas saltadas; fresh 88,3 %,
75,73 comidas, 10,25 dolores; pieza_apagada
18,3 %, sin_clase 25,0 %, clase_revuelta 11,7 %
saltando esperas sobre azar, gradiente 30,0 %.
Dosis: 288,43 encuentros saltados en nivel 4 y
509,72 en nivel 5, 0 en lado y deriva.

Veredicto bajo la puerta pre-declarada: NEGATIVO.
No cruzan la deriva larga heredero y fresh
(85,0 %/88,3 % frente a 90 %, dolores
10,77/10,25 frente a 10) ni el nivel 5 (89,40
frente a 90); todo lo demas si. Acotar la quietud
del heredero a donde la clase manda sube el nivel
4 de 107,63 a 108,17 y el nivel 5 de 88,82 a
89,40 sin cobrar en ningun mundo de lado o
deriva, pero no basta para cruzar el nivel 5 ni
toca la mezcla larga. Siguiente, que la cadena
elija: bajar dolores sin cobrar supervivencia ni
nivel 5 en la mezcla larga, con esta puerta
entera como no-regresion.
"""

from __future__ import annotations

from engine.nano_inherited_halved_bit import (
    InheritedHalvedBitFitnessStoreOrganism,
    InheritedHalvedBitIdentityStoreOrganism)
from engine.nano_pain_wait_bit import PAIN_WAIT_HUNGER


class HeirSideWaitBitMixin:
    """Heredero: quietud solo donde el lado manda."""

    def __init__(self, *args,
                 heir_side_wait_bit: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.heir_side_wait_bit = heir_side_wait_bit
        self.heir_side_wait_skips = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   heir_side_wait_bit: bool = True,
                   **kwargs):
        """Nace heredero; el nacimiento no viaja en bytes."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            heir_side_wait_bit=heir_side_wait_bit, **kwargs)

    def act(self, sense: tuple) -> int:
        if self.heir_side_wait_bit and self.born_from_bytes \
                and self.learn and self.keep_kind \
                and self.pain_wait_pending > 0 \
                and self.hunger < PAIN_WAIT_HUNGER \
                and sense[2] == 0 and sense[0] != 0 \
                and not self._side_active():
            self.heir_side_wait_skips += 1
            saved = self.pain_wait_bit
            self.pain_wait_bit = False
            try:
                return super().act(sense)
            finally:
                self.pain_wait_bit = saved
        return super().act(sense)


class HeirSideWaitBitIdentityStoreOrganism(
        HeirSideWaitBitMixin,
        InheritedHalvedBitIdentityStoreOrganism):
    """Bayas 164 con quietud del heredero acotada."""


class HeirSideWaitBitFitnessStoreOrganism(
        HeirSideWaitBitMixin,
        InheritedHalvedBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

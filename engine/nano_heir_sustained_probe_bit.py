"""El heredero prueba un latido antes (ronda 170).

Una frase: quien nacio de bytes prueba el lado
menos malo desde racha 5 sin salida en vez de 6;
entrenando y fresh prueban como siempre, desde 6.

La 169 cerro NEGATIVA (heredero parte antes:
apenas mueve la mezcla, larga heredero
83,3 %/10,52 dolores, fresh 88,3 %/10,25, nivel
5 91,08; suite 2848). Humo previo (20 semillas,
variantes solo en evaluacion salvo candidatos
enteros, sin puerta medida, declarado en
round170/PLAN.md): ablaciones de las piezas
anteriores cobran o no mueven, salvo sin prueba
sostenida, que sube el heredero a 90 % cobrando
dolores; bonus, dados, espera, partido otra vez,
decaimiento y saltar decisivos cobran o no
mueven. Prueba sostenida desde 8 no mueve, desde
4 es desastre, desde 5 baja dolores largos del
heredero de 9,75 a 9,00 con mas comidas y la
vieja mejor, pero fresh cobra dolores; solo
heredero desde 5 da la misma ganancia con fresh
cifra a cifra como la base, y entero tambien
entrenando cobra la vieja y el nivel 5. La cadena
elige un solo cambio: entrenando y fresh con la
prueba como la 169, y quien nace de bytes deja
de callar un latido antes.

La pieza, sobre la 169 sin tocar clases
anteriores, sin op nuevo y sin bytes nuevos:
escritura local, escritura entera en la
sostenida, prueba sostenida, duplicado a racha
12, duplicado temprano a racha 4, raiz del
hambre, espera tras doler, espera del heredero
solo donde la clase manda, heredero sin dados
en peligro, regla del heredero x1,05, dados del
heredero x1,1, heredero parte a racha 10, dados
tarde, regla suave y partido heredado/propio
intactos salvo el umbral de prueba del heredero.
Parametro heir_sustained_probe_bit: True
candidato, False es la 169 tal cual con bytes
identicos. Sin clase inerte; congelado no entra;
dosis contada en latidos de prueba del heredero
a racha 5; nada nuevo viaja, el nacimiento no
viaja en los bytes. Riesgos declarados antes de
medir: el humo baja dolores del heredero 0,75
pero no mueve fresh ni supervivencia, puede no
bastar en la mezcla larga; el nivel 5 ya cruzado
no debe perderse; heredero y fresh largos del
humo 85 %/95 % con dolores 9,00/10,45 frente a
puerta 90 % y 10; distinguir por el nacimiento
es estado vivo, no sentido; clase revuelta puede
probar antes sobre azar; bayas e invertido del
heredero no se midieron en el humo.

Medidas (demo en round170/demo170.py, 7080 pruebas;
puerta 77 repetida; reanudada desde checkpoint
tras un reinicio en la semilla 40): base169
apagada reproduce la 169 cifra a cifra (bayas
100 %, 119,88 comidas, 0,42 dolores, aptitud
169,05, valor200 22,933, nivel 4 110,75, nivel
5 91,08, clase x lado 95,0 % y 84,90, ley
cambiante 95,0 % y 82,72, dos veces 95,0 % y
80,07, deriva vieja 90,0 % y 76,57, deriva
larga 83,3 % y 70,10, bytes 3021/3024) y
base107 la 107 (88,3 %, 51,22, 40,83, 13,72,
-9,68, 96,60, 94,28, 3009/3012). Entrenando
cifra a cifra como la 169: 0,017 muertes,
672,03 comidas, 35,38 dolores, bytes
3021/3024. Bayas 100 %, 119,75 comidas, 0,47
dolores, aptitud 168,82, herencia entera
(valor200 22,783 frente a 6,25, comidas200
23,617 frente a 9,983, dolores200 0,417 frente
a 1,867; fresh en bayas 53,3 %), nivel 4
110,75, nivel 5 91,08 (puerta 90, sigue
cruzando), invertido entero (100 %, 119,43,
3,07, 163,30), la 77 entera (0,934, azar 3,381,
bytes 924, edicion 100 %/0, vueltas
0,458/0,186). Clase x lado heredero 96,7 %,
86,52, 2,33, signos 58/60; fresh 100 %, 91,28.
Ley cambiante heredero 96,7 %, 84,03, 4,27;
fresh 100 %, 88,93. Dos veces heredero 96,7 %,
81,40, 6,20; fresh 100 %, 86,60. Ley que nace
invertida heredero 93,3 %, 79,78, 4,48; fresh
100 %, 87,80, 4,35. Deriva vieja heredero
86,7 % (puerta 90 %), 73,87 comidas, 7,88
dolores; fresh 96,7 %, 82,55, 7,73: la vieja
deja de cruzar, cobra dos semillas frente a la
169. Deriva larga 350-650: heredero 78,3 %
(puerta 90 %), 67,03 comidas, 9,95 dolores
(puerta 10, cruza), aptitud 86,30; fresh
88,3 %, 75,73 comidas, 10,25 dolores, cifra a
cifra como la 169; pieza_apagada 28,3 %
probando antes sin clase, sin_clase 25,0 %,
clase_revuelta 8,3 %, gradiente 30,0 %. Dosis:
1,00 latidos en deriva larga, 0,97 en la vieja,
0,80 en clase x lado, 27,32 en bayas, 0 en
niveles 4 y 5.

Veredicto bajo la puerta pre-declarada: NEGATIVO.
No cruza la deriva larga heredero y fresh
(78,3 %/88,3 % frente a 90 %, dolores fresh
10,25 frente a 10) ni la deriva vieja heredero
(86,7 % frente a 90 %); todo lo demas si,
incluido el nivel 5 (91,08 frente a 90) y los
dolores largos del heredero, que bajan de 10,52
a 9,95 y cruzan su umbral por primera vez en
esta linea. Probar un latido antes compra
dolores y mundos de lado (heredero 95,0 % a
96,7 %) cobrando supervivencia en deriva: en
la mezcla, callar un latido mas era proteccion,
no espera. La dosis del humo no generaliza en
supervivencia. Siguiente, que la cadena elija:
bajar dolores sin cobrar supervivencia en la
mezcla larga, con esta puerta entera como
no-regresion y el nivel 5 ya cruzado que no
perder. 9 tests nuevos; suite 2857 en verde, 27 saltados.
"""

from __future__ import annotations

from engine.nano_heir_early_halved_bit import (
    HeirEarlyHalvedBitFitnessStoreOrganism,
    HeirEarlyHalvedBitIdentityStoreOrganism)
from engine.nano_sustained_probe_bit import (
    SUSTAINED_NO_EXIT_STEPS)

HEIR_SUSTAINED_PROBE_STREAK = SUSTAINED_NO_EXIT_STEPS - 1


class HeirSustainedProbeBitMixin:
    """Heredero: prueba desde racha 5 sin salida."""

    def __init__(self, *args,
                 heir_sustained_probe_bit: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.heir_sustained_probe_bit = \
            heir_sustained_probe_bit
        self.heir_sustained_probe_steps = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   heir_sustained_probe_bit: bool = True,
                   **kwargs):
        """Nace heredero; el nacimiento no viaja en bytes."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            heir_sustained_probe_bit=heir_sustained_probe_bit,
            **kwargs)

    def kind_bit_bonus(self, action: int) -> float:
        if self.heir_sustained_probe_bit \
                and self.born_from_bytes and self.learn \
                and self.keep_kind \
                and self.no_exit_streak \
                == HEIR_SUSTAINED_PROBE_STREAK:
            # Un latido antes de la sostenida: la prueba
            # relativa deja de callar solo para el
            # heredero, como si la racha ya durara seis.
            saved = self.sustained_probe_bit
            self.sustained_probe_bit = False
            try:
                bonus = super().kind_bit_bonus(action)
            finally:
                self.sustained_probe_bit = saved
            if bonus != 0.0:
                history = self.store.history
                if history and history[-1] < 6 \
                        and action == history[-1] // 2 - 1:
                    self.heir_sustained_probe_steps += 1
            return bonus
        return super().kind_bit_bonus(action)


class HeirSustainedProbeBitIdentityStoreOrganism(
        HeirSustainedProbeBitMixin,
        HeirEarlyHalvedBitIdentityStoreOrganism):
    """Bayas 169 con el heredero probando antes."""


class HeirSustainedProbeBitFitnessStoreOrganism(
        HeirSustainedProbeBitMixin,
        HeirEarlyHalvedBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

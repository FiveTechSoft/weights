"""El heredero adulto tira dados aun mas altos (ronda 175).

Una frase: quien nacio de bytes, desde el latido
500, multiplica otra vez su epsilon por 1,2 al
actuar. Entrenando y fresh tiran como la 174.

La 174 cerro NEGATIVA (heredero adulto escucha
mas bajo: sube una semilla en cada deriva, larga
heredero 81,7 %/9,85, vieja 88,3 %, fresh
88,3 %/10,18, nivel 5 91,08; suite 2897), con el
push de 172-174 pendiente de tarjeta al empezar;
HEAD remoto al empezar 102b96f. Humo previo (20
semillas, variantes solo en evaluacion salvo
candidato entero, sin puerta medida, declarado en
round175/PLAN.md): bonus por edad no mueve o
cobra; dados del fresh por edad cobran
supervivencia o dolores; dados y bonus por
ventana cobran; espera por umbral de hambre o
sin espera cobra; prueba sostenida fresh, partir
a otro umbral, decaimiento, prueba tras dolor y
dados por racha o tras dolor cobran o no mueven.
Dados del heredero adulto x1,2 extra desde 500
bajan dolores largos heredero de 9,65 a 9,55 y
viejos de 7,65 a 7,45 sin cobrar supervivencia,
fresh ni nivel 5. La cadena elige un solo
cambio: la dosis solo del heredero adulto.

La pieza, sobre la 174 sin tocar clases
anteriores, sin op nuevo y sin bytes nuevos:
escritura local, escritura entera en la
sostenida, prueba sostenida, duplicado a racha
12, duplicado temprano a racha 4, raiz del
hambre, espera tras doler, espera del heredero
solo donde la clase manda, heredero sin dados
en peligro, regla del heredero x1,05, dados del
heredero x1,1, heredero parte a racha 10,
heredero prueba a racha 5 con dolor reciente,
fresh adulto bonus x0,95 desde 500, heredero
adulto dados x1,3 desde 500, heredero adulto
bonus x0,9 desde 500, dados tarde, regla suave
y partido heredado/propio intactos salvo los
dados extra del heredero adulto. Parametro
heir_adult_dice_bit: True candidato, False es la
174 tal cual con bytes identicos. Sin clase
inerte; congelado no entra; dosis contada en
latidos del heredero adulto con los dados extra;
nada nuevo viaja, la edad no viaja en los bytes.
Riesgos declarados antes de medir: el humo solo
baja dolores heredero 0,10/0,20 y no mueve
supervivencia ni fresh, puede no bastar en la
mezcla larga; el nivel 5 ya cruzado no debe
perderse; heredero y fresh largos del humo
90 %/95 % con dolores 9,55/10,35 frente a puerta
90 % y 10; distinguir por el nacimiento es
estado vivo, no sentido, aunque la edad si es
vivida; clase revuelta puede tirar dados extra
sobre azar; bayas e invertido del heredero no se
midieron en el humo.
Medidas (demo en round175/demo175.py, 7080
pruebas; puerta 77 repetida): base174 apagada
reproduce la 174 cifra a cifra (bayas 100 %,
119,53 comidas, 0,45 dolores, aptitud 168,63,
valor200 22,933, nivel 4 110,75, nivel 5 91,08,
clase x lado 95,0 % y 84,63, ley cambiante
95,0 % y 82,48, dos veces 95,0 % y 79,77,
deriva vieja 88,3 % y 74,27, deriva larga
81,7 % y 68,80, bytes 3021/3024) y base107 la
107 (88,3 %, 51,22, 40,83, 13,72, -9,68, 96,60,
94,28, 3009/3012). Entrenando cifra a cifra como
la 174: 0,017 muertes, 672,03 comidas, 35,38
dolores, bytes 3021/3024. Bayas 100 %, 119,50
comidas, 0,52 dolores, aptitud 168,47, herencia
entera (valor200 22,933 frente a 6,25,
comidas200 23,667 frente a 9,983, dolores200
0,367 frente a 1,867; fresh en bayas 53,3 %),
nivel 4 110,75, nivel 5 91,08 (puerta 90, sigue
cruzando), invertido entero (100 %, 118,40,
3,63, 161,13), la 77 entera (0,934, azar 3,381,
bytes 924, edicion 100 %/0, vueltas
0,458/0,186). Clase x lado heredero 95,0 %,
84,45, 2,45, signos 57/60; fresh 100 %, 91,28.
Ley cambiante heredero 95,0 %, 82,32, 4,35;
fresh 100 %, 88,92. Dos veces heredero 95,0 %,
79,62, 6,25; fresh 100 %, 86,60. Ley que nace
invertida heredero 98,3 %, 83,63, 4,38; fresh
100 %, 87,80, 4,35. Deriva vieja heredero
88,3 % (puerta 90 %), 73,77 comidas, 7,77
dolores; fresh 96,7 %, 82,60 comidas, 7,73
dolores: la vieja sigue sin cruzar. Deriva
larga 350-650: heredero 81,7 % (puerta 90 %),
68,48 comidas, 9,98 dolores (puerta 10, cruza),
aptitud 89,35; fresh 88,3 %, 75,80 comidas,
10,18 dolores; pieza_apagada 28,3 %, sin_clase
25,0 %, clase_revuelta 6,7 %, gradiente 30,0 %.
Dosis heredero: 410,97 latidos con dados extra
en deriva larga, 443,30 en la vieja, 475,00 en
mundos de lado, 500,00 en bayas y niveles, 0 en
fresh.

Veredicto bajo la puerta pre-declarada:
NEGATIVO. No cruza la deriva larga heredero y
fresh (81,7 %/88,3 % frente a 90 %, dolores
fresh 10,18 frente a 10) ni la deriva vieja
heredero (88,3 % frente a 90 %); todo lo demas
si, incluido el nivel 5 (91,08 frente a 90) y
los dolores largos del heredero bajo el umbral.
Mas dados adultos no suben supervivencia y
devuelven dolores largos de 9,85 a 9,98 y
comidas de 68,80 a 68,48: la dosis del humo no
generaliza y el cuello sigue en supervivencia
en deriva. Siguiente, que la cadena elija:
bajar dolores sin cobrar supervivencia en la
mezcla larga, con esta puerta entera como
no-regresion y el nivel 5 ya cruzado que no
perder. 10 tests nuevos; suite 2907 en verde,
27 saltados.
"""

from __future__ import annotations

from engine.nano_heir_age_bonus_bit import (
    HeirAgeBonusBitFitnessStoreOrganism,
    HeirAgeBonusBitIdentityStoreOrganism)

HEIR_ADULT_DICE_STEP = 500
HEIR_ADULT_DICE_SCALE = 1.2


class HeirAdultDiceBitMixin:
    """Heredero adulto: epsilon x1,2 mas desde 500."""

    def __init__(self, *args,
                 heir_adult_dice_bit: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.heir_adult_dice_bit = heir_adult_dice_bit
        self.heir_adult_dice_steps = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   heir_adult_dice_bit: bool = True,
                   **kwargs):
        """Nace heredero; la edad no viaja en bytes."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            heir_adult_dice_bit=heir_adult_dice_bit,
            **kwargs)

    def _adult_heir_extra(self) -> bool:
        return self.heir_adult_dice_bit \
            and self.born_from_bytes and self.learn \
            and self.keep_kind

    def act(self, sense: tuple) -> int:
        if self._adult_heir_extra() \
                and self.heir_age_steps >= HEIR_ADULT_DICE_STEP:
            self.heir_adult_dice_steps += 1
            saved = self.epsilon
            self.epsilon = saved * HEIR_ADULT_DICE_SCALE
            try:
                return super().act(sense)
            finally:
                self.epsilon = saved
        return super().act(sense)


class HeirAdultDiceBitIdentityStoreOrganism(
        HeirAdultDiceBitMixin,
        HeirAgeBonusBitIdentityStoreOrganism):
    """Bayas 174 con dados extra del heredero adulto."""


class HeirAdultDiceBitFitnessStoreOrganism(
        HeirAdultDiceBitMixin,
        HeirAgeBonusBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

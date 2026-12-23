"""Dados tranquilos en racha (ronda 176).

Una frase: heredero y fresh, con racha sin salida
de al menos 4, multiplican su epsilon por 0,8 al
actuar. Entrenando tira como la 175.

La 175 cerro NEGATIVA (mas dados adultos:
supervivencia no sube, dolores largos 9,98, larga
heredero 81,7 %, vieja 88,3 %, fresh 88,3 %/10,18,
nivel 5 91,08; suite 2907), con el push de 172-175
pendiente de tarjeta al empezar; HEAD remoto al
empezar 102b96f. Humo previo (20 semillas, variantes
solo en evaluacion, sin puerta medida, declarado en
round176/PLAN.md): ninguna variante baja dolores
sin cobrar supervivencia; dados y bonus por edad,
de joven, por ventana, espera por hambre o dos
encuentros, prueba sostenida desde 5 o 7, partir a
otro umbral, decaimiento, saltar decisivos, epsilon
y bonus por brazo, prueba con dolor reciente, bonus
tras dolor o comida reciente o por hambre, y dados
por hambre baja o tras comida reciente cobran o no
mueven. Dados x0,8 desde racha 4 dejan dolores
largos cifra a cifra en ambos brazos, suben comidas
largas fresh y cobran comidas heredero. La cadena
elige un solo cambio: la dosis en racha para
heredero y fresh.

La pieza, sobre la 175 sin tocar clases
anteriores, sin op nuevo y sin bytes nuevos:
escritura local, escritura entera en la sostenida,
prueba sostenida, duplicado a racha 12, duplicado
temprano a racha 4, raiz del hambre, espera tras
doler, espera del heredero solo donde la clase
manda, heredero sin dados en peligro, regla del
heredero x1,05, dados del heredero x1,1, heredero
parte a racha 10, heredero prueba a racha 5 con
dolor reciente, fresh adulto bonus x0,95 desde 500,
heredero adulto dados x1,3 desde 500, heredero
adulto bonus x0,9 desde 500, heredero adulto dados
extra x1,2 desde 500, dados tarde, regla suave y
partido heredado/propio intactos salvo los dados
tranquilos en racha. Parametro streak_calm_dice_bit:
True candidato, False es la 175 tal cual con bytes
identicos. Sin clase inerte; congelado no entra;
dosis contada en latidos con racha de al menos 4 y
dados tranquilos; nada nuevo viaja, la racha no
viaja en los bytes. Riesgos declarados antes de
medir: el humo no baja dolores y cobra comidas
heredero, puede no bastar en la mezcla larga; el
nivel 5 ya cruzado no debe perderse; heredero y
fresh largos del humo 90 %/95 % con dolores
9,55/10,35 frente a puerta 90 % y 10; distinguir
por epsilon es estado vivo, no sentido, aunque la
racha si es vivida; clase revuelta puede tirar
dados tranquilos sobre azar; bayas e invertido no
se midieron en el humo.
Medidas (demo en round176/demo176.py, 7080
pruebas; puerta 77 repetida): base175 apagada
reproduce la 175 cifra a cifra (bayas 100 %,
119,50 comidas, 0,52 dolores, aptitud 168,47,
valor200 22,933, nivel 4 110,75, nivel 5 91,08,
clase x lado 95,0 % y 84,45, ley cambiante
95,0 % y 82,32, dos veces 95,0 % y 79,62,
deriva vieja 88,3 % y 73,77, deriva larga
81,7 % y 68,48, bytes 3021/3024) y base107 la
107 (88,3 %, 51,22, 40,83, 13,72, -9,68, 96,60,
94,28, 3009/3012). Entrenando cifra a cifra como
la 175: 0,017 muertes, 672,03 comidas, 35,38
dolores, bytes 3021/3024. Bayas 100 %, 119,58
comidas, 0,52 dolores, aptitud 168,55, herencia
entera (valor200 22,933 frente a 6,233,
comidas200 23,667 frente a 9,933, dolores200
0,367 frente a 1,850; fresh en bayas 53,3 %),
nivel 4 110,75, nivel 5 91,08 (puerta 90, sigue
cruzando), invertido entero (100 %, 118,50,
3,23, 162,03), la 77 entera (0,934, azar 3,381,
bytes 924, edicion 100 %/0, vueltas
0,458/0,186). Clase x lado heredero 95,0 %,
84,52, 2,40, signos 57/60; fresh 100 %, 91,28.
Ley cambiante heredero 95,0 %, 82,37, 4,30;
fresh 100 %, 88,93. Dos veces heredero 95,0 %,
79,68, 6,20; fresh 100 %, 86,62. Ley que nace
invertida heredero 98,3 %, 83,62, 4,40; fresh
100 %, 87,80, 4,35. Deriva vieja heredero
88,3 % (puerta 90 %), 73,80 comidas, 7,77
dolores; fresh 96,7 %, 82,55 comidas, 7,77
dolores: la vieja sigue sin cruzar. Deriva
larga 350-650: heredero 81,7 % (puerta 90 %),
68,40 comidas, 9,88 dolores (puerta 10, cruza),
aptitud 89,47; fresh 88,3 %, 75,63 comidas,
10,25 dolores; pieza_apagada 28,3 %, sin_clase
25,0 %, clase_revuelta 5,0 %, gradiente 30,0 %.
Dosis: 49,95 latidos tranquilos heredero en
deriva larga, 44,62 en la vieja, 44,60 en mundos
de lado, 109,53 en bayas, 0 en niveles; fresh
14,52 en derivas.

Veredicto bajo la puerta pre-declarada:
NEGATIVO. No cruza la deriva larga heredero y
fresh (81,7 %/88,3 % frente a 90 %, dolores
fresh 10,25 frente a 10) ni la deriva vieja
heredero (88,3 % frente a 90 %); todo lo demas
si, incluido el nivel 5 (91,08 frente a 90) y
los dolores largos del heredero bajo el umbral.
Dados tranquilos en racha bajan dolores largos
heredero de 9,98 a 9,88 sin cobrar supervivencia,
pero cobran comidas heredero y fresh y dolores
fresh de 10,18 a 10,25: la dosis del humo no
generaliza y el cuello sigue en supervivencia en
deriva. Siguiente, que la cadena elija: bajar
dolores sin cobrar supervivencia en la mezcla
larga, con esta puerta entera como no-regresion y
el nivel 5 ya cruzado que no perder. 10 tests
nuevos; suite 2917 en verde, 27 saltados.
"""

from __future__ import annotations

from engine.nano_heir_adult_dice_bit import (
    HeirAdultDiceBitFitnessStoreOrganism,
    HeirAdultDiceBitIdentityStoreOrganism)

STREAK_CALM_DICE_STREAK = 4
STREAK_CALM_DICE_SCALE = 0.8
STREAK_CALM_DICE_EPSILON_MAX = 0.02


class StreakCalmDiceBitMixin:
    """En racha sin salida: epsilon x0,8 al actuar."""

    def __init__(self, *args,
                 streak_calm_dice_bit: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.streak_calm_dice_bit = streak_calm_dice_bit
        self.streak_calm_dice_steps = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   streak_calm_dice_bit: bool = True,
                   **kwargs):
        """Nace heredero; la racha no viaja en bytes."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            streak_calm_dice_bit=streak_calm_dice_bit,
            **kwargs)

    def _streak_calm(self) -> bool:
        return self.streak_calm_dice_bit and self.learn \
            and self.keep_kind \
            and self.epsilon <= STREAK_CALM_DICE_EPSILON_MAX \
            and self.no_exit_streak >= STREAK_CALM_DICE_STREAK

    def act(self, sense: tuple) -> int:
        if self._streak_calm():
            self.streak_calm_dice_steps += 1
            saved = self.epsilon
            self.epsilon = saved * STREAK_CALM_DICE_SCALE
            try:
                return super().act(sense)
            finally:
                self.epsilon = saved
        return super().act(sense)


class StreakCalmDiceBitIdentityStoreOrganism(
        StreakCalmDiceBitMixin,
        HeirAdultDiceBitIdentityStoreOrganism):
    """Bayas 175 con dados tranquilos en racha."""


class StreakCalmDiceBitFitnessStoreOrganism(
        StreakCalmDiceBitMixin,
        HeirAdultDiceBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

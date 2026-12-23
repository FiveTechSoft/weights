"""Dados tranquilos en racha solo fresh (ronda 177).

Una frase: solo quien no nacio de bytes, con racha
sin salida de al menos 4, multiplica su epsilon por
0,8 al actuar. Entrenando y heredero tiran como la
176 y la 175 respectivamente.

La 176 cerro NEGATIVA (dados tranquilos en racha:
dolores heredero 9,88, cobra fresh, larga heredero
81,7 %, vieja 88,3 %, fresh 88,3 %/10,25, nivel 5
91,08; suite 2917), con el push de 172-176
pendiente de tarjeta al empezar; HEAD remoto al
empezar 102b96f. Humo previo (20 semillas, variantes
solo en evaluacion, sin puerta medida, declarado en
round177/PLAN.md): dados tranquilos solo fresh
devuelven heredero a la 175 (larga 75,05/9,55, vieja
78,30/7,45) y conservan la ganancia fresh de la 176
(79,95/10,35, vieja fresh 85,10/8,10); solo heredero
pierde la ganancia fresh; racha 3 da lo mismo, racha
6 y x0,9 la pierden, x0,7 cobra heredero; bonus en
racha no mueve; espera solo en racha, epsilon fresh
donde la clase manda, prueba sostenida fresh,
partido, decaimiento, bonus y epsilon fresh cobran
supervivencia, comidas o dolores. La cadena elige
un solo cambio: la dosis en racha solo fresh.

La pieza, sobre la 176 sin tocar clases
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
extra x1,2 desde 500, dados tranquilos en racha,
dados tarde, regla suave y partido heredado/propio
intactos salvo que los dados tranquilos solo entran
si no nacio de bytes. Parametro
fresh_streak_calm_dice_bit: True candidato, False
es la 176 tal cual con bytes identicos. Sin clase
inerte; congelado no entra; dosis contada en
latidos fresh con racha de al menos 4 y dados
tranquilos; nada nuevo viaja, la racha no viaja en
los bytes. Riesgos declarados antes de medir: el
humo no baja dolores y fresh queda como la 176;
quitarle los dados tranquilos al heredero puede
devolver sus dolores largos sobre el umbral; el
nivel 5 ya cruzado no debe perderse; heredero y
fresh largos del humo 90 %/95 % con dolores
9,55/10,35 frente a puerta 90 % y 10; distinguir
por nacimiento es estado vivo, no sentido, aunque
la racha si es vivida; clase revuelta puede tirar
dados tranquilos sobre azar; bayas e invertido no
se midieron en el humo.
Medidas (demo en round177/demo177.py, 7080
pruebas; puerta 77 repetida): base176 apagada
reproduce la 176 cifra a cifra (bayas 100 %,
119,58 comidas, 0,52 dolores, aptitud 168,55,
valor200 22,933, nivel 4 110,75, nivel 5 91,08,
clase x lado 95,0 % y 84,52, ley cambiante
95,0 % y 82,37, dos veces 95,0 % y 79,68,
deriva vieja 88,3 % y 73,80, deriva larga
81,7 % y 68,40, bytes 3021/3024) y base107 la
107 (88,3 %, 51,22, 40,83, 13,72, -9,68, 96,60,
94,28, 3009/3012). Entrenando cifra a cifra como
la 176: 0,017 muertes, 672,03 comidas, 35,38
dolores, bytes 3021/3024. Bayas 100 %, 119,50
comidas, 0,52 dolores, aptitud 168,47, herencia
entera (valor200 22,933 frente a 6,233,
comidas200 23,667 frente a 9,933, dolores200
0,367 frente a 1,850; fresh en bayas 53,3 %),
nivel 4 110,75, nivel 5 91,08 (puerta 90, sigue
cruzando), invertido entero (100 %, 118,40,
3,63, 161,13), la 77 entera (0,934, azar 3,381,
bytes 924, edicion 100 %/0, vueltas
0,458/0,186). Clase x lado heredero 95,0 %,
84,45, 2,45, signos 57/60; fresh 100 %, 91,28.
Ley cambiante heredero 95,0 %, 82,32, 4,35;
fresh 100 %, 88,93. Dos veces heredero 95,0 %,
79,62, 6,25; fresh 100 %, 86,62. Ley que nace
invertida heredero 98,3 %, 83,63, 4,38; fresh
100 %, 87,80, 4,35. Deriva vieja heredero
88,3 % (puerta 90 %), 73,77 comidas, 7,77
dolores; fresh 96,7 %, 82,55 comidas, 7,77
dolores: la vieja sigue sin cruzar. Deriva
larga 350-650: heredero 81,7 % (puerta 90 %),
68,48 comidas, 9,98 dolores (puerta 10, cruza),
aptitud 89,35; fresh 88,3 %, 75,63 comidas,
10,25 dolores; pieza_apagada 28,3 %, sin_clase
25,0 %, clase_revuelta 6,7 %, gradiente 30,0 %.
Dosis: 0 latidos tranquilos heredero; fresh
14,52 en derivas, 13,33 en mundos de lado,
63,10 en bayas, 0 en niveles.

Veredicto bajo la puerta pre-declarada:
NEGATIVO. No cruza la deriva larga heredero y
fresh (81,7 %/88,3 % frente a 90 %, dolores
fresh 10,25 frente a 10) ni la deriva vieja
heredero (88,3 % frente a 90 %); todo lo demas
si, incluido el nivel 5 (91,08 frente a 90) y
los dolores largos del heredero bajo el umbral.
Dados tranquilos solo fresh devuelven al
heredero cifra a cifra a la 175 y dejan al
fresh cifra a cifra como la 176: repartir la
dosis entre brazos no mueve supervivencia y el
cuello sigue en supervivencia en deriva.
Siguiente, que la cadena elija: bajar dolores
sin cobrar supervivencia en la mezcla larga,
con esta puerta entera como no-regresion y el
nivel 5 ya cruzado que no perder. 11 tests
nuevos; suite 2928 en verde, 27 saltados.
"""

from __future__ import annotations

from engine.nano_streak_calm_dice_bit import (
    STREAK_CALM_DICE_SCALE,
    STREAK_CALM_DICE_STREAK,
    StreakCalmDiceBitFitnessStoreOrganism,
    StreakCalmDiceBitIdentityStoreOrganism)

FRESH_STREAK_CALM_DICE_STREAK = STREAK_CALM_DICE_STREAK
FRESH_STREAK_CALM_DICE_SCALE = STREAK_CALM_DICE_SCALE


class FreshStreakCalmDiceBitMixin:
    """Dados tranquilos en racha solo si no nacio de bytes."""

    def __init__(self, *args,
                 fresh_streak_calm_dice_bit: bool = True,
                 **kwargs):
        # Fresh: la 176 ya trae los dados tranquilos.
        kwargs.setdefault("streak_calm_dice_bit", True)
        super().__init__(*args, **kwargs)
        self.fresh_streak_calm_dice_bit = \
            fresh_streak_calm_dice_bit

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   fresh_streak_calm_dice_bit: bool = True,
                   **kwargs):
        """Nace heredero: sin dados tranquilos si candidato."""
        kwargs.setdefault(
            "streak_calm_dice_bit",
            not fresh_streak_calm_dice_bit)
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            fresh_streak_calm_dice_bit=fresh_streak_calm_dice_bit,
            **kwargs)

    @property
    def fresh_streak_calm_dice_steps(self) -> int:
        return self.streak_calm_dice_steps


class FreshStreakCalmDiceBitIdentityStoreOrganism(
        FreshStreakCalmDiceBitMixin,
        StreakCalmDiceBitIdentityStoreOrganism):
    """Bayas 176 con dados tranquilos solo fresh."""


class FreshStreakCalmDiceBitFitnessStoreOrganism(
        FreshStreakCalmDiceBitMixin,
        StreakCalmDiceBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

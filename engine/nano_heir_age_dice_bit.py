"""El heredero adulto tira dados mas altos (ronda 173).

Una frase: quien nacio de bytes cuenta latidos
y desde el 500 su epsilon se multiplica por 1,3
al actuar. Entrenando y fresh tiran como la 172,
y en peligro sentido el heredero sigue sin dados.

La 172 cerro NEGATIVA (fresh adulto escucha mas
bajo: dolores fresh 10,25 a 10,18 sin cobrar,
cuello en supervivencia en deriva, larga
heredero 80,0 %, vieja 86,7 %, fresh 88,3 %,
nivel 5 91,08; suite 2877), con el push lanzado
y tarjeta pendiente al empezar; HEAD remoto al
empezar 102b96f. Humo previo (20 semillas,
variantes solo en evaluacion salvo candidato
entero, sin puerta medida, declarado en
round173/PLAN.md): bonus por ventana, hambre,
dolor o comida reciente, racha y edad no mueve
la larga o cobra dolores, el bonus ya satura el
argmax; dados por ventana, espera por hambre,
sostenida desde 5, partir otra vez, decaimiento
y saltar decisivos cobran supervivencia o
dolores. Dados del heredero x1,3 desde el
latido 500 baja dolores largos heredero de 9,75
a 9,65 y viejos de 7,85 a 7,65 sin cobrar
supervivencia ni nivel 5; x1,1 no baja dolores,
x1,5 cobra comidas viejas, desde 300 cobra
supervivencia y desde 700 no baja dolores. La
cadena elige un solo cambio: la dosis solo del
heredero adulto.

La pieza, sobre la 172 sin tocar clases
anteriores, sin op nuevo y sin bytes nuevos:
escritura local, escritura entera en la
sostenida, prueba sostenida, duplicado a racha
12, duplicado temprano a racha 4, raiz del
hambre, espera tras doler, espera del heredero
solo donde la clase manda, heredero sin dados
en peligro, regla del heredero x1,05, dados del
heredero x1,1, heredero parte a racha 10,
heredero prueba a racha 5 con dolor reciente,
fresh adulto bonus x0,95 desde 500, dados
tarde, regla suave y partido heredado/propio
intactos salvo los dados del heredero adulto.
Parametro heir_age_dice_bit: True candidato,
False es la 172 tal cual con bytes identicos.
Sin clase inerte; congelado no entra; dosis
contada en latidos del heredero adulto con
dados escalados; nada nuevo viaja, la edad no
viaja en los bytes. Riesgos declarados antes de
medir: el humo baja dolores heredero solo 0,10
en la larga y no mueve supervivencia ni fresh,
puede no bastar en la mezcla larga; el nivel 5
ya cruzado no debe perderse; heredero y fresh
largos del humo 90 %/95 % con dolores
9,65/10,35 frente a puerta 90 % y 10; distinguir
por el nacimiento es estado vivo, no sentido,
aunque la edad si es vivida; clase revuelta
puede tirar dados mas altos sobre azar; bayas e
invertido del heredero no se midieron en el humo.

Medidas (demo en round173/demo173.py, 7080
pruebas; puerta 77 repetida): base172 apagada
reproduce la 172 cifra a cifra (bayas 100 %,
119,88 comidas, 0,42 dolores, aptitud 169,05,
valor200 22,933, nivel 4 110,75, nivel 5 91,08,
clase x lado 95,0 % y 84,98, ley cambiante
95,0 % y 82,83, dos veces 95,0 % y 80,13,
deriva vieja 86,7 % y 74,10, deriva larga
80,0 % y 67,82, bytes 3021/3024) y base107 la
107 (88,3 %, 51,22, 40,83, 13,72, -9,68, 96,60,
94,28, 3009/3012). Entrenando cifra a cifra
como la 172: 0,017 muertes, 672,03 comidas,
35,38 dolores, bytes 3021/3024. Bayas 100 %,
119,52 comidas, 0,43 dolores, aptitud 168,65,
herencia entera (valor200 22,933 frente a 6,25,
comidas200 23,667 frente a 9,983, dolores200
0,367 frente a 1,867; fresh en bayas 53,3 %),
nivel 4 110,75, nivel 5 91,08 (puerta 90, sigue
cruzando), invertido entero (100 %, 119,05,
3,18, 162,68), la 77 entera (0,934, azar 3,381,
bytes 924, edicion 100 %/0, vueltas
0,458/0,186). Clase x lado heredero 95,0 %,
84,63, 2,45, signos 57/60; fresh 100 %, 91,28.
Ley cambiante heredero 95,0 %, 82,53, 4,35;
fresh 100 %, 88,92. Dos veces heredero 95,0 %,
79,80, 6,25; fresh 100 %, 86,60. Ley que nace
invertida heredero 98,3 %, 83,90, 4,35; fresh
100 %, 87,80, 4,35. Deriva vieja heredero
86,7 % (puerta 90 %), 73,57 comidas, 7,80
dolores; fresh 96,7 %, 82,60 comidas, 7,73
dolores: la vieja sigue sin cruzar. Deriva
larga 350-650: heredero 80,0 % (puerta 90 %),
68,12 comidas, 9,93 dolores (puerta 10, cruza),
aptitud 88,25; fresh 88,3 %, 75,80 comidas,
10,18 dolores; pieza_apagada 28,3 %, sin_clase
25,0 %, clase_revuelta 8,3 %, gradiente 30,0 %.
Dosis heredero: 404,40 latidos escalados en
deriva larga, 436,73 en la vieja, 475,00 en
mundos de lado, 500,00 en bayas y niveles, 0
en fresh.

Veredicto bajo la puerta pre-declarada:
NEGATIVO. No cruza la deriva larga heredero y
fresh (80,0 %/88,3 % frente a 90 %, dolores
fresh 10,18 frente a 10) ni la deriva vieja
heredero (86,7 % frente a 90 %); todo lo demas
si, incluido el nivel 5 (91,08 frente a 90) y
los dolores largos del heredero, que bajan de
10,18 a 9,93 y cruzan su umbral. Mas azar
heredado adulto alivia dolores en deriva sin
cobrar supervivencia, pero no la sube: el
cuello sigue en supervivencia en deriva.
Siguiente, que la cadena elija: bajar dolores
sin cobrar supervivencia en la mezcla larga,
con esta puerta entera como no-regresion y el
nivel 5 ya cruzado que no perder. 10 tests
nuevos; suite 2887 en verde, 27 saltados.
"""

from __future__ import annotations

from engine.nano_fresh_age_bonus_bit import (
    FreshAgeBonusBitFitnessStoreOrganism,
    FreshAgeBonusBitIdentityStoreOrganism)

HEIR_AGE_DICE_STEP = 500
HEIR_AGE_DICE_SCALE = 1.3


class HeirAgeDiceBitMixin:
    """Heredero adulto: epsilon x1,3 desde 500."""

    def __init__(self, *args,
                 heir_age_dice_bit: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.heir_age_dice_bit = heir_age_dice_bit
        self.heir_age_dice_steps = 0
        self.heir_age_steps = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   heir_age_dice_bit: bool = True,
                   **kwargs):
        """Nace heredero; la edad no viaja en bytes."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            heir_age_dice_bit=heir_age_dice_bit,
            **kwargs)

    def _adult_heir(self) -> bool:
        return self.heir_age_dice_bit \
            and self.born_from_bytes and self.learn \
            and self.keep_kind

    def live_one_step(self, sense, action, ate, hurt,
                      approach=0):
        result = super().live_one_step(
            sense, action, ate, hurt, approach)
        if self._adult_heir():
            self.heir_age_steps += 1
        return result

    def act(self, sense: tuple) -> int:
        if self._adult_heir() \
                and self.heir_age_steps >= HEIR_AGE_DICE_STEP:
            self.heir_age_dice_steps += 1
            saved = self.epsilon
            self.epsilon = saved * HEIR_AGE_DICE_SCALE
            try:
                return super().act(sense)
            finally:
                self.epsilon = saved
        return super().act(sense)


class HeirAgeDiceBitIdentityStoreOrganism(
        HeirAgeDiceBitMixin,
        FreshAgeBonusBitIdentityStoreOrganism):
    """Bayas 172 con dados del heredero adulto."""


class HeirAgeDiceBitFitnessStoreOrganism(
        HeirAgeDiceBitMixin,
        FreshAgeBonusBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

"""El heredero adulto escucha la regla mas bajo (ronda 174).

Una frase: quien nacio de bytes cuenta latidos
y desde el 500 su bonus de clase se multiplica
por 0,9. Entrenando y fresh escuchan como la 173.

La 173 cerro NEGATIVA (heredero adulto dados
x1,3 desde 500: dolores largos 9,93 cruzan,
supervivencia no sube, larga heredero 80,0 %,
vieja 86,7 %, fresh 88,3 %/10,18, nivel 5 91,08;
suite 2887), con el push de 172+173 pendiente de
tarjeta al empezar; HEAD remoto al empezar
102b96f. Humo previo (20 semillas, variantes solo
en evaluacion salvo candidato entero, sin puerta
medida, declarado en round174/PLAN.md): dados
del fresh por edad, de joven, por ventana, por
hambre y por dolor o comida reciente cobran
supervivencia o dolores; espera fresh, partir
otra vez, decaimiento y partir o reescribir al
doler cobran; bonus fresh adulto mas atenuado
cobra comidas o dolores. Bonus del heredero
adulto x0,9 desde el latido 500 sube comidas
viejas heredero de 78,50 a 78,60 sin cobrar
supervivencia, dolores ni nivel 5; x0,95 y x1,1
no mueven, x0,85 cobra y desde 700 no mueve. La
cadena elige un solo cambio: la dosis solo del
heredero adulto.

La pieza, sobre la 173 sin tocar clases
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
adulto dados x1,3 desde 500, dados tarde, regla
suave y partido heredado/propio intactos salvo
el bonus del heredero adulto. Parametro
heir_age_bonus_bit: True candidato, False es la
173 tal cual con bytes identicos. Sin clase
inerte; congelado no entra; dosis contada en
latidos del heredero adulto con la regla
atenuada; nada nuevo viaja, la edad no viaja en
los bytes. Riesgos declarados antes de medir:
el humo solo sube comidas viejas 0,10 y no mueve
supervivencia, dolores ni fresh, puede no
bastar en la mezcla larga; el nivel 5 ya cruzado
no debe perderse; heredero y fresh largos del
humo 90 %/95 % con dolores 9,65/10,35 frente a
puerta 90 % y 10; distinguir por el nacimiento
es estado vivo, no sentido, aunque la edad si
es vivida; clase revuelta puede atenuar sobre
azar; bayas e invertido del heredero no se
midieron en el humo.
Medidas (demo en round174/demo174.py, 7080
pruebas; puerta 77 repetida): base173 apagada
reproduce la 173 cifra a cifra (bayas 100 %,
119,52 comidas, 0,43 dolores, aptitud 168,65,
valor200 22,933, nivel 4 110,75, nivel 5 91,08,
clase x lado 95,0 % y 84,63, ley cambiante
95,0 % y 82,53, dos veces 95,0 % y 79,80,
deriva vieja 86,7 % y 73,57, deriva larga
80,0 % y 68,12, bytes 3021/3024) y base107 la
107 (88,3 %, 51,22, 40,83, 13,72, -9,68, 96,60,
94,28, 3009/3012). Entrenando cifra a cifra
como la 173: 0,017 muertes, 672,03 comidas,
35,38 dolores, bytes 3021/3024. Bayas 100 %,
119,53 comidas, 0,45 dolores, aptitud 168,63,
herencia entera (valor200 22,933 frente a 6,25,
comidas200 23,667 frente a 9,983, dolores200
0,367 frente a 1,867; fresh en bayas 53,3 %),
nivel 4 110,75, nivel 5 91,08 (puerta 90, sigue
cruzando), invertido entero (100 %, 119,05,
3,18, 162,68), la 77 entera (0,934, azar 3,381,
bytes 924, edicion 100 %/0, vueltas
0,458/0,186). Clase x lado heredero 95,0 %,
84,63, 2,45, signos 57/60; fresh 100 %, 91,28.
Ley cambiante heredero 95,0 %, 82,48, 4,35;
fresh 100 %, 88,92. Dos veces heredero 95,0 %,
79,77, 6,25; fresh 100 %, 86,60. Ley que nace
invertida heredero 98,3 %, 83,82, 4,38; fresh
100 %, 87,80, 4,35. Deriva vieja heredero
88,3 % (puerta 90 %), 74,27 comidas, 7,75
dolores; fresh 96,7 %, 82,60 comidas, 7,73
dolores: la vieja sigue sin cruzar, pero sube
una semilla. Deriva larga 350-650: heredero
81,7 % (puerta 90 %), 68,80 comidas, 9,85
dolores (puerta 10, cruza), aptitud 89,93;
fresh 88,3 %, 75,80 comidas, 10,18 dolores;
pieza_apagada 28,3 %, sin_clase 25,0 %,
clase_revuelta 6,7 %, gradiente 30,0 %. Dosis
heredero: 411,82 latidos atenuados en deriva
larga, 444,22 en la vieja, 475,95 en mundos de
lado, 501,00 en bayas y niveles, 0 en fresh.

Veredicto bajo la puerta pre-declarada:
NEGATIVO. No cruza la deriva larga heredero y
fresh (81,7 %/88,3 % frente a 90 %, dolores
fresh 10,18 frente a 10) ni la deriva vieja
heredero (88,3 % frente a 90 %); todo lo demas
si, incluido el nivel 5 (91,08 frente a 90) y
los dolores largos del heredero bajo el umbral.
Escuchar la regla mas bajo de adulto sube una
semilla en cada deriva y baja dolores sin
cobrar en lado ni niveles, pero no basta: el
cuello sigue en supervivencia en deriva.
Siguiente, que la cadena elija: bajar dolores
sin cobrar supervivencia en la mezcla larga,
con esta puerta entera como no-regresion y el
nivel 5 ya cruzado que no perder. 10 tests
nuevos; suite 2897 en verde, 27 saltados.
"""

from __future__ import annotations

from engine.nano_heir_age_dice_bit import (
    HeirAgeDiceBitFitnessStoreOrganism,
    HeirAgeDiceBitIdentityStoreOrganism)

HEIR_AGE_BONUS_STEP = 500
HEIR_AGE_BONUS_SCALE = 0.9


class HeirAgeBonusBitMixin:
    """Heredero adulto: bonus de clase x0,9 desde 500."""

    def __init__(self, *args,
                 heir_age_bonus_bit: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.heir_age_bonus_bit = heir_age_bonus_bit
        self.heir_age_bonus_steps = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   heir_age_bonus_bit: bool = True,
                   **kwargs):
        """Nace heredero; la edad no viaja en bytes."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            heir_age_bonus_bit=heir_age_bonus_bit,
            **kwargs)

    def _adult_heir_bonus(self) -> bool:
        return self.heir_age_bonus_bit \
            and self.born_from_bytes and self.learn \
            and self.keep_kind

    def live_one_step(self, sense, action, ate, hurt,
                      approach=0):
        result = super().live_one_step(
            sense, action, ate, hurt, approach)
        if self._adult_heir_bonus() \
                and self.heir_age_steps >= HEIR_AGE_BONUS_STEP:
            self.heir_age_bonus_steps += 1
        return result

    def kind_bit_bonus(self, action: int) -> float:
        bonus = super().kind_bit_bonus(action)
        if self._adult_heir_bonus() \
                and self.heir_age_steps >= HEIR_AGE_BONUS_STEP:
            return bonus * HEIR_AGE_BONUS_SCALE
        return bonus


class HeirAgeBonusBitIdentityStoreOrganism(
        HeirAgeBonusBitMixin,
        HeirAgeDiceBitIdentityStoreOrganism):
    """Bayas 173 con el heredero adulto atenuando."""


class HeirAgeBonusBitFitnessStoreOrganism(
        HeirAgeBonusBitMixin,
        HeirAgeDiceBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

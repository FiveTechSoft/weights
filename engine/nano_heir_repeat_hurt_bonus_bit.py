"""Aun mas bajo solo si el dolor se repite (ronda 186).

Una frase: quien nacio de bytes, en los 5 latidos
tras el ultimo dolor, escucha x0,6 total solo si
dolio 3 veces en los ultimos 100 latidos; si no,
x0,7 como la 184. Entrenando y fresh como la 185.

La 185 cerro NEGATIVA (escuchar aun mas bajo tras
doler ayuda en deriva vieja, heredero 95,0 %, pero
cobra en larga 85,0 % a 80,0 %, dolores 10,35,
fresh 88,3 %/10,25, nivel 5 91,08; suite 3019),
empujada como db0650c; HEAD remoto al empezar y
al cerrar db0650c, sin moverse (PR #154 del otro
Muse pendiente, su fichero no tocado). Humo previo
(20 semillas, variantes solo en evaluacion, sin
puerta medida, declarado en round186/PLAN.md):
volver a la 184 larga 90 %/74,95/9,15; atenuar mas
solo si el dolor se repite, 2 en 50 larga
90 %/74,50/9,15, 2 en 100 90 %/74,90/8,90, 3 en
100 90 %/75,40/8,90 y vieja 95 %/77,70/7,85; en
ambos brazos no mueve fresh y solo fresh cobra
supervivencia. La cadena elige un solo cambio:
dudar aun mas solo cuando el dolor se repite.

La pieza, sobre la 185 sin tocar clases
anteriores, sin op nuevo y sin bytes nuevos: todo
lo de la 185 intacto, y si aprende, guarda clase
y nacio de bytes, en los 5 latidos tras el ultimo
dolor el bonus extra de la 185 (x0,6 total) solo
se mantiene si dolio 3 veces en los ultimos 100
latidos; si no, se deshace y escucha x0,7 como la
184. Parametro heir_repeat_hurt_bonus_bit: True
candidato, False es la 185 tal cual con bytes
identicos. Sin clase inerte; congelado no entra;
dosis contada en latidos tras dolor repetido con
el bonus aun mas bajo; nada nuevo viaja, el dolor
no viaja en los bytes. Riesgos declarados antes
de medir: el humo baja dolores heredero solo
0,20 y cobra dolores viejos frente a la 184; la
dosis puede no generalizar; el nivel 5 ya cruzado
y la vieja cruzada no deben perderse; heredero y
fresh largos del humo 90 %/95 % con dolores
8,90/10,35 frente a puerta 90 % y 10; distinguir
por nacimiento es estado vivo, no sentido, aunque
el dolor repetido si es vivido; clase revuelta
puede atenuar sobre azar; bayas e invertido no se
midieron en el humo.

Medidas (demo en round186/demo186.py, 7080
pruebas; puerta 77 repetida): base185 apagada
reproduce la 185 cifra a cifra (bayas 100 %,
119,50 comidas, 0,52 dolores, aptitud 168,47,
valor200 22,933, nivel 4 110,75, nivel 5 91,08,
clase x lado 95,0 % y 84,30, ley cambiante
95,0 % y 82,03, dos veces 95,0 % y 79,12, deriva
vieja 95,0 % y 77,62, deriva larga 80,0 % y
68,60, bytes 3021/3024) y base107 la 107
(88,3 %, 51,22, 40,83, 13,72, -9,68, 96,60,
94,28, 3009/3012). Entrenando cifra a cifra como
la 185: 0,017 muertes, 672,03 comidas, 35,38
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
84,35, 2,45, signos 57/60; fresh 100 %, 91,28.
Ley cambiante heredero 95,0 %, 82,17, 4,37;
fresh 100 %, 88,93. Dos veces heredero 95,0 %,
79,42, 6,25; fresh 100 %, 86,62. Ley que nace
invertida heredero 98,3 %, 83,47, 4,43; fresh
100 %, 87,80, 4,35. Deriva vieja heredero
88,3 % (puerta 90 %, deja de cruzar), 74,15
comidas, 8,00 dolores; fresh 96,7 %, 82,55
comidas, 7,77 dolores. Deriva larga 350-650:
heredero 80,0 % (puerta 90 %), 68,23 comidas,
9,92 dolores (puerta 10, cruza), aptitud 88,40;
fresh 88,3 %, 75,63 comidas, 10,25 dolores,
cifra a cifra como la 185; pieza_apagada
28,3 %, sin_clase 25,0 %, clase_revuelta
13,3 %, gradiente 30,0 %. Dosis: 32,82 latidos
aun mas bajos por repeticion heredero en deriva
larga, 23,03 en la vieja, 3,07 en clase x lado,
0,10 en bayas; fresh 0,00 en derivas.

**Veredicto bajo la puerta pre-declarada:
NEGATIVO.** No cruza la deriva larga heredero y
fresh (80,0 %/88,3 % frente a 90 %, dolores
9,92/10,25 frente a 10) ni la vieja heredero
(88,3 % frente a 90 %); todo lo demas si,
incluido el nivel 5 (91,08 frente a 90).
Atenuar mas solo con dolor repetido baja los
dolores largos bajo la puerta (10,35 a 9,92) sin
subir supervivencia y cobra la vieja (95,0 % a
88,3 %): la repeticion distingue donde duele,
pero no donde la ley ya cambio. Siguiente, que
la cadena elija: bajar dolores sin cobrar
supervivencia en la mezcla larga, con esta
puerta entera como no-regresion y el nivel 5 ya
cruzado y la vieja cruzada que no perder. 11
tests nuevos; suite 3030 en verde, 27
saltados.
"""

from __future__ import annotations

from engine.nano_heir_deeper_hurt_bonus_bit import (
    HEIR_DEEPER_HURT_EXTRA,
    HeirDeeperHurtBonusBitFitnessStoreOrganism,
    HeirDeeperHurtBonusBitIdentityStoreOrganism)
from engine.nano_heir_recent_hurt_bonus_bit import (
    HEIR_RECENT_HURT_WINDOW)

HEIR_REPEAT_HURT_COUNT = 3
HEIR_REPEAT_HURT_WINDOW = 100


class HeirRepeatHurtBonusBitMixin:
    """Bonus x0,6 solo con dolor repetido; si no x0,7."""

    def __init__(self, *args,
                 heir_repeat_hurt_bonus_bit: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.heir_repeat_hurt_bonus_bit = \
            heir_repeat_hurt_bonus_bit
        self.heir_repeat_hurt_bonus_steps = 0
        self._heir_repeat_step = 0
        self._heir_repeat_hurts = []
        self._heir_repeat_undo = False

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   heir_repeat_hurt_bonus_bit: bool = True,
                   **kwargs):
        """Nace heredero; el dolor no viaja en bytes."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            heir_repeat_hurt_bonus_bit=
            heir_repeat_hurt_bonus_bit,
            **kwargs)

    def _heir_repeat_hurt(self) -> bool:
        return self.heir_repeat_hurt_bonus_bit \
            and self.learn and self.keep_kind \
            and self.born_from_bytes \
            and self._heir_repeat_hurts \
            and self._heir_repeat_step \
            - self._heir_repeat_hurts[-1] \
            <= HEIR_RECENT_HURT_WINDOW

    def _heir_repeated(self) -> bool:
        return sum(
            1 for t in self._heir_repeat_hurts
            if self._heir_repeat_step - t
            <= HEIR_REPEAT_HURT_WINDOW) \
            >= HEIR_REPEAT_HURT_COUNT

    def kind_bit_bonus(self, action: int) -> float:
        bonus = super().kind_bit_bonus(action)
        if self._heir_repeat_undo:
            return bonus / HEIR_DEEPER_HURT_EXTRA
        return bonus

    def act(self, sense: tuple) -> int:
        if self._heir_repeat_hurt():
            if self._heir_repeated():
                self.heir_repeat_hurt_bonus_steps += 1
                return super().act(sense)
            self._heir_repeat_undo = True
            try:
                return super().act(sense)
            finally:
                self._heir_repeat_undo = False
        return super().act(sense)

    def live_one_step(self, sense, action, ate, hurt,
                      approach=0):
        result = super().live_one_step(
            sense, action, ate, hurt, approach)
        self._heir_repeat_step += 1
        if hurt:
            self._heir_repeat_hurts.append(
                self._heir_repeat_step)
            self._heir_repeat_hurts = [
                t for t in self._heir_repeat_hurts
                if self._heir_repeat_step - t
                <= HEIR_REPEAT_HURT_WINDOW]
        return result


class HeirRepeatHurtBonusBitIdentityStoreOrganism(
        HeirRepeatHurtBonusBitMixin,
        HeirDeeperHurtBonusBitIdentityStoreOrganism):
    """Bayas 185 con atenuacion por dolor repetido."""


class HeirRepeatHurtBonusBitFitnessStoreOrganism(
        HeirRepeatHurtBonusBitMixin,
        HeirDeeperHurtBonusBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

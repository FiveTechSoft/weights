"""Atenuacion graduada por repeticion (ronda 187).

Una frase: quien nacio de bytes, en los 5 latidos
tras el ultimo dolor, escucha x0,7 con un dolor,
x0,6 con dos en 100 latidos y x0,514 con tres o
mas. Entrenando y fresh como la 186.

La 186 cerro NEGATIVA (atenuar mas solo si el
dolor se repite baja dolores largos 10,35 a 9,92
sin subir supervivencia, larga heredero 80,0 %,
vieja cae 95,0 % a 88,3 %, fresh 88,3 %/10,25,
nivel 5 91,08; suite 3030), empujada como
f7646f0; HEAD remoto al empezar f7646f0 (PR #154
del otro Muse pendiente, su fichero no tocado).
Humo previo (20 semillas, variantes solo en
evaluacion, sin puerta medida, declarado en
round187/PLAN.md): base186 larga 90 %/75,40/8,90;
atenuar aun mas con 3 en 100 larga
95 %/76,95/9,15; graduada extra x6/7 con 2 en 100
larga 95 %/76,90/8,95 y vieja 95 %/78,30/7,70;
en fresh atenuar cobra o no mueve; dados por
dolor, espera, sostenida a 5 y decaimiento
cobran. La cadena elige un solo cambio: graduar
la atenuacion por repeticion.

La pieza, sobre la 186 sin tocar clases
anteriores, sin op nuevo y sin bytes nuevos: todo
lo de la 186 intacto, y si aprende, guarda clase
y nacio de bytes, en los 5 latidos tras el ultimo
dolor, si dolio 2 veces en los ultimos 100
latidos, el bonus se atenua un paso mas (x6/7
extra). Parametro heir_graded_hurt_bonus_bit:
True candidato, False es la 186 tal cual con
bytes identicos. Sin clase inerte; congelado no
entra; dosis contada en latidos con atenuacion
graduada; nada nuevo viaja, el dolor no viaja en
los bytes. Riesgos declarados antes de medir: el
humo puede no generalizar; fresh queda como la
186; el nivel 5 ya cruzado y la vieja no deben
perderse; heredero y fresh largos del humo
95 %/95 % con dolores 8,95/10,35 frente a puerta
90 % y 10; distinguir por nacimiento es estado
vivo, no sentido, aunque el dolor repetido si es
vivido; clase revuelta puede atenuar sobre azar;
bayas e invertido no se midieron en el humo.

Medidas (demo en round187/demo187.py, 7080
pruebas; puerta 77 repetida): base186 apagada
reproduce la 186 cifra a cifra (bayas 100 %,
119,50 comidas, 0,52 dolores, aptitud 168,47,
valor200 22,933, nivel 4 110,75, nivel 5 91,08,
clase x lado 95,0 % y 84,35, ley cambiante
95,0 % y 82,17, dos veces 95,0 % y 79,42, deriva
vieja 88,3 % y 74,15, deriva larga 80,0 % y
68,23, bytes 3021/3024) y base107 la 107
(88,3 %, 51,22, 40,83, 13,72, -9,68, 96,60,
94,28, 3009/3012). Entrenando cifra a cifra como
la 186: 0,017 muertes, 672,03 comidas, 35,38
dolores, bytes 3021/3024. Bayas 100 %, 119,50
comidas, 0,52 dolores, aptitud 168,47, herencia
entera (valor200 22,933 frente a 6,233,
comidas200 23,667 frente a 9,933, dolores200
0,367 frente a 1,850; fresh en bayas 53,3 %),
nivel 4 110,75, nivel 5 91,08 (puerta 90, sigue
cruzando), invertido entero (100 %, 118,45,
3,72, 161,02), la 77 entera (0,934, azar 3,381,
bytes 924, edicion 100 %/0, vueltas
0,458/0,186). Clase x lado heredero 95,0 %,
84,30, 2,47, signos 57/60; fresh 100 %, 91,28.
Ley cambiante heredero 95,0 %, 82,07, 4,37;
fresh 100 %, 88,93. Dos veces heredero 95,0 %,
79,32, 6,27; fresh 100 %, 86,62. Ley que nace
invertida heredero 98,3 %, 83,42, 4,43; fresh
100 %, 87,80, 4,35. Deriva vieja heredero
90,0 % (puerta 90 %, vuelve a cruzar), 75,07
comidas, 7,85 dolores; fresh 96,7 %, 82,55
comidas, 7,77 dolores. Deriva larga 350-650:
heredero 80,0 % (puerta 90 %), 67,77 comidas,
9,88 dolores (puerta 10, cruza), aptitud 88,00;
fresh 88,3 %, 75,63 comidas, 10,25 dolores,
cifra a cifra como la 186; pieza_apagada
28,3 %, sin_clase 25,0 %, clase_revuelta
11,7 %, gradiente 30,0 %. Dosis: 45,13 latidos
con atenuacion graduada heredero en deriva
larga, 33,85 en la vieja, 7,27 en clase x lado,
0,70 en bayas; fresh 0,00 en derivas.

**Veredicto bajo la puerta pre-declarada:
NEGATIVO.** No cruza la deriva larga heredero y
fresh (80,0 %/88,3 % frente a 90 %, dolores
9,88/10,25 frente a 10); todo lo demas si,
incluido el nivel 5 (91,08 frente a 90) y la
vieja heredero, que vuelve a cruzar (88,3 % a
90,0 %). Graduar la atenuacion recupera la vieja
y baja un poco los dolores largos (9,92 a 9,88)
sin subir supervivencia larga y cobrando comidas
(68,23 a 67,77): el humo no generaliza en
supervivencia. Siguiente, que la cadena elija:
bajar dolores sin cobrar supervivencia en la
mezcla larga, con esta puerta entera como
no-regresion y el nivel 5 ya cruzado y la vieja
cruzada que no perder. 11 tests nuevos; suite
3041 en verde, 27 saltados.
"""

from __future__ import annotations

from engine.nano_heir_recent_hurt_bonus_bit import (
    HEIR_RECENT_HURT_WINDOW)
from engine.nano_heir_repeat_hurt_bonus_bit import (
    HEIR_REPEAT_HURT_WINDOW,
    HeirRepeatHurtBonusBitFitnessStoreOrganism,
    HeirRepeatHurtBonusBitIdentityStoreOrganism)

HEIR_GRADED_HURT_COUNT = 2
HEIR_GRADED_HURT_EXTRA = 6.0 / 7.0


class HeirGradedHurtBonusBitMixin:
    """Un paso mas bajo si dolio 2 veces en 100."""

    def __init__(self, *args,
                 heir_graded_hurt_bonus_bit: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.heir_graded_hurt_bonus_bit = \
            heir_graded_hurt_bonus_bit
        self.heir_graded_hurt_bonus_steps = 0
        self._heir_graded_step = 0
        self._heir_graded_hurts = []
        self._heir_graded_active = False

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   heir_graded_hurt_bonus_bit: bool = True,
                   **kwargs):
        """Nace heredero; el dolor no viaja en bytes."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            heir_graded_hurt_bonus_bit=
            heir_graded_hurt_bonus_bit,
            **kwargs)

    def _heir_graded(self) -> bool:
        return self.heir_graded_hurt_bonus_bit \
            and self.learn and self.keep_kind \
            and self.born_from_bytes \
            and self._heir_graded_hurts \
            and self._heir_graded_step \
            - self._heir_graded_hurts[-1] \
            <= HEIR_RECENT_HURT_WINDOW \
            and sum(
                1 for t in self._heir_graded_hurts
                if self._heir_graded_step - t
                <= HEIR_REPEAT_HURT_WINDOW) \
            >= HEIR_GRADED_HURT_COUNT

    def kind_bit_bonus(self, action: int) -> float:
        bonus = super().kind_bit_bonus(action)
        if self._heir_graded_active:
            return bonus * HEIR_GRADED_HURT_EXTRA
        return bonus

    def act(self, sense: tuple) -> int:
        if self._heir_graded():
            self.heir_graded_hurt_bonus_steps += 1
            self._heir_graded_active = True
            try:
                return super().act(sense)
            finally:
                self._heir_graded_active = False
        return super().act(sense)

    def live_one_step(self, sense, action, ate, hurt,
                      approach=0):
        result = super().live_one_step(
            sense, action, ate, hurt, approach)
        self._heir_graded_step += 1
        if hurt:
            self._heir_graded_hurts.append(
                self._heir_graded_step)
            self._heir_graded_hurts = [
                t for t in self._heir_graded_hurts
                if self._heir_graded_step - t
                <= HEIR_REPEAT_HURT_WINDOW]
        return result


class HeirGradedHurtBonusBitIdentityStoreOrganism(
        HeirGradedHurtBonusBitMixin,
        HeirRepeatHurtBonusBitIdentityStoreOrganism):
    """Bayas 186 con atenuacion graduada."""


class HeirGradedHurtBonusBitFitnessStoreOrganism(
        HeirGradedHurtBonusBitMixin,
        HeirRepeatHurtBonusBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

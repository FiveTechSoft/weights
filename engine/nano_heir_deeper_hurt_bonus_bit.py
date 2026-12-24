"""Tras doler, el heredero escucha aun mas bajo (ronda 185).

Una frase: quien nacio de bytes, en los 5 latidos
tras el ultimo dolor, multiplica su bonus de clase
por 0,6 total al actuar en vez del 0,7 de la 184;
entrenando y fresh escuchan como la 184.

La 184 cerro NEGATIVA pero con avance (escuchar
mas bajo tras doler: larga heredero 81,7 % a
85,0 %, vieja heredero cruza por primera vez
90,0 %, dolores largos 10,12, fresh 88,3 %/10,25,
nivel 5 91,08; suite 3008), empujada como
6907e4a; HEAD remoto al empezar 6907e4a. Humo
previo (20 semillas, variantes solo en evaluacion,
sin puerta medida, declarado en round185/PLAN.md):
escuchar mas bajo tras doler tambien fresh cobra
supervivencia o dolores fresh; ventana heredero
de 8 cobra supervivencia y de 3 devuelve dolores;
x0,6 total en 5 latidos baja dolores largos
heredero 9,15 a 9,10 sin cobrar supervivencia ni
nivel 5; atenuar tras comida, dados tras dolor,
espera fresh, sostenida fresh, bonus adulto fresh,
decaimiento y partir al doler cobran o no mueven.
La cadena elige un solo cambio: dudar aun mas de
la regla heredada justo despues de que duela.

La pieza, sobre la 184 sin tocar clases
anteriores, sin op nuevo y sin bytes nuevos: todo
lo de la 184 intacto, y si aprende, guarda clase
y nacio de bytes, en los 5 latidos tras el ultimo
dolor su bonus de clase se multiplica por 0,6/0,7
mas al actuar (x0,6 total). Parametro
heir_deeper_hurt_bonus_bit: True candidato, False
es la 184 tal cual con bytes identicos. Sin clase
inerte; congelado no entra; dosis contada en
latidos tras dolor con el bonus aun mas bajo;
nada nuevo viaja, el dolor reciente no viaja en
los bytes. Riesgos declarados antes de medir: el
humo baja dolores heredero solo 0,05 y cobra
comidas largas y dolores viejos; la dosis puede
no generalizar; el nivel 5 ya cruzado y la vieja
recien cruzada no deben perderse; heredero y
fresh largos del humo 90 %/95 % con dolores
9,10/10,35 frente a puerta 90 % y 10; distinguir
por nacimiento es estado vivo, no sentido, aunque
el dolor reciente si es vivido; clase revuelta
puede atenuar sobre azar; bayas e invertido no se
midieron en el humo.

Medidas (demo en round185/demo185.py, 7080 pruebas; puerta 77 repetida): base184 apagada reproduce la 184 cifra a cifra (bayas 100 %, 119,50 comidas, 0,52 dolores, aptitud 168,47, valor200 22,933, nivel 4 110,75, nivel 5 91,08, clase x lado 95,0 % y 84,37, ley cambiante 95,0 % y 82,20, dos veces 95,0 % y 79,42, deriva vieja 90,0 % y 74,82, deriva larga 85,0 % y 70,15, bytes 3021/3024) y base107 la 107 (88,3 %, 51,22, 40,83, 13,72, -9,68, 96,60, 94,28, 3009/3012). Entrenando cifra a cifra como la 184: 0,017 muertes, 672,03 comidas, 35,38 dolores, bytes 3021/3024. Bayas 100 %, 119,50 comidas, 0,52 dolores, aptitud 168,47, herencia entera (valor200 22,933 frente a 6,233, comidas200 23,667 frente a 9,933, dolores200 0,367 frente a 1,850; fresh en bayas 53,3 %), nivel 4 110,75, nivel 5 91,08 (puerta 90, sigue cruzando), invertido entero (100 %, 118,40, 3,63, 161,13), la 77 entera (0,934, azar 3,381, bytes 924, edicion 100 %/0, vueltas 0,458/0,186). Clase x lado heredero 95,0 %, 84,30, 2,45, signos 57/60; fresh 100 %, 91,28. Ley cambiante heredero 95,0 %, 82,03, 4,35; fresh 100 %, 88,93. Dos veces heredero 95,0 %, 79,12, 6,27; fresh 100 %, 86,62. Ley que nace invertida heredero 98,3 %, 83,33, 4,43; fresh 100 %, 87,80, 4,35. Deriva vieja heredero 95,0 % (puerta 90 %, cruza y sube), 77,62 comidas, 8,07 dolores; fresh 96,7 %, 82,55 comidas, 7,77 dolores. Deriva larga 350-650: heredero 80,0 % (puerta 90 %), 68,60 comidas, 10,35 dolores (puerta 10), aptitud 87,90; fresh 88,3 %, 75,63 comidas, 10,25 dolores, cifra a cifra como la 184; pieza_apagada 28,3 %, sin_clase 25,0 %, clase_revuelta 13,3 %, gradiente 30,0 %. Dosis: 60,55 latidos aun mas bajos heredero en deriva larga, 47,88 en la vieja, 14,32 en clase x lado, 3,10 en bayas, 3,55/8,23 en niveles 4/5; fresh 0,00 en derivas.

**Veredicto bajo la puerta pre-declarada: NEGATIVO.** No cruza la deriva larga heredero y fresh (80,0 %/88,3 % frente a 90 %, dolores 10,35/10,25 frente a 10); todo lo demas si, incluido el nivel 5 (91,08 frente a 90) y la deriva vieja heredero, que sube de 90,0 % a 95,0 %. Escuchar aun mas bajo tras doler ayuda donde la ley deriva vieja y cobra donde la mezcla es larga: pierde tres semillas largas frente a la 184 (85,0 % a 80,0 %) y los dolores largos suben de 10,12 a 10,35; la dosis del humo no generaliza en la larga y el cuello sigue en la mezcla larga, ahora con fresh tambien. Siguiente, que la cadena elija: bajar dolores sin cobrar supervivencia en la mezcla larga, con esta puerta entera como no-regresion y el nivel 5 ya cruzado y la vieja cruzada que no perder. 11 tests nuevos; suite 3019 en verde, 27 saltados.
"""

from __future__ import annotations

from engine.nano_heir_recent_hurt_bonus_bit import (
    HEIR_RECENT_HURT_BONUS_SCALE,
    HEIR_RECENT_HURT_WINDOW,
    HeirRecentHurtBonusBitFitnessStoreOrganism,
    HeirRecentHurtBonusBitIdentityStoreOrganism)

HEIR_DEEPER_HURT_BONUS_SCALE = 0.6
HEIR_DEEPER_HURT_EXTRA = (
    HEIR_DEEPER_HURT_BONUS_SCALE
    / HEIR_RECENT_HURT_BONUS_SCALE)


class HeirDeeperHurtBonusBitMixin:
    """Bonus x0,6 total en 5 latidos tras doler."""

    def __init__(self, *args,
                 heir_deeper_hurt_bonus_bit: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.heir_deeper_hurt_bonus_bit = \
            heir_deeper_hurt_bonus_bit
        self.heir_deeper_hurt_bonus_steps = 0
        self._heir_deeper_hurt_step = 0
        self._heir_deeper_hurt_last = -10 ** 9
        self._heir_deeper_hurt_active = False

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   heir_deeper_hurt_bonus_bit: bool = True,
                   **kwargs):
        """Nace heredero; el dolor no viaja en bytes."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            heir_deeper_hurt_bonus_bit=
            heir_deeper_hurt_bonus_bit,
            **kwargs)

    def _heir_deeper_hurt(self) -> bool:
        return self.heir_deeper_hurt_bonus_bit \
            and self.learn and self.keep_kind \
            and self.born_from_bytes \
            and self._heir_deeper_hurt_step \
            - self._heir_deeper_hurt_last \
            <= HEIR_RECENT_HURT_WINDOW

    def kind_bit_bonus(self, action: int) -> float:
        bonus = super().kind_bit_bonus(action)
        if self._heir_deeper_hurt_active:
            return bonus * HEIR_DEEPER_HURT_EXTRA
        return bonus

    def act(self, sense: tuple) -> int:
        if self._heir_deeper_hurt():
            self.heir_deeper_hurt_bonus_steps += 1
            self._heir_deeper_hurt_active = True
            try:
                return super().act(sense)
            finally:
                self._heir_deeper_hurt_active = False
        return super().act(sense)

    def live_one_step(self, sense, action, ate, hurt,
                      approach=0):
        result = super().live_one_step(
            sense, action, ate, hurt, approach)
        self._heir_deeper_hurt_step += 1
        if hurt:
            self._heir_deeper_hurt_last = \
                self._heir_deeper_hurt_step
        return result


class HeirDeeperHurtBonusBitIdentityStoreOrganism(
        HeirDeeperHurtBonusBitMixin,
        HeirRecentHurtBonusBitIdentityStoreOrganism):
    """Bayas 184 con la regla aun mas baja tras doler."""


class HeirDeeperHurtBonusBitFitnessStoreOrganism(
        HeirDeeperHurtBonusBitMixin,
        HeirRecentHurtBonusBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

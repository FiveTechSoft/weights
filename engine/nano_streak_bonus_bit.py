"""En racha sin salida la regla suena mas bajo (ronda 179).

Una frase: heredero y fresh, con racha sin salida
de al menos 6, multiplican su bonus de clase por
0,9 al actuar. Entrenando escucha como la 178.

La 178 cerro NEGATIVA (partir otra vez a racha 36
nunca entra, dosis 0, candidato cifra a cifra la
177; larga heredero 81,7 %/9,98, vieja 88,3 %,
fresh 88,3 %/10,25, nivel 5 91,08; suite 2939),
con el push de la 178 pendiente de tarjeta al
empezar; HEAD remoto al empezar 286d192. Humo
previo (20 semillas, variantes solo en evaluacion,
sin puerta medida, declarado en round179/PLAN.md):
partir otra vez fresh a 18 cobra, a 24 cobra
comidas, a 30 no mueve; heredero a 18 cobra, a 24
y 30 no mueve; bonus y dados por edad, ventana,
joven, espera y sostenida cobran o no mueven;
bonus en racha 6 x0,9 no mueve ninguna cifra;
dados en racha, decaimiento y bonus total cobran.
La cadena elige un solo cambio: atenuar en racha.

La pieza, sobre la 178 sin tocar clases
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
extra x1,2 desde 500, dados tranquilos en racha
solo fresh, fresh parte otra vez a racha 36, dados
tarde, regla suave y partido heredado/propio
intactos, y si aprende, guarda clase y su epsilon
es como mucho 0,02, con racha sin salida de al
menos 6 su bonus de clase se multiplica por 0,9
al actuar. Parametro streak_bonus_bit: True
candidato, False es la 178 tal cual con bytes
identicos. Sin clase inerte; congelado no entra;
dosis contada en latidos en racha con el bonus
atenuado; nada nuevo viaja, la racha no viaja en
los bytes. Riesgos declarados antes de medir: el
humo no mueve ninguna cifra y fresh queda como la
178; atenuar puede cobrar en la demo de 60; el
nivel 5 ya cruzado no debe perderse; heredero y
fresh largos del humo 90 %/95 % con dolores
9,55/10,35 frente a puerta 90 % y 10; distinguir
por epsilon es estado vivo, no sentido, aunque la
racha si es vivida; clase revuelta puede atenuar
sobre azar; bayas e invertido no se midieron en
el humo.
Medidas (demo en round179/demo179.py, 7080 pruebas; puerta 77 repetida): base178 apagada reproduce la 178 cifra a cifra (bayas 100 %, 119,50 comidas, 0,52 dolores, aptitud 168,47, valor200 22,933, nivel 4 110,75, nivel 5 91,08, clase x lado 95,0 % y 84,45, ley cambiante 95,0 % y 82,32, dos veces 95,0 % y 79,62, deriva vieja 88,3 % y 73,77, deriva larga 81,7 % y 68,48, bytes 3021/3024) y base107 la 107 (88,3 %, 51,22, 40,83, 13,72, -9,68, 96,60, 94,28, 3009/3012). Entrenando cifra a cifra como la 178: 0,017 muertes, 672,03 comidas, 35,38 dolores, bytes 3021/3024. Bayas 100 %, 119,50 comidas, 0,52 dolores, aptitud 168,47, herencia entera (valor200 22,933 frente a 6,233, comidas200 23,667 frente a 9,933, dolores200 0,367 frente a 1,850; fresh en bayas 53,3 %), nivel 4 110,75, nivel 5 91,08 (puerta 90, sigue cruzando), invertido entero (100 %, 118,40, 3,63, 161,13), la 77 entera (0,934, azar 3,381, bytes 924, edicion 100 %/0, vueltas 0,458/0,186). Clase x lado heredero 95,0 %, 84,45, 2,45, signos 57/60; fresh 100 %, 91,28. Ley cambiante heredero 95,0 %, 82,32, 4,35; fresh 100 %, 88,93. Dos veces heredero 95,0 %, 79,62, 6,25; fresh 100 %, 86,62. Ley que nace invertida heredero 98,3 %, 83,63, 4,38; fresh 100 %, 87,80, 4,35. Deriva vieja heredero 88,3 % (puerta 90 %), 73,77 comidas, 7,77 dolores; fresh 96,7 %, 82,55 comidas, 7,77 dolores: la vieja sigue sin cruzar. Deriva larga 350-650: heredero 81,7 % (puerta 90 %), 68,48 comidas, 9,98 dolores (puerta 10, cruza), aptitud 89,35; fresh 88,3 %, 75,63 comidas, 10,25 dolores; pieza_apagada 28,3 %, sin_clase 25,0 %, clase_revuelta 6,7 %, gradiente 30,0 %. Dosis: 45,72 latidos atenuados heredero en deriva larga, 41,67 en la vieja, 42,52 en mundos de lado, 48,20 en bayas, 0 en niveles; fresh 12,27 en derivas.

**Veredicto bajo la puerta pre-declarada: NEGATIVO.** No cruza la deriva larga heredero y fresh (81,7 %/88,3 % frente a 90 %, dolores fresh 10,25 frente a 10) ni la deriva vieja heredero (88,3 % frente a 90 %); todo lo demas si, incluido el nivel 5 (91,08 frente a 90) y los dolores largos del heredero bajo el umbral. Atenuar el bonus en racha entra de verdad (dosis 45,72 latidos en deriva larga) pero el candidato es cifra a cifra la 178 en todo: el bonus satura el argmax y un 10 % menos no cambia ninguna accion. Siguiente, que la cadena elija: bajar dolores sin cobrar supervivencia en la mezcla larga, con esta puerta entera como no-regresion y el nivel 5 ya cruzado que no perder. 12 tests nuevos; suite 2951 en verde, 27 saltados.
"""

from __future__ import annotations

from engine.nano_fresh_again_halved_bit import (
    FreshAgainHalvedBitFitnessStoreOrganism,
    FreshAgainHalvedBitIdentityStoreOrganism)

STREAK_BONUS_STREAK = 6
STREAK_BONUS_SCALE = 0.9
STREAK_BONUS_EPSILON_MAX = 0.02


class StreakBonusBitMixin:
    """En racha sin salida: bonus de clase x0,9."""

    def __init__(self, *args,
                 streak_bonus_bit: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.streak_bonus_bit = streak_bonus_bit
        self.streak_bonus_steps = 0
        self._streak_bonus_active = False

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   streak_bonus_bit: bool = True,
                   **kwargs):
        """Nace heredero; la racha no viaja en bytes."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            streak_bonus_bit=streak_bonus_bit,
            **kwargs)

    def _streak_bonus(self) -> bool:
        return self.streak_bonus_bit and self.learn \
            and self.keep_kind \
            and self.epsilon <= STREAK_BONUS_EPSILON_MAX \
            and self.no_exit_streak >= STREAK_BONUS_STREAK

    def kind_bit_bonus(self, action: int) -> float:
        bonus = super().kind_bit_bonus(action)
        if self._streak_bonus_active:
            return bonus * STREAK_BONUS_SCALE
        return bonus

    def act(self, sense: tuple) -> int:
        if self._streak_bonus():
            self.streak_bonus_steps += 1
            self._streak_bonus_active = True
            try:
                return super().act(sense)
            finally:
                self._streak_bonus_active = False
        return super().act(sense)


class StreakBonusBitIdentityStoreOrganism(
        StreakBonusBitMixin,
        FreshAgainHalvedBitIdentityStoreOrganism):
    """Bayas 178 con la regla mas baja en racha."""


class StreakBonusBitFitnessStoreOrganism(
        StreakBonusBitMixin,
        FreshAgainHalvedBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

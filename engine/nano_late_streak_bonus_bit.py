"""En racha larga la regla suena a mitad (ronda 181).

Una frase: heredero y fresh, con racha sin salida
de al menos 12, multiplican su bonus de clase por
0,5 total al actuar, en vez del 0,7 desde racha 6
de la 180. Entrenando escucha como la 180.

La 180 cerro NEGATIVA (atenuar bonus en racha a
x0,7 entra pero apenas cambia acciones, candidato
cifra a cifra la 179 salvo 0,04 comidas; larga
heredero 81,7 %/9,98, vieja 88,3 %, fresh
88,3 %/10,25, nivel 5 91,08; suite 2963), con el
push de 178-180 pendiente de tarjeta al empezar;
HEAD remoto al empezar 286d192. Humo previo (20
semillas, variantes solo en evaluacion, sin puerta
medida, declarado en round181/PLAN.md): bonus en
racha 10 x0,5 cobra heredero y x0,3 cobra
supervivencia; bonus en racha 12 x0,5 no mueve
ninguna cifra; dados en racha, espera de 2 o sin
espera, sostenida desde 5, partir otra vez,
comida reciente, prueba a racha 5 fresh y bonus
por hambre cobran o no mueven. La cadena elige un
solo cambio: esperar mas antes de desconfiar y
desconfiar mas en racha larga.

La pieza, sobre la 180 sin tocar clases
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
bonus x0,9 desde 500, heredero adulto dados
extra x1,2 desde 500, dados tranquilos en racha
solo fresh, fresh parte otra vez a racha 36,
bonus en racha x0,7 desde 6 sustituido por x0,5
desde 12, dados tarde, regla suave y partido
heredado/propio intactos, y si aprende, guarda
clase y su epsilon es como mucho 0,02, con racha
sin salida de al menos 12 su bonus de clase se
multiplica por 0,5 al actuar. Parametro
late_streak_bonus_bit: True candidato, False es
la 180 tal cual con bytes identicos. Sin clase
inerte; congelado no entra; dosis contada en
latidos en racha con el bonus atenuado; nada
nuevo viaja, la racha no viaja en los bytes.
Riesgos declarados antes de medir: el humo no
mueve ninguna cifra y fresh queda como la 180;
en racha 10 x0,5 ya cobraba en el humo; el nivel
5 ya cruzado no debe perderse; heredero y fresh
largos del humo 90 %/95 % con dolores
9,55/10,35 frente a puerta 90 % y 10; distinguir
por epsilon es estado vivo, no sentido, aunque
la racha si es vivida; clase revuelta puede
atenuar sobre azar; bayas e invertido no se
midieron en el humo.
Medidas (demo en round181/demo181.py, 7080 pruebas; puerta 77 repetida): base180 apagada reproduce la 180 cifra a cifra (bayas 100 %, 119,50 comidas, 0,52 dolores, aptitud 168,47, valor200 22,933, nivel 4 110,75, nivel 5 91,08, clase x lado 95,0 % y 84,45, ley cambiante 95,0 % y 82,32, dos veces 95,0 % y 79,62, deriva vieja 88,3 % y 73,73, deriva larga 81,7 % y 68,48, bytes 3021/3024) y base107 la 107 (88,3 %, 51,22, 40,83, 13,72, -9,68, 96,60, 94,28, 3009/3012). Entrenando cifra a cifra como la 180: 0,017 muertes, 672,03 comidas, 35,38 dolores, bytes 3021/3024. Bayas 100 %, 119,50 comidas, 0,52 dolores, aptitud 168,47, herencia entera (valor200 22,933 frente a 6,233, comidas200 23,667 frente a 9,933, dolores200 0,367 frente a 1,850; fresh en bayas 53,3 %), nivel 4 110,75, nivel 5 91,08 (puerta 90, sigue cruzando), invertido entero (100 %, 118,40, 3,63, 161,13), la 77 entera (0,934, azar 3,381, bytes 924, edicion 100 %/0, vueltas 0,458/0,186). Clase x lado heredero 95,0 %, 84,45, 2,45, signos 57/60; fresh 100 %, 91,28. Ley cambiante heredero 95,0 %, 82,32, 4,35; fresh 100 %, 88,93. Dos veces heredero 95,0 %, 79,62, 6,25; fresh 100 %, 86,62. Ley que nace invertida heredero 98,3 %, 83,63, 4,38; fresh 100 %, 87,80, 4,35. Deriva vieja heredero 88,3 % (puerta 90 %), 73,77 comidas, 7,77 dolores; fresh 96,7 %, 82,55 comidas, 7,77 dolores: la vieja sigue sin cruzar. Deriva larga 350-650: heredero 81,7 % (puerta 90 %), 68,48 comidas, 9,98 dolores (puerta 10, cruza), aptitud 89,35; fresh 88,3 %, 75,63 comidas, 10,25 dolores; pieza_apagada 28,3 %, sin_clase 25,0 %, clase_revuelta 6,7 %, gradiente 30,0 %. Dosis: 36,20 latidos atenuados heredero en deriva larga, 33,28 en la vieja, 34,08 en mundos de lado, 0,23 en bayas, 0 en niveles; fresh 6,75 en derivas.

**Veredicto bajo la puerta pre-declarada: NEGATIVO.** No cruza la deriva larga heredero y fresh (81,7 %/88,3 % frente a 90 %, dolores fresh 10,25 frente a 10) ni la deriva vieja heredero (88,3 % frente a 90 %); todo lo demas si, incluido el nivel 5 (91,08 frente a 90) y los dolores largos del heredero bajo el umbral. Esperar a racha 12 para atenuar a mitad entra de verdad (dosis 36,20 latidos en deriva larga) pero el candidato es cifra a cifra la 180 en todo salvo 0,04 comidas en la deriva vieja, que vuelven a la cifra de la 179: el bonus sigue saturando el argmax y ni atenuar antes ni atenuar mas tarde cambia apenas ninguna accion. Siguiente, que la cadena elija: bajar dolores sin cobrar supervivencia en la mezcla larga, con esta puerta entera como no-regresion y el nivel 5 ya cruzado que no perder. 12 tests nuevos; suite 2975 en verde, 27 saltados.
"""



from __future__ import annotations

from engine.nano_deep_streak_bonus_bit import (
    DeepStreakBonusBitFitnessStoreOrganism,
    DeepStreakBonusBitIdentityStoreOrganism)

LATE_STREAK_BONUS_STREAK = 12
LATE_STREAK_BONUS_SCALE = 0.5
LATE_STREAK_BONUS_EPSILON_MAX = 0.02


class LateStreakBonusBitMixin:
    """En racha larga: bonus de clase x0,5 total."""

    def __init__(self, *args,
                 late_streak_bonus_bit: bool = True,
                 **kwargs):
        # Candidato: el x0,7 desde 6 de la 180 no
        # entra, entra el x0,5 desde 12. Apagado: 180.
        if late_streak_bonus_bit:
            kwargs["deep_streak_bonus_bit"] = False
            kwargs["streak_bonus_bit"] = False
        super().__init__(*args, **kwargs)
        self.late_streak_bonus_bit = late_streak_bonus_bit
        self.late_streak_bonus_steps = 0
        self._late_streak_bonus_active = False

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   late_streak_bonus_bit: bool = True,
                   **kwargs):
        """Nace heredero; la racha no viaja en bytes."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            late_streak_bonus_bit=late_streak_bonus_bit,
            **kwargs)

    def _late_streak_bonus(self) -> bool:
        return self.late_streak_bonus_bit and self.learn \
            and self.keep_kind \
            and self.epsilon <= LATE_STREAK_BONUS_EPSILON_MAX \
            and self.no_exit_streak >= LATE_STREAK_BONUS_STREAK

    def kind_bit_bonus(self, action: int) -> float:
        bonus = super().kind_bit_bonus(action)
        if self._late_streak_bonus_active:
            return bonus * LATE_STREAK_BONUS_SCALE
        return bonus

    def act(self, sense: tuple) -> int:
        if self._late_streak_bonus():
            self.late_streak_bonus_steps += 1
            self._late_streak_bonus_active = True
            try:
                return super().act(sense)
            finally:
                self._late_streak_bonus_active = False
        return super().act(sense)


class LateStreakBonusBitIdentityStoreOrganism(
        LateStreakBonusBitMixin,
        DeepStreakBonusBitIdentityStoreOrganism):
    """Bayas 180 con la regla a mitad en racha larga."""


class LateStreakBonusBitFitnessStoreOrganism(
        LateStreakBonusBitMixin,
        DeepStreakBonusBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

"""Partir otra vez a racha 24 (ronda 182).

Una frase: heredero y fresh, con racha sin salida
de al menos 24, parten otra vez sus cuentas
propias a mitad, una vez por episodio. Entrenando
parte como la 181.

La 181 cerro NEGATIVA (atenuar a mitad en racha
12 entra pero no cambia acciones, candidato cifra
a cifra la 180 salvo 0,04 comidas; larga heredero
81,7 %/9,98, vieja 88,3 %, fresh 88,3 %/10,25,
nivel 5 91,08; suite 2975), con el push de
178-181 pendiente de tarjeta al empezar; HEAD
remoto al empezar 286d192. Humo previo (20
semillas, variantes solo en evaluacion, sin puerta
medida, declarado en round182/PLAN.md): silenciar
la regla en racha cobra supervivencia, invertirla
cobra en ambos brazos, intercambiar las cuentas
es desastroso, dados cero en racha no mueven o
cobran, sostenida desde 4 y esperar solo en racha
cobran; partir otra vez a racha 24 en ambos deja
al heredero cifra a cifra y cobra solo comidas
fresh. La cadena elige un solo cambio: dudar de
las cuentas propias una vez mas en racha muy
larga.

La pieza, sobre la 181 sin tocar clases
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
bonus en racha x0,5 desde 12, dados tarde, regla
suave y partido heredado/propio intactos, y si
aprende, guarda clase y su epsilon es como
mucho 0,02, con racha sin salida de al menos 24
parte otra vez sus cuentas propias a mitad, una
vez por episodio. Parametro again_halved_bit:
True candidato, False es la 181 tal cual con
bytes identicos. Sin clase inerte; congelado no
entra; dosis contada en latidos con el partido
otra vez; nada nuevo viaja, la racha no viaja en
los bytes. Riesgos declarados antes de medir: el
humo cobra comidas fresh y no baja dolores; el
heredero del humo no se movio y su dosis puede
ser casi nula; el nivel 5 ya cruzado no debe
perderse; heredero y fresh largos del humo
90 %/95 % con dolores 9,55/10,35 frente a puerta
90 % y 10; distinguir por epsilon es estado
vivo, no sentido, aunque la racha si es vivida;
clase revuelta puede partir sobre azar; bayas e
invertido no se midieron en el humo.
Medidas (demo en round182/demo182.py, 7080 pruebas; puerta 77 repetida): base181 apagada reproduce la 181 cifra a cifra (bayas 100 %, 119,50 comidas, 0,52 dolores, aptitud 168,47, valor200 22,933, nivel 4 110,75, nivel 5 91,08, clase x lado 95,0 % y 84,45, ley cambiante 95,0 % y 82,32, dos veces 95,0 % y 79,62, deriva vieja 88,3 % y 73,77, deriva larga 81,7 % y 68,48, bytes 3021/3024) y base107 la 107 (88,3 %, 51,22, 40,83, 13,72, -9,68, 96,60, 94,28, 3009/3012). Entrenando cifra a cifra como la 181: 0,017 muertes, 672,03 comidas, 35,38 dolores, bytes 3021/3024. Bayas 100 %, 119,50 comidas, 0,52 dolores, aptitud 168,47, herencia entera (valor200 22,933 frente a 5,933, comidas200 23,667 frente a 9,633, dolores200 0,367 frente a 1,850; fresh en bayas 53,3 %), nivel 4 110,75, nivel 5 91,08 (puerta 90, sigue cruzando), invertido entero (100 %, 118,40, 3,63, 161,13), la 77 entera (0,934, azar 3,381, bytes 924, edicion 100 %/0, vueltas 0,458/0,186). Clase x lado heredero 95,0 %, 84,45, 2,45, signos 57/60; fresh 100 %, 91,45. Ley cambiante heredero 95,0 %, 82,32, 4,35; fresh 100 %, 89,05. Dos veces heredero 95,0 %, 79,62, 6,25; fresh 100 %, 86,75. Ley que nace invertida heredero 98,3 %, 83,65, 4,40; fresh 100 %, 87,80, 4,35. Deriva vieja heredero 88,3 % (puerta 90 %), 73,82 comidas, 7,73 dolores; fresh 96,7 %, 82,53 comidas, 7,73 dolores: la vieja sigue sin cruzar. Deriva larga 350-650: heredero 81,7 % (puerta 90 %), 68,40 comidas, 10,00 dolores (puerta 10, cruza justo), aptitud 89,23; fresh 88,3 %, 75,63 comidas, 10,25 dolores; pieza_apagada 28,3 %, sin_clase 25,0 %, clase_revuelta 5,0 %, gradiente 30,0 %. Dosis: 0,85 partidos otra vez heredero en deriva larga, 0,77 en la vieja, 0,80 en mundos de lado, 0,00 en bayas y niveles; fresh 0,27 en derivas.

**Veredicto bajo la puerta pre-declarada: NEGATIVO.** No cruza la deriva larga heredero y fresh (81,7 %/88,3 % frente a 90 %, dolores fresh 10,25 frente a 10) ni la deriva vieja heredero (88,3 % frente a 90 %); todo lo demas si, incluido el nivel 5 (91,08 frente a 90) y los dolores largos del heredero justo en el umbral. Partir otra vez a racha 24 entra poco (0,85 episodios en deriva larga) y apenas mueve: heredero cifra a cifra la 181 en bayas y mundos de lado, vieja +0,05 comidas y -0,04 dolores, larga -0,08 comidas y dolores 9,98 a 10,00; fresh mejora un poco en mundos de lado y queda cifra a cifra en la larga. Dudar mas de las cuentas no sube supervivencia en deriva: el cuello sigue ahi. Siguiente, que la cadena elija: bajar dolores sin cobrar supervivencia en la mezcla larga, con esta puerta entera como no-regresion y el nivel 5 ya cruzado que no perder. 11 tests nuevos; suite 2986 en verde, 27 saltados.
"""

from __future__ import annotations

from engine.nano_late_streak_bonus_bit import (
    LateStreakBonusBitFitnessStoreOrganism,
    LateStreakBonusBitIdentityStoreOrganism)

AGAIN_HALVED_STREAK = 24
AGAIN_HALVED_EPSILON_MAX = 0.02


class AgainHalvedBitMixin:
    """En racha muy larga: cuentas propias a mitad."""

    def __init__(self, *args,
                 again_halved_bit: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.again_halved_bit = again_halved_bit
        self.again_halved_counts = 0
        self._again_halved_episode = False

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   again_halved_bit: bool = True,
                   **kwargs):
        """Nace heredero; la racha no viaja en bytes."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            again_halved_bit=again_halved_bit,
            **kwargs)

    def live_one_step(self, sense, action, ate, hurt,
                      approach=0):
        result = super().live_one_step(
            sense, action, ate, hurt, approach)
        if self.no_exit_streak == 0:
            self._again_halved_episode = False
        elif self.again_halved_bit and self.learn \
                and self.keep_kind \
                and self.epsilon <= AGAIN_HALVED_EPSILON_MAX \
                and self.no_exit_streak >= AGAIN_HALVED_STREAK \
                and not self._again_halved_episode:
            self._again_halved_episode = True
            self.again_halved_counts += 1
            self.own_side_counts = [
                [[pair[0] // 2, pair[1] // 2] for pair in side]
                for side in self.own_side_counts]
        return result


class AgainHalvedBitIdentityStoreOrganism(
        AgainHalvedBitMixin,
        LateStreakBonusBitIdentityStoreOrganism):
    """Bayas 181 con partido otra vez a racha 24."""


class AgainHalvedBitFitnessStoreOrganism(
        AgainHalvedBitMixin,
        LateStreakBonusBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

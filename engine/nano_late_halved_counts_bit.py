"""Esperar mas antes de partir las cuentas (ronda 163).

Una frase: partir a racha 12 olvida demasiado pronto
en la mezcla larga; la experiencia propia todavia
vale cuando la salida tarda el doble.

La 162 suavizo la regla escrita una decima y la
deriva vieja cruzo entera y mejor (heredero 95,0 %,
fresh 90,0 %), clase x lado y ley cambiante subieron
a 96,7 %, pero la deriva larga quedo heredero
85,0 %/10,77 dolores y fresh 83,3 %/10,38 sin
moverse, nivel 5 88,87 (suite 2789). Humo previo
(20 semillas, variantes solo en evaluacion salvo
candidatos enteros, sin puerta medida, declarado en
round163/PLAN.md): bajar mas el bonus cobra una
semilla de heredero y subirlo no mueve a fresh;
suavizar solo con racha o con hambre, cifra a cifra
como la base; esperar 2 o 4 tras doler cobra
supervivencia y renovar la espera entero cobra el
nivel 5; cero dados a racha 8 cobra una semilla de
fresh; sin raiz del hambre baja dolores cobrando
supervivencia. Partir cuentas otra vez a racha
24/36 apenas mueve y a 18 sube supervivencia
cobrando dolores. Partir solo tarde, a racha 24 en
vez de 12: en evaluacion heredero igual (85 %,
72,50 comidas, 10,60 dolores), fresh baja dolores
de 10,95 a 10,45 con mas comidas, vieja 90 %,
nivel 5 igual; entero entrenando cifra a cifra como
en evaluacion, porque entrenando apenas se parte.
A racha 20 fresh 10,50 y a 28/32 cobra una semilla.
La cadena elige un solo cambio: esperar el doble
antes de olvidar lo propio.

La pieza, sobre la 162 sin tocar clases anteriores,
sin op nuevo y sin bytes nuevos: escritura local,
escritura entera en la sostenida, prueba sostenida,
duplicado a racha 12, duplicado temprano a racha 4,
raiz del hambre, espera tras doler, dados tarde y
regla suave intactos, y las cuentas propias se
parten una vez por episodio sin salida a racha 24,
cuatro veces la sostenida de 6, en vez de a racha
12 como desde la ronda 153. Parametro
late_halved_counts_bit: True candidato y apaga el
partido a 12 de la cadena, False es la 162 tal cual
con bytes identicos. Sin clase inerte; congelado no
parte cuentas, como el partido de la 153; dosis
contada en episodios partidos tarde; nada nuevo
viaja, lo partido viaja en las cuentas. Nadie dice
que la ley deriva: sin salida durante mucho mas
tiempo, lo vivido pesa la mitad. Riesgos declarados
antes de medir: dolores del humo entero
10,60/10,45 frente a puerta 10 y heredero sin
moverse; nivel 5 del humo 88,95 frente a 90 en el
subconjunto y la 162 ya dio 88,87 en la demo, la
pieza no lo toca en el humo; heredero del humo
85 % frente a 90 % y vieja justo en 90 %; el 24
elegido en 20 semillas y ya candidato no elegido
en el humo de la 162; clase revuelta puede partir
cuentas sobre azar sin deber cruzar.

Medidas (demo en round163/demo163.py, 7080 pruebas;
puerta 77 repetida): base162 apagada reproduce la
162 cifra a cifra (bayas 100 %, 120,58 comidas,
0,53 dolores, aptitud 169,52, valor200 23,08,
nivel 4 107,68, nivel 5 88,87, clase x lado
96,7 % y 86,22, ley cambiante 96,7 % y 83,98,
dos veces 96,7 % y 81,25, deriva vieja 95,0 % y
78,97, deriva larga 85,0 % y 70,62, bytes
3021/3024) y base107 la 107 (88,3 %, 51,22,
40,83, 13,72, -9,68, 96,60, 94,28, 3009/3012).
Entrenando: 0,017 muertes, 672,03 comidas frente
a 672,45 base162, 35,38 dolores frente a 35,13,
0,03 episodios partidos tarde, bytes 3021/3024.
Bayas 100 %, 120,68 comidas, 0,57 dolores, aptitud
169,55, herencia entera (valor200 23,05 frente a
6,25, comidas200 24,05 frente a 9,98, dolores200
0,500 frente a 1,867; fresh en bayas 53,3 %),
nivel 4 107,63, nivel 5 88,82 (puerta 90),
invertido entero (100 %, 119,70, 1,85, 166,00),
la 77 entera (0,934, azar 3,381, bytes 924,
edicion 100 %/0, vueltas 0,458/0,186). Clase x
lado heredero 96,7 %, 86,22 comidas, 2,25
dolores, signos 58/60; fresh 100 %, 91,28. Ley
cambiante heredero 96,7 %, 83,97, 4,18; fresh
100 %, 88,93. Dos veces heredero 96,7 %, 81,28,
6,12; fresh 100 %, 86,60. Ley que nace invertida
heredero 100 %, 85,40; fresh 100 %, 87,80.
Deriva vieja: heredero 95,0 %, 79,43 comidas,
7,88 dolores; fresh 96,7 %, 82,55, 7,73: la vieja
cruza entera y fresh mejora. Deriva larga
350-650: heredero 81,7 % (puerta 90 %), 69,67
comidas, 10,87 dolores (puerta 10), aptitud
88,77, 0,92 episodios partidos tarde; fresh
88,3 %, 75,73 comidas, 10,25 dolores; pieza_apagada
25,0 %, sin_clase 25,0 %, clase_revuelta 11,7 %
partiendo cuentas sobre azar, gradiente 30,0 %.

Veredicto bajo la puerta pre-declarada: NEGATIVO.
No cruzan la deriva larga heredero y fresh
(81,7 %/88,3 % frente a 90 %, dolores
10,87/10,25 frente a 10) ni el nivel 5 (88,82
frente a 90); todo lo demas si, y fresh mejora en
todos los mundos de lado y deriva. Partir tarde
ayuda a quien aprende de cero y cobra al heredero
en la mezcla larga: lo heredado necesita partirse
antes que lo propio. Siguiente, que la cadena
elija: bajar dolores sin cobrar supervivencia ni
nivel 5 en la mezcla larga, con esta puerta entera
como no-regresion.
"""

from __future__ import annotations

from engine.nano_gentle_rule_bit import (
    GentleRuleBitFitnessStoreOrganism,
    GentleRuleBitIdentityStoreOrganism)
from engine.nano_sustained_probe_bit import (
    SUSTAINED_NO_EXIT_STEPS)

LATE_HALVED_COUNTS_STREAK = 4 * SUSTAINED_NO_EXIT_STEPS


class LateHalvedCountsBitMixin:
    """Sin salida cuatro veces sostenida, partir cuentas."""

    def __init__(self, *args,
                 late_halved_counts_bit: bool = True, **kwargs):
        if late_halved_counts_bit:
            kwargs["halved_counts_bit"] = False
        super().__init__(*args, **kwargs)
        self.late_halved_counts_bit = late_halved_counts_bit
        self.late_halved_counts = 0
        self._late_halved_episode = False

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   late_halved_counts_bit: bool = True,
                   **kwargs):
        """Nace sin episodio; lo partido viaja en cuentas."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            late_halved_counts_bit=late_halved_counts_bit,
            **kwargs)

    def live_one_step(self, sense, action, ate, hurt,
                      approach=0):
        result = super().live_one_step(
            sense, action, ate, hurt, approach)
        if self.no_exit_streak == 0:
            self._late_halved_episode = False
        elif self.late_halved_counts_bit and self.learn \
                and self.keep_kind \
                and self.no_exit_streak \
                >= LATE_HALVED_COUNTS_STREAK \
                and not self._late_halved_episode:
            self._late_halved_episode = True
            self.late_halved_counts += 1
            self.own_side_counts = [
                [[pair[0] // 2, pair[1] // 2] for pair in side]
                for side in self.own_side_counts]
        return result


class LateHalvedCountsBitIdentityStoreOrganism(
        LateHalvedCountsBitMixin,
        GentleRuleBitIdentityStoreOrganism):
    """Bayas 162 con cuentas partidas tarde."""


class LateHalvedCountsBitFitnessStoreOrganism(
        LateHalvedCountsBitMixin,
        GentleRuleBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

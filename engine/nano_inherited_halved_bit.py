"""Lo heredado se parte antes que lo propio (ronda 164).

Una frase: quien nace de bytes trae cuentas de otra
vida; sin salida, lo heredado se parte a racha 12 y
lo propio espera a racha 24.

La 163 espero mas antes de partir las cuentas (a
racha 24 en vez de 12) y ayudo a fresh en todos los
mundos de lado y deriva (larga fresh 88,3 %/10,25
dolores), pero cobro al heredero en la mezcla larga
(81,7 %/10,87), nivel 5 88,82 (suite 2795). Humo
previo (20 semillas, variantes solo en evaluacion
salvo candidatos enteros, sin puerta medida,
declarado en round164/PLAN.md): partir a racha fija
16/18/20 no mueve al heredero y cobra a fresh;
partir otra vez a 36, cifra a cifra como la base;
partir a 12 solo si las cuentas suman mas de 80 es
parecido con umbral arbitrario; bonus x1,1 baja
dolores heredero en evaluacion pero entero cobra
vieja, nivel 5 y dolores; dados a cero a 8 y
esperar 2 tras doler cobran; sin espera tras doler
dolores largos suben. Heredero parte a 12 y fresh
a 24 combina lo mejor de cada uno en el humo:
larga heredero 85 %, 72,25 comidas, 10,60 dolores,
fresh 95 %, 79,80, 10,45, vieja heredero 95 %,
80,30, 8,25, vieja fresh 100 %, nivel 5 88,95;
entero entrenando cifra a cifra como en evaluacion,
porque entrenando es fresh y parte a 24 como la
163. La cadena elige lo que la 163 nombro.

La pieza, sobre la 163 sin tocar clases anteriores,
sin op nuevo y sin bytes nuevos: escritura local,
escritura entera en la sostenida, prueba sostenida,
duplicado a racha 12, duplicado temprano a racha 4,
raiz del hambre, espera tras doler, dados tarde y
regla suave intactos, y las cuentas se parten una
vez por episodio sin salida: a racha 12 si el
organismo nacio de bytes, a racha 24 si nacio de
cero. Parametro inherited_halved_bit: True
candidato y apaga el partido tarde de la 163,
False es la 163 tal cual con bytes identicos. Sin
clase inerte; congelado no parte cuentas; dosis
contada en episodios partidos; nada nuevo viaja,
el nacimiento no viaja en los bytes: cada heredero
vuelve a nacer heredero. Riesgos declarados antes
de medir: dolores del humo entero 10,60/10,45
frente a puerta 10, la pieza no baja dolores en el
humo; nivel 5 del humo 88,95 frente a 90 y la 163
ya dio 88,82 en la demo; heredero del humo 85 %
frente a 90 % y la 162 partiendo a 12 dio 85,0 %
en la demo; distinguir por el nacimiento es estado
vivo, no sentido; clase revuelta puede partir
cuentas sobre azar sin deber cruzar.

Medidas (demo en round164/demo164.py, 7080 pruebas;
puerta 77 repetida): base163 apagada reproduce la
163 cifra a cifra (bayas 100 %, 120,68 comidas,
0,57 dolores, aptitud 169,55, valor200 23,05,
nivel 4 107,63, nivel 5 88,82, clase x lado
96,7 % y 86,22, ley cambiante 96,7 % y 83,97,
dos veces 96,7 % y 81,28, deriva vieja 95,0 % y
79,43, deriva larga 81,7 % y 69,67, bytes
3021/3024) y base107 la 107 (88,3 %, 51,22,
40,83, 13,72, -9,68, 96,60, 94,28, 3009/3012).
Entrenando cifra a cifra como la 163, porque
entrenando es fresh y parte a 24: 0,017 muertes,
672,03 comidas, 35,38 dolores, bytes 3021/3024.
Bayas 100 %, 120,68 comidas, 0,57 dolores, aptitud
169,55, herencia entera (valor200 23,05 frente a
6,25, comidas200 24,05 frente a 9,98, dolores200
0,500 frente a 1,867; fresh en bayas 53,3 %),
nivel 4 107,63, nivel 5 88,82 (puerta 90),
invertido entero (100 %, 119,60, 2,10, 165,40),
la 77 entera (0,934, azar 3,381, bytes 924,
edicion 100 %/0, vueltas 0,458/0,186). Clase x
lado heredero 96,7 %, 86,18 comidas, 2,37
dolores, signos 58/60; fresh 100 %, 91,28. Ley
cambiante heredero 96,7 %, 83,95, 4,30; fresh
100 %, 88,93. Dos veces heredero 96,7 %, 81,22,
6,23; fresh 100 %, 86,60. Ley que nace invertida
heredero 98,3 %, 84,07; fresh 100 %, 87,80.
Deriva vieja: heredero 95,0 %, 79,07 comidas,
7,67 dolores; fresh 96,7 %, 82,55, 7,73: la vieja
cruza entera. Deriva larga 350-650: heredero
85,0 % (puerta 90 %), 70,70 comidas, 10,77
dolores (puerta 10), aptitud 91,67, 1,47 episodios
partidos; fresh 88,3 %, 75,73 comidas, 10,25
dolores; pieza_apagada 25,0 %, sin_clase 25,0 %,
clase_revuelta 11,7 % partiendo cuentas sobre
azar, gradiente 30,0 %.

Veredicto bajo la puerta pre-declarada: NEGATIVO.
No cruzan la deriva larga heredero y fresh
(85,0 %/88,3 % frente a 90 %, dolores
10,77/10,25 frente a 10) ni el nivel 5 (88,82
frente a 90); todo lo demas si. Partir lo heredado
antes deshace el cobro de la 163 al heredero
(81,7 % a 85,0 %, dolores 10,87 a 10,77, como la
162) sin perder lo que fresh gano partiendo tarde,
pero deshacer no es avanzar: la mezcla larga sigue
sin cruzar y el nivel 5 no se mueve. Siguiente,
que la cadena elija: bajar dolores sin cobrar
supervivencia ni nivel 5 en la mezcla larga, con
esta puerta entera como no-regresion.
"""

from __future__ import annotations

from engine.nano_late_halved_counts_bit import (
    LATE_HALVED_COUNTS_STREAK,
    LateHalvedCountsBitFitnessStoreOrganism,
    LateHalvedCountsBitIdentityStoreOrganism)
from engine.nano_sustained_probe_bit import (
    SUSTAINED_NO_EXIT_STEPS)

INHERITED_HALVED_STREAK = 2 * SUSTAINED_NO_EXIT_STEPS
OWN_HALVED_STREAK = LATE_HALVED_COUNTS_STREAK


class InheritedHalvedBitMixin:
    """Heredero parte a 12; quien aprende de cero, a 24."""

    def __init__(self, *args,
                 inherited_halved_bit: bool = True, **kwargs):
        if inherited_halved_bit:
            kwargs["late_halved_counts_bit"] = False
            kwargs["halved_counts_bit"] = False
        super().__init__(*args, **kwargs)
        self.inherited_halved_bit = inherited_halved_bit
        self.inherited_halved_counts = 0
        self.born_from_bytes = False
        self._inherited_halved_episode = False

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   inherited_halved_bit: bool = True,
                   **kwargs):
        """Nace heredero; el nacimiento no viaja en bytes."""
        org = super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            inherited_halved_bit=inherited_halved_bit,
            **kwargs)
        org.born_from_bytes = True
        return org

    def live_one_step(self, sense, action, ate, hurt,
                      approach=0):
        result = super().live_one_step(
            sense, action, ate, hurt, approach)
        if self.no_exit_streak == 0:
            self._inherited_halved_episode = False
        elif self.inherited_halved_bit and self.learn \
                and self.keep_kind \
                and not self._inherited_halved_episode:
            threshold = INHERITED_HALVED_STREAK \
                if self.born_from_bytes else OWN_HALVED_STREAK
            if self.no_exit_streak >= threshold:
                self._inherited_halved_episode = True
                self.inherited_halved_counts += 1
                self.own_side_counts = [
                    [[pair[0] // 2, pair[1] // 2]
                     for pair in side]
                    for side in self.own_side_counts]
        return result


class InheritedHalvedBitIdentityStoreOrganism(
        InheritedHalvedBitMixin,
        LateHalvedCountsBitIdentityStoreOrganism):
    """Bayas 163 con lo heredado partido antes."""


class InheritedHalvedBitFitnessStoreOrganism(
        InheritedHalvedBitMixin,
        LateHalvedCountsBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

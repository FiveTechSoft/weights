"""Sin salida el doble de sostenida, partir las cuentas
(ronda 153).

Una frase: probar a los seis latidos sin salida y,
si no tener salida dura el doble, olvidar la mitad
de las cuentas de lado.

La 152 probo solo tras sin salida sostenida seis
latidos y la deriva 400-600 cruzo entera por primera
vez: heredero 91,7 %, fresh 90,0 %, nivel 5 90,20
(suite 2706). Dejo subir el mundo otra vez. Humo
previo (20 semillas, sin puerta medida, declarado en
round153/PLAN.md): la deriva rapida es mas facil
(450-550: 95 %/100 %); lo que cuesta es la duracion
de la mezcla (375-625: 90 %/90 %; 350-650: 80 %/95 %,
dolores 12,30/11,95; 300-700: 65 %/80 %); dos
derivas 200-350 y 550-700 dan 90 %/90 % con dolores
13,15/12,05. La cadena sube la duracion a 350-650,
mezcla de 300 latidos. Humo de piezas en ese mundo,
solo en evaluacion: congelar la escritura sostenida
85 %/95 %; partir las cuentas al sostener 95 %
heredero pero fresh 85 %; cuarto de la clase sentida
85 %/90 %; cancelar lo comun o purificar, sin efecto;
partir en el segundo episodio 85 %/95 % con dolores
11,20/11,95; partir al llegar la racha a 12,
95 %/95 %, 78,05/79,15 comidas, dolores
12,20/12,15, signos 19/20, deriva vieja 100 % y
nivel 5 90,05. Candidato entero entrenando: 0
muertes, 678,50 comidas, deriva larga 90 %/95 %,
dolores 11,85/12,15, nivel 5 89,80 en el humo.

La pieza, sobre la 152 sin tocar clases anteriores,
sin op nuevo y sin bytes nuevos: mundo nuevo
LongDriftingSideKindWorld, clase x lado cuya ley
deriva entre los latidos 350 y 650; escritura local,
prueba relativa y sostenida intactas, y si la racha
sin salida llega a 12 latidos seguidos, el doble de
la sostenida de la 152, las cuentas de lado x clase
se parten por la mitad con division entera, una vez
por episodio sostenido. Un latido con salida
reinicia racha y episodio. Parametro
halved_counts_bit: True candidato, False es la 152
tal cual con bytes identicos. Sin clase inerte,
congelado no parte. La dosis se cuenta en veces que
se parte; racha y episodio son estado vivo que no
viaja. Nadie dice que la ley deriva larga: si no
tener salida dura el doble, la certeza vieja se
olvida a la mitad. Riesgos declarados antes de
medir: dolores en deriva larga del humo 11,85/12,15
frente a puerta 10; nivel 5 del humo 89,80 frente a
90; partir es olvidar y clase revuelta puede partir
sobre azar sin deber cruzar.

Medido (demo round153, 7080 pruebas, puerta 77
repetida): base152 apagada reproduce la 152 cifra a
cifra (bayas 100 %, 120,25 comidas, 0,17 dolores,
aptitud 169,92, valor200 23,42, nivel 4 108,82,
nivel 5 90,20, clase x lado 96,7 % y 85,55, ley
cambiante 96,7 % y 83,67, dos veces 96,7 % y 81,53,
deriva 91,7 % y 75,92, bytes 3020/3024) y base107
la 107 (88,3 %, 51,22, 40,83, 13,72, -9,68, 96,60,
94,28, 3009/3012). Entrenando: 0 muertes, 676,85
comidas frente a 676,98 base152, 13,73 dolores,
2,05 veces partido. Bayas 100 %, 120,25 comidas,
0,17 dolores, aptitud 169,92, herencia entera
(valor200 23,42 frente a 7,48, comidas200 23,65
frente a 11,42, dolores200 0,117 frente a 1,967;
fresh en bayas 63,3 %), nivel 4 108,97, nivel 5
90,05, invertido entero (100 %, 120,87, 2,07,
166,73), bytes 3020/3024, la 77 entera (0,934, azar
3,381, bytes 924, edicion 100 %/0, vueltas
0,458/0,186). Clase x lado heredero 95,0 %, 84,48
comidas, 2,73 dolores, signos 57/60; fresh 96,7 %,
88,68. Ley cambiante heredero 95,0 %, 82,45, 4,63,
signos 57/60; fresh 96,7 %, 87,02. Dos veces
heredero 95,0 %, 80,75, 6,53, signos 57/60; fresh
96,7 %, 85,63. Ley que nace invertida heredero
96,7 %, 84,28; fresh 95,0 %, 84,57. Deriva vieja:
heredero 88,3 % (puerta 90 %), 77,25 comidas, 8,80
dolores, 1,65 veces partido, signos 55/60 frente a
49/60 base152; fresh 90,0 %, 81,83, 8,58, signos
57/60. Deriva larga 350-650: heredero 83,3 %
(puerta 90 %), 71,60 comidas, 11,70 dolores
(puerta 10), aptitud 89,87, 1,88 veces partido,
signos 54/60 frente a 41/60 base152 (75,0 %,
64,73, 12,08); fresh 83,3 %, 75,53, 11,90, signos
50/60; pieza_apagada 23,3 %, sin_clase 25,0 %,
clase_revuelta 15,0 % partiendo sobre azar,
gradiente 30,0 %.

Veredicto bajo la puerta pre-declarada: NEGATIVO.
No cruzan la deriva larga heredero y fresh
(83,3 %/83,3 % frente a 90 %, dolores 11,70/11,90
frente a 10) ni la deriva vieja del heredero
(88,3 % frente a 90 %); todo lo demas si, nivel 5
incluido. Partir las cuentas a doble sostenida es
forma: la deriva larga sube de 75,0 % a 83,3 %
heredero con signos 54/60 frente a 41/60, y la
vieja come mas con menos dolores, pero cobra una
semilla en la vieja y los dolores de la mezcla
larga no bajan de 10. Siguiente, que la cadena
elija: bajar los dolores en la mezcla larga sin
cobrar en la vieja (partir solo cuando la mezcla
ya es larga de verdad, o no comer lo dudoso con
hambre baja), con esta puerta entera como
no-regresion.
"""

from __future__ import annotations

from engine.nano_no_exit_bit import DriftingSideKindWorld
from engine.nano_sustained_probe_bit import (
    SUSTAINED_NO_EXIT_STEPS,
    SustainedProbeBitFitnessStoreOrganism,
    SustainedProbeBitIdentityStoreOrganism)

HALVED_COUNTS_STREAK = 2 * SUSTAINED_NO_EXIT_STEPS


class LongDriftingSideKindWorld(DriftingSideKindWorld):
    """Clase x lado cuya ley deriva larga, 350 a 650.

    Como la deriva de la 146, pero la mezcla dura 300
    latidos: hasta 350 manda la ley original, entre
    350 y 650 la probabilidad de ley invertida crece
    linealmente de 0 a 1, y desde 650 manda la
    invertida. Nadie avisa al organismo.
    """

    def __init__(self, seed: int = 0, size: int = 21,
                 flip: bool = False,
                 shuffle_kind: bool = False,
                 drift_steps: tuple = (350, 650)):
        super().__init__(seed=seed, size=size, flip=flip,
                         shuffle_kind=shuffle_kind,
                         drift_steps=drift_steps)


class HalvedCountsBitMixin:
    """Sin salida el doble de sostenida, partir cuentas."""

    def __init__(self, *args,
                 halved_counts_bit: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.halved_counts_bit = halved_counts_bit
        self.halved_counts = 0
        self._halved_episode = False

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   halved_counts_bit: bool = True, **kwargs):
        """Nace sin episodio; lo partido viaja en cuentas."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            halved_counts_bit=halved_counts_bit, **kwargs)

    def live_one_step(self, sense, action, ate, hurt,
                      approach=0):
        result = super().live_one_step(
            sense, action, ate, hurt, approach)
        if self.no_exit_streak == 0:
            self._halved_episode = False
        elif self.halved_counts_bit and self.learn \
                and self.keep_kind \
                and self.no_exit_streak >= HALVED_COUNTS_STREAK \
                and not self._halved_episode:
            self._halved_episode = True
            self.halved_counts += 1
            self.own_side_counts = [
                [[pair[0] // 2, pair[1] // 2] for pair in side]
                for side in self.own_side_counts]
        return result


class HalvedCountsBitIdentityStoreOrganism(
        HalvedCountsBitMixin,
        SustainedProbeBitIdentityStoreOrganism):
    """Bayas 152 con cuentas partidas a doble sostenida."""


class HalvedCountsBitFitnessStoreOrganism(
        HalvedCountsBitMixin,
        SustainedProbeBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

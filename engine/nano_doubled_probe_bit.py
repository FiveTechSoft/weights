"""Sin salida el doble de sostenida, probar el doble
de fuerte (ronda 154).

Una frase: cuando la certeza vieja se parte a la
mitad, el lado menos malo se prueba el doble de
fuerte.

La 153 partio las cuentas a racha 12 y la deriva
larga subio de 75,0 % a 83,3 % heredero, pero los
dolores quedaron en 11,70/11,90 frente a puerta 10
y la deriva vieja del heredero cayo a 88,3 %
(suite 2717). Dejo bajar los dolores en la mezcla
larga sin cobrar en la vieja. Humo previo (20
semillas, entrenamiento 153, variantes solo en
evaluacion, sin puerta medida, declarado en
round154/PLAN.md): partir mas tarde (racha 18/24),
partir otra vez cada 12, cuarto a racha 12 o solo
la clase sentida no bajan los dolores del heredero
de 11,30 y cobran supervivencia; no comer lo
dudoso con hambre baja tampoco (11,90 desde racha
12). Duplicar el bonus de clase a racha 12 da
larga heredero 90 %, 76,75 comidas, 10,85 dolores
frente a 11,85 base, fresh igual 95 % y 12,15,
vieja 95 % y 8,10 dolores; factor 1,5, 3 y 4 dan
cifra a cifra lo mismo, satura; duplicar desde
racha 6 baja fresh a 90 %.

La pieza, sobre la 153 sin tocar clases anteriores,
sin op nuevo y sin bytes nuevos: escritura local,
prueba sostenida y cuentas partidas intactas, y si
la racha sin salida llega a 12 latidos, el doble
de la sostenida de la 152, el bonus de clase se
duplica. Parametro doubled_probe_bit: True
candidato, False es la 153 tal cual con bytes
identicos. Sin clase inerte; la dosis se cuenta en
latidos con bonus duplicado y la racha es estado
vivo que no viaja. Nadie dice que la ley deriva:
si no tener salida dura el doble, se olvida la
mitad y se prueba el doble de fuerte. Riesgos
declarados antes de medir: fresh en el humo no
cambia (12,15 dolores frente a puerta 10);
dolores heredero del humo 10,85 frente a 10 y
nivel 5 89,80 frente a 90; clase revuelta puede
duplicar sobre azar sin deber cruzar.

Medido (demo round154, 7080 pruebas, puerta 77
repetida): base153 apagada reproduce la 153 cifra a
cifra (bayas 100 %, 120,25 comidas, 0,17 dolores,
aptitud 169,92, valor200 23,42, nivel 4 108,97,
nivel 5 90,05, clase x lado 95,0 % y 84,48, ley
cambiante 95,0 % y 82,45, dos veces 95,0 % y
80,75, deriva vieja 88,3 % y 77,25, deriva larga
83,3 % y 71,60, bytes 3020/3024) y base107 la 107
(88,3 %, 51,22, 40,83, 13,72, -9,68, 96,60,
94,28, 3009/3012). Entrenando: 0 muertes, 676,80
comidas frente a 676,85 base153, 13,73 dolores,
1,98 veces partido, 4,45 latidos duplicados.
Bayas 100 %, 120,77 comidas, 0,20 dolores, aptitud
170,37, herencia entera (valor200 23,53 frente a
7,48, comidas200 23,83 frente a 11,42, dolores200
0,150 frente a 1,967; fresh en bayas 63,3 %),
nivel 4 108,85, nivel 5 89,83 (puerta 90),
invertido entero (100 %, 120,87, 2,07, 166,73),
bytes 3020/3024, la 77 entera (0,934, azar 3,381,
bytes 924, edicion 100 %/0, vueltas 0,458/0,186).
Clase x lado heredero 95,0 %, 84,65 comidas, 2,67
dolores, signos 57/60; fresh 98,3 %, 90,10. Ley
cambiante heredero 95,0 %, 82,63, 4,57, signos
57/60; fresh 98,3 %, 88,53. Dos veces heredero
95,0 %, 80,97, 6,45, signos 57/60; fresh 98,3 %,
87,00. Ley que nace invertida heredero 96,7 %,
84,13; fresh 95,0 %, 84,57. Deriva vieja:
heredero 88,3 % (puerta 90 %), 77,03 comidas,
8,70 dolores, signos 55/60; fresh 90,0 %, 81,88,
8,55, signos 57/60. Deriva larga 350-650:
heredero 83,3 % (puerta 90 %), 71,90 comidas,
11,22 dolores (puerta 10), aptitud 91,13, signos
54/60, 26,38 latidos duplicados; fresh 83,3 %,
75,45, 11,90, signos 50/60; pieza_apagada 23,3 %,
sin_clase 25,0 %, clase_revuelta 13,3 % duplicando
sobre azar, gradiente 30,0 %.

Veredicto bajo la puerta pre-declarada: NEGATIVO.
No cruzan la deriva larga heredero y fresh
(83,3 %/83,3 % frente a 90 %, dolores 11,22/11,90
frente a 10), la deriva vieja del heredero
(88,3 % frente a 90 %) ni el nivel 5 (89,83 frente
a 90); todo lo demas si. Probar el doble de fuerte
baja los dolores de la mezcla larga del heredero
de 11,70 a 11,22 y de la vieja de 8,80 a 8,70 sin
cobrar supervivencia, pero fresh no se mueve y el
nivel 5 cae bajo puerta: la fuerza no era el
cuello, o no sola. Siguiente, que la cadena elija:
que fresh tambien sienta la mezcla larga (la
duracion sentida sin herencia), o bajar dolores
sin tocar el bonus en niveles, con esta puerta
entera como no-regresion.
"""

from __future__ import annotations

from engine.nano_halved_counts_bit import (
    HALVED_COUNTS_STREAK,
    HalvedCountsBitFitnessStoreOrganism,
    HalvedCountsBitIdentityStoreOrganism)

DOUBLED_PROBE_STREAK = HALVED_COUNTS_STREAK


class DoubledProbeBitMixin:
    """Sin salida el doble de sostenida, bonus doble."""

    def __init__(self, *args,
                 doubled_probe_bit: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.doubled_probe_bit = doubled_probe_bit
        self.doubled_probe_steps = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   doubled_probe_bit: bool = True, **kwargs):
        """Nace sin racha; lo partido viaja en cuentas."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            doubled_probe_bit=doubled_probe_bit, **kwargs)

    def kind_bit_bonus(self, action: int) -> float:
        bonus = super().kind_bit_bonus(action)
        if self.doubled_probe_bit and self.learn \
                and self.keep_kind \
                and self.no_exit_streak >= DOUBLED_PROBE_STREAK \
                and bonus != 0.0:
            history = self.store.history
            if history and history[-1] < 6 \
                    and action == history[-1] // 2 - 1:
                self.doubled_probe_steps += 1
            return 2.0 * bonus
        return bonus


class DoubledProbeBitIdentityStoreOrganism(
        DoubledProbeBitMixin,
        HalvedCountsBitIdentityStoreOrganism):
    """Bayas 153 con prueba el doble de fuerte a racha 12."""


class DoubledProbeBitFitnessStoreOrganism(
        DoubledProbeBitMixin,
        HalvedCountsBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

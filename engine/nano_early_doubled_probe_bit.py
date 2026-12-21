"""Sin salida cuatro latidos, probar el doble de
fuerte (ronda 155).

Una frase: la duracion sentida empieza antes de
que la sostenida abra la prueba, y quien no
sostiene doce si sostiene cuatro.

La 154 duplico el bonus a racha 12 y bajo los
dolores del heredero en la mezcla larga de 11,70 a
11,22, pero fresh no se movio (83,3 %, 11,90
dolores) y el nivel 5 cayo a 89,83 (suite 2727).
Fresh apenas siente la mezcla: prueba 2,98 latidos
frente a 20,87 del heredero, parte cuentas 0,55
frente a 1,75 y duplica 0,45 frente a 26,38; sus
cuentas jovenes se reescriben (9,20 escrituras
locales) y la racha sin salida se reinicia antes
de sostenerse. Humo previo (20 semillas, cuatro
humos, variantes solo en evaluacion salvo el
candidato entero, sin puerta medida, declarado en
round155/PLAN.md): sostenida mas corta, partir a
racha 6, callar el bonus, suelo de bonus, rechazar
lo dudoso, racha que decae, reinicio de epoca
suave, tope de cuentas, bonus encogido o que se
apaga, racha por clase y escrituras locales como
duracion no bajan los dolores de fresh o cobran
supervivencia; fresh no se mueve con casi nada que
toque cuentas. El peso del bonus si lo mueve:
bonus x1,5 siempre da fresh 90 % y 11,50 dolores,
y duplicar el bonus desde racha 4 da lo mismo en
fresh con heredero 90 %, 76,55 comidas, 10,60
dolores y vieja 95 %, 7,95; desde racha 2/3/6
peor o igual. Candidato entero entrenando:
duplicar desde racha 4 entrena 0 muertes, 675,40
comidas, 13,70 dolores; larga heredero 90 %,
77,25, 10,75; fresh 90 %, 77,05, 11,50; vieja
heredero 95 %, 7,85; nivel 5 90,10.

La pieza, sobre la 154 sin tocar clases anteriores,
sin op nuevo y sin bytes nuevos: escritura local,
prueba sostenida, cuentas partidas y duplicado a
racha 12 intactos, y si la racha sin salida llega
a 4 latidos el bonus de clase se duplica, con lo
que a racha 12 o mas es el cuadruple de la base,
porque el duplicado de la 154 ya va dentro.
Parametro early_doubled_probe_bit: True candidato,
False es la 154 tal cual con bytes identicos. Sin
clase inerte; la dosis se cuenta en latidos
duplicados antes de tiempo y la racha es estado
vivo que no viaja. Nadie dice que la ley deriva:
si no tener salida dura cuatro latidos, se prueba
el doble de fuerte. Riesgos declarados antes de
medir: dolores del humo entero 10,75/11,50 frente
a puerta 10; el cuatro elegido en 20 semillas;
supervivencia y nivel 5 del humo en el borde;
clase revuelta puede duplicar sobre azar sin deber
cruzar.

Medido (demo round155, 7080 pruebas, puerta 77
repetida): base154 apagada reproduce la 154 cifra a
cifra (bayas 100 %, 120,77 comidas, 0,20 dolores,
aptitud 170,37, valor200 23,53, nivel 4 108,85,
nivel 5 89,83, clase x lado 95,0 % y 84,65, ley
cambiante 95,0 % y 82,63, dos veces 95,0 % y
80,97, deriva vieja 88,3 % y 77,03, deriva larga
83,3 % y 71,90, bytes 3020/3024) y base107 la 107
(88,3 %, 51,22, 40,83, 13,72, -9,68, 96,60,
94,28, 3009/3012). Entrenando: 0 muertes, 677,25
comidas frente a 676,80 base154, 13,73 dolores,
1,22 veces partido, 210,03 latidos duplicados
antes de tiempo. Bayas 100 %, 120,37 comidas,
0,20 dolores, aptitud 169,97, herencia entera
(valor200 23,43 frente a 7,57, comidas200 23,73
frente a 11,37, dolores200 0,150 frente a 1,900;
fresh en bayas 61,7 %), nivel 4 109,15, nivel 5
90,20, invertido entero (100 %, 120,73, 2,02,
166,70), bytes 3017/3024, la 77 entera (0,934,
azar 3,381, bytes 924, edicion 100 %/0, vueltas
0,458/0,186). Clase x lado heredero 95,0 %, 84,75
comidas, 2,68 dolores, signos 57/60; fresh
98,3 %, 90,15. Ley cambiante heredero 95,0 %,
82,73, 4,58, signos 57/60; fresh 98,3 %, 88,50.
Dos veces heredero 95,0 %, 81,00, 6,50, signos
57/60; fresh 98,3 %, 86,93. Ley que nace
invertida heredero 96,7 %, 84,22; fresh 93,3 %,
83,25. Deriva vieja: heredero 81,7 % (puerta
90 %), 73,93 comidas, 8,82 dolores, signos 52/60;
fresh 90,0 %, 81,70, 8,50, signos 57/60. Deriva
larga 350-650: heredero 86,7 % (puerta 90 %),
73,42 comidas, 11,60 dolores (puerta 10), aptitud
93,55, signos 54/60, 38,52 latidos duplicados
antes de tiempo; fresh 81,7 %, 74,62, 11,47,
signos 50/60; pieza_apagada 28,3 %, sin_clase
25,0 %, clase_revuelta 11,7 % duplicando sobre
azar, gradiente 30,0 %.

Veredicto bajo la puerta pre-declarada: NEGATIVO.
No cruzan la deriva larga heredero y fresh
(86,7 %/81,7 % frente a 90 %, dolores 11,60/11,47
frente a 10) ni la deriva vieja del heredero
(81,7 % frente a 90 %, peor que el 88,3 % base);
todo lo demas si, nivel 5 incluido (90,20).
Duplicar antes mueve a fresh, dolores de 11,90 a
11,47, y sube la supervivencia larga del heredero
de 83,3 % a 86,7 %, pero cobra supervivencia en
la vieja y en fresh: la fuerza temprana no era el
cuello, o no sola. Siguiente, que la cadena elija:
bajar dolores sin cobrar supervivencia, con esta
puerta entera como no-regresion.
"""

from __future__ import annotations

from engine.nano_doubled_probe_bit import (
    DoubledProbeBitFitnessStoreOrganism,
    DoubledProbeBitIdentityStoreOrganism)
from engine.nano_sustained_probe_bit import (
    SUSTAINED_NO_EXIT_STEPS)

EARLY_DOUBLED_PROBE_STREAK = SUSTAINED_NO_EXIT_STEPS - 2


class EarlyDoubledProbeBitMixin:
    """Sin salida cuatro latidos, bonus doble."""

    def __init__(self, *args,
                 early_doubled_probe_bit: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.early_doubled_probe_bit = early_doubled_probe_bit
        self.early_doubled_probe_steps = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   early_doubled_probe_bit: bool = True, **kwargs):
        """Nace sin racha; lo escrito viaja en las cuentas."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            early_doubled_probe_bit=early_doubled_probe_bit,
            **kwargs)

    def kind_bit_bonus(self, action: int) -> float:
        bonus = super().kind_bit_bonus(action)
        if self.early_doubled_probe_bit and self.learn \
                and self.keep_kind \
                and self.no_exit_streak \
                >= EARLY_DOUBLED_PROBE_STREAK \
                and bonus != 0.0:
            history = self.store.history
            if history and history[-1] < 6 \
                    and action == history[-1] // 2 - 1:
                self.early_doubled_probe_steps += 1
            return 2.0 * bonus
        return bonus


class EarlyDoubledProbeBitIdentityStoreOrganism(
        EarlyDoubledProbeBitMixin,
        DoubledProbeBitIdentityStoreOrganism):
    """Bayas 154 con duplicado desde racha cuatro."""


class EarlyDoubledProbeBitFitnessStoreOrganism(
        EarlyDoubledProbeBitMixin,
        DoubledProbeBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

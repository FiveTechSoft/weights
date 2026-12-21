"""Sin salida sostenida, escribir la ley entera
(ronda 157).

Una frase: en la mezcla larga la ley que deriva
invierte las dos clases a la vez; si no tener salida
dura, lo que cambio no es una clase, es la ley
entera.

La 156 calmo los dados desde racha 4 y subio la
deriva vieja del heredero de 81,7 % a 86,7 % y los
mundos de lado a 96,7 %, pero la deriva larga quedo
heredero 81,7 %/11,73 dolores y fresh 81,7 %/11,45,
nivel 5 90,28 (suite 2746). Humo previo (20 semillas,
tres humos, variantes solo en evaluacion salvo
candidatos enteros, sin puerta medida, declarado en
round157/PLAN.md): dados calientes suben
supervivencia heredero a 90 % con dolores 11,30;
bonus en racha satura cifra a cifra; bonus por
confianza y reescribir partiendo cobran
supervivencia y dolores; esperar baja dolores
cobrando supervivencia y comidas; rodear forzado
mata sin comer. Congelar la escritura local con
racha sostenida da larga heredero 90 %, 76,00
comidas, 11,15 dolores frente a 85 %, 74,20, 10,75
base, fresh 90 %, 77,25, 11,45 y vieja 95 %, 8,05;
candidato entero entrenando cifra a cifra como la
156 en el humo.

La pieza, sobre la 156 sin tocar clases anteriores,
sin op nuevo y sin bytes nuevos: escritura local,
prueba sostenida, cuentas partidas, duplicado a racha
12, duplicado temprano a racha 4 y dados calmados
intactos, y si la racha sin salida llega a 6 latidos,
la sostenida de la 152, al llegar un desenlace
decisivo de lado x clase la escritura local no se
hace y manda la escritura entera de la 145, que
reescribe las dos clases; las cuentas siguen
contando y la epoca sigue reiniciandose. Parametro
frozen_write_bit: True candidato, False es la 156 tal
cual con bytes identicos. Sin clase inerte; congelado
no escribe entero; la dosis se cuenta en desenlaces
decisivos escritos enteros por la sostenida y la
racha es estado vivo que no viaja. Nadie dice que la
ley deriva: si no tener salida dura, se reescribe la
ley entera, no una clase. Riesgos declarados antes de
medir: dolores del humo entero 11,15/11,45 frente a
puerta 10; nivel 5 del humo 88,95 frente a 90 en el
subconjunto; el seis elegido en 20 semillas; clase
revuelta puede escribir entero sobre azar sin deber cruzar.

Medidas (demo en round157/demo157.py, 7080 pruebas;
puerta 77 repetida): base156 apagada reproduce la
156 cifra a cifra (bayas 100 %, 120,08 comidas, 0,28
dolores, aptitud 169,52, valor200 23,03, nivel 4
108,38, nivel 5 90,28, clase x lado 96,7 % y 87,05,
ley cambiante 96,7 % y 85,25, dos veces 96,7 % y
83,22, deriva vieja 86,7 % y 76,32, deriva larga
81,7 % y 70,40, bytes 3015/3024) y base107 la 107
(88,3 %, 51,22, 40,83, 13,72, -9,68, 96,60, 94,28,
3009/3012). Entrenando cifra a cifra como la 156: 0
muertes, 678,88 comidas, 13,83 dolores, 0,08
desenlaces escritos enteros por la sostenida. Bayas
100 %, 120,08 comidas, 0,28 dolores, aptitud 169,52,
herencia entera (valor200 23,03 frente a 7,57,
comidas200 23,50 frente a 11,37, dolores200 0,233
frente a 1,900; fresh en bayas 61,7 %), nivel 4
108,38, nivel 5 90,28, invertido entero (100 %,
120,92, 1,80, 167,32), bytes 3015/3024, la 77 entera
(0,934, azar 3,381, bytes 924, edicion 100 %/0,
vueltas 0,458/0,186). Clase x lado, cambiante y dos
veces heredero 96,7 %, fresh 98,3 %, cifra a cifra
como la 156. Ley que nace invertida heredero 95,0 %,
82,85; fresh 93,3 %, 83,25. Deriva vieja: heredero
86,7 % (puerta 90 %), 76,35 comidas, 8,62 dolores,
signos 56/60; fresh 90,0 %, 81,93, 8,55. Deriva
larga 350-650: heredero 83,3 % (puerta 90 %), 71,28
comidas, 11,73 dolores (puerta 10), aptitud 89,48,
signos 54/60 frente a 52/60 base156, 2,70 desenlaces
escritos enteros; fresh 81,7 %, 74,68, 11,45, cifra
a cifra como la 156; pieza_apagada 28,3 %, sin_clase
25,0 %, clase_revuelta 8,3 % escribiendo entero
sobre azar, gradiente 30,0 %.

Veredicto bajo la puerta pre-declarada: NEGATIVO.
No cruzan la deriva larga heredero y fresh
(83,3 %/81,7 % frente a 90 %, dolores 11,73/11,45
frente a 10) ni la deriva vieja del heredero
(86,7 % frente a 90 %); todo lo demas si, nivel 5
incluido (90,28). Escribir la ley entera en la
sostenida sube la supervivencia larga del heredero
de 81,7 % a 83,3 % y los signos de 52/60 a 54/60
sin cobrar dolores, pero fresh no se mueve y los
dolores no bajan: la forma era entera, la dosis
llega tarde o no basta. Siguiente, que la cadena
elija: bajar dolores sin cobrar supervivencia en la
mezcla larga, con esta puerta entera como
no-regresion.
"""

from __future__ import annotations

from engine.nano_calm_dice_bit import (
    CalmDiceBitFitnessStoreOrganism,
    CalmDiceBitIdentityStoreOrganism)
from engine.nano_sustained_probe_bit import (
    SUSTAINED_NO_EXIT_STEPS)

FROZEN_WRITE_STREAK = SUSTAINED_NO_EXIT_STEPS


class FrozenWriteBitMixin:
    """Sin salida sostenida, escritura entera."""

    def __init__(self, *args,
                 frozen_write_bit: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.frozen_write_bit = frozen_write_bit
        self.frozen_write_steps = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   frozen_write_bit: bool = True, **kwargs):
        """Nace sin racha; lo contado viaja en las cuentas."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            frozen_write_bit=frozen_write_bit, **kwargs)

    def live_one_step(self, sense, action, ate, hurt,
                      approach=0):
        if self.frozen_write_bit and self.learn \
                and self.keep_kind \
                and self.no_exit_streak >= FROZEN_WRITE_STREAK \
                and sense[2] == 0 and sense[0] != 0 \
                and action == sense[0] and (ate or hurt):
            self.frozen_write_steps += 1
            saved = self.local_kind_bit
            self.local_kind_bit = False
            try:
                return super().live_one_step(
                    sense, action, ate, hurt, approach)
            finally:
                self.local_kind_bit = saved
        return super().live_one_step(
            sense, action, ate, hurt, approach)


class FrozenWriteBitIdentityStoreOrganism(
        FrozenWriteBitMixin,
        CalmDiceBitIdentityStoreOrganism):
    """Bayas 156 con escritura entera en la sostenida."""


class FrozenWriteBitFitnessStoreOrganism(
        FrozenWriteBitMixin,
        CalmDiceBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

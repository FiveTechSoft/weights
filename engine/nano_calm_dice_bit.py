"""Sin salida cuatro latidos, dados a mitad (ronda 156).

Una frase: la misma duracion que la 155 sintio para
probar el doble, sentida para tirar menos dados; en la
mezcla, parte de los dolores son azar, no regla.

La 155 duplico el bonus desde racha 4 y movio a fresh
(dolores 11,90 a 11,47) y subio la supervivencia larga
del heredero de 83,3 % a 86,7 %, pero cobro
supervivencia en la deriva vieja (81,7 %) y en fresh
(81,7 %), con dolores 11,60/11,47 frente a puerta 10
(suite 2736). Humo previo (20 semillas, seis humos,
variantes solo en evaluacion salvo candidatos enteros,
sin puerta medida, declarado en round156/PLAN.md):
refractario tras dolor y esperar bajan dolores
cobrando supervivencia y comidas; aversion mas fuerte
que atraccion empeora al heredero; partir cuentas a
racha 8 sube supervivencia en evaluacion (95 % larga,
100 % vieja) pero sube dolores y entero cobra
entrenando (0,55 muertes, 29,80 dolores); partir solo
en duda no se dispara nunca; enfriar la escritura
local sube dolores. Dados que se calman si bajan
dolores: epsilon mitad desde racha 4, larga heredero
10,25 dolores y fresh 11,45 frente a 10,75/11,50 base,
vieja 95 %; candidato entero entrenando 0 muertes,
677,25 comidas, 14,30 dolores, larga heredero 85 %,
74,20, 10,75, fresh 90 %, 77,25, 11,45, vieja 95 %,
8,05, nivel 5 88,95.

La pieza, sobre la 155 sin tocar clases anteriores,
sin op nuevo y sin bytes nuevos: escritura local,
prueba sostenida, cuentas partidas, duplicado a racha
12 y duplicado temprano a racha 4 intactos, y si la
racha sin salida llega a 4 latidos el epsilon de ese
latido se parte por la mitad al actuar y se restaura
despues. Parametro calm_dice_bit: True candidato,
False es la 155 tal cual con bytes identicos. Sin
clase inerte; congelado no calma; la dosis se cuenta
en latidos calmados y la racha es estado vivo que no
viaja. Nadie dice que la ley deriva: si no tener
salida dura cuatro latidos, se explora la mitad.
Riesgos declarados antes de medir: supervivencia
larga heredero del humo entero 85 % frente a puerta
90 %; nivel 5 del humo 88,95 frente a 90; dolores
10,75/11,45 frente a 10; el cuatro y la mitad
elegidos en 20 semillas; clase revuelta puede calmar
dados sobre azar sin deber cruzar.

Medidas (demo en round156/demo156.py, 7080 pruebas;
puerta 77 repetida): base155 apagada reproduce la
155 cifra a cifra y base107 la 107. Entrenando: 0
muertes, 678,88 comidas frente a 677,25 base155,
13,83 dolores, 228,17 latidos calmados. Bayas
100 %, 120,08 comidas, 0,28 dolores, aptitud
169,52, herencia entera, nivel 4 108,38, nivel 5
90,28, invertido entero 100 %, bytes 3015/3024, la
77 entera. Clase x lado, cambiante y dos veces
heredero 96,7 %, fresh 98,3 %. Deriva vieja
heredero 86,7 %, 76,32 comidas, 8,63 dolores;
fresh 90,0 %, 81,93, 8,55. Deriva larga heredero
81,7 %, 70,40, 11,73, signos 52/60, 61,75 latidos
calmados; fresh 81,7 %, 74,68, 11,45; pieza_apagada
28,3 %, sin_clase 25,0 %, clase_revuelta 11,7 %
calmando sobre azar.

Veredicto bajo la puerta pre-declarada: NEGATIVO.
No cruzan la deriva larga heredero y fresh
(81,7 %/81,7 % frente a 90 %, dolores 11,73/11,45
frente a 10) ni la deriva vieja del heredero
(86,7 % frente a 90 %); todo lo demas si, nivel 5
incluido (90,28). Calmar dados sube la vieja de
81,7 % a 86,7 % y los mundos de lado, pero en la
mezcla larga cobra supervivencia y no baja
dolores: los dolores de la mezcla no eran azar.
Siguiente, que la cadena elija: bajar dolores sin
cobrar supervivencia en la mezcla larga, con esta
puerta entera como no-regresion.
"""

from __future__ import annotations

from engine.nano_early_doubled_probe_bit import (
    EARLY_DOUBLED_PROBE_STREAK,
    EarlyDoubledProbeBitFitnessStoreOrganism,
    EarlyDoubledProbeBitIdentityStoreOrganism)

CALM_DICE_STREAK = EARLY_DOUBLED_PROBE_STREAK


class CalmDiceBitMixin:
    """Sin salida cuatro latidos, epsilon a mitad."""

    def __init__(self, *args,
                 calm_dice_bit: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.calm_dice_bit = calm_dice_bit
        self.calm_dice_steps = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   calm_dice_bit: bool = True, **kwargs):
        """Nace sin racha; lo escrito viaja en las cuentas."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            calm_dice_bit=calm_dice_bit, **kwargs)

    def act(self, sense: tuple) -> int:
        if not self.calm_dice_bit or not self.learn \
                or not self.keep_kind \
                or self.no_exit_streak < CALM_DICE_STREAK:
            return super().act(sense)
        saved = self.epsilon
        self.epsilon = saved / 2
        self.calm_dice_steps += 1
        try:
            return super().act(sense)
        finally:
            self.epsilon = saved


class CalmDiceBitIdentityStoreOrganism(
        CalmDiceBitMixin,
        EarlyDoubledProbeBitIdentityStoreOrganism):
    """Bayas 155 con dados calmados desde racha cuatro."""


class CalmDiceBitFitnessStoreOrganism(
        CalmDiceBitMixin,
        EarlyDoubledProbeBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

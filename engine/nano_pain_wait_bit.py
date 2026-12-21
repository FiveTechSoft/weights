"""Tras doler, esperar tres encuentros (ronda 159).

Una frase: el dolor no se responde enseguida; tres
encuentros de quietud si el hambre no aprieta.

La 158 hizo hablar mas alto a la regla con hambre y
subio la supervivencia larga del heredero de 83,3 %
a 85,0 % bajando sus dolores de 11,73 a 11,63, pero
cobro en los mundos de lado, en la vieja y en el
nivel 5 (89,95), y fresh no se movio (81,7 %/11,45;
suite 2761). Humo previo (20 semillas, tres humos,
variantes solo en evaluacion salvo candidatos
enteros, sin puerta medida, declarado en
round159/PLAN.md): esperar saciado sin salida baja
dolores del heredero cobrando supervivencia y fresh
duele mas; raiz solo en racha, raiz con tope y
escritura entera antes o despues, cifra a cifra
igual; dados a cero desde racha 4 bajan dolores
heredero de 11,05 a 10,55 en evaluacion y curan el
nivel 5 entero (91,20) pero cobran supervivencia
larga entera (75 %) y no mueven a fresh. Esperar
tres encuentros tras doler es lo unico que mueve
los dolores de fresh (11,45 a 10,80 en evaluacion);
entero entrenando: 0 muertes, 670,35 comidas,
30,15 dolores frente a 14,25 base; larga heredero
85 %, 72,50, 11,00; fresh 90 %, 76,70, 10,80;
vieja 95 %, 8,45; nivel 5 87,90. Esperar solo si
la racha ya es 4/6 cae al heredero a 70 % y fresh
no se mueve: el dolor que ensena a fresh llega
antes de la racha.

La pieza, sobre la 158 sin tocar clases anteriores,
sin op nuevo y sin bytes nuevos: escritura local,
escritura entera en la sostenida, prueba sostenida,
cuentas partidas, duplicado a racha 12, duplicado
temprano a racha 4, dados calmados y raiz del
hambre intactos, y al doler quedan tres encuentros
decisivos de espera: ante un encuentro decisivo
con hambre menor que 0,5 el organismo se queda, ve
el contexto y descuenta un encuentro; con hambre
de 0,5 o mas come como siempre y la espera sigue
pendiente. Parametro pain_wait_bit: True candidato,
False es la 158 tal cual con bytes identicos. Sin
clase inerte; congelado no espera; dosis contada en
encuentros esperados; la espera pendiente es estado
vivo y no viaja. Nadie dice que la ley deriva: tras
perder, no jugar tres monedas. Riesgos declarados
antes de medir: dolores del humo entero
11,00/10,80 frente a puerta 10; nivel 5 del humo
87,90 frente a 90 en el subconjunto y la 158 ya dio
89,95 en la demo; entrenando duele el doble en el
humo y puede cobrar donde la ley es firme; los tres
encuentros y el hambre 0,5 elegidos en 20 semillas;
clase revuelta puede esperar sobre azar sin deber
cruzar.

Medidas (demo en round159/demo159.py, 7080 pruebas;
puerta 77 repetida; reanudada desde checkpoint tras
un reinicio en la semilla 40): base158 apagada
reproduce la 158 cifra a cifra (bayas 100 %, 120,47
comidas, 0,13 dolores, aptitud 170,20, valor200
23,62, nivel 4 108,67, nivel 5 89,95, clase x lado
95,0 % y 84,95, ley cambiante 95,0 % y 82,97, dos
veces 95,0 % y 81,33, deriva vieja 85,0 % y 76,00,
deriva larga 85,0 % y 72,55, bytes 3014/3024) y
base107 la 107 (88,3 %, 51,22, 40,83, 13,72,
-9,68, 96,60, 94,28, 3009/3012). Entrenando: 0
muertes, 672,57 comidas frente a 678,25 base158,
31,30 dolores frente a 13,58, 55,52 encuentros
esperados, bytes 3021/3024. Bayas 100 %, 120,58
comidas, 0,15 dolores, aptitud 170,28, herencia
entera (valor200 23,67 frente a 5,42, comidas200
23,87 frente a 9,45, dolores200 0,100 frente a
2,017; fresh en bayas 53,3 %), nivel 4 107,77,
nivel 5 88,23 (puerta 90), invertido entero
(100 %, 119,82, 2,32, 165,18), la 77 entera
(0,934, azar 3,381, bytes 924, edicion 100 %/0,
vueltas 0,458/0,186). Clase x lado heredero
95,0 %, 84,93 comidas, 2,57 dolores; fresh 98,3 %,
89,28. Ley cambiante heredero 95,0 %, 82,75, 4,47;
fresh 98,3 %, 87,15. Dos veces heredero 96,7 %,
81,08, 6,32; fresh 98,3 %, 85,05. Ley que nace
invertida heredero 95,0 %, 81,95; fresh 95,0 %,
83,45. Deriva vieja: heredero 91,7 %, 77,08
comidas, 7,92 dolores; fresh 90,0 %, 76,52, 8,30:
la vieja cruza entera. Deriva larga 350-650:
heredero 85,0 % (puerta 90 %), 71,38 comidas,
10,72 dolores (puerta 10), aptitud 92,45, signos
53/60, 28,88 encuentros esperados; fresh 81,7 %,
70,08, 10,33 dolores, 28,68 esperados;
pieza_apagada 25,0 %, sin_clase 25,0 %,
clase_revuelta 6,7 % esperando sobre azar,
gradiente 30,0 %.

Veredicto bajo la puerta pre-declarada: NEGATIVO.
No cruzan la deriva larga heredero y fresh
(85,0 %/81,7 % frente a 90 %, dolores 10,72/10,33
frente a 10) ni el nivel 5 (88,23 frente a 90);
todo lo demas si, deriva vieja incluida. Esperar
tras doler baja los dolores largos de 11,63 a
10,72 heredero y de 11,45 a 10,33 fresh sin cobrar
supervivencia larga y cruza la vieja, pero cobra
en el nivel 5 y entrenando duele mas del doble:
la quietud ayuda en la mezcla y estorba donde la
ley es firme. Siguiente, que la cadena elija:
bajar dolores sin cobrar supervivencia ni nivel 5
en la mezcla larga, con esta puerta entera como
no-regresion.
"""

from __future__ import annotations

from engine.nano_hunger_root_bit import (
    HungerRootBitFitnessStoreOrganism,
    HungerRootBitIdentityStoreOrganism)
from engine.nano_organism import sense_symbol

PAIN_WAIT_ENCOUNTERS = 3
PAIN_WAIT_HUNGER = 0.5


class PainWaitBitMixin:
    """Tras doler, tres encuentros de quietud."""

    def __init__(self, *args,
                 pain_wait_bit: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.pain_wait_bit = pain_wait_bit
        self.pain_wait_pending = 0
        self.pain_wait_steps = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   pain_wait_bit: bool = True, **kwargs):
        """Nace sin espera pendiente; nada nuevo viaja."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            pain_wait_bit=pain_wait_bit, **kwargs)

    def act(self, sense: tuple) -> int:
        if self.pain_wait_bit and self.learn \
                and self.keep_kind \
                and self.pain_wait_pending > 0 \
                and self.hunger < PAIN_WAIT_HUNGER \
                and sense[2] == 0 and sense[0] != 0:
            self.pain_wait_pending -= 1
            self.pain_wait_steps += 1
            self._see(sense_symbol(sense))
            return 0
        return super().act(sense)

    def live_one_step(self, sense, action, ate, hurt,
                      approach=0):
        result = super().live_one_step(
            sense, action, ate, hurt, approach)
        if hurt and self.pain_wait_bit and self.learn \
                and self.keep_kind:
            self.pain_wait_pending = PAIN_WAIT_ENCOUNTERS
        return result


class PainWaitBitIdentityStoreOrganism(
        PainWaitBitMixin,
        HungerRootBitIdentityStoreOrganism):
    """Bayas 158 con quietud tras doler."""


class PainWaitBitFitnessStoreOrganism(
        PainWaitBitMixin,
        HungerRootBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

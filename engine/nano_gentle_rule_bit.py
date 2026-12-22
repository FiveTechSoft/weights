"""Confiar un poco menos en la regla escrita (ronda 162).

Una frase: la regla heredada manda demasiado en la
mezcla; rebajar su voz una decima deja sitio a lo
que el organismo siente ahora.

La 161 apago los dados tarde, a racha sin salida
12, y curo la deriva vieja (heredero 91,7 %,
fresh 90,0 %) acercando el nivel 5 a 89,07, pero
en la mezcla larga cobro una semilla de heredero
y subio dolores (83,3 %/11,03, fresh 83,3 %/10,38;
suite 2783). Humo previo (20 semillas, variantes
solo en evaluacion salvo candidatos enteros, sin
puerta medida, declarado en round162/PLAN.md):
calmar dados antes del cero tarde o apagarlos a
racha 16/20 no baja dolores del heredero; acotar
o alargar la espera tras doler sube el nivel 5 en
evaluacion cobrando supervivencia larga; quitar
raiz, duplicados o escritura entera no mueve el
frente; partir cuentas tarde (racha 16 a 28) baja
dolores a 10,70/10,45 pero la vieja cae a 85 %.
Bonus de clase a 0,9 entero entrenando: 0,05
muertes, 669,40 comidas, 35,20 dolores; larga
heredero 85 %, 72,25, 10,60; fresh 95 %, 78,85,
10,95; vieja 95 %, 80,30, 8,25; nivel 5 88,95.
El entero que baja dolores del heredero, sube la
vieja y acerca el nivel 5 a la vez sin cobrar
fresh; a 0,85 cobra dolores y a 0,95 no hace nada
en evaluacion. Combinarlo con partir a 24 baja
dolores fresh a 10,45, pero son dos cambios y la
atribucion se enturbia: la cadena elige uno solo.

La pieza, sobre la 161 sin tocar clases anteriores,
sin op nuevo y sin bytes nuevos: escritura local,
escritura entera en la sostenida, prueba sostenida,
cuentas partidas, duplicado a racha 12, duplicado
temprano a racha 4, raiz del hambre, espera tras
doler y dados tarde intactos, y el bonus de clase
que devuelve la cadena se multiplica por 0,9.
Parametro gentle_rule_bit: True candidato, False
es la 161 tal cual con bytes identicos. Sin clase
inerte (bonus cero sin clase); congelado tambien
escucha la regla suave, como el bonus mismo; dosis
contada en llamadas con bonus no nulo suavizado;
nada nuevo viaja. Nadie dice que la ley deriva:
la voz escrita baja un poco y la experiencia
presente pesa un poco mas. Riesgos declarados
antes de medir: dolores del humo entero
10,60/10,95 frente a puerta 10 y fresh sin
moverse; nivel 5 del humo 88,95 frente a 90 en el
subconjunto y la 161 ya dio 89,07 en la demo;
heredero del humo entero 85 % frente a 90 % y una
muerte entrenando en 20; el 0,9 elegido en 20
semillas; clase revuelta puede suavizar sobre azar
sin deber cruzar.

Medidas (demo en round162/demo162.py, 7080 pruebas;
puerta 77 repetida): base161 apagada reproduce la
161 cifra a cifra (bayas 100 %, 120,22 comidas,
0,22 dolores, aptitud 169,78, valor200 23,52,
nivel 4 108,15, nivel 5 89,07, clase x lado
95,0 % y 85,03, ley cambiante 95,0 % y 82,92,
dos veces 96,7 % y 81,15, deriva vieja 91,7 % y
76,87, deriva larga 83,3 % y 69,07, bytes
3021/3024) y base107 la 107 (88,3 %, 51,22,
40,83, 13,72, -9,68, 96,60, 94,28, 3009/3012).
Entrenando: 0,017 muertes, 672,45 comidas frente
a 671,03 base161, 35,13 dolores frente a 33,88,
7314,40 llamadas suavizadas, bytes 3021/3024.
Bayas 100 %, 120,58 comidas, 0,53 dolores, aptitud
169,52, herencia entera (valor200 23,08 frente a
5,30, comidas200 24,02 frente a 9,40, dolores200
0,467 frente a 2,050; fresh en bayas 53,3 %),
nivel 4 107,68, nivel 5 88,87 (puerta 90),
invertido entero (100 %, 118,82, 2,38, 164,05),
la 77 entera (0,934, azar 3,381, bytes 924,
edicion 100 %/0, vueltas 0,458/0,186). Clase x
lado heredero 96,7 %, 86,22 comidas, 2,33
dolores, signos 58/60; fresh 98,3 %, 89,28. Ley
cambiante heredero 96,7 %, 83,98, 4,27; fresh
98,3 %, 87,12. Dos veces heredero 96,7 %, 81,25,
6,20; fresh 98,3 %, 85,07. Ley que nace invertida
heredero 96,7 %, 82,73; fresh 95,0 %, 83,45.
Deriva vieja: heredero 95,0 %, 78,97 comidas,
7,67 dolores, signos 57/60; fresh 90,0 %, 76,45,
8,40: la vieja cruza entera y mejor. Deriva larga
350-650: heredero 85,0 % (puerta 90 %), 70,62
comidas, 10,77 dolores (puerta 10), aptitud
91,58, signos 53/60; fresh 83,3 %, 70,82, 10,38
dolores, cifra a cifra como la 161;
pieza_apagada 25,0 %, sin_clase 25,0 %,
clase_revuelta 11,7 % suavizando sobre azar,
gradiente 30,0 %.

Veredicto bajo la puerta pre-declarada: NEGATIVO.
No cruzan la deriva larga heredero y fresh
(85,0 %/83,3 % frente a 90 %, dolores
10,77/10,38 frente a 10) ni el nivel 5 (88,87
frente a 90); todo lo demas si, y clase x lado,
cambiante y vieja suben. Suavizar la regla ayuda
donde la ley es firme y en la vieja, recupera una
semilla de heredero largo y baja sus dolores de
11,03 a 10,77, pero fresh no se mueve y el nivel
5 retrocede: una decima menos de voz escrita no
basta en la mezcla. Siguiente, que la cadena
elija: bajar dolores sin cobrar supervivencia ni
nivel 5 en la mezcla larga, con esta puerta entera
como no-regresion.
"""

from __future__ import annotations

from engine.nano_late_zero_dice_bit import (
    LateZeroDiceBitFitnessStoreOrganism,
    LateZeroDiceBitIdentityStoreOrganism)

GENTLE_RULE_SCALE = 0.9


class GentleRuleBitMixin:
    """El bonus de clase, una decima mas suave."""

    def __init__(self, *args,
                 gentle_rule_bit: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.gentle_rule_bit = gentle_rule_bit
        self.gentle_rule_steps = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   gentle_rule_bit: bool = True, **kwargs):
        """Nace con la misma voz suave; nada nuevo viaja."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            gentle_rule_bit=gentle_rule_bit, **kwargs)

    def kind_bit_bonus(self, action: int) -> float:
        bonus = super().kind_bit_bonus(action)
        if not self.gentle_rule_bit or bonus == 0.0:
            return bonus
        self.gentle_rule_steps += 1
        return GENTLE_RULE_SCALE * bonus


class GentleRuleBitIdentityStoreOrganism(
        GentleRuleBitMixin,
        LateZeroDiceBitIdentityStoreOrganism):
    """Bayas 161 con la regla una decima mas suave."""


class GentleRuleBitFitnessStoreOrganism(
        GentleRuleBitMixin,
        LateZeroDiceBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

"""La regla del heredero habla mas alto (ronda 167).

Una frase: quien nacio de bytes escucha su bonus
de clase un 5 % mas alto; entrenando y fresh lo
escuchan como siempre.

La 166 cerro NEGATIVA pero el nivel 5 cruzo por
primera vez en esta linea (91,22; deriva larga
heredero 85,0 %/10,77 dolores, fresh
88,3 %/10,25; suite 2819). Humo previo (20
semillas, variantes solo en evaluacion salvo
candidato entero, sin puerta medida, declarado en
round167/PLAN.md): bonus del heredero x1,05 baja
dolores largos del heredero de 10,60 a 10,40 y
viejos de 8,25 a 8,00 sin cobrar supervivencia,
comidas ni nivel 5; x1,02 no mueve la larga y
x1,2 cobra comidas; fresh x1,2 no mueve, fresh
x0,9 baja dolores cobrando comidas; escala x0,95
baja dolores cobrando supervivencia. Dados:
fresh sin dados en peligro no mueve nada, fresh
con menos dados donde el lado manda hunde fresh,
heredero x0,75 con el lado activo sube la larga
cobrando dolores y vieja, heredero x1,5 sube la
vieja cobrando comidas y nivel 5. Saltar
decisivos baja dolores cobrando supervivencia o
la vieja; esperar solo con menos hambre cobra;
sostenida desde 5 cobra la vieja y desde 7 no
mueve; partir cuentas a otra racha apenas mueve
o cobra. La cadena elige lo unico que baja
dolores sin cobrar: entrenando y fresh con el
bonus como la 166, y quien nace de bytes lo
multiplica por 1,05.

La pieza, sobre la 166 sin tocar clases
anteriores, sin op nuevo y sin bytes nuevos:
escritura local, escritura entera en la
sostenida, prueba sostenida, duplicado a racha
12, duplicado temprano a racha 4, raiz del
hambre, espera tras doler, espera del heredero
solo donde la clase manda, heredero sin dados
en peligro, dados tarde, regla suave y partido
heredado/propio intactos, y si el organismo
nacio de bytes, aprende y guarda clase, su bonus
de clase se multiplica por 1,05. Parametro
heir_kind_bonus_bit: True candidato, False es la
166 tal cual con bytes identicos. Sin clase
inerte; congelado no entra; dosis contada en
aplicaciones del bonus escalado; nada nuevo
viaja, el nacimiento no viaja en los bytes.
Riesgos declarados antes de medir: el humo baja
dolores del heredero solo 0,20 y no mueve fresh,
puede no bastar para cruzar dolores ni
supervivencia en la mezcla larga; el nivel 5 ya
cruzado no debe perderse; heredero y fresh
largos del humo 85 %/95 % con dolores
10,40/10,45 frente a puerta 90 % y 10;
distinguir por el nacimiento es estado vivo, no
sentido; clase revuelta puede escalar un bonus
sobre azar; bayas e invertido del heredero no se
midieron en el humo.

Medidas (demo en round167/demo167.py, 7080 pruebas;
puerta 77 repetida): base166 apagada reproduce la
166 cifra a cifra (bayas 100 %, 120,68 comidas,
0,57 dolores, aptitud 169,55, valor200 23,05,
nivel 4 110,75, nivel 5 91,22, clase x lado
96,7 % y 86,18, ley cambiante 96,7 % y 83,95,
dos veces 96,7 % y 81,22, deriva vieja 95,0 % y
79,07, deriva larga 85,0 % y 70,70, bytes
3021/3024) y base107 la 107 (88,3 %, 51,22,
40,83, 13,72, -9,68, 96,60, 94,28, 3009/3012).
Entrenando cifra a cifra como la 166: 0,017
muertes, 672,03 comidas, 35,38 dolores, bytes
3021/3024. Bayas 100 %, 120,50 comidas, 0,35
dolores, aptitud 169,80, herencia entera
(valor200 23,133 frente a 6,25, comidas200 23,80
frente a 9,98, dolores200 0,333 frente a 1,867;
fresh en bayas 53,3 %), nivel 4 110,75, nivel 5
91,17 (puerta 90, sigue cruzando), invertido
entero (100 %, 119,62, 2,10, 165,42), la 77
entera (0,934, azar 3,381, bytes 924, edicion
100 %/0, vueltas 0,458/0,186). Clase x lado
heredero 96,7 %, 86,20, 2,37, signos 58/60;
fresh 100 %, 91,28. Ley cambiante heredero
96,7 %, 83,95, 4,30; fresh 100 %, 88,93. Dos
veces heredero 96,7 %, 81,23, 6,23; fresh
100 %, 86,60. Ley que nace invertida heredero
98,3 %, 84,17, 4,37; fresh 100 %, 87,80, 4,35.
Deriva vieja heredero 93,3 %, 78,63 comidas,
7,72 dolores; fresh 96,7 %, 82,55, 7,73: la
vieja cruza entera pero cobra una semilla frente
a la 166. Deriva larga 350-650: heredero
83,3 % (puerta 90 %), 70,03 comidas, 10,78
dolores (puerta 10), aptitud 90,13; fresh
88,3 %, 75,73 comidas, 10,25 dolores, cifra a
cifra como la 166; pieza_apagada 28,3 %
escalando un bonus sin clase, sin_clase 25,0 %,
clase_revuelta 6,7 %, gradiente 30,0 %. Dosis:
2599,65 aplicaciones en deriva larga, 2763,25 en
la vieja, 2999,60 en nivel 5, 2937,30 en bayas.

Veredicto bajo la puerta pre-declarada: NEGATIVO.
No cruza la deriva larga heredero y fresh
(83,3 %/88,3 % frente a 90 %, dolores
10,78/10,25 frente a 10); todo lo demas si,
incluido el nivel 5 (91,17 frente a 90). La
ganancia del humo de 20 semillas no generaliza a
las 60: la regla del heredero un 5 % mas alta
mejora bayas (0,57 a 0,35 dolores) pero cobra
una semilla en la vieja y otra en la larga sin
bajar dolores de la mezcla. Escuchar mas alto lo
heredado no es la dosis; en la mezcla la regla
ya habla bastante. Siguiente, que la cadena
elija: bajar dolores sin cobrar supervivencia
en la mezcla larga, con esta puerta entera como
no-regresion y el nivel 5 ya cruzado que no
perder. 9 tests nuevos; suite 2830 en verde,
27 saltados.
"""

from __future__ import annotations

from engine.nano_heir_danger_dice_bit import (
    HeirDangerDiceBitFitnessStoreOrganism,
    HeirDangerDiceBitIdentityStoreOrganism)

HEIR_KIND_BONUS_SCALE = 1.05


class HeirKindBonusBitMixin:
    """Heredero: bonus de clase un 5 % mas alto."""

    def __init__(self, *args,
                 heir_kind_bonus_bit: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.heir_kind_bonus_bit = heir_kind_bonus_bit
        self.heir_kind_bonus_steps = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   heir_kind_bonus_bit: bool = True,
                   **kwargs):
        """Nace heredero; el nacimiento no viaja en bytes."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            heir_kind_bonus_bit=heir_kind_bonus_bit,
            **kwargs)

    def kind_bit_bonus(self, action: int) -> float:
        bonus = super().kind_bit_bonus(action)
        if self.heir_kind_bonus_bit and self.born_from_bytes \
                and self.learn and self.keep_kind:
            self.heir_kind_bonus_steps += 1
            return bonus * HEIR_KIND_BONUS_SCALE
        return bonus


class HeirKindBonusBitIdentityStoreOrganism(
        HeirKindBonusBitMixin,
        HeirDangerDiceBitIdentityStoreOrganism):
    """Bayas 166 con la regla del heredero mas alta."""


class HeirKindBonusBitFitnessStoreOrganism(
        HeirKindBonusBitMixin,
        HeirDangerDiceBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

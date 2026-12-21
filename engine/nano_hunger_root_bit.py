"""Con hambre, la regla habla mas alto (ronda 158).

Una frase: con hambre, la regla escrita habla mas
alto, dividida por la raiz de la saciedad.

La 157 escribio la ley entera en la sostenida y subio
la supervivencia larga del heredero de 81,7 % a
83,3 % sin cobrar dolores (11,73), pero fresh no se
movio (81,7 %/11,45), nivel 5 90,28 (suite 2754).
Humo previo (20 semillas, tres humos, variantes solo
en evaluacion salvo candidatos enteros, sin puerta
medida, declarado en round158/PLAN.md): dolor que
cuenta doble/triple sube fresh a 95 % con dolores
11,95; comida doble baja dolores cobrando
supervivencia; partir cuentas al doler o cada 8
desenlaces es catastrofe (dolores 20-42); memoria de
dolor sube fresh a 95 % con dolores 11,90-12,05 y
cobra al heredero; refractario de escritura cobra
supervivencia y sube dolores; bonus relativo sube
nivel 5 a 92,80 pero heredero cae a 80 %; hambre al
cuadrado cobra en todas partes. Hambre que amplifica
como raiz en evaluacion: larga heredero 90 %,
75,65 comidas, 11,10 dolores frente a 90 %, 76,00,
11,15 base; fresh 90 %, 77,25, 11,45; vieja 95 %,
7,85; nivel 5 88,95. Sin rebaja o a la cuarta, cifra
a cifra igual en evaluacion: satura por arriba, lo
que mueve es no dejar que el hambre apague la regla.
Candidato entero entrenando: 0 muertes, 675,80
comidas, 14,25 dolores; larga heredero 85 %, 73,55,
11,05; fresh 90 %, 77,25, 11,45; vieja 95 %, 7,75;
nivel 5 89,40. Raiz solo desde racha 4 o con hambre
alta entrena y evalua como la 157, inerte donde
importa.

La pieza, sobre la 157 sin tocar clases anteriores,
sin op nuevo y sin bytes nuevos: escritura local,
escritura entera en la sostenida, prueba sostenida,
cuentas partidas, duplicado a racha 12, duplicado
temprano a racha 4 y dados calmados intactos, y el
bonus de clase que devuelve la cadena se divide por
la raiz de (1-hambre) con suelo 0,05: con hambre
0,75 el bonus se duplica frente a saciado, y con
hambre extrema se multiplica por raiz(20). Parametro hunger_root_bit: True
candidato, False es la 157 tal cual con bytes
identicos. Sin clase inerte (bonus cero sin clase);
congelado tambien escucha la regla, como el bonus
mismo; dosis contada en llamadas con bonus no nulo y
hambre mayor que cero; nada viaja en bytes nuevos.
Nadie dice que la ley deriva: con hambre, lo
aprendido sigue hablando mas alto. Riesgos
declarados antes de medir: dolores del humo entero
11,05/11,45 frente a puerta 10 y fresh sin moverse;
supervivencia larga heredero del humo entero 85 %
frente a puerta 90 %; nivel 5 del humo 89,40 frente
a 90 en el subconjunto; la raiz elegida en 20
semillas; clase revuelta puede escuchar la regla
con raiz sobre azar sin deber cruzar.

Medidas (demo en round158/demo158.py, 7080 pruebas;
puerta 77 repetida; reanudada desde checkpoint tras
un reinicio en la semilla 50): base157 apagada
reproduce la 157 cifra a cifra (bayas 100 %, 120,08
comidas, 0,28 dolores, aptitud 169,52, valor200
23,03, nivel 4 108,38, nivel 5 90,28, clase x lado
96,7 % y 87,05, ley cambiante 96,7 % y 85,25, dos
veces 96,7 % y 83,22, deriva vieja 86,7 % y 76,35,
deriva larga 83,3 % y 71,28, bytes 3015/3024) y
base107 la 107 (88,3 %, 51,22, 40,83, 13,72,
-9,68, 96,60, 94,28, 3009/3012). Entrenando: 0
muertes, 678,25 comidas frente a 678,88 base157,
13,58 dolores frente a 13,83, bytes 3014/3024.
Bayas 100 %, 120,47 comidas, 0,13 dolores, aptitud
170,20, herencia entera (valor200 23,62 frente a
7,57, comidas200 23,82 frente a 11,37, dolores200
0,100 frente a 1,900; fresh en bayas 61,7 %), nivel
4 108,67, nivel 5 89,95 (puerta 90), invertido
entero (100 %, 120,92, 1,80, 167,32), la 77 entera
(0,934, azar 3,381, bytes 924, edicion 100 %/0,
vueltas 0,458/0,186). Clase x lado heredero 95,0 %,
84,95 comidas, 2,67 dolores; fresh 98,3 %, 90,15.
Ley cambiante heredero 95,0 %, 82,97, 4,57; fresh
98,3 %, 88,48. Dos veces heredero 95,0 %, 81,33,
6,47; fresh 98,3 %, 86,93. Ley que nace invertida
heredero 96,7 %, 84,22; fresh 93,3 %, 83,25.
Deriva vieja: heredero 85,0 % (puerta 90 %), 76,00
comidas, 8,77 dolores; fresh 90,0 %, 81,93, 8,55.
Deriva larga 350-650: heredero 85,0 % (puerta
90 %), 72,55 comidas, 11,63 dolores (puerta 10),
aptitud 91,78; fresh 81,7 %, 74,68, 11,45, cifra a
cifra como la 157; pieza_apagada 25,0 %, sin_clase
25,0 %, clase_revuelta 8,3 % escuchando la regla
con raiz sobre azar, gradiente 30,0 %.

Veredicto bajo la puerta pre-declarada: NEGATIVO.
No cruzan la deriva larga heredero y fresh
(85,0 %/81,7 % frente a 90 %, dolores 11,63/11,45
frente a 10), la deriva vieja del heredero (85,0 %
frente a 90 %) ni el nivel 5 (89,95 frente a 90);
todo lo demas si. La raiz sube la supervivencia
larga del heredero de 83,3 % a 85,0 % y baja sus
dolores de 11,73 a 11,63 y entrenando come casi
igual con menos dolores, pero cobra en los mundos
de lado (96,7 % a 95,0 %), en la vieja y en el
nivel 5, y fresh no se mueve: escuchar mas la regla
con hambre ayuda donde la ley deriva y estorba
donde la ley es firme. Siguiente, que la cadena
elija: bajar dolores sin cobrar supervivencia en la
mezcla larga, con esta puerta entera como
no-regresion.
"""

from __future__ import annotations

import math

from engine.nano_frozen_write_bit import (
    FrozenWriteBitFitnessStoreOrganism,
    FrozenWriteBitIdentityStoreOrganism)

HUNGER_ROOT_FLOOR = 0.05


class HungerRootBitMixin:
    """Con hambre, el bonus crece como 1/raiz(saciedad)."""

    def __init__(self, *args,
                 hunger_root_bit: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.hunger_root_bit = hunger_root_bit
        self.hunger_root_steps = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   hunger_root_bit: bool = True, **kwargs):
        """Nace con la misma raiz; nada nuevo viaja."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            hunger_root_bit=hunger_root_bit, **kwargs)

    def kind_bit_bonus(self, action: int) -> float:
        bonus = super().kind_bit_bonus(action)
        if not self.hunger_root_bit or bonus == 0.0 \
                or self.hunger <= 0.0:
            return bonus
        self.hunger_root_steps += 1
        return bonus / math.sqrt(
            max(HUNGER_ROOT_FLOOR, 1.0 - self.hunger))


class HungerRootBitIdentityStoreOrganism(
        HungerRootBitMixin,
        FrozenWriteBitIdentityStoreOrganism):
    """Bayas 157 con la regla hablando mas alto con hambre."""


class HungerRootBitFitnessStoreOrganism(
        HungerRootBitMixin,
        FrozenWriteBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

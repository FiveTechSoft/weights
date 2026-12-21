"""Sin salida cuatro latidos, no tirar dados (ronda 160).

Una frase: en la sostenida la regla decide sola;
el azar no juega donde cada moneda duele.

La 159 hizo esperar tres encuentros tras doler y
bajo los dolores largos de 11,63 a 10,72 heredero
y de 11,45 a 10,33 fresh sin cobrar supervivencia
larga, cruzando la deriva vieja entera, pero el
nivel 5 cayo a 88,23 y entrenando dolio mas del
doble (suite 2769). Humo previo (20 semillas,
variantes solo en evaluacion salvo candidatos
enteros, sin puerta medida, declarado en
round160/PLAN.md): acotar la espera a misma clase,
misma celda, celda en duda, dolor sorpresa, dolor
repetido o sin comida entre dolores cura el nivel
5 en evaluacion pero cobra supervivencia larga;
esperar cinco baja dolores heredero a 9,70
cobrando supervivencia a 65 %; ventana esperando
solo la misma clase da fresh 95 % en evaluacion y
heredero entero 80 %. Dados a cero desde racha
sin salida 4 sobre la 159: en evaluacion larga
heredero 85 % a 90 %; entero entrenando 0 muertes,
674,05 comidas, 33,55 dolores; larga heredero
90 %, 73,65, 11,50; fresh 90 %, 76,70, 10,80;
vieja 95 %; nivel 5 88,75. El unico entero del
humo con heredero y fresh largos en 90 % a la vez.

La pieza, sobre la 159 sin tocar clases anteriores,
sin op nuevo y sin bytes nuevos: escritura local,
escritura entera en la sostenida, prueba sostenida,
cuentas partidas, duplicado a racha 12, duplicado
temprano a racha 4, dados calmados, raiz del hambre
y espera tras doler intactos, y si la racha sin
salida llega a 4 latidos el epsilon de ese latido
es cero al actuar y se restaura despues. Parametro
zero_dice_bit: True candidato, False es la 159 tal
cual con bytes identicos. Sin clase inerte;
congelado no apaga dados; dosis contada en latidos
sin dados; la racha no viaja. Nadie dice que la ley
deriva: sin salida, no explorar. Riesgos declarados
antes de medir: dolores del humo entero
11,50/10,80 frente a puerta 10; nivel 5 del humo
88,75 frente a 90 en el subconjunto y la 159 ya
dio 88,23 en la demo; entrenando duele como la
159; la racha 4 elegida en 20 semillas; clase
revuelta puede apagar dados sobre azar sin deber
cruzar.

Medidas (demo en round160/demo160.py, 7080 pruebas;
puerta 77 repetida): base159 apagada reproduce la
159 cifra a cifra (bayas 100 %, 120,58 comidas,
0,15 dolores, aptitud 170,28, valor200 23,67,
nivel 4 107,77, nivel 5 88,23, clase x lado
95,0 % y 84,93, ley cambiante 95,0 % y 82,75,
dos veces 96,7 % y 81,08, deriva vieja 91,7 % y
77,08, deriva larga 85,0 % y 71,38, bytes
3021/3024) y base107 la 107 (88,3 %, 51,22,
40,83, 13,72, -9,68, 96,60, 94,28, 3009/3012).
Entrenando: 0 muertes, 673,62 comidas frente a
672,57 base159, 32,43 dolores frente a 31,30,
226,03 latidos sin dados, bytes 3021/3024. Bayas
100 %, 120,63 comidas, 0,12 dolores, aptitud
170,40, herencia entera (valor200 23,75 frente a
5,38, comidas200 23,88 frente a 9,45, dolores200
0,067 frente a 2,033; fresh en bayas 53,3 %),
nivel 4 107,92, nivel 5 88,68 (puerta 90),
invertido entero (100 %, 119,65, 2,18, 165,28),
la 77 entera (0,934, azar 3,381, bytes 924,
edicion 100 %/0, vueltas 0,458/0,186). Clase x
lado heredero 96,7 %, 85,77 comidas, 2,62
dolores, signos 58/60; fresh 98,3 %, 89,28. Ley
cambiante heredero 96,7 %, 83,60, 4,50; fresh
98,3 %, 87,17. Dos veces heredero 96,7 %, 81,25,
6,33; fresh 98,3 %, 85,07. Ley que nace invertida
heredero 96,7 %, 83,03; fresh 95,0 %, 83,45.
Deriva vieja: heredero 88,3 % (puerta 90 %),
74,48 comidas, 8,20 dolores, signos 54/60; fresh
90,0 %, 76,52, 8,30. Deriva larga 350-650:
heredero 85,0 % (puerta 90 %), 69,30 comidas,
10,67 dolores (puerta 10), aptitud 90,47, signos
52/60, 58,37 latidos sin dados; fresh 81,7 %,
70,08, 10,33 dolores, cifra a cifra como la 159;
pieza_apagada 31,7 %, sin_clase 25,0 %,
clase_revuelta 6,7 % apagando dados sobre azar,
gradiente 30,0 %.

Veredicto bajo la puerta pre-declarada: NEGATIVO.
No cruzan la deriva larga heredero y fresh
(85,0 %/81,7 % frente a 90 %, dolores
10,67/10,33 frente a 10), la deriva vieja del
heredero (88,3 %, que la 159 cruzaba con 91,7 %)
ni el nivel 5 (88,68 frente a 90); todo lo demas
si, y clase x lado y cambiante suben a 96,7 %.
Apagar los dados en la sostenida ayuda donde la
ley es firme y no mueve la mezcla larga: el azar
no era lo que cobraba en la mezcla. Siguiente,
que la cadena elija: bajar dolores sin cobrar
supervivencia ni nivel 5 en la mezcla larga, con
esta puerta entera como no-regresion.
"""

from __future__ import annotations

from engine.nano_pain_wait_bit import (
    PainWaitBitFitnessStoreOrganism,
    PainWaitBitIdentityStoreOrganism)

ZERO_DICE_STREAK = 4


class ZeroDiceBitMixin:
    """Sin salida cuatro latidos, epsilon cero."""

    def __init__(self, *args,
                 zero_dice_bit: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.zero_dice_bit = zero_dice_bit
        self.zero_dice_steps = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   zero_dice_bit: bool = True, **kwargs):
        """Nace sin racha; nada nuevo viaja."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            zero_dice_bit=zero_dice_bit, **kwargs)

    def act(self, sense: tuple) -> int:
        if self.zero_dice_bit and self.learn \
                and self.keep_kind \
                and self.no_exit_streak >= ZERO_DICE_STREAK:
            self.zero_dice_steps += 1
            saved = self.epsilon
            self.epsilon = 0.0
            try:
                return super().act(sense)
            finally:
                self.epsilon = saved
        return super().act(sense)


class ZeroDiceBitIdentityStoreOrganism(
        ZeroDiceBitMixin,
        PainWaitBitIdentityStoreOrganism):
    """Bayas 159 sin dados en la sostenida."""


class ZeroDiceBitFitnessStoreOrganism(
        ZeroDiceBitMixin,
        PainWaitBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

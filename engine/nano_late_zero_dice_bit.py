"""Sin salida doce latidos, no tirar dados (ronda 161).

Una frase: dados enteros mientras la mezcla dura;
solo la sostenida larga calla el azar.

La 160 apago los dados desde racha sin salida 4 y
subio clase x lado y ley cambiante a 96,7 %, pero
no movio la mezcla larga (heredero 85,0 %/10,67
dolores, fresh 81,7 %/10,33), la deriva vieja del
heredero cayo a 88,3 % y el nivel 5 quedo en 88,68
(suite 2776). Humo previo (20 semillas, variantes
solo en evaluacion salvo candidatos enteros, sin
puerta medida, declarado en round161/PLAN.md):
acotar la espera de la 159 cura el nivel 5 en
evaluacion (91,10 esperando solo lo firme) pero
cobra supervivencia larga; bonus a 0,75 sube al
heredero en evaluacion a 95 % cobrando fresh y
vieja, y entero cae a 80 %; bonus relativo cura el
nivel 5 (93,80) cobrando heredero y dolores;
escritura entera antes o despues, cifra a cifra
igual. Dados a cero tarde, sin calmar antes: a
racha 12 en evaluacion heredero 90 %, 73,85
comidas, 10,85 dolores, fresh 95 %, 78,85, 10,95,
vieja 95 %, nivel 5 88,75; entero entrenando 0
muertes, 670,80 comidas, 35,75 dolores, larga
heredero 85 %, 72,00, 10,85, fresh 95 %, 78,85,
10,95, vieja 90 %, nivel 5 88,35. El entero del
humo mas cerca de la puerta en conjunto.

La pieza, sobre la 160 sin tocar clases anteriores,
sin op nuevo y sin bytes nuevos: escritura local,
escritura entera en la sostenida, prueba sostenida,
cuentas partidas, duplicado a racha 12, duplicado
temprano a racha 4, raiz del hambre y espera tras
doler intactos, y la politica de dados de las
rondas 156 y 160 (calmar a racha 4 y apagar a
racha 4) se sustituye por una sola: dados enteros
hasta que la racha sin salida llega a 12 latidos,
y desde ahi el epsilon de ese latido es cero al
actuar y se restaura despues. Parametro
late_zero_dice_bit: True candidato, False es la
160 tal cual con bytes identicos. Sin clase
inerte; congelado no apaga dados; dosis contada en
latidos sin dados tarde; la racha no viaja. Nadie
dice que la ley deriva: explorar mientras no hay
salida, callar el azar cuando ya dura demasiado.
Riesgos declarados antes de medir: dolores del
humo entero 10,85/10,95 frente a puerta 10; nivel
5 del humo 88,35 frente a 90 en el subconjunto y
la 160 ya dio 88,68 en la demo; heredero del humo
entero 85 % frente a 90 %; la racha 12 elegida en
20 semillas; clase revuelta puede apagar dados
sobre azar sin deber cruzar.

Medidas (demo en round161/demo161.py, 7080 pruebas;
puerta 77 repetida): base160 apagada reproduce la
160 cifra a cifra (bayas 100 %, 120,63 comidas,
0,12 dolores, aptitud 170,40, valor200 23,75,
nivel 4 107,92, nivel 5 88,68, clase x lado
96,7 % y 85,77, ley cambiante 96,7 % y 83,60,
dos veces 96,7 % y 81,25, deriva vieja 88,3 % y
74,48, deriva larga 85,0 % y 69,30, bytes
3021/3024) y base107 la 107 (88,3 %, 51,22,
40,83, 13,72, -9,68, 96,60, 94,28, 3009/3012).
Entrenando: 0 muertes, 671,03 comidas frente a
673,62 base160, 33,88 dolores frente a 32,43,
3,60 latidos sin dados tarde, bytes 3021/3024.
Bayas 100 %, 120,22 comidas, 0,22 dolores, aptitud
169,78, herencia entera (valor200 23,52 frente a
5,30, comidas200 23,88 frente a 9,40, dolores200
0,183 frente a 2,050; fresh en bayas 53,3 %),
nivel 4 108,15, nivel 5 89,07 (puerta 90),
invertido entero (100 %, 118,72, 2,47, 163,78),
la 77 entera (0,934, azar 3,381, bytes 924,
edicion 100 %/0, vueltas 0,458/0,186). Clase x
lado heredero 95,0 %, 85,03 comidas, 2,55
dolores, signos 57/60; fresh 98,3 %, 89,28. Ley
cambiante heredero 95,0 %, 82,92, 4,45; fresh
98,3 %, 87,12. Dos veces heredero 96,7 %, 81,15,
6,30; fresh 98,3 %, 85,07. Ley que nace invertida
heredero 96,7 %, 83,03; fresh 95,0 %, 83,45.
Deriva vieja: heredero 91,7 %, 76,87 comidas,
7,92 dolores, signos 55/60; fresh 90,0 %, 76,47,
8,40: la vieja cruza entera. Deriva larga
350-650: heredero 83,3 % (puerta 90 %), 69,07
comidas, 11,03 dolores (puerta 10), aptitud
88,67, signos 52/60, 42,62 latidos sin dados
tarde; fresh 83,3 %, 70,82, 10,38 dolores;
pieza_apagada 35,0 %, sin_clase 25,0 %,
clase_revuelta 5,0 % apagando dados sobre azar,
gradiente 30,0 %.

Veredicto bajo la puerta pre-declarada: NEGATIVO.
No cruzan la deriva larga heredero y fresh
(83,3 %/83,3 % frente a 90 %, dolores
11,03/10,38 frente a 10) ni el nivel 5 (89,07
frente a 90); todo lo demas si, y la deriva vieja
vuelve a cruzar entera (91,7 %/90,0 %). Dados
tarde curan la vieja y acercan el nivel 5, pero en
la mezcla larga cobran una semilla de heredero y
suben dolores: explorar mas no era lo que faltaba
en la mezcla. Siguiente, que la cadena elija:
bajar dolores sin cobrar supervivencia ni nivel 5
en la mezcla larga, con esta puerta entera como
no-regresion.
"""

from __future__ import annotations

from engine.nano_zero_dice_bit import (
    ZeroDiceBitFitnessStoreOrganism,
    ZeroDiceBitIdentityStoreOrganism)

LATE_ZERO_DICE_STREAK = 12


class LateZeroDiceBitMixin:
    """Dados enteros hasta doce; desde ahi, epsilon cero."""

    def __init__(self, *args,
                 late_zero_dice_bit: bool = True, **kwargs):
        if late_zero_dice_bit:
            kwargs["calm_dice_bit"] = False
            kwargs["zero_dice_bit"] = False
        super().__init__(*args, **kwargs)
        self.late_zero_dice_bit = late_zero_dice_bit
        self.late_zero_dice_steps = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   late_zero_dice_bit: bool = True, **kwargs):
        """Nace sin racha; nada nuevo viaja."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            late_zero_dice_bit=late_zero_dice_bit, **kwargs)

    def act(self, sense: tuple) -> int:
        if self.late_zero_dice_bit and self.learn \
                and self.keep_kind \
                and self.no_exit_streak \
                >= LATE_ZERO_DICE_STREAK:
            self.late_zero_dice_steps += 1
            saved = self.epsilon
            self.epsilon = 0.0
            try:
                return super().act(sense)
            finally:
                self.epsilon = saved
        return super().act(sense)


class LateZeroDiceBitIdentityStoreOrganism(
        LateZeroDiceBitMixin,
        ZeroDiceBitIdentityStoreOrganism):
    """Bayas 160 con dados tarde."""


class LateZeroDiceBitFitnessStoreOrganism(
        LateZeroDiceBitMixin,
        ZeroDiceBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

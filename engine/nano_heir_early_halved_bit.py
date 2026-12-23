"""El heredero parte sus cuentas antes (ronda 169).

Una frase: quien nacio de bytes parte sus cuentas
a racha 10 sin salida en vez de a 12; entrenando
y fresh parten como siempre, a 24.

La 168 cerro NEGATIVA (dados del heredero x1,1:
dolores largos 10,78 a 10,53, cobra semillas
donde la ley es firme, larga heredero
83,3 %/10,53 dolores, fresh 88,3 %/10,25, nivel
5 91,08; suite 2839). Humo previo (20 semillas,
variantes solo en evaluacion salvo candidatos
enteros, sin puerta medida, declarado en
round169/PLAN.md): partir heredero a 8 no baja
dolores, a 9 cobra la vieja, a 10 y a 11 baja
dolores largos de 9,80 a 9,75 sin cobrar
supervivencia ni nivel 5, a 14 con menos
comidas y a 16 no mueve; partir fresh cobra;
bonus fresh x0,95 baja dolores fresh en
evaluacion pero entero cobra supervivencia del
heredero; mas dados cobran supervivencia o
dolores; decaimiento, espera de 4 y sostenida
desde 7 cobran o no mueven; partir al doler es
desastre. La cadena elige un solo cambio:
entrenando y fresh con el partido como la 168, y
quien nace de bytes parte una vez por episodio
sin salida al llegar a racha 10.

La pieza, sobre la 168 sin tocar clases
anteriores, sin op nuevo y sin bytes nuevos:
escritura local, escritura entera en la
sostenida, prueba sostenida, duplicado a racha
12, duplicado temprano a racha 4, raiz del
hambre, espera tras doler, espera del heredero
solo donde la clase manda, heredero sin dados
en peligro, regla del heredero x1,05, dados del
heredero x1,1, dados tarde, regla suave y
partido heredado/propio intactos salvo el umbral
del heredero. Parametro heir_early_halved_bit:
True candidato, False es la 168 tal cual con
bytes identicos. Sin clase inerte; congelado no
entra; dosis contada en partidos del heredero a
racha 10; nada nuevo viaja, el nacimiento no
viaja en los bytes. Riesgos declarados antes de
medir: el humo baja dolores del heredero solo
0,05 y no mueve fresh ni supervivencia, puede
no bastar en la mezcla larga; el nivel 5 ya
cruzado no debe perderse; heredero y fresh
largos del humo 85 %/95 % con dolores
9,75/10,45 frente a puerta 90 % y 10; distinguir
por el nacimiento es estado vivo, no sentido;
clase revuelta puede partir antes sobre azar;
bayas e invertido del heredero no se midieron
en el humo.

Medidas (demo en round169/demo169.py, 7080 pruebas;
puerta 77 repetida): base168 apagada reproduce la
168 cifra a cifra (bayas 100 %, 119,88 comidas,
0,42 dolores, aptitud 169,05, valor200 22,933,
nivel 4 110,75, nivel 5 91,08, clase x lado
95,0 % y 84,80, ley cambiante 95,0 % y 82,63,
dos veces 95,0 % y 80,07, deriva vieja 90,0 % y
76,65, deriva larga 83,3 % y 69,90, bytes
3021/3024) y base107 la 107 (88,3 %, 51,22,
40,83, 13,72, -9,68, 96,60, 94,28, 3009/3012).
Entrenando cifra a cifra como la 168: 0,017
muertes, 672,03 comidas, 35,38 dolores, bytes
3021/3024. Bayas 100 %, 119,88 comidas, 0,42
dolores, aptitud 169,05, herencia entera
(valor200 22,933 frente a 6,25, comidas200
23,667 frente a 9,983, dolores200 0,367 frente
a 1,867; fresh en bayas 53,3 %), nivel 4 110,75,
nivel 5 91,08 (puerta 90, sigue cruzando),
invertido entero (100 %, 119,40, 2,95, 163,50),
la 77 entera (0,934, azar 3,381, bytes 924,
edicion 100 %/0, vueltas 0,458/0,186). Clase x
lado heredero 95,0 %, 84,90, 2,48, signos 57/60;
fresh 100 %, 91,28. Ley cambiante heredero
95,0 %, 82,72, 4,38; fresh 100 %, 88,93. Dos
veces heredero 95,0 %, 80,07, 6,28; fresh
100 %, 86,60. Ley que nace invertida heredero
98,3 %, 84,10, 4,37; fresh 100 %, 87,80, 4,35.
Deriva vieja heredero 90,0 %, 76,57 comidas,
8,10 dolores; fresh 96,7 %, 82,55, 7,73: la
vieja cruza justo en la puerta, cobrando 0,13
dolores frente a la 168. Deriva larga 350-650:
heredero 83,3 % (puerta 90 %), 70,10 comidas,
10,52 dolores (puerta 10), aptitud 90,73; fresh
88,3 %, 75,73 comidas, 10,25 dolores, cifra a
cifra como la 168; pieza_apagada 28,3 % partiendo
antes sin clase, sin_clase 25,0 %,
clase_revuelta 10,0 %, gradiente 30,0 %. Dosis:
1,67 partidos en deriva larga, 1,48 en la vieja,
1,40 en clase x lado, 0,48 en bayas, 0 en
niveles 4 y 5.

Veredicto bajo la puerta pre-declarada: NEGATIVO.
No cruza la deriva larga heredero y fresh
(83,3 %/88,3 % frente a 90 %, dolores
10,52/10,25 frente a 10); todo lo demas si,
incluido el nivel 5 (91,08 frente a 90). Partir
antes apenas mueve la mezcla: dolores largos del
heredero de 10,53 a 10,52 y comidas de 69,90 a
70,10, cobrando dolores en la vieja. La dosis
del humo no generaliza; el umbral del partido no
era el cuello. Siguiente, que la cadena elija:
bajar dolores sin cobrar supervivencia en la
mezcla larga, con esta puerta entera como
no-regresion y el nivel 5 ya cruzado que no
perder. 9 tests nuevos; suite 2848 en verde,
27 saltados.
"""

from __future__ import annotations

from engine.nano_heir_dice_bit import (
    HeirDiceBitFitnessStoreOrganism,
    HeirDiceBitIdentityStoreOrganism)

HEIR_EARLY_HALVED_STREAK = 10


class HeirEarlyHalvedBitMixin:
    """Heredero: parte sus cuentas a racha 10."""

    def __init__(self, *args,
                 heir_early_halved_bit: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.heir_early_halved_bit = heir_early_halved_bit
        self.heir_early_halved_counts = 0
        self._heir_early_halved_episode = False

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   heir_early_halved_bit: bool = True,
                   **kwargs):
        """Nace heredero; el nacimiento no viaja en bytes."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            heir_early_halved_bit=heir_early_halved_bit,
            **kwargs)

    def live_one_step(self, sense, action, ate, hurt,
                      approach=0):
        heir_piece = self.heir_early_halved_bit \
            and self.born_from_bytes
        if heir_piece:
            # El partido heredado a 12 no debe volver a
            # partir en el mismo episodio: lo sustituye
            # el de racha 10 de esta pieza.
            saved = self.inherited_halved_bit
            self.inherited_halved_bit = False
            try:
                result = super().live_one_step(
                    sense, action, ate, hurt, approach)
            finally:
                self.inherited_halved_bit = saved
        else:
            result = super().live_one_step(
                sense, action, ate, hurt, approach)
        if self.no_exit_streak == 0:
            self._heir_early_halved_episode = False
        elif heir_piece and self.learn and self.keep_kind \
                and not self._heir_early_halved_episode \
                and self.no_exit_streak \
                >= HEIR_EARLY_HALVED_STREAK:
            self._heir_early_halved_episode = True
            self.heir_early_halved_counts += 1
            self.own_side_counts = [
                [[pair[0] // 2, pair[1] // 2]
                 for pair in side]
                for side in self.own_side_counts]
        return result


class HeirEarlyHalvedBitIdentityStoreOrganism(
        HeirEarlyHalvedBitMixin,
        HeirDiceBitIdentityStoreOrganism):
    """Bayas 168 con el heredero partiendo antes."""


class HeirEarlyHalvedBitFitnessStoreOrganism(
        HeirEarlyHalvedBitMixin,
        HeirDiceBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

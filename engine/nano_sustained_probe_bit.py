"""Sin salida sostenida seis latidos, probar el lado
menos malo (ronda 152).

Una frase: probar temprano solo cuando no tener
salida dura; la mezcla se siente como duracion, no
como escritura.

La 151 probo el lado menos malo desde un quinto del
hambre: la deriva subio a 88,3 % heredero y 90,0 %
fresh frente a puerta 90 %, pero el nivel 5 cayo a
89,40 y los dolores en deriva fueron 9,65 (suite
2692). Dejo probar temprano sin cobrar en dolores
ni en nivel 5: probar solo cuando la mezcla ya se
ha sentido, o fuerza que crezca con el hambre.
Humo previo (20 semillas, entrenamiento completo y
evaluacion, sin puerta medida, declarado en
round152/PLAN.md): probar tras la escritura local
llega tarde (deriva heredero 80 %); ambas clases sin
salida, 75 %; la fuerza creciente con el hambre no
cambia las decisiones de la 151; cota 0,30, 75 %;
tope de dosis, 75 %/65 %; probar hasta la primera
escritura, 90 % con 8,2 dolores y nivel 5 89,85.
Sin salida sostenida N latidos seguidos separa el
seis: deriva heredero 100 % y fresh 95 %, 80,35
comidas, 10,05 dolores, nivel 5 90,05, bayas 121,0
comidas, entrenando 0 muertes y 678,6 comidas;
N=4 y N=5 dan 95 %, N=10 da 85 %. El seis sale del
humo y se declara: la puerta de 60 semillas decide
si era forma o ruido.

La pieza, sobre la 151 sin tocar clases anteriores,
sin op nuevo y sin bytes nuevos: la escritura local
de la 150 y la prueba relativa de la 151 quedan
intactas, pero la prueba solo se abre si la clase
sentida lleva al menos 6 latidos seguidos sin
salida (las dos celdas con cuota menor o igual que
0, alguna estrictamente negativa, contado tras cada
latido sentido; un latido con salida reinicia la
cuenta). Sin sostenida manda la 150: silencio sin
salida desde la mitad del hambre. Parametro
sustained_probe_bit: True candidato, False es la
151 tal cual con bytes identicos. Sin clase inerte,
congelado no prueba. La dosis se cuenta en latidos
de prueba y la racha es estado vivo que no viaja:
el heredero nace sin racha. Nadie dice que la ley
deriva: si no tener salida dura seis latidos, el
lado menos malo se prueba; si es un tropiezo, se
calla como antes. Riesgos declarados antes de
medir: el seis esta elegido en 20 semillas; dolores
del humo 10,05 frente a puerta 10 y nivel 5 90,05
frente a 90, ambos en el borde; clase revuelta
puede sostener sobre azar y no debe cruzar.

Medido (demo round152, 6600 pruebas, puerta 77
repetida): base151 apagada reproduce la 151 cifra a
cifra (bayas 100 %, 120,68 comidas, 0,57 dolores,
aptitud 169,55, valor200 22,90, nivel 4 108,70,
nivel 5 89,40, clase x lado 96,7 % y 86,52 comidas,
ley cambiante 96,7 % y 84,82, dos veces 96,7 % y
82,82, deriva 88,3 % y 73,08, bytes 3017/3024) y
base107 la 107 (88,3 %, 51,22, 40,83, 13,72,
-9,68, 96,60, 94,28, 3009/3012). Entrenando la
pieza prueba poco y no muere: 0 muertes frente a
0,017 base151, 676,98 comidas frente a 684,13,
13,72 dolores frente a 15,03, 1,32 latidos de
prueba frente a 8,75. Bayas 100 %, 120,25 comidas,
0,17 dolores, aptitud 169,92, herencia entera
(valor200 23,42 frente a 8,12, comidas200 23,65
frente a 11,95, dolores200 0,117 frente a 1,917;
fresh en bayas 66,7 %), nivel 4 108,82, nivel 5
90,20, invertido entero (100 %, 119,78 comidas,
0,40 dolores, aptitud 168,98), bytes 3020/3024, la
77 entera (0,934, azar 3,381, bytes 924, edicion
100 %/0, vueltas 0,458/0,186). Clase x lado
heredero 96,7 %, 85,55 comidas, 2,23 dolores,
signos 58/60; fresh 98,3 %, 90,82. Ley cambiante
heredero 96,7 %, 83,67 comidas, 4,15 dolores,
1,93 escrituras locales, signos 58/60; fresh
98,3 %, 88,78. Dos veces heredero 96,7 %, 81,53
comidas, 6,17 dolores, 3,97 locales, signos 57/60;
fresh 98,3 %, 87,40. Ley que nace invertida
heredero 98,3 %, 85,90 comidas; fresh 100 %,
89,03. Deriva: heredero 91,7 %, 75,92 comidas,
9,12 dolores, aptitud 103,52, 6,55 escrituras
locales, 30,93 latidos de prueba, signos 49/60
frente a 44/60 base151; fresh 90,0 %, 81,68
comidas, 8,18 dolores, 6,15 locales, signos 57/60;
pieza_apagada 33,3 %, sin_clase 25,0 %,
clase_revuelta 13,3 % sosteniendo sobre azar,
gradiente 30,0 %.

Veredicto bajo la puerta pre-declarada: POSITIVO
entero. Cruza todo: bayas, herencia, niveles 4 y
5, bytes, invertido, la 77, clase x lado, ley
cambiante, dos veces y deriva heredero y fresh.
La mezcla sentida como duracion es la forma que
faltaba: probar solo si no tener salida dura seis
latidos sube la deriva de 88,3 %/90,0 % a
91,7 %/90,0 % con menos dolores (9,12 frente a
9,65), devuelve el nivel 5 a 90,20 y entrenando no
muere, sin cobrar en herencia. El mundo que deriva
cruza entero por primera vez en la cadena. Siguiente,
que la cadena elija: subir el mundo otra vez (deriva
mas rapida o mas larga, o composicion sobre la
deriva), con esta puerta entera como no-regresion.
"""

from __future__ import annotations

from engine.nano_early_probe_bit import (
    EarlyProbeBitFitnessStoreOrganism,
    EarlyProbeBitIdentityStoreOrganism)

SUSTAINED_NO_EXIT_STEPS = 6


class SustainedProbeBitMixin:
    """Probar solo si no tener salida dura seis latidos."""

    def __init__(self, *args,
                 sustained_probe_bit: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.sustained_probe_bit = sustained_probe_bit
        self.no_exit_streak = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   sustained_probe_bit: bool = True, **kwargs):
        """Nace sin racha; lo escrito viaja en las cuentas."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            sustained_probe_bit=sustained_probe_bit, **kwargs)

    def live_one_step(self, sense, action, ate, hurt,
                      approach=0):
        result = super().live_one_step(
            sense, action, ate, hurt, approach)
        if self._side_active() and sense[2] == 0 \
                and sense[0] != 0:
            kind = 1 if sense[1] else 0
            shares = self.side_kind_shares()
            if shares[0][kind] <= 0 and shares[1][kind] <= 0 \
                    and (shares[0][kind] < 0
                         or shares[1][kind] < 0):
                self.no_exit_streak += 1
            else:
                self.no_exit_streak = 0
        return result

    def kind_bit_bonus(self, action: int) -> float:
        if not self.sustained_probe_bit \
                or self.no_exit_streak >= SUSTAINED_NO_EXIT_STEPS:
            return super().kind_bit_bonus(action)
        # Sin salida todavia no sostenida: manda la 150,
        # silencio desde la mitad del hambre.
        saved = self.early_probe_bit
        self.early_probe_bit = False
        try:
            return super().kind_bit_bonus(action)
        finally:
            self.early_probe_bit = saved


class SustainedProbeBitIdentityStoreOrganism(
        SustainedProbeBitMixin,
        EarlyProbeBitIdentityStoreOrganism):
    """Bayas 151 con prueba solo tras sin salida sostenida."""


class SustainedProbeBitFitnessStoreOrganism(
        SustainedProbeBitMixin,
        EarlyProbeBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

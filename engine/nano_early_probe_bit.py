"""Sin salida, probar el lado menos malo desde un
quinto del hambre (ronda 151).

Una frase: la escritura local se mantiene y, sin
salida, no se calla esperando a que el hambre
apriete a la mitad: desde un quinto de la escala se
prueba el lado menos malo.

La 150 escribio solo la clase contradicha, entera, y
callo sin salida desde la mitad del hambre: no
cobro entrenando (0 muertes, 676,03 comidas), la
herencia se mantuvo y la deriva subio a 80,0 %
heredero y 85,0 % fresh frente a puerta 90 %, con
todo lo demas cruzando (suite 2680). Dejo dos
caminos: localidad con memoria de la ultima
escritura, o probar relativo sobre la escritura
local. Humo previo (20 semillas, entrenamiento
completo y evaluacion, sin puerta medida, declarado
en round151/PLAN.md): la memoria en todas sus formas
(retener, bajar a celda, ablandar la clase o todo,
escribir la otra clase, desconfirmar lo escrito)
empeora la deriva o cobra entrenando; probar
relativo con la cota de la 146 (hambre a la mitad)
deja el heredero igual que la 150 y mejora el fresh,
porque la prueba llega tarde; sin cota cobra
entrenando y en herencia. El barrido de la cota
separa 0,20: deriva 90 % heredero y 95 % fresh,
entrenando 0 muertes y 686,45 comidas, bayas y
mundos de lado intactos, nivel 5 89,60. La cota sale
del humo y se declara: la puerta de 60 semillas
decide si era forma o ruido.

La pieza, sobre la 150 sin tocar clases anteriores,
sin op nuevo y sin bytes nuevos: la escritura local
de la 150 queda intacta y, sin salida (las dos
celdas de la clase sentida con cuota menor o igual
que 0, alguna estrictamente negativa) y con hambre
al menos 0,20, un quinto de la escala, el bonus es
la prueba relativa de la 148: 0,3 por la diferencia
de cuotas entre lados partida por 2, hacia la
direccion sentida y negada para la contraria.
Sustituye al silencio sin salida de la 146/149/150,
que pedia hambre a la mitad para callar entero.
Parametro early_probe_bit: True candidato, False es
la 150 tal cual con bytes identicos. Sin clase
inerte, congelado no prueba. La dosis se cuenta en
latidos de prueba, estado vivo que no viaja. Nadie
dice que la ley deriva: sin salida y con algo de
hambre, el lado menos malo se prueba en vez de
esperar callando a tener mas hambre. Riesgos
declarados antes de medir: la cota esta elegida en
20 semillas con umbral afilado (0,22 y 0,18 dan
85 % en el humo); nivel 5 del humo 89,60 frente a
puerta 90 y dolores en deriva 9,55 frente a 10;
probar entrenando cambia el almacen que viaja;
clase revuelta puede probar sobre azar y no debe
cruzar.

Medido (demo round151, 6600 pruebas, puerta 77
repetida): base150 apagada reproduce la 150 cifra a
cifra (bayas 100 %, 120,47 comidas, 0,15 dolores,
aptitud 170,17, valor200 23,62, nivel 4 108,88,
nivel 5 90,18, clase x lado 96,7 % y 84,58 comidas,
ley cambiante 96,7 % y 82,65, dos veces 96,7 % y
80,62, deriva 80,0 % y 65,77, bytes 3020/3024) y
base107 la 107 (88,3 %, 51,22, 40,83, 13,72,
-9,68, 96,60, 94,28, 3009/3012). Entrenando la
pieza prueba temprano y come mas: 0,017 muertes
(una en 60 semillas) frente a 0 base150, 684,13
comidas frente a 676,03, 15,03 dolores frente a
13,62. Bayas 100 %, 120,68 comidas, 0,57 dolores,
aptitud 169,55, herencia entera (valor200 22,90
frente a 8,68, comidas200 24,00 frente a 12,35,
dolores200 0,550 frente a 1,833; fresh en bayas
68,3 %), nivel 4 108,70, nivel 5 89,40 (puerta 90),
invertido entero (100 %, 120,52 comidas, 0,78
dolores, aptitud 168,95), bytes 3017/3024, la 77
entera (0,934, azar 3,381, bytes 924, edicion
100 %/0, vueltas 0,458/0,186). Clase x lado
heredero 96,7 %, 86,52 comidas, 2,07 dolores,
16,02 latidos de prueba, signos 58/60; fresh
100 %, 92,20. Ley cambiante heredero 96,7 %, 84,82
comidas, 4,00 dolores, 1,93 escrituras locales,
signos 58/60; fresh 100 %, 90,22. Dos veces
heredero 96,7 %, 82,82 comidas, 5,90 dolores, 3,87
locales, signos 58/60; fresh 100 %, 88,65. Ley que
nace invertida heredero 96,7 %, 84,68 comidas;
fresh 100 %, 89,00. Deriva: heredero 88,3 %
(puerta 90 %, una semilla corta), 73,08 comidas,
9,65 dolores, aptitud 97,95, 7,08 escrituras
locales, 36,25 latidos de prueba, signos 44/60
frente a 39/60 base150; fresh 90,0 %, 81,53
comidas, 8,13 dolores, 6,13 locales, signos 56/60;
pieza_apagada 23,3 %, sin_clase 25,0 %,
clase_revuelta 10,0 % probando sobre azar,
gradiente 30,0 %.

Veredicto bajo la puerta pre-declarada: NEGATIVO.
No cruzan la supervivencia en deriva del heredero
(88,3 % frente a 90 %) ni el nivel 5 (89,40 frente
a 90); todo lo demas si, deriva fresh incluida en
90,0 % exacto. Probar el lado menos malo desde un
quinto del hambre es forma y no solo ruido del
humo: la deriva sube de 80,0 %/85,0 % a
88,3 %/90,0 % con mas comidas, los mundos de lado
fresh llegan a 100 % y entrenando se come mas, pero
cobra en dolores (9,65 en deriva, 0,57 en bayas) y
en el nivel 5, y el heredero sigue a una semilla.
Siguiente, que la cadena elija: probar temprano sin
cobrar en el nivel 5 ni en dolores (probar solo
cuando la mezcla ya se ha sentido, o fuerza de la
prueba que crezca con el hambre sin llegar tarde),
con esta puerta entera como no-regresion.
"""

from __future__ import annotations

from engine.nano_kind_bit import KIND_BIT_WEIGHT
from engine.nano_local_kind_bit import (
    LocalKindBitFitnessStoreOrganism,
    LocalKindBitIdentityStoreOrganism)

EARLY_PROBE_HUNGER = 0.2


class EarlyProbeBitMixin:
    """Sin salida y con algo de hambre, probar relativo."""

    def __init__(self, *args,
                 early_probe_bit: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.early_probe_bit = early_probe_bit

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   early_probe_bit: bool = True, **kwargs):
        """Nace sin dosis; lo escrito viaja en las cuentas."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            early_probe_bit=early_probe_bit, **kwargs)

    def kind_bit_bonus(self, action: int) -> float:
        if not self.early_probe_bit or not self.learn \
                or not self._side_active() \
                or self.hunger < EARLY_PROBE_HUNGER \
                or not self.store.history:
            return super().kind_bit_bonus(action)
        sense = self.store.history[-1]
        if sense >= 6:
            return super().kind_bit_bonus(action)
        direction = sense // 2 - 1
        if direction == 0 or action == 0:
            return super().kind_bit_bonus(action)
        kind = sense % 2
        shares = self.side_kind_shares()
        if shares[0][kind] <= 0 and shares[1][kind] <= 0 \
                and (shares[0][kind] < 0
                     or shares[1][kind] < 0):
            # sin salida y con algo de hambre: probar el
            # lado menos malo en vez de callar hasta la
            # mitad del hambre
            side = 1 if direction > 0 else 0
            relative = (shares[side][kind]
                        - shares[1 - side][kind]) / 2
            bonus = KIND_BIT_WEIGHT * relative
            if action == direction:
                self.probe_steps += 1
                return bonus
            return -bonus
        return super().kind_bit_bonus(action)


class EarlyProbeBitIdentityStoreOrganism(
        EarlyProbeBitMixin,
        LocalKindBitIdentityStoreOrganism):
    """Bayas 150 con prueba relativa temprana sin salida."""


class EarlyProbeBitFitnessStoreOrganism(
        EarlyProbeBitMixin,
        LocalKindBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

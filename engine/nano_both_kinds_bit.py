"""Ablandar solo cuando la mezcla se siente en las
dos clases, y sin salida callar (ronda 149).

Una frase: una contradiccion puede ser un cambio de
fase y se escribe entera; cuando la contradiccion se
ha sentido en las dos clases, es mezcla y se escribe
blando; sin salida, el hambre calla la regla.

La 148 escribio blando a la primera contradiccion y
probo por el lado menos malo sin salida: transformo
al fresh (deriva de 70,0 % a 88,3 %, mundos de lado
100 %) pero entrenando cobro en el almacen que viaja
(heredero de 98,3 % a 93,3 % en los mundos de lado,
nivel 5 89,67, puerta 90; suite 2632), y pidio que
la pieza no cobre entrenando. Humo previo (20
semillas, entrenamiento completo y evaluacion, sin
puerta medida, declarado en round149/PLAN.md):
probar solo tras una contradiccion sentida en esta
vida no cambia el entrenamiento cifra a cifra,
porque la contradiccion de fase llega pronto y arma
el cerrojo; cerrar el cerrojo al primer desenlace
que confirma baja los latidos de prueba entrenando
de 78,9 a 7,7 sin cambiar ni una cifra del
heredero: la prueba no cobra entrenando, cobran las
escrituras blandas (3,03 entrenando, cada una parte
las cuentas por la mitad y el heredero nace con
cuentas pequenas). Escribir entero (145) y probar
relativo sana al heredero (bayas 100 %, lado 95 %,
cambiante 95 %, nivel 5 90,75 en el humo) pero el
fresh en deriva cae a 85 %. Ablandar desde la
segunda contradiccion de la vida sube el fresh a
95 % y cobra entrenando otra vez (nivel 5 88,55);
ablandar si la contradiccion oscila sin desenlace
que confirme en la misma celda sube el fresh a
100 % y cobra una escritura blanda entrenando
(nivel 5 88,9). Las contradicciones entrenando son
todas de la clase 1 (veneno/cerca en las fases de
entrenamiento); en deriva se sienten en las dos
clases. La cadena elige ablandar solo cuando la
mezcla se ha sentido en las dos clases en esta vida,
y sin salida callar entero como en la 146 en vez de
probar por el menos malo: en el humo, entrenando
0 escrituras blandas, heredero bayas 100 %, lado
95 %, cambiante 95 %, deriva 80 %, nivel 5 91,1;
fresh deriva 90 %. Probar plano, probar hacia la
cercana y escribir solo el signo salieron peor.

La pieza, sobre la 148 sin tocar clases anteriores,
sin op nuevo, sin constantes nuevas y sin bytes
nuevos: la mayoria de la 147 sigue retirada y la
prueba relativa de la 148 se retira. Al sentir la
contradiccion (142, desenlace decisivo propio en
celda confirmada cuyo signo de cuota anuncia lo
contrario), si en esta vida solo se ha contradicho
una clase, lo invertido se escribe entero
intercambiando [comidas, dolores] en las cuatro
celdas (145), la duda se abre y las celdas se
desconfirman, sin partir las cuentas. Si la
contradiccion es de la otra clase, la mezcla se ha
sentido en las dos clases: el cerrojo se arma y
desde entonces cada contradiccion escribe blando
como en la 148, intercambiado y partido por la
mitad, sin abrir duda y con las celdas confirmadas.
Sin salida (las dos celdas de la clase sentida con
cuota menor o igual que 0, alguna estrictamente
negativa) y con hambre al menos a la mitad de la
escala, la cota de la 146, el bonus calla entero y
mandan almacen y gradiente, que empujan hacia la
baya cercana. Con una celda positiva hay salida y
manda lo de antes; bajo media hambre tambien.
Parametro both_kinds_bit: True candidato, False es
la 148 tal cual con bytes identicos. Sin clase
inerte, congelado no escribe ni calla. La dosis se
cuenta en escrituras enteras, escrituras blandas y
latidos callados sin salida; el cerrojo y la ultima
clase contradicha son estado vivo que no viaja, el
heredero nace sin cerrojo. Nadie dice que el mundo
entrena o evalua: una contradiccion en una sola
clase puede ser un cambio de fase y se escribe
entera sin cobrar en las cuentas que viajan; la
mezcla se reconoce porque contradice en las dos
clases. Riesgos declarados antes de medir: en
deriva la segunda clase puede tardar en contradecir
o no llegar, y hasta entonces se escribe entero
como en la 145; en ley cambiante y dos veces las
dos clases contradicen y el cerrojo ablanda donde
la 145 cruzaba escribiendo entero; callar sin
salida puede perder lo que la prueba relativa gano
al fresh de la 148; clase revuelta puede armar el
cerrojo sobre azar y no debe cruzar.

Medido (demo round149, 6600 pruebas, puerta 77
repetida): base148 apagada reproduce la 148 cifra a
cifra (bayas 96,7 %, 116,60 comidas, 0,20 dolores,
aptitud 164,53, valor200 22,72, nivel 4 108,53,
nivel 5 89,67, clase x lado 93,3 % y 82,05 comidas,
ley cambiante 93,3 % y 80,75, dos veces 93,3 % y
80,68, deriva 83,3 % y 65,13, bytes 3020/3024) y
base107 la 107 (88,3 %, 51,22, 40,83, 13,72,
-9,68, 96,60, 94,28, 3009/3012). Entrenando la
pieza no cobra: 0 escrituras blandas, 2,97
escrituras enteras, 5,50 latidos callados, muertes
0,53 frente a 0,80 base148, comidas 541,00 frente a
528,73, el cerrojo nunca se arma entrenando. Bayas
100 %, 119,97 comidas, 0,13 dolores, aptitud
169,70, herencia entera (valor200 23,52 frente a
8,05, comidas200 23,72 frente a 11,88, dolores200
0,100 frente a 1,917; fresh en bayas 68,3 %), nivel
4 108,77, nivel 5 90,42, invertido cruza exacto
(90,0 %, 105,93 comidas, 0,65 dolores, aptitud
149,63), bytes 3020/3024, la 77 entera (0,934, azar
3,381, bytes 924, edicion 100 %/0, vueltas
0,458/0,186): las cifras de la 146, sanado todo lo
que la 148 rompio. Clase x lado heredero 96,7 %,
84,68 comidas, 1,73 dolores, signos 58/60; fresh
95,0 %, 86,50. Ley cambiante heredero 96,7 %,
83,57 comidas, 0,97 escrituras enteras y ninguna
blanda, signos 58/60; fresh 95,0 %, 85,92. Dos
veces heredero 96,7 %, 83,45 comidas, 3,67 dolores,
1,53 enteras y 0,40 blandas, signos 58/60; fresh
95,0 %, 85,95. Ley que nace invertida heredero
98,3 %, 84,73 comidas; fresh 91,7 %, 82,28. Deriva:
heredero 75,0 % (puerta 90 %), 61,33 comidas, 8,35
dolores, aptitud 82,13, 1,83 escrituras enteras y
1,95 blandas frente a 5,08 base148, 24,67 latidos
callados, signos 41/60; fresh 70,0 %, 63,45 comidas,
8,95 dolores, 1,77 blandas, signos 39/60;
pieza_apagada 41,7 %, sin_clase 25,0 %,
clase_revuelta 11,7 % armando el cerrojo sobre
azar, gradiente 30,0 %.

Veredicto bajo la puerta pre-declarada: NEGATIVO.
Solo la supervivencia en deriva, heredero y fresh,
no cruza; todo lo demas si, el invertido exacto.
No cobrar entrenando sana la herencia (de 93,3 % a
96,7 % en los mundos de lado, bayas de 96,7 % a
100 %, nivel 5 de 89,67 a 90,42, de vuelta a las
cifras de la 146), pero el cerrojo se arma tarde en
la mezcla (1,95 escrituras blandas del heredero
frente a 5,08 de la 148) y callar sin salida pierde
lo que la prueba relativa gano: la deriva cae de
83,3 %/88,3 % a 75,0 %/70,0 %. La mezcla necesita
ablandar pronto y probar, y entrenando necesita no
ablandar: el discriminador de las dos clases llega
tarde. Siguiente, que la cadena elija: un
discriminador mas temprano que no cobre entrenando
(oscilacion en la celda sin cobrar en el nivel 5, o
probar relativo con el cerrojo de las dos clases),
con esta puerta entera como no-regresion.
"""

from __future__ import annotations

from engine.nano_no_exit_bit import NO_EXIT_HUNGER
from engine.nano_softened_probe_bit import (
    SoftenedProbeBitFitnessStoreOrganism,
    SoftenedProbeBitIdentityStoreOrganism)


class BothKindsBitMixin:
    """Entero hasta sentir la mezcla en las dos clases."""

    def __init__(self, *args,
                 both_kinds_bit: bool = True, **kwargs):
        # la base es la 148: mayoria retirada y, con la
        # pieza apagada, escritura blanda y prueba
        # relativa tal cual
        if both_kinds_bit:
            kwargs["softened_probe_bit"] = True
        else:
            kwargs.setdefault("softened_probe_bit", True)
        super().__init__(*args, **kwargs)
        self.both_kinds_bit = both_kinds_bit
        # estado vivo que no viaja: ultima clase
        # contradicha y cerrojo de mezcla sentida en
        # las dos clases; dosis de escrituras enteras
        self.last_contradicted_kind = None
        self.both_kinds_felt = False
        self.whole_writes = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   both_kinds_bit: bool = True, **kwargs):
        """Nace sin cerrojo; lo escrito viaja en cuentas."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            both_kinds_bit=both_kinds_bit, **kwargs)

    def kind_bit_bonus(self, action: int) -> float:
        if not self.both_kinds_bit or not self.learn \
                or not self._side_active() \
                or self.hunger < NO_EXIT_HUNGER \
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
            # sin salida y con hambre: la prueba
            # relativa de la 148 se retira, calla
            # entero como en la 146
            if action == direction:
                self.no_exit_silenced += 1
            return 0.0
        return super().kind_bit_bonus(action)

    def live_one_step(self, sense: tuple, action: int,
                      ate: bool, hurt: bool,
                      approach: int = 0) -> None:
        if self.both_kinds_bit \
                and self.contradiction_doubt_bit \
                and self.written_inversion_bit \
                and self._side_active() and self.learn \
                and sense[2] == 0 and sense[0] != 0 \
                and action == sense[0] and (ate or hurt):
            side = 1 if sense[0] > 0 else 0
            kind = 1 if sense[1] else 0
            share = self.side_kind_shares()[side][kind]
            if self.side_cell_confirmed[side][kind] and (
                    (share > 0 and hurt)
                    or (share < 0 and ate)):
                if self.last_contradicted_kind is not None \
                        and kind != self.last_contradicted_kind:
                    # la mezcla se ha sentido en las
                    # dos clases en esta vida
                    self.both_kinds_felt = True
                self.last_contradicted_kind = kind
                if self.both_kinds_felt:
                    # mezcla: escribir blando como en
                    # la 148, cuentas a la mitad
                    super().live_one_step(
                        sense, action, ate, hurt, approach)
                    return
                # una sola clase contradicha: puede ser
                # cambio de fase, escribir entero como
                # en la 145 sin cobrar en las cuentas
                self.whole_writes += 1
                self.softened_probe_bit = False
                try:
                    super().live_one_step(
                        sense, action, ate, hurt, approach)
                finally:
                    self.softened_probe_bit = True
                return
        super().live_one_step(sense, action, ate, hurt,
                              approach)


class BothKindsBitIdentityStoreOrganism(
        BothKindsBitMixin,
        SoftenedProbeBitIdentityStoreOrganism):
    """Bayas 148 con mezcla sentida en las dos clases."""


class BothKindsBitFitnessStoreOrganism(
        BothKindsBitMixin,
        SoftenedProbeBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

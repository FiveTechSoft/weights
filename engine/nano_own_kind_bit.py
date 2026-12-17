"""El bit contado solo con desenlaces propios (ronda 130).

Una frase: el heredero no reconstruye el bit de las filas
heredadas, donde el segundo hueco cambiaba de significado
entre mundos; lo cuenta de su propia vida desde el
nacimiento.

La 129 escribio el bit de la clase como valor que suma al
elegir (0,3*share agrupando direcciones desde las filas del
almacen) y cruzo supervivencia (93,3 %, puerta 90 %), nivel
4 (112,58, puerta 100) e invertido (96,7 %) por primera vez
en esta linea, con aptitud 39,28 frente a 88,3 % y 13,72 de
base107 reproducida. Pero la herencia cayo: valor200 -5,27
frente a 17,68 del fresh con la pieza, comidas200 14,73
frente a 19,68 y dolores200 10,00 frente a 1,00. El fresh,
sin entrenamiento mixto, aprende el bit limpio en el propio
mundo de bayas (102,57 comidas, 1,02 dolores, aptitud
143,87); el heredero reconstruye el bit de unas filas donde
el segundo hueco es clase en bayas y "cerca" en los niveles
2-5, y ese alias contamina la cuota venenosa (share1 media
-0,12, signos correctos solo 45/60; nivel 5 cae a 37,92
comidas frente a 94,28 base107, donde la regla lee "cerca"
como si fuera clase).

La pieza, sobre la 129 sin tocar clases anteriores, sin op
nuevo y sin constantes nuevas, es la primera salida que la
propia 129 pidio: el organismo anota en estado vivo, desde
que nace, solo sus propios desenlaces decisivos al moverse
hacia lo sentido sin peligro y con direccion no nula
(comio o dolio, por clase sentida, agrupando izquierda y
derecha como la 129); share_k = (comidas-dolores)/
(comidas+dolores) de esos conteos propios, 0 si aun no hay
desenlace decisivo propio. Al elegir suma lo mismo que la
129, 0,3*share hacia lo sentido y -0,3*share alejandose,
quedarse no suma. Quien nace de bytes nace con los conteos
a cero: el almacen heredado sigue guiando el valor de un
paso y la mirada imaginada como en la 107/129, pero el bit
no se reconstruye de sus filas; se aprende de la propia
vida en el mundo donde se vive, como el fresh de la 129.
Nadie dice que clase envenena. Sin clase (keep_kind False)
la pieza es inerte. Congelado (learn False) no anota
desenlaces. Conteos y aplicaciones son estado vivo no
serializado, sin bytes nuevos. Actua toda la vida,
entrenamiento y evaluacion. Parametro own_kind_bit: True
candidato, False es la 129 tal cual (bit leido de las
filas); kind_bit=False sigue siendo la 107 tal cual.

Medido en la ronda 130 (4560 pruebas, protocolo 86-97;
puerta 77 repetida): olvidar el bit heredado compra casi
toda la puerta y cae por una guarda de dos dolores. Base129
apagada reproduce la 129 cifra a cifra (93,3 %, aptitud
39,28, valor200 -5,27, nivel 4 112,58, bytes 3004/3008) y
base107 la 107 (88,3 %, 13,72, -9,68, 96,60, 3005/3008).
El candidato (955,50 aplicaciones en bayas) sobrevive
95,0 % (puerta 90 %), come 113,38 con 1,07 dolores y
aptitud 158,75 sobre el gradiente solo (-4,77) y sobre el
fresh con la pieza (86,7 %, 102,57 comidas, 1,02 dolores,
143,87): el heredero que aprende el bit de su propia vida
sobre el almacen heredado vive mejor que el fresco y que
el heredero de la 129. Pieza_apagada desde sus bytes cae a
78,3 % y 5,30: la regla es causa de la vida comprada.
Nivel 4 cruza entero: 112,15 comidas (puerta 100), 1,13
dolores, supervivencia 100 %. Invertido cruza entero:
100 %, 119,57 comidas, 1,08 dolores, aptitud 167,40.
Bytes 3005/3008 y la 77 entera (0,934, azar 3,381, bytes
924, edicion 100 %/0, vueltas 0,458/0,186). Sin clase
56,7 % y -40,33, clase revuelta 20,0 % y -14,70: la
identidad sigue siendo la causa. Herencia casi entera:
valor200 20,02 frente a 17,68 del fresh y comidas200
22,08 frente a 19,68 pasan, pero dolores200 1,033 frente
a 1,000 del fresh no pasa la guarda, por 0,033 (dos
dolores en 60 semillas). El alias sigue cobrando donde el
bit se cuenta en entrenamiento mixto: share propio al
cerrar share0 1,0 y share1 media +0,199, signos correctos
0/60, con 279,82 y 444,38 desenlaces decisivos propios por
clase; entrenar con el bit propio duele mas (188,13
dolores frente a 103,37 base129) y nivel 5 sigue caido
(39,20 comidas frente a 94,28 base107, supervivencia
100 %, aptitud 4+5 246,51 frente a 285,29), donde contar
"cerca" como clase sigue mandando al elegir. Veredicto
negativo bajo la puerta pre-declarada: la guarda de
dolores200 no cruza; supervivencia, valor200, comidas200,
nivel 4, bytes, invertido y la 77 si. Olvidar el bit
heredado era la pieza: lo que queda es el alias al contar
en mundos mezclados. Siguiente pieza que pide: separar el
significado del segundo hueco por mundo sentido, o que el
conteo propio se reinicie cuando el mundo sentido cambia.
"""

from __future__ import annotations

from engine.nano_kind_bit import (
    KindBitFitnessStoreOrganism,
    KindBitIdentityStoreOrganism)


class OwnKindBitMixin:
    """El bit se cuenta de la propia vida, no de los bytes."""

    def __init__(self, *args, own_kind_bit: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.own_kind_bit = own_kind_bit
        # desenlaces propios decisivos por clase sentida:
        # [comidas, dolores] al moverse hacia lo sentido
        self.own_kind_counts = [[0, 0], [0, 0]]

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   own_kind_bit: bool = True, **kwargs):
        """Un recien nacido: almacen heredado, bit a cero."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            own_kind_bit=own_kind_bit, **kwargs)

    def kind_shares(self) -> tuple:
        """Cuota decisiva por clase, solo de desenlaces propios.

        Con own_kind_bit apagado es la 129 tal cual: la cuota
        leida de las filas del almacen.
        """
        if not self.own_kind_bit:
            return super().kind_shares()
        if not self.keep_kind:
            return (0.0, 0.0)
        shares = []
        for eat, hurt in self.own_kind_counts:
            decisive = eat + hurt
            shares.append(
                (eat - hurt) / decisive if decisive > 0 else 0.0)
        return tuple(shares)

    def live_one_step(self, sense: tuple, action: int,
                      ate: bool, hurt: bool,
                      approach: int = 0) -> None:
        # anotar solo lo propio y decisivo: moverse hacia lo
        # sentido sin peligro y comer o doler en ese latido
        if self.own_kind_bit and self.kind_bit \
                and self.keep_kind and self.learn \
                and sense[2] == 0 and sense[0] != 0 \
                and action == sense[0] and (ate or hurt):
            counts = self.own_kind_counts[1 if sense[1] else 0]
            counts[0 if ate else 1] += 1
        super().live_one_step(sense, action, ate, hurt, approach)


class OwnKindBitIdentityStoreOrganism(
        OwnKindBitMixin, KindBitIdentityStoreOrganism):
    """Bayas 129 con el bit contado de la propia vida."""


class OwnKindBitFitnessStoreOrganism(
        OwnKindBitMixin, KindBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

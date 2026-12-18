"""Dos conteos por mundo sentido (ronda 134).

Una frase: cada mundo sentido tiene su propio bit contado
de la propia vida, y los dos viajan en los bytes.

La 132 hizo viajar el conteo de la epoca en 4 bytes
contados y cruzo la puerta de bayas entera por primera
vez (100 %, aptitud 169,28, herencia entera, nivel 4
107,53, invertido 100 %), pero el bit heredado mandaba
tambien donde "cerca" no es clase y el nivel 5 quedo
caido a 32,08 comidas. La 133 silencio el bit en cuanto
el peligro se siente en esta vida: bayas mejora (100 %,
120,43 comidas, 0,08 dolores, aptitud 170,27, herencia
entera con dolores200 0,050), nivel 5 se cura entero
(94,08, puerta 90), invertido 100 % identico a la 132,
pero nivel 4 cae a 98,58 frente a puerta 100: ahi el bit
leyendo "cerca" compraba porque el olor dice verdad, y
silenciarlo lo devuelve hacia base107 (96,60).
Veredicto negativo bajo la puerta. Subir el mundo
componiendo lado y clase en el anillo ya resulto letal
por geometria en humo de 3 semillas; no se repite.

La pieza, sobre la 133 sin tocar clases anteriores, sin
op nuevo y sin constantes nuevas, es la primera salida
que la propia 133 pidio: dos conteos por mundo sentido.
Organismo de la 133 entero y una sola cosa cambia: hay
dos conteos propios por epoca, uno por mundo sentido.
Mientras el peligro no se ha sentido en esta vida
(bayas) manda y cuenta el conteo de clase, como la 133
entera. En cuanto el peligro cruza la membrana, en vez
de callar manda y cuenta el segundo conteo, el de
"cerca": desenlaces decisivos propios al moverse hacia
lo sentido sin peligro, por valor del segundo hueco,
con el mismo reinicio de epoca al contradecirse el
signo y el mismo peso 0,3*share al elegir. El conteo de
clase queda congelado en el bit limpio de bayas, como en
la 133. Los dos conteos viajan en los bytes: a los 4
bytes contados de la 132 se anaden 4 bytes contados del
conteo de "cerca", capados a 255. El heredero nace sin
cerrojo, con los dos conteos sembrados: en bayas manda
el de clase desde el primer latido; en los niveles
manda el de clase hasta el primer peligro sentido y
desde ahi el de "cerca" heredado. Nadie dice que clase
envenena ni que significa "cerca". Parametro
two_world_bits: True candidato, False es la 133 tal
cual con bytes identicos; danger_silences_bit=False
sigue siendo la 132, epoch_bit_travels=False la 131,
epoch_kind_bit=False la 130, own_kind_bit=False la 129
y kind_bit=False la 107. Leer bytes del candidato exige
two_world_bits=True. Sin clase inerte (los dos conteos
a cero, sufijos de ceros), congelado no cuenta ni
reinicia en ningun conteo pero el cerrojo si cambia que
bit manda al elegir, fresh nace con los dos conteos a
cero y sin cerrojo. Riesgos declarados antes de medir:
el conteo de "cerca" se aprende en las fases 4 y 5
seguidas y lo que viaja es la ultima epoca vivida,
mezclada entre el nivel donde el olor dice verdad y
donde miente; moverse hacia lo sentido "lejos" rara vez
es decisivo y ese lado del conteo puede quedar casi
vacio; en un mundo de bayas con peligro de verdad, tras
el primer peligro mandaria el bit de "cerca" para
siempre en esa vida.
"""

from __future__ import annotations

from engine.nano_danger_silenced_bit import (
    DangerSilencedBitFitnessStoreOrganism,
    DangerSilencedBitIdentityStoreOrganism)
from engine.nano_kind_bit import KindBitMixin


class TwoWorldBitsMixin:
    """Un bit por mundo sentido, los dos en los bytes."""

    def __init__(self, *args, two_world_bits: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.two_world_bits = two_world_bits
        # desenlaces propios decisivos en el mundo con
        # peligro, por valor del segundo hueco
        self.own_near_counts = [[0, 0], [0, 0]]
        self.near_epoch_resets = [0, 0]

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   two_world_bits: bool = True, **kwargs):
        """Un recien nacido: hereda los dos bits, no el cerrojo."""
        counts = None
        if two_world_bits:
            # los ultimos 4 bytes son el conteo de "cerca"
            # del padre, capado a un byte por numero
            counts = data[-4:]
            data = data[:-4]
        org = super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            two_world_bits=two_world_bits, **kwargs)
        if counts is not None:
            org.own_near_counts = [
                [counts[0], counts[1]],
                [counts[2], counts[3]]]
        return org

    def to_bytes(self) -> bytes:
        """Lo aprendido, la duda y los dos bits de la epoca."""
        data = super().to_bytes()
        if self.two_world_bits:
            data += bytes(
                min(255, count)
                for pair in self.own_near_counts
                for count in pair)
        return data

    def near_shares(self) -> tuple:
        """Cuota decisiva del segundo hueco en mundo con peligro."""
        if not self.keep_kind:
            return (0.0, 0.0)
        shares = []
        for eat, hurt in self.own_near_counts:
            decisive = eat + hurt
            shares.append(
                (eat - hurt) / decisive if decisive > 0 else 0.0)
        return tuple(shares)

    def kind_shares(self) -> tuple:
        """El share que manda: el del mundo sentido en esta vida."""
        if self.two_world_bits and self.danger_sensed:
            return self.near_shares()
        return super().kind_shares()

    def act(self, sense: tuple) -> int:
        action = super().act(sense)
        if self.two_world_bits and self.danger_sensed \
                and self.kind_bit and self.keep_kind \
                and sense[2] == 0 and sense[0] != 0:
            # la 133 no lo contaba por silenciado; aqui el
            # bit de "cerca" si manda y cuenta como dosis
            self.kind_bit_applied += 1
        return action

    def kind_bit_bonus(self, action: int) -> float:
        if self.two_world_bits and self.danger_sensed:
            # manda el bit de "cerca": el bonus de la 129
            # con el share del mundo con peligro
            return KindBitMixin.kind_bit_bonus(self, action)
        return super().kind_bit_bonus(action)

    def live_one_step(self, sense: tuple, action: int,
                      ate: bool, hurt: bool,
                      approach: int = 0) -> None:
        if self.two_world_bits:
            self._latch(sense)
            if self.danger_sensed and self.kind_bit \
                    and self.keep_kind and self.learn \
                    and sense[2] == 0 and sense[0] != 0 \
                    and action == sense[0] and (ate or hurt):
                slot = 1 if sense[1] else 0
                eat, pain = self.own_near_counts[slot]
                # la contradiccion reinicia la epoca, como
                # en la 131, tambien en el conteo de "cerca"
                if self.epoch_kind_bit and (
                        (ate and pain > eat)
                        or (hurt and eat > pain)):
                    self.own_near_counts[slot] = \
                        [1, 0] if ate else [0, 1]
                    self.near_epoch_resets[slot] += 1
                else:
                    counts = self.own_near_counts[slot]
                    counts[0 if ate else 1] += 1
        # la 133 silencia el conteo de clase tras el cerrojo
        super().live_one_step(sense, action, ate, hurt,
                              approach)


class TwoWorldBitsIdentityStoreOrganism(
        TwoWorldBitsMixin,
        DangerSilencedBitIdentityStoreOrganism):
    """Bayas 133 con un bit por mundo sentido."""


class TwoWorldBitsFitnessStoreOrganism(
        TwoWorldBitsMixin,
        DangerSilencedBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase.

Medido en la ronda 134 (4560 pruebas, protocolo 86-97;
puerta 77 repetida): el bit de "cerca" cura el nivel 4
y cobra el 5. Base133 apagada reproduce la 133 cifra a
cifra (100 %, aptitud 170,27, valor200 23,78,
dolores200 0,050, nivel 4 98,58, nivel 5 94,08, bytes
2996/3012) y base107 la 107 (88,3 %, 13,72, -9,68,
96,60, 94,28, 3009/3012). El candidato entrena peor
que base133 (556,30 comidas y 12,00 dolores frente a
589,73 y 12,02, muertes 3,63 en ambos): el bit de
"cerca" mandando en las fases 4/5 del entrenamiento
cobra ahi. El cerrojo cierra en el latido 4005, el
conteo de clase viaja limpio ([219,83, 0, 0, 1,98],
heredero nace con share [+1, -1], signos 60/60) y el
de "cerca" viaja de un solo lado ([95,17, 0, 0, 0],
share [+1, 0], 95,17 decisivos en el hueco 0 y 0,00 en
el 1, sin reinicios): el riesgo declarado se cumple,
moverse hacia lo sentido con el hueco en 1 nunca es
decisivo en los niveles. En bayas sobrevive 100 %
(puerta 90 %), come 120,47 con 0,20 dolores y aptitud
170,07, sobre el fresh con la pieza (86,7 %, 102,57,
1,02, 143,87); pieza_apagada desde sus bytes cae a
71,7 % y -1,77. Herencia entera: valor200 23,75 frente
a 17,68, comidas200 24,02 frente a 19,68 y dolores200
0,133 frente a 1,000. Invertido cruza entero (100 %,
120,47, 0,03, 170,40). Bytes 2977/3016, los 4 contados
nuevos incluidos, y la 77 entera (0,934, azar 3,381,
bytes 924, edicion 100 %/0, vueltas 0,458/0,186). Sin
clase 56,7 % y -40,33; clase revuelta 0,0 % y -1,13.
Nivel 4 se cura entero: 113,82 comidas (puerta 100)
frente a 98,58 base133 y 96,60 base107, 0,97 dolores,
supervivencia 100 %, con 818,07 aplicaciones del bit
de "cerca" tras el cerrojo en el latido 6,40; aptitud
161,88. Pero nivel 5 cae: 37,85 comidas frente a
puerta 90 y 94,08 base133, supervivencia 98,3 %, con
825,70 aplicaciones tras el cerrojo en el latido 9,12;
aptitud 4+5 245,66 frente a 285,56 base133 y 285,29
base107. El bit de "cerca" aprendido donde el olor
dice verdad manda tambien donde miente, y ahi empuja
hacia lo sentido como el bit heredado de la 132
(32,08). Veredicto negativo bajo la puerta
pre-declarada: solo el nivel 5 no cruza; supervivencia,
herencia entera, nivel 4, bytes, invertido y la 77 si.
Dos mundos sentidos no bastan: los niveles 4 y 5 se
sienten igual por el peligro y se distinguen por si el
olor dice verdad. Siguiente pieza que pide: un cerrojo
que distinga el nivel donde el olor miente, sentido por
la propia vida (la sorpresa de direccion de la 83, o
contar el bit de "cerca" solo cuando moverse hacia lo
sentido acerca de verdad).
"""

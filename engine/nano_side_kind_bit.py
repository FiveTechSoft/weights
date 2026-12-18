"""Subir el mundo: componer clase x lado (ronda 138).

Una frase: ni la clase sola ni el lado solo dicen si
alimenta; hay que componer los dos.

La puerta entera cruzo en la 137 (bayas 100 %, aptitud
169,98, herencia entera, nivel 4 108,63, nivel 5 90,60,
invertido 100 %). La estrategia aprobada por Antonio el
2026-12-17 manda despues subir el mundo para obligar a
componer, con geometria no letal y la puerta entera como
no-regresion. El mundo nuevo, SideKindWorld: una sola baya
en anillo de 21, clase al azar en cada reaparicion a 4-8
pasos, lo sentido sin cambio (direccion, clase, peligro
0). La ley: pisar alimenta si la clase difiere del lado de
aproximacion (0 hacia el este, 1 hacia el oeste) y
envenena si coincide (1 hacia el este, 0 hacia el oeste).
Si es venenosa por el lado sentido, la salida es rodear el
anillo y aproximarse por el lado seguro. Humo antes de
declarar la puerta (round138/smoke.py, 60 semillas): con
dos bayas el oraculo que sabe la ley muere (0 %, 0,57
comidas, oscila en el antipodo, la geometria letal de la
133); con una baya vive entero (100 %, 94,68 comidas, 0
dolores; ley invertida 100 %, 95,33); el oraculo
solo-clase muere (0 %, 0,37). Componer es necesario.

La pieza, sobre la 137 sin tocar clases anteriores, sin
op nuevo y sin constantes nuevas, declarada antes de
medir en round138/PLAN.md: el bit de clase agrupaba
direcciones, una cuota por clase; aqui el conteo propio
por epocas se separa tambien por lado sentido, cuatro
celdas (lado x clase) con sus [comidas, dolores]
decisivos propios al moverse hacia lo sentido sin
peligro, reinicio de epoca por celda al contradecirse el
signo (131), y el bonus de siempre, 0,3*share, con la
share de la celda (lado, clase) sentida en vez de la
agrupada. Los conteos por lado viajan en 8 bytes contados
nuevos tras los de la 137, capados a 255. Solo manda y
cuenta sin peligro sentido y antes del cerrojo de
peligro; tras el cerrojo manda el bit de "cerca" con su
cerrojo de duda (134-137) sin cambio. Parametro
side_kind_bit: True candidato, False es la 137 tal cual
con bytes identicos. Sin clase inerte, congelado no
cuenta, fresh nace con las cuatro celdas a cero. Nadie
dice que clase envenena por que lado. Riesgos declarados
antes de medir: el heredero nace con celdas del mundo
viejo (clase 1 venenosa por ambos lados) y el lado oeste
debe reiniciar su epoca con un desenlace contradictorio
que el bonus equivocado puede impedir; separar por lado
parte la evidencia en bayas viejas; el almacen ya guarda
filas por lado x clase y puede componer solo. Enmienda
declarada antes de la demo: en humo de 5 semillas el
heredero sin rebaja oscila en el antipodo y muere con
0-2 comidas, sin desenlace que reinicie la celda oeste;
con celdas a cero compone pero paga en bayas viejas. El
bonus por celda se rebaja con el hambre, x(1-hambre),
la forma del descuento de dolor de la 89: saciado manda
la regla heredada, hambriento cede y prueba.

Medido en la ronda 138 (5160 pruebas, protocolo 86-97
mas mundo nuevo; puerta 77 repetida): componer se
aprende de cero pero el heredero no cruza. Base137
apagada reproduce la 137 cifra a cifra (bayas 100 %,
120,22 comidas, 0,12 dolores, aptitud 169,98,
valor200 23,67, dolores200 0,067, nivel 4 108,63,
nivel 5 90,60, bytes 3004/3016) y base107 la 107
(88,3 %, 51,22, 40,83, 13,72, -9,68, 96,60, 94,28,
3009/3012). El candidato entrena sin muertes (672,67
comidas y 16,30 dolores frente a 595,57, 12,15 y 3,63
muertes base137), celdas limpias del mundo viejo
([[1,-1],[1,-1]] en 60/60, viajan
[109,57, 0, 0, 1,68, 111,37, 0, 0, 1,93]). Bayas
100 %, 119,95 comidas, 0,18 dolores, aptitud 169,58;
herencia entera (valor200 23,20 frente a 8,23 del
fresh, comidas200 23,53 frente a 11,70, dolores200
0,167 frente a 1,733); invertido entero (100 %,
120,70, 0,23, 170,23); bytes 3020/3024; la 77 entera
(0,934, azar 3,381, bytes 924, edicion 100 %/0,
vueltas 0,458/0,186). Nivel 4 cruza (108,47) pero
nivel 5 cae a 89,53 frente a puerta 90 y 90,60
base137: la rebaja por hambre cobra donde la puerta
ya cruzaba por 0,60, y el fresh en bayas cae a 63,3 %
frente a 86,7 % de la 137. En el mundo clase x lado el
heredero candidato sobrevive 61,7 % (puerta 90 %),
come 52,15 (puerta 60) con 1,65 dolores (puerta 10),
signos de celda correctos al cerrar 37/60, reinicios
oeste [0,78, 0,62]; base137 muere entero (0 %, 0,48
comidas: el bit agrupado oscila), pieza_apagada
26,7 % con 42,42 comidas y 41,32 dolores (el almacen
solo no compone), sin_clase 28,3 %, clase_revuelta
28,3 % y 9,92 comidas, gradiente 26,7 %. El fresh con
la pieza compone: 95,0 %, 87,07 comidas, 2,13
dolores, signos 57/60, cerca del oraculo (100 %,
94,68, 0); con la ley invertida fresh 93,3 % y
heredero 58,3 %. Veredicto negativo bajo la puerta
pre-declarada: mundo nuevo y nivel 5 no cruzan; bayas,
herencia, nivel 4, bytes, invertido y la 77 si. La
composicion existe y se aprende de la propia vida; lo
que no cruza es heredarla al reves: las celdas del
padre, aun rebajadas por el hambre, atrapan al
heredero en el antipodo en 23 de 60 semillas antes del
desenlace que reiniciaria la celda. Siguiente pieza
que pide: que la celda heredada sin confirmar por vida
propia mande rebajada y la propia entera (el fresh no
pagaria la rebaja), o duda por ayuno sostenido que
calle la regla heredada hasta probar.
"""

from __future__ import annotations

import random

from engine.nano_kind_bit import KIND_BIT_WEIGHT
from engine.nano_reopening_doubt_latch import (
    ReopeningDoubtLatchFitnessStoreOrganism,
    ReopeningDoubtLatchIdentityStoreOrganism)
from engine.seed_organism import Organism


class SideKindWorld:
    """Una baya cuya clase alimenta o envenena segun el lado.

    Lo que cruza la membrana: (direccion de la baya, su
    clase, peligro = 0), como en bayas. La ley: pisarla
    alimenta si la clase difiere del lado de aproximacion
    (0 moviendose al este, 1 moviendose al oeste) y
    envenena si coincide. Con flip la ley se invierte; con
    shuffle_kind la clase sentida es azar en cada latido,
    aunque la ley sigue: control de atribucion.
    """

    def __init__(self, seed: int = 0, size: int = 21,
                 flip: bool = False,
                 shuffle_kind: bool = False):
        self.size = size
        self.flip = flip
        self.shuffle_kind = shuffle_kind
        self._rng = random.Random(seed + 138000)
        self.pos = size // 2
        self.kind = self._rng.randrange(2)
        self.spot = self._place()

    def _place(self) -> int:
        side = self._rng.choice((-1, 1))
        return (self.pos
                + side * self._rng.randint(4, 8)) % self.size

    def sense(self) -> tuple:
        east = (self.spot - self.pos) % self.size
        direction = 0 if east == 0 else \
            (1 if east <= self.size // 2 else -1)
        kind = self._rng.randrange(2) \
            if self.shuffle_kind else self.kind
        return (direction, kind, 0)

    def step(self, organism: Organism) -> None:
        sense = self.sense()
        action = organism.act(sense)
        dist_before = min((self.spot - self.pos) % self.size,
                          (self.pos - self.spot) % self.size)
        self.pos = (self.pos + action) % self.size
        dist_after = min((self.spot - self.pos) % self.size,
                         (self.pos - self.spot) % self.size)
        approach = (dist_after < dist_before) - \
            (dist_after > dist_before)
        ate = hurt = False
        if self.pos == self.spot:
            side_bit = 1 if action > 0 else 0
            poison = (self.kind == side_bit) != self.flip
            ate, hurt = not poison, poison
            self.kind = self._rng.randrange(2)
            self.spot = self._place()
        organism.live_one_step(sense, action, ate, hurt,
                               approach)


class SideKindBitMixin:
    """El bit de clase contado por lado x clase."""

    def __init__(self, *args, side_kind_bit: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.side_kind_bit = side_kind_bit
        # celdas [lado][clase] = [comidas, dolores] propios;
        # lado 0 es direccion -1, lado 1 es direccion +1
        self.own_side_counts = [
            [[0, 0], [0, 0]], [[0, 0], [0, 0]]]
        self.side_epoch_resets = [[0, 0], [0, 0]]
        self.side_bit_applied = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   side_kind_bit: bool = True, **kwargs):
        """Un recien nacido que hereda tambien las celdas."""
        counts = None
        if side_kind_bit:
            counts = data[-8:]
            data = data[:-8]
        org = super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            side_kind_bit=side_kind_bit, **kwargs)
        if counts is not None:
            org.own_side_counts = [
                [[counts[0], counts[1]],
                 [counts[2], counts[3]]],
                [[counts[4], counts[5]],
                 [counts[6], counts[7]]]]
        return org

    def to_bytes(self) -> bytes:
        """Lo de la 137 y las cuatro celdas en 8 bytes."""
        data = super().to_bytes()
        if self.side_kind_bit:
            data += bytes(
                min(255, count)
                for side in self.own_side_counts
                for pair in side
                for count in pair)
        return data

    def side_kind_shares(self) -> tuple:
        """Cuota decisiva por celda (lado x clase)."""
        if not self.keep_kind:
            return ((0.0, 0.0), (0.0, 0.0))
        shares = []
        for side in self.own_side_counts:
            row = []
            for eat, hurt in side:
                decisive = eat + hurt
                row.append(
                    (eat - hurt) / decisive
                    if decisive > 0 else 0.0)
            shares.append(tuple(row))
        return tuple(shares)

    def _side_active(self) -> bool:
        return bool(self.side_kind_bit and self.kind_bit
                    and self.keep_kind
                    and not self.danger_sensed)

    def kind_bit_bonus(self, action: int) -> float:
        if not self._side_active():
            return super().kind_bit_bonus(action)
        if not self.store.history:
            return 0.0
        sense = self.store.history[-1]
        if sense >= 6:
            return super().kind_bit_bonus(action)
        direction = sense // 2 - 1
        if direction == 0 or action == 0:
            return 0.0
        share = self.side_kind_shares()[
            1 if direction > 0 else 0][sense % 2]
        # enmienda declarada antes de la demo: el hambre
        # rebaja la regla heredada, x(1-hambre) como el
        # descuento de dolor de la 89; sin ella el heredero
        # oscila en el antipodo sin desenlace que reinicie
        # la epoca de la celda equivocada
        bonus = KIND_BIT_WEIGHT * share * (1.0 - self.hunger)
        if action == direction:
            return bonus
        return -bonus

    def act(self, sense: tuple) -> int:
        if self._side_active() and sense[2] == 0 \
                and sense[0] != 0:
            self.side_bit_applied += 1
        return super().act(sense)

    def live_one_step(self, sense: tuple, action: int,
                      ate: bool, hurt: bool,
                      approach: int = 0) -> None:
        if self._side_active() and self.learn \
                and sense[2] == 0 and sense[0] != 0 \
                and action == sense[0] and (ate or hurt):
            side = 1 if sense[0] > 0 else 0
            kind = 1 if sense[1] else 0
            eat, pain = self.own_side_counts[side][kind]
            # la contradiccion reinicia la epoca de la
            # celda, como la 131 por clase
            if (ate and pain > eat) \
                    or (hurt and eat > pain):
                self.own_side_counts[side][kind] = \
                    [1, 0] if ate else [0, 1]
                self.side_epoch_resets[side][kind] += 1
            else:
                counts = self.own_side_counts[side][kind]
                counts[0 if ate else 1] += 1
        super().live_one_step(sense, action, ate, hurt,
                              approach)


class SideKindBitIdentityStoreOrganism(
        SideKindBitMixin,
        ReopeningDoubtLatchIdentityStoreOrganism):
    """Bayas 137 con el bit compuesto por lado x clase."""


class SideKindBitFitnessStoreOrganism(
        SideKindBitMixin,
        ReopeningDoubtLatchFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

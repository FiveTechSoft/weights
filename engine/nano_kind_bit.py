"""El bit de la clase, escrito como regla (ronda 129).

Una frase: el significado de la clase es el mismo a
izquierda y a derecha, asi que se anota una sola vez
agrupando las dos direcciones, en vez de diluirlo en filas.

Filtrar el gradiente quedo agotado en sus tres formas
(126 ancho toda la vida 70,0 %, 127 seguro inerte 88,3 %,
128 ancho solo heredero 70,0 %, frente a 88,3 % base107).
Otro frente, el que la diseccion lateral del almacen de
la 107 (2026-12-16, fuera del repo) dejo medido: el bit
de la clase es legible en 120/120 almacenes entrenados y
escribible a mano (hacia la clase buena doler es
exactamente 0,0; 18 filas escritas, 258 bytes, llevaban a
un fresco de 68,3 % a 85,0 % aprendiendo y a 100 %
congelado). En el organismo vivo ese bit vive diluido:
las filas parten la evidencia por direccion (-1/+1) y por
contexto reciente.

La pieza, sobre el organismo de la 107 sin tocar clases
anteriores, sin op nuevo y sin constantes nuevas (0,3 es
la escala de alivio de la huella 65 y del empuje 87/90):
para cada clase k en {0, 1} se lee del propio almacen,
agrupando las dos direcciones, lo contado al moverse
hacia lo sentido de esa clase (filas sentido+accion
hacia, sentidos sin peligro direccion -1/+1 por clase), y
se anota la cuota decisiva share_k = (comidas - dolores)
/ (comidas + dolores) contados en esas dos filas, en
[-1, 1], 0 si aun no hay desenlace decisivo contado.
Enmienda declarada antes de medir la demo: leer share de
la distribucion predict lavaba el signo (clase venenosa
+0,039 tras entrenar, la mezcla suma filas donde comer
supera a doler); la diseccion leia las filas directamente
y asi se lee aqui. Al elegir, si lo sentido no
lleva peligro y la direccion no es 0, moverse hacia lo
sentido suma 0,3 * share de su clase y alejarse resta lo
mismo; quedarse no suma. Nadie dice que clase envenena:
share sale del almacen aprendido viviendo, se recalcula
al elegir (cache por latido, estado vivo no serializado)
y el heredero lo reconstruye de los bytes heredados, sin
bytes nuevos. Sin clase (keep_kind False) la pieza es
inerte, porque la clase no cruza. Actua toda la vida,
entrenamiento y evaluacion; aplicaciones contadas como
dosis. Parametro kind_bit: True candidato, False es la
107 tal cual.

Medido en la ronda 129 (4020 pruebas, protocolo 86-97;
puerta 77 repetida): el bit escrito cruza supervivencia,
nivel 4 e invertido por primera vez en esta linea, y la
herencia cae contra un fresh que con la pieza aprende el
bit limpio. Base107 apagada reproduce la 107 cifra a
cifra (88,3 %, aptitud 13,72, valor200 -9,68, nivel 4
96,60, bytes 3005/3008). El candidato (962,08
aplicaciones en bayas) sobrevive 93,3 % (puerta 90 %),
come 51,88 con 29,63 dolores y aptitud 39,28 sobre el
gradiente solo (-4,77); pieza_apagada desde sus bytes
88,3 % y 10,78: la regla es causa de la vida comprada.
Nivel 4 cruza entero: 112,58 comidas (puerta 100),
1,67 dolores, supervivencia 100 %. Invertido cruza
entero: 96,7 %, aptitud 112,42. Bytes 3004/3008 y la 77
entera (0,934, azar 3,381, bytes 924, edicion 100 %/0,
vueltas 0,458/0,186). Sin clase 56,7 % y -40,33, clase
revuelta 63,3 % y -36,65: la identidad sigue siendo la
causa. Pero la herencia no pasa: valor200 -5,27 frente
a 17,68 del fresh con la pieza, comidas200 14,73 frente
a 19,68 y dolores200 10,00 frente a 1,00. El fresh en
bayas come 102,57 con 1,02 dolores y aptitud 143,87
(survive 86,7 %): sin entrenamiento mixto, el bit se
aprende limpio en el propio mundo. En el almacen
entrenado share0 es 1,0 siempre pero share1 media solo
-0,12 y signos correctos en 45/60: el segundo hueco es
clase en bayas y "cerca" en los niveles 2-5, y ese alias
contamina la fila agrupada de la clase venenosa. El
cobro se ve tambien en nivel 5: candidato 37,92 comidas
frente a 94,28 base107 (supervivencia 98,3 %, aptitud
4+5 244,07 frente a 285,29), donde la regla lee "cerca"
como si fuera clase. Veredicto negativo bajo la puerta
pre-declarada: herencia no cruza; supervivencia, nivel
4, bytes, invertido y la 77 si. Escribir el bit compra
la vida que dieciocho rondas de ajuste no compraron, y
lo que cobra es el alias del segundo hueco entre mundos.
Siguiente pieza que pide: que el bit se cuente solo con
desenlaces propios desde el nacimiento (olvidar el bit
heredado contaminado), o separar el significado del
segundo hueco por mundo sentido.
"""

from __future__ import annotations

from engine.nano_relation_organism import (
    RelationFitnessStoreOrganism,
    RelationIdentityStoreOrganism)

# la escala de alivio de la huella 65 y del empuje 87/90
KIND_BIT_WEIGHT = 0.3


class KindBitMixin:
    """Una sola regla por clase, agrupando direcciones."""

    def __init__(self, *args, kind_bit: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.kind_bit = kind_bit
        self.kind_bit_applied = 0
        self._kind_share_cache = None

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   kind_bit: bool = True, **kwargs):
        """Un recien nacido que reconstruye el bit de los bytes."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            kind_bit=kind_bit, **kwargs)

    def kind_shares(self) -> tuple:
        """Cuota decisiva por clase, agrupando direcciones.

        Para cada clase, lo contado al moverse hacia lo
        sentido de esa clase a izquierda y a derecha:
        (comidas - dolores) / (comidas + dolores) en las
        dos filas (sentido, accion hacia) agrupadas.
        """
        if not self.keep_kind:
            return (0.0, 0.0)
        key = (self.steps, tuple(self.store.history[-3:]))
        if self._kind_share_cache is not None and \
                self._kind_share_cache[0] == key:
            return self._kind_share_cache[1]
        shares = []
        for kind in (0, 1):
            eat = hurt = 0.0
            for direction in (-1, 1):
                sense = (direction + 1) * 2 + kind
                action_symbol = self.action_base + direction + 1
                row = self.store.counts[2].get(
                    (sense, action_symbol))
                if row:
                    eat += row[self.outcome_base]
                    hurt += row[self.outcome_base + 1]
            decisive = eat + hurt
            shares.append(
                (eat - hurt) / decisive if decisive > 0 else 0.0)
        shares = tuple(shares)
        self._kind_share_cache = (key, shares)
        return shares

    def kind_bit_bonus(self, action: int) -> float:
        """Lo que la regla de la clase suma a esta accion."""
        if not self.kind_bit or not self.keep_kind:
            return 0.0
        if not self.store.history:
            return 0.0
        sense = self.store.history[-1]
        if sense >= 6:
            return 0.0
        direction = sense // 2 - 1
        if direction == 0 or action == 0:
            return 0.0
        share = self.kind_shares()[sense % 2]
        if action == direction:
            return KIND_BIT_WEIGHT * share
        return -KIND_BIT_WEIGHT * share

    def act(self, sense: tuple) -> int:
        if self.kind_bit and self.keep_kind and sense[2] == 0 \
                and sense[0] != 0:
            self.kind_bit_applied += 1
        return super().act(sense)

    def _action_value(self, action: int) -> float:
        return super()._action_value(action) \
            + self.kind_bit_bonus(action)


class KindBitIdentityStoreOrganism(
        KindBitMixin, RelationIdentityStoreOrganism):
    """Bayas 107 con el bit de la clase como regla."""


class KindBitFitnessStoreOrganism(
        KindBitMixin, RelationFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

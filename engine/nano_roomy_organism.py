"""Gastar el sitio que sobra en mas filas guardadas.

Una frase: la puerta de bytes es 4096 y el organismo de la
107 gastaba 3005; el sitio que sobra guarda filas por el
mismo valor contra la mezcla.

La 107 dejo el organismo de bayas con el almacen de la 106
en supervivencia 88,3 % (puerta 90 %), herencia valor200
-9,68 frente a -5,62 del fresh, nivel 4 en 96,60 comidas
(puerta 100) y bytes 3005 media y 3008 maximo (puerta
4096): el presupuesto 150 x alfabeto heredado de la 101
(3000 con alfabeto de latidos 20) deja unos 1090 bytes sin
gastar bajo la puerta. Una de las piezas que dejo la 107
fue gastar ese sitio en mas filas guardadas.

La pieza compone sin tocar clases anteriores y sin op
nuevo: organismo de la 107 entero (clase, rebaja del
dolor, espera, mirada imaginada, sorpresa de direccion,
byte de duda, almacen de la 106 con hueco y relacion) y
solo cambia el presupuesto de bytes del almacen, de
150 x alfabeto a la puerta menos la envoltura del
organismo (4096 - 8 = 4088). La seleccion de filas sigue
siendo la de la 102, valor contra la mezcla sin la fila,
voraz por valor/byte: cambia cuanto sitio hay, no como se
gasta. El presupuesto es del organismo, no del almacen en
general: la clase de la 106 conserva su defecto
150 x alfabeto y la puerta de la 77 en alfabeto 10 no se
mueve. Parametro store_budget: 4088 candidato, 3000 es la
107 tal cual desde el mismo entrenamiento, porque el
presupuesto solo actua al guardar. El heredero nace con el
mismo presupuesto declarado, para que al volver a guardar
no pierda las filas heredadas. Sin constantes nuevas fuera
de la puerta ya declarada.

Medido en la ronda 108 (3600 pruebas, protocolo de la
86-97 sin ablandar el mundo; puerta de la 77 repetida con
el almacen de la 106 en su presupuesto de siempre): mas
sitio no compra vida en bayas. El candidato gasta solo
3354 bytes media y 3447 maximo de los 4088 de presupuesto
(base107 reproducida desde el mismo almacen con 3000:
3005 media y 3008 maximo, supervivencia 88,3 %, aptitud
13,72, valor200 -9,68, nivel 4 96,60, cifra a cifra la
107): las filas elegibles se agotan antes que el sitio, y
las que entran de mas son las de menor valor contra la
mezcla. En bayas el candidato sobrevive 85,0 % (puerta
90 %), come 49,13 con 38,98 dolores y aptitud 13,67 sobre
el gradiente solo (-4,77); sin clase cae a 56,7 % y
-40,33 y clase revuelta a 63,3 % y -32,03: la identidad
sigue siendo la causa. El invertido ya no cruza entero
(85,0 %, aptitud 2,97; base107 91,7 %). La herencia no
pasa (valor200 -9,82 frente a -5,62 del fresh, dolores200
10,62 frente a 7,82; comidas200 11,42 frente a 10,02 si
pasa) y nivel 4 queda en 96,75 comidas (puerta 100;
nivel 5: 94,65, dolores 1,55/1,10, supervivencia 100 %
en ambos; niveles 4+5 aptitud 286,10 frente a 285,29 de
base107: en los niveles el sitio de mas si ayuda un
poco). No pierde la puerta de la 77 (estructurada 0,934,
azar 3,381, bytes 924, edicion 100 %/0, vueltas
0,458/0,186). Veredicto negativo bajo la puerta
pre-declarada: el dolor temprano del heredero no viene de
que falten filas guardadas, y las filas de menor valor
cobran en bayas lo que ayudan en niveles. Siguiente pieza
que pide: heredar solo las reglas, o nacer sin la rebaja
del dolor hasta que el mundo lo confirme, como dejo la 97.
"""

from __future__ import annotations

from engine.nano_relation import RelationMixtureBudgetedNanoStore
from engine.nano_relation_organism import (
    RelationFitnessStoreOrganism,
    RelationIdentityStoreOrganism)
from engine.nano_trust import MAGIC

# la puerta de bytes de las bayas menos la envoltura
# del organismo (cabecera TRST y byte de duda)
BYTE_GATE = 4096
WRAPPER_BYTES = 8
ROOMY_BUDGET = BYTE_GATE - WRAPPER_BYTES


class RoomyStoreMixin:
    """El organismo de la 107 con el sitio entero para guardar."""

    def __init__(self, *args, store_budget: int = ROOMY_BUDGET,
                 **kwargs):
        if store_budget <= 0 or store_budget > ROOMY_BUDGET:
            raise ValueError(
                f"presupuesto fuera de la puerta: {store_budget!r}")
        if kwargs.get("store_kind", "relation") != "relation":
            raise ValueError(
                "la pieza gasta sitio en el almacen de la 106")
        store = kwargs.get("store")
        super().__init__(*args, **kwargs)
        self.store_budget = store_budget
        if store is None:
            self.store = RelationMixtureBudgetedNanoStore(
                alphabet=self.alphabet, byte_budget=store_budget)
        else:
            self.store.byte_budget = store_budget

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   store_budget: int = ROOMY_BUDGET, **kwargs):
        """Un recien nacido que hereda almacen, duda y sitio."""
        if store_budget <= 0 or store_budget > ROOMY_BUDGET:
            raise ValueError(
                f"presupuesto fuera de la puerta: {store_budget!r}")
        assert data[:4] == MAGIC, "no es un organismo con confianza"
        assert len(data) > 8, "faltan los bytes de la herencia"
        store = RelationMixtureBudgetedNanoStore.from_bytes(
            data[7:-1], byte_budget=store_budget)
        org = cls(seed=seed, epsilon=epsilon, learn=learn,
                  store=store, store_budget=store_budget, **kwargs)
        org.surprise = data[-1] / 255.0
        return org


class RoomyIdentityStoreOrganism(
        RoomyStoreMixin, RelationIdentityStoreOrganism):
    """Bayas 107 gastando el sitio que sobra bajo 4096."""

    keep_kind = True


class RoomyFitnessStoreOrganism(
        RoomyStoreMixin, RelationFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

    keep_kind = False

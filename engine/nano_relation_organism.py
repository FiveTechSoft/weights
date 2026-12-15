"""El organismo de bayas con el almacen de la relacion.

Una frase: la mejor vida medida (91) con el mejor almacen
medido (106), sin podar simbolos para caber.

La 91 dejo la mejor marca en bayas (supervivencia 81,7 %,
aptitud 13,95) con el almacen denso de la 77 y 5421 bytes;
las podas 94-96 compraron sitio (3848 bytes) a costa de
vida (71,7 %). Desde entonces el almacen aprendio a
guardar disperso (99), a gastar el sitio segun el valor de
cada fila contra la mezcla (102), a mirar con hueco
perdiendo voto al ser desmentido (103/104) y a compartir
estadistica con una relacion aprendida con todas las
visitas (106), pero el organismo de bayas seguia con el
almacen de la 77.

La pieza compone sin tocar clases anteriores: organismo de
la 91 entero (clase, rebaja del dolor, espera, mirada
imaginada, sorpresa de direccion, byte de duda) y almacen
de la 106 entero en vez del de la 77. La forma de latido
es la de la 91 (sentido 12, acciones 3, resultados 5,
alfabeto 20): podar simbolos ya no es la forma de caber,
porque el presupuesto 150 x alfabeto (3000 bytes con
alfabeto 20, mas 8 de envoltura) gasta el sitio por valor
y queda bajo la puerta de 4096 sin moverla. La relacion
mira los 3 simbolos recientes del latido y las filas con
hueco las distancias 2 y 3, con el umbral y la confianza
que decae de siempre.

Parametro store_kind para atribuciones: "relation"
candidato (106), "skip" sin relacion (104), "mixture" sin
hueco ni relacion (102), "base" almacen de la 77 (el
organismo 91 tal cual). Los bytes de una forma no se leen
con otra: store_kind debe coincidir al heredar y un
almacen de otro alfabeto se rechaza en voz alta.

Medido en la ronda 107 (5340 pruebas, protocolo de la
86-97 sin ablandar el mundo; puerta de la 77 repetida con
el almacen candidato): el almacen nuevo compra vida y
sitio, pero no la puerta entera. En bayas el candidato
sobrevive 88,3 % (puerta 90 %; base91 reproducida 81,7 %,
base96 71,7 %), come 51,22 con 40,83 dolores y aptitud
13,72 sobre el gradiente solo (-4,77), con 3005 bytes
media y 3008 maximo (puerta 4096; base91 5421). La
relacion nunca pasa el umbral en el latido (anotada
(0, 0, 1) gamma 0 en las 60 semillas, precision media
0,591: el eco de fase, no una ley que anuncie), asi que
candidato y sin_relacion son casi la misma vida (88,3 %,
aptitud 13,83); lo que compra es el hueco y el
presupuesto: sin_hueco sobrevive 85,0 % con aptitud 14,67
y base91 81,7 %. Sin clase cae a 56,7 % y aptitud -40,33,
clase revuelta 70,0 % y -29,47: la identidad sigue siendo
la causa. El invertido cruza entero (91,7 %, aptitud
2,68). Pero la herencia completa no pasa (valor200 -9,68
frente a -5,62 del fresh, dolores200 10,63 frente a 7,82;
comidas200 11,58 frente a 10,02 si pasa) y nivel 4 queda
en 96,60 comidas (puerta 100; nivel 5: 94,28, dolores
1,67/1,13, supervivencia 100 % en ambos; niveles 4+5
aptitud 285,29). No pierde la puerta de la 77
(estructurada 0,934, azar 3,381, bytes 924, edicion
100 %/0, vueltas 0,458/0,186). Veredicto negativo bajo la
puerta pre-declarada, el mas cerca en bayas: guardar por
valor con hueco compra casi toda la vida y todo el sitio,
pero el heredero se sigue doliendo pronto y el nivel 4 no
llega. Siguiente pieza que pide: atacar el dolor temprano
del heredero (heredar solo las reglas, o nacer sin la
rebaja del dolor hasta que el mundo lo confirme, como
dejo la 97), o gastar el sitio que sobra bajo la puerta
de bytes en mas filas guardadas.
"""

from __future__ import annotations

from engine.nano_lookahead import (LookaheadFitnessStoreOrganism,
                                   LookaheadIdentityStoreOrganism)
from engine.nano_mixture_budget import MixtureBudgetedNanoStore
from engine.nano_pruned import PrunedRelearnNanoStore
from engine.nano_relation import RelationMixtureBudgetedNanoStore
from engine.nano_skip_decay import (
    DecayingSkipMixtureBudgetedNanoStore)
from engine.nano_trust import MAGIC

STORE_KINDS = {
    "relation": RelationMixtureBudgetedNanoStore,
    "skip": DecayingSkipMixtureBudgetedNanoStore,
    "mixture": MixtureBudgetedNanoStore,
    "base": PrunedRelearnNanoStore,
}


class RelationStoreMixin:
    """El organismo de la 91 con el almacen que se declare."""

    def __init__(self, *args, store_kind: str = "relation",
                 **kwargs):
        if store_kind not in STORE_KINDS:
            raise ValueError(
                f"almacen desconocido: {store_kind!r}")
        store = kwargs.get("store")
        super().__init__(*args, **kwargs)
        self.store_kind = store_kind
        if store is not None:
            if store.alphabet != self.alphabet:
                # los bytes de una forma no se leen con otra
                raise ValueError(
                    f"almacen de alfabeto {store.alphabet} "
                    f"para organismo de alfabeto "
                    f"{self.alphabet}")
            self.store = store
        elif store_kind != "base":
            self.store = STORE_KINDS[store_kind](
                alphabet=self.alphabet)

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   store_kind: str = "relation", **kwargs):
        """Un recien nacido que hereda almacen y duda."""
        if store_kind not in STORE_KINDS:
            raise ValueError(
                f"almacen desconocido: {store_kind!r}")
        assert data[:4] == MAGIC, "no es un organismo con confianza"
        assert len(data) > 8, "faltan los bytes de la herencia"
        store = STORE_KINDS[store_kind].from_bytes(data[7:-1])
        org = cls(seed=seed, epsilon=epsilon, learn=learn,
                  store=store, store_kind=store_kind, **kwargs)
        org.surprise = data[-1] / 255.0
        return org


class RelationIdentityStoreOrganism(
        RelationStoreMixin, LookaheadIdentityStoreOrganism):
    """Bayas 91 con el almacen de la 106 entero."""

    keep_kind = True


class RelationFitnessStoreOrganism(
        RelationStoreMixin, LookaheadFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

    keep_kind = False

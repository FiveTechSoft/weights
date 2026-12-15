"""El heredero nace solo con las reglas (ronda 109).

Una frase: el padre guarda entero como en la 107, pero el
recien nacido conserva solo lo que el padre pudo decir
como regla.

La 107 dejo el organismo de bayas con el almacen de la 106
en supervivencia 88,3 % (puerta 90 %) y herencia valor200
-9,68 frente a -5,62 del fresh: el heredero come algo mas
que el recien nacido sin herencia y se duele mucho mas
pronto. La 97 midio que atenuar cuanto manda lo heredado
no mueve ese dolor temprano, y la 108 que gastar el sitio
que sobra en mas filas guardadas lo cobra. Quedaban dos
piezas de la 97; esta ronda elige heredar solo las reglas.

La pieza, sin tocar clases anteriores y sin op nuevo:
entrenar y guardar es la 107 tal cual, byte a byte. Al
reconstruir desde los mismos bytes, el heredero conserva
unicamente la capa de reglas contiguas aprendidas
(contexto -> simbolo, con su confianza medida y las
manuales si las hubiera) y el byte de duda, y suelta todo
lo demas heredado: filas de conteos y visitas, filas con
hueco y su confianza, relacion anotada y su contador, y
la confianza por longitud vuelve a 1 como al nacer de
cero. La historia nace vacia como en la 107 y aprender
sigue entero: las filas se vuelven a contar desde la
experiencia propia y las reglas heredadas decaen y se
restauran con la disciplina de siempre. Parametro
inherit: "rules" candidato, "full" es la 107 tal cual
desde los mismos bytes, la pieza apagada en el mismo
almacen. Sin constantes nuevas.

Medido en la ronda 109 (3600 pruebas, protocolo de la
86-97 sin ablandar el mundo; puerta de la 77 repetida):
las reglas solas no bastan para vivir, aunque el nivel 4
cruza por fin. Base107 desde los mismos bytes reproduce
la 107 cifra a cifra (supervivencia 88,3 %, aptitud
13,72, valor200 -9,68, nivel 4 96,60, bytes 3005/3008).
El candidato hereda 114,5 reglas de media (104-123) y al
volver a guardar ocupa 685 bytes de media, pero en bayas
sobrevive 70,0 % (puerta 90 %), come 34,35 con 27,15
dolores y aptitud 15,05 sobre el gradiente solo (-4,77):
vale mas que base107 y vive menos, porque sin las
distribuciones heredadas arriesga con menos mapa. La
herencia temprana mejora algo y no cruza (valor200 -8,65
frente a -5,62 del fresh y -9,68 de base107; dolores200
10,30 frente a 7,82 y 10,63; comidas200 11,95 frente a
10,02 si pasa). Sin clase 80,0 % y -2,35, clase revuelta
68,3 % y -14,77: la identidad sigue siendo la causa. El
invertido deja de cruzar (63,3 %, aptitud 11,68; base107
91,7 %). Nivel 4 cruza entero por primera vez en esta
linea (106,03 comidas, puerta 100; nivel 5 95,85,
dolores 6,82/7,27, supervivencia 100 % en ambos; niveles
4+5 aptitud 273,72 frente a 285,29 de base107: come como
el fresh y se duele como el fresh). Bytes entrenados
3005/3008 y la 77 entera (estructurada 0,934, azar
3,381, bytes 924, edicion 100 %/0, vueltas 0,458/0,186).
Veredicto negativo bajo la puerta pre-declarada:
supervivencia, herencia e invertido no cruzan; nivel 4,
bytes y la 77 si. El dolor temprano no viene de heredar
las distribuciones: sin ellas el heredero se duele casi
igual pronto y muere mas. Siguiente pieza que pide la
que queda de la 97: nacer sin la rebaja del dolor hasta
que el mundo lo confirme.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from engine.nano_relation_organism import (
    RelationFitnessStoreOrganism,
    RelationIdentityStoreOrganism)


def _drop_everything_but_rules(store):
    """Suelta lo heredado salvo reglas, manuales y confianza."""
    alphabet = store.alphabet
    store.counts = [defaultdict(lambda: [0] * alphabet)
                    for _ in range(store.max_context + 1)]
    if hasattr(store, "visits"):
        store.visits = [defaultdict(int)
                        for _ in range(store.max_context + 1)]
    if hasattr(store, "skip_counts"):
        store.skip_counts = {
            lag: defaultdict(lambda: [0] * alphabet)
            for lag in store.skip_counts}
    if hasattr(store, "skip_visits"):
        store.skip_visits = {lag: defaultdict(int)
                             for lag in store.skip_visits}
    if hasattr(store, "skip_confidence"):
        store.skip_confidence = {}
    if hasattr(store, "_skip_streaks"):
        store._skip_streaks = {}
    if hasattr(store, "relation_counts"):
        store.relation_counts = Counter()
    if hasattr(store, "relation_found"):
        store.relation_found = None
        store.relation_confidence = None
    if hasattr(store, "length_trust"):
        store.length_trust = [1.0] * (store.max_context + 1)
    if hasattr(store, "_kept_cache"):
        store._kept_cache = None
    store.history = []
    return store


class RulesHeirMixin:
    """Organismo 107 cuyo heredero nace solo con las reglas."""

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   inherit: str = "rules", **kwargs):
        """Un recien nacido que hereda solo reglas y duda."""
        if inherit not in ("rules", "full"):
            raise ValueError(f"herencia desconocida: {inherit!r}")
        org = super().from_bytes(data, seed=seed, epsilon=epsilon,
                                 learn=learn, **kwargs)
        org.inherit = inherit
        if inherit == "rules":
            _drop_everything_but_rules(org.store)
        return org


class RulesHeirIdentityStoreOrganism(
        RulesHeirMixin, RelationIdentityStoreOrganism):
    """Bayas 107 heredando solo las reglas."""

    keep_kind = True


class RulesHeirFitnessStoreOrganism(
        RulesHeirMixin, RelationFitnessStoreOrganism):
    """La misma herencia sin clase: atribucion sin_clase."""

    keep_kind = False

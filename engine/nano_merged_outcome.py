"""\"Nada\" y alejarse son el mismo simbolo (ronda 96).

Una frase: quedarse quieto deja de anunciar nada gratis;
anuncia lo mismo que alejarse, "no me acerque".

La 95 fundio la clase en direccion cero y compro sitio sin
llegar a la puerta (bytes entrenados 4293 frente a 4483 de
base94, puerta 4096; bayas supervivencia 76,7 %; herencia
valor200 -9,50 frente a -4,97 del fresh). Dejo dos vias:
atacar la herencia o fundir el resultado "nada" con
alejarse, la otra poda que dejo la 94. La cadena elige
fundir: es la pieza mas simple, sigue la linea de podas
94-95 que compra sitio sin tocar la clase donde decide, y
de paso toca la cautela que la 86 midio (quedarse anuncia
nada = 0 y alejarse anuncia alejarse = -0,1, asi que el
valor de un paso prefiere esperar y el hambre mata).

La pieza, sobre el organismo de la 95 sin tocar clases
65-95, conserva entero lo de la 95 (clase fundida en
direccion cero, poda con peligro, sorpresa de direccion,
gradiente segun duda, rebaja del dolor, espera que cuesta,
mirada imaginada con descuento 0,9, almacen de la 77, byte
de duda) y cambia una sola cosa: el resultado. De los 5
resultados del latido (comio, dolio, se acerco, se alejo,
nada) se funden los dos ultimos en un solo simbolo con el
valor de alejarse (-0,1, escala ya usada, sin constantes
nuevas), en el valor de un paso y en lo imaginado. La
sorpresa de direccion lee el simbolo fundido como
alejarse, que es su hueco: declarado. Resultados 4,
sentido 7 y acciones 3 como la 95: alfabeto 14 en vez de
15; cada fila guardada ocupa 1 byte menos y los contextos
tras "nada"/alejarse se funden de 2 a 1. Sin clase,
sentido 5 y alfabeto 12.

Parametro merge_outcome para atribuciones: False es la 95
tal cual. La serializacion es la de la 86-95 y el alfabeto
viaja en los bytes; los bytes de una forma no se leen con
otra: merge_outcome debe coincidir al heredar y un almacen
de otro alfabeto se rechaza en voz alta.

Medido en la ronda 96 (4380 pruebas, protocolo de la
86-95 sin ablandar el mundo; protocolo de la 77 repetido):
fundir compra por fin el sitio entero, pero no la vida.
Bytes entrenados 3848 frente a 4293 de base95 reproducida
de la 95: primera vez bajo la puerta de 4096, y el maximo
por semilla tambien (4046); solo_resultado 4939, sin_clase
2499. En bayas sobrevive 71,7 % (puerta 90 %; base95
76,7 %), come 49,00 con 40,27 dolores y aptitud 4,30,
sobre el gradiente solo (-4,77), sin_clase (-38,22, 65,90
dolores) y clase_revuelta (-33,07), bajo base95 (8,20) y
solo_resultado (78,3 %, aptitud 4,23): quedarse ya no
anuncia gratis y come mas que base95, pero duele mas y
sobrevive menos. Herencia completa no pasa (valor200
-8,90 frente a -5,60 del fresh, que gana en aptitud entera
con 14,07; dolores200 10,35 frente a 8,88), aunque mejora
la de base95 (-9,50). El invertido cruza entero y con
margen en supervivencia (98,3 %, aptitud -4,13 sobre el
gradiente -4,77), comiendo 101,13 con 77,22 dolores.
Nivel 4 en 97,77 comidas y 0,75 dolores (puerta 100;
base95 96,75 y 0,88), nivel 5 en 96,48 y 0,90,
supervivencia 100 % en ambos; niveles 4+5 aptitud 290,95
frente a 288,30 de base95. No pierde la puerta de la 77
(estructurada 1,024, azar 3,381, bytes 1408, edicion
100 %, vueltas 0,442/0,181). Veredicto negativo bajo la
puerta pre-declarada: la poda de resultados cierra la
clausula de bytes sin perder la clase, pero la vida en
bayas, la herencia y el nivel 4 siguen sin cruzar.
Siguiente pieza que pide: atacar la herencia que sigue
sin pasar, ya sin la excusa del sitio.
"""

from __future__ import annotations

from engine.nano_merged_kind import (
    MergedKindFitnessStoreOrganism,
    MergedKindIdentityStoreOrganism)
from engine.nano_organism import OUTCOME_VALUE
from engine.nano_pruned import PrunedRelearnNanoStore

# comio, dolio, se acerco, no me acerque (alejarse/nada)
MERGED_OUTCOME_VALUE = OUTCOME_VALUE[:4]


class MergedOutcomeMixin:
    """Alejarse y nada cruzan la membrana como un simbolo."""

    def __init__(self, *args, merge_outcome: bool = True,
                 **kwargs):
        store = kwargs.pop("store", None)
        super().__init__(*args, **kwargs)
        self.merge_outcome = merge_outcome
        if merge_outcome:
            # un resultado menos: el alfabeto baja un simbolo
            self.alphabet -= 1
        if store is not None:
            if store.alphabet != self.alphabet:
                # los bytes de una forma no se leen con otra
                raise ValueError(
                    f"almacen de alfabeto {store.alphabet} "
                    f"para fusion de resultado "
                    f"{merge_outcome!r} de alfabeto "
                    f"{self.alphabet}")
            self.store = store
        elif merge_outcome:
            self.store = PrunedRelearnNanoStore(
                alphabet=self.alphabet)

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   merge_outcome: bool = True, **kwargs):
        """Un recien nacido que hereda el almacen fundido."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            merge_outcome=merge_outcome, **kwargs)

    def outcome_index(self, ate: bool, hurt: bool,
                      approach: int) -> int:
        """El resultado del latido: 4 con fusion, 5 sin ella."""
        if ate:
            return 0
        if hurt:
            return 1
        if approach > 0:
            return 2
        if approach < 0 or self.merge_outcome:
            # alejarse y nada: el mismo simbolo, "no me acerque"
            return 3
        return 4

    def _see(self, symbol: int) -> None:
        if self.merge_outcome and \
                symbol == self.outcome_base + 4:
            # la cadena cuenta "nada" en el quinto hueco;
            # aqui ese hueco no existe y cruza como alejarse
            symbol = self.outcome_base + 3
        super()._see(symbol)

    def _action_value(self, action: int) -> float:
        if not self.merge_outcome:
            return super()._action_value(action)
        context = tuple(self.store.history[-2:]
                        + [self.action_base + action + 1])
        dist = self.store.predict(context)
        values = (MERGED_OUTCOME_VALUE[0],
                  -self.effective_pain_price(),
                  MERGED_OUTCOME_VALUE[2],
                  MERGED_OUTCOME_VALUE[3])
        value = sum(dist[self.outcome_base + i] * v
                    for i, v in enumerate(values))
        # lo imaginado despues, como la mirada de la 91: su
        # tabla se calcula con los 4 resultados fundidos
        # porque la distribucion ya no tiene quinto hueco
        if self.lookahead and self.store.history and \
                self.store.history[-1] < self.action_base:
            value += self.imagined_future(
                self.store.history[-1], action)
        return value


class MergedOutcomeIdentityStoreOrganism(
        MergedOutcomeMixin, MergedKindIdentityStoreOrganism):
    """Identidad 86 con podas 94/95 y resultado fundido."""

    keep_kind = True


class MergedOutcomeFitnessStoreOrganism(
        MergedOutcomeMixin, MergedKindFitnessStoreOrganism):
    """La misma fusion sin clase: atribucion sin_clase."""

    keep_kind = False

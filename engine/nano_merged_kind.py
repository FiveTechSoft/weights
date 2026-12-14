"""La clase no cruza cuando la direccion es cero (ronda 95).

Una frase: la clase cruza la membrana solo donde decide, y
con la comida alineada no decide el lado.

La 94 podo el alfabeto de latidos sin perder la clase (con
peligro solo cruza el lado): bytes entrenados 4483 frente a
5421 de base91 (puerta 4096), menos dolores en los mundos
viejos, pero en bayas supervivencia 76,7 % frente a 81,7 %
y herencia sin pasar. Siguiente que dejo: podar un simbolo
mas, el resultado "nada" fundido con alejarse o la clase
cuando la direccion es cero, o atacar la herencia. La
cadena elige podar un simbolo mas en su forma simple: la
clase en direccion cero. Fundir "nada" con alejarse tocaria
el resultado, donde la 86 midio la cautela que mata
(quedarse anuncia nada, alejarse anuncia alejarse).

La pieza, sobre el organismo de la 94 sin tocar clases
65-94, conserva entero lo de la 94 (poda con peligro,
clase, sorpresa de direccion, gradiente segun duda, rebaja
del dolor, espera que cuesta, mirada imaginada con
descuento 0,9, almacen de la 77, byte de duda) y cambia una
sola cosa: el simbolo de lo sentido sin peligro. Direccion
-1 x clase (2 simbolos), direccion 0 fundida (1), direccion
+1 x clase (2): 5 sin peligro y 2 con peligro (solo el
lado, como la 94), sentido 7, alfabeto 15 en vez de 16.
Cada fila guardada ocupa 1 byte menos y los contextos
alineados se funden de 2 a 1. En bayas la direccion cero
casi no ocurre (la baya mas cercana nunca esta encima al
sentir, reaparece al pisarla); en los mundos viejos el
segundo hueco es "cerca" y fundirlo en direccion cero
funde contextos alineados cerca/lejos. Sin constantes
nuevas.

Parametro merge_dir0 para atribuciones: con prune="none"
es solo_dir0 (sentido 5 + 6 = 11, alfabeto 19), que separa
fundir la clase en cero de podar con peligro; sin clase la
fusion no cambia nada (sentido 5, alfabeto 13, como la 94),
declarado. La serializacion es la de la 86-94 y el alfabeto
viaja en los bytes; los bytes de una forma no se leen con
otra: merge_dir0 y prune deben coincidir al heredar y un
almacen de otro alfabeto se rechaza en voz alta.

Medido en la ronda 95 (4380 pruebas, protocolo de la
86-94 sin ablandar el mundo; protocolo de la 77 repetido):
fundir compra sitio, pero no la puerta. Bytes entrenados
4293 frente a 4483 de base94 reproducida de la 94 (puerta
4096: baja 190 y no llega); solo_dir0 5232, sin_clase
2772. En bayas sobrevive 76,7 %, igual que base94 (puerta
90 %), come 45,73 con 37,93 dolores y aptitud 8,20, sobre
el gradiente solo (-4,77), sin_clase (-34,92, 62,82
dolores) y clase_revuelta (-34,13), bajo base94 (10,57) y
sobre solo_dir0 (76,7 %, aptitud 8,05). Herencia completa
no pasa y empeora (valor200 -9,50 frente a -4,97 del
fresh, que gana en aptitud entera con 23,98; dolores200
10,15 frente a 7,42). El invertido si cruza entero esta
vez (supervivencia 91,7 %, aptitud 1,47 sobre el
gradiente). Nivel 4 en 96,75 comidas y 0,88 dolores
(puerta 100; base94 97,03 y 1,0), nivel 5 en 95,48 y
1,08, supervivencia 100 % en ambos; niveles 4+5 aptitud
288,30 frente a 289,63 de base94. No pierde la puerta de
la 77 (estructurada 1,024, azar 3,381, bytes 1408,
edicion 100 %, vueltas 0,442/0,181). Veredicto negativo
bajo la puerta pre-declarada: fundir la clase en direccion
cero compra sitio sin perder la clase donde decide, pero
no el sitio entero ni la vida en bayas, y la herencia
empeora. Siguiente pieza que pide: atacar la herencia que
sigue sin pasar, o fundir el resultado "nada" con
alejarse, la otra poda que dejo la 94.
"""

from __future__ import annotations

from engine.nano_pruned import PrunedRelearnNanoStore
from engine.nano_pruned_beat import (
    PrunedBeatFitnessStoreOrganism,
    PrunedBeatIdentityStoreOrganism)

# (clase, fusion, poda) -> (sentido, alfabeto); acciones 3 y
# resultados 5 siempre, como desde la 78
_SHAPES = {
    (True, True, "food_dir"): (7, 15),
    (True, True, "harm_side"): (8, 16),
    (True, True, "none"): (11, 19),
    (True, False, "food_dir"): (8, 16),
    (True, False, "harm_side"): (9, 17),
    (True, False, "none"): (12, 20),
    (False, True, "food_dir"): (5, 13),
    (False, True, "harm_side"): (6, 14),
    (False, True, "none"): (9, 17),
    (False, False, "food_dir"): (5, 13),
    (False, False, "harm_side"): (6, 14),
    (False, False, "none"): (9, 17),
}


class MergedKindMixin:
    """Con la comida alineada, la clase no cruza."""

    keep_kind = True

    def __init__(self, *args, merge_dir0: bool = True,
                 prune: str = "food_dir", **kwargs):
        if prune not in ("food_dir", "harm_side", "none"):
            raise ValueError(f"poda desconocida: {prune!r}")
        store = kwargs.pop("store", None)
        super().__init__(*args, prune=prune, **kwargs)
        self.merge_dir0 = merge_dir0
        senses, alphabet = _SHAPES[self.keep_kind, merge_dir0,
                                   prune]
        self.alphabet = alphabet
        self.action_base = senses
        self.outcome_base = senses + 3
        if store is not None:
            if store.alphabet != alphabet:
                # los bytes de una forma no se leen con otra
                raise ValueError(
                    f"almacen de alfabeto {store.alphabet} "
                    f"para fusion {merge_dir0!r} y poda "
                    f"{prune!r} de alfabeto {alphabet}")
            self.store = store
        elif self.store.alphabet != alphabet:
            self.store = PrunedRelearnNanoStore(alphabet=alphabet)

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   merge_dir0: bool = True,
                   prune: str = "food_dir", **kwargs):
        """Un recien nacido que hereda el almacen fundido."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            merge_dir0=merge_dir0, prune=prune, **kwargs)

    def _sense_symbol(self, sense: tuple) -> int:
        if not self.merge_dir0 or not self.keep_kind:
            return super()._sense_symbol(sense)
        food_dir, kind, harm_dir = sense
        if harm_dir == 0:
            if food_dir == 0:
                # alineado: la clase no decide el lado
                return 2
            if food_dir < 0:
                return 1 if kind else 0
            return 4 if kind else 3
        base = 5
        if self.prune == "food_dir":
            # con peligro solo cruza el lado, como la 94
            return base + (1 if harm_dir > 0 else 0)
        if self.prune == "harm_side":
            return base + food_dir + 1
        # sin poda con peligro: direccion x lado, como la 86
        return base + (food_dir + 1) * 2 + (1 if harm_dir > 0
                                            else 0)


class MergedKindIdentityStoreOrganism(
        MergedKindMixin, PrunedBeatIdentityStoreOrganism):
    """Identidad 86 con mirada 91, poda 94 y clase fundida."""

    keep_kind = True


class MergedKindFitnessStoreOrganism(
        MergedKindMixin, PrunedBeatFitnessStoreOrganism):
    """La misma forma sin clase: atribucion sin_clase."""

    keep_kind = False

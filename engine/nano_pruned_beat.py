"""Podar el alfabeto de latidos sin perder la clase (ronda 94).

Una frase: cuando hay peligro, solo cruza la membrana el lado
del peligro; la clase se conserva donde decide.

La 91 dejo mirar mas alla de un paso como lo mas cerca en
bayas (supervivencia 81,7 %, aptitud 13,95; invertido cruza
95 %), con herencia sin pasar, nivel 4 en 96,85 comidas y
bytes 5421 sobre la puerta de 4096. Las cautelas de la 92 y
la 93 no compraron la puerta. Queda la otra via que dejo la
92: podar el alfabeto de latidos como en la 79 sin perder la
clase. La 79 podo una dimension entera de lo sentido ("cerca",
18 -> 9 simbolos) y compro sitio sin perder vida (bytes
5763 -> 3546).

La pieza, sobre el organismo de la 91 sin tocar clases
65-93 y sin la cautela de la 92/93, conserva entero lo de la
91 (clase, sorpresa de direccion, gradiente segun duda,
rebaja del dolor, espera que cuesta, mirada imaginada con
descuento 0,9, almacen de la 77, byte de duda) y cambia una
sola cosa: el simbolo de lo sentido. Hoy (86) sin peligro
cruza direccion x clase (6 simbolos) y con peligro direccion
x lado del peligro (6): 12 simbolos de sentido, alfabeto 20.
La clase ya no cruza cuando el peligro manda (86); la poda
extiende ese principio un paso: con peligro tampoco cruza la
direccion de la comida, solo el lado del peligro (2
simbolos). Sin peligro no cambia nada: direccion x clase
entera. En bayas nunca hay peligro sentido, asi que el
latido de bayas es el de la 91 simbolo a simbolo; lo que se
poda es lo que los mundos viejos guardaban de mas y el ancho
de cada fila serializada, que es el alfabeto: sentido 8,
alfabeto 16 en vez de 20, cada fila 4 bytes menos y los
contextos con peligro fundidos de 6 a 2. Sin constantes
nuevas; la huida del gradiente sigue usando el sentido crudo
fuera del almacen, como siempre.

Parametro prune para atribuciones: "food_dir" es el
candidato; "harm_side" poda la otra dimension (con peligro
cruza la direccion de la comida y no el lado; sentido 9,
alfabeto 17) y separa que dimension compra sitio y a que
coste; "none" es la 91 tal cual. La serializacion es la de
la 86-93 y el alfabeto viaja en los bytes del almacen; los
bytes de una poda no se leen con otra, declarado: prune debe
coincidir al heredar y un almacen de otro alfabeto se
rechaza en voz alta. Sin clase (atribucion sin_clase) la
misma poda deja sentido 3 + 2 = 5 y alfabeto 13.

Medido en la ronda 94 (4380 pruebas, protocolo de la
86-93 sin ablandar el mundo; protocolo de la 77 repetido):
podar compra sitio y dolores en los mundos viejos, pero no
la puerta. Bytes entrenados 4483 frente a 5421 de base91
reproducida de la 91 (puerta 4096: baja 938 y no llega);
poda_lado 4794, sin_clase 2772. En niveles 4+5 el candidato
duele menos que base91 (1,98 frente a 3,42 dolores) y vale
mas (aptitud 289,63 frente a 285,20), con nivel 4 en 97,03
comidas y 1,0 dolores (puerta 100; base91 96,85 y 1,85) y
nivel 5 en 96,57 y 0,98. Pero en bayas sobrevive menos que
base91 (76,7 % frente a 81,7 %, puerta 90 %), come 45,03
con 36,40 dolores y aptitud 10,57, sobre el gradiente solo
(-4,77), sin_clase (-34,92, 62,82 dolores) y clase_revuelta
(-26,07), bajo base91 (13,95) y sobre poda_lado (71,7 %,
7,65): la dimension podada es la barata, pero el almacen
entrenado en los mundos viejos podados llega a bayas algo
peor. Herencia completa no pasa (valor200 -7,80 frente a
-5,23 del fresh, que gana en aptitud entera con 22,37;
dolores200 9,07 frente a 7,65), el invertido ya no cruza
entero (supervivencia 88,3 %, puerta 90 %; aptitud -0,05
sobre el gradiente). No pierde la puerta de la 77
(estructurada 1,024, azar 3,381, bytes 1408, edicion 100 %,
vueltas 0,442/0,181). Veredicto negativo bajo la puerta
pre-declarada: podar el alfabeto compra sitio sin perder la
clase, pero no el sitio entero ni la vida en bayas.
Siguiente pieza que pide: podar un simbolo mas, el
resultado "nada" fundido con alejarse o la clase cuando la
direccion es cero, o atacar la herencia que sigue sin
pasar.
"""

from __future__ import annotations

from engine.nano_lookahead import (LookaheadFitnessStoreOrganism,
                                   LookaheadIdentityStoreOrganism)
from engine.nano_pruned import PrunedRelearnNanoStore

# (sentido, alfabeto) segun clase y poda; acciones 3 y
# resultados 5 siempre, como desde la 78
_SHAPES = {
    (True, "food_dir"): (8, 16),
    (True, "harm_side"): (9, 17),
    (True, "none"): (12, 20),
    (False, "food_dir"): (5, 13),
    (False, "harm_side"): (6, 14),
    (False, "none"): (9, 17),
}


class PrunedBeatMixin:
    """Con peligro, solo cruza el lado del peligro."""

    keep_kind = True

    def __init__(self, *args, prune: str = "food_dir", **kwargs):
        if prune not in ("food_dir", "harm_side", "none"):
            raise ValueError(f"poda desconocida: {prune!r}")
        store_given = kwargs.get("store") is not None
        super().__init__(*args, **kwargs)
        self.prune = prune
        senses, alphabet = _SHAPES[self.keep_kind, prune]
        self.alphabet = alphabet
        self.action_base = senses
        self.outcome_base = senses + 3
        if self.store.alphabet != alphabet:
            if store_given:
                # los bytes de una poda no se leen con otra
                raise ValueError(
                    f"almacen de alfabeto {self.store.alphabet} "
                    f"para poda {prune!r} de alfabeto {alphabet}")
            self.store = PrunedRelearnNanoStore(alphabet=alphabet)

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   prune: str = "food_dir", **kwargs):
        """Un recien nacido que hereda el almacen podado."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            prune=prune, **kwargs)

    def _sense_symbol(self, sense: tuple) -> int:
        if self.prune == "none":
            return super()._sense_symbol(sense)
        food_dir, kind, harm_dir = sense
        if harm_dir == 0:
            # sin peligro no cambia nada: la clase se conserva
            if self.keep_kind:
                return (food_dir + 1) * 2 + (1 if kind else 0)
            return food_dir + 1
        base = 6 if self.keep_kind else 3
        if self.prune == "food_dir":
            # con peligro solo cruza el lado del peligro
            return base + (1 if harm_dir > 0 else 0)
        # atribucion: con peligro cruza la comida, no el lado
        return base + food_dir + 1


class PrunedBeatIdentityStoreOrganism(
        PrunedBeatMixin, LookaheadIdentityStoreOrganism):
    """Identidad 86 con mirada 91 y alfabeto podado."""

    keep_kind = True


class PrunedBeatFitnessStoreOrganism(
        PrunedBeatMixin, LookaheadFitnessStoreOrganism):
    """La misma poda sin clase: atribucion sin_clase."""

    keep_kind = False

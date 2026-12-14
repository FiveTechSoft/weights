"""Sorpresa de direccion: acercarse o alejarse (ronda 83).

Una frase: dudar solo de la direccion anunciada, sin que el
suceso de comer infle la sorpresa en los dos mundos por igual.

La 82 dejo medido que la sorpresa contra el valor anunciado
cruza el nivel 5 (68,1 comidas) pero apenas distingue mundos
(0,147 en nivel 4 frente a 0,158 en nivel 5): comer o no es un
suceso, no una esperanza, y su varianza domina el error. Esta
pieza, sobre el SurpriseGradientStoreOrganism de la 82 sin
tocar clases 69-82, cambia una sola cosa: que se anuncia.
Antes del resultado el almacen anuncia la direccion de la
accion hecha, solo con los resultados de direccion,
anunciado = (P(acercarse) - P(alejarse)) /
(P(acercarse) + P(alejarse)) en [-1, 1], y 0 si no anuncia
direccion alguna; comer y doler no entran. Al llegar el
latido el error es |approach - anunciado| / 2, en [0, 1], y
la sorpresa sostenida y el peso del gradiente son los de la
82 sin constantes nuevas: s = (s + error) / 2, peso 0,1 si
s <= 0,1, 0,3 si s >= 0,3, lineal entre medias. Donde el olor
dice la verdad la direccion anunciada se cumple casi siempre
y manda el almacen; donde miente el 30 % de las veces la
direccion falla sostenido y manda lo que acaba de pasar.
Sorpresa y peso medio son estado vivo y no se serializan,
como en la 82; la serializacion es la de la 79.

Medido en la ronda 83 (3600 pruebas, protocolo de la 82 con
brazos grad01/margen 81/sorpresa 82/direccion/fuerte 0,3 y
controles recien nacido direccion sin nada y gradiente solo
67; protocolo de la 77 repetido): el candidato cruza los dos
niveles a la vez, cosa que ninguna pieza anterior hizo: nivel
4 sobrevive 100 %, come 100,1 (puerta 100) con 2,90 dolores
y peso medio 0,186; nivel 5 sobrevive 100 %, come 97,1
(puerta 60) con 2,22 dolores y peso medio 0,243, casi el
fuerte (100,2 y 98,0) sin declararlo fijo. La sorpresa de
direccion si distingue mundos: 0,187 en nivel 4 frente a
0,271 en nivel 5, diferencia 0,084 frente a 0,011 de la
sorpresa de valor. No pierde la puerta de la 77
(estructurada 1,024, azar 3,381, bytes 1408, edicion 100 %,
vueltas 0,442/0,181), bytes entrenados 3201, y la suma 4+5
(197,2) por fin supera al gradiente solo (194,2), con nivel
4 tambien por encima (100,1 frente a 96,7): que anade el
almacen queda positivo en comidas. Veredicto parcial bajo la
puerta pre-declarada por una sola clausula: la herencia
inmediata es 0,92x (puerta 1,0x), porque el recien nacido
direccion sin nada ya come 110,1 en nivel 4 y 95,9 en nivel
5 en sus primeros pasos con el mismo mecanismo; heredar no
resta en la vida entera, resta en los primeros 200 pasos
frente a un recien nacido que aprende direccion deprisa y
duele mas (6,93 y 7,77 dolores frente a 2,90 y 2,22).
Siguiente pieza: medir la herencia contra el coste en
dolores, o declarar el candidato y atacar la herencia
inmediata sin tocar lo que ya cruza.
"""

from __future__ import annotations

from engine.nano_gradient import GradientStoreOrganism
from engine.nano_pruned import PrunedRelearnNanoStore
from engine.nano_surprise import SurpriseGradientStoreOrganism
from engine.nano_trust import MAGIC


class DirectionSurpriseStoreOrganism(SurpriseGradientStoreOrganism):
    """Almacen mas gradiente que pesa segun sorpresa de direccion."""

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True):
        """Un recien nacido que hereda el almacen, sin sorpresa."""
        assert data[:4] == MAGIC, "no es un organismo con confianza"
        return cls(seed=seed, epsilon=epsilon, learn=learn,
                   store=PrunedRelearnNanoStore.from_bytes(data[7:]))

    def announced_direction(self, action: int) -> float:
        """Direccion anunciada en [-1, 1], sin comer ni doler."""
        context = tuple(self.store.history[-2:]
                        + [self.action_base + action + 1])
        dist = self.store.predict(context)
        closer = dist[self.outcome_base + 2]
        farther = dist[self.outcome_base + 3]
        if closer + farther <= 1e-12:
            return 0.0
        return (closer - farther) / (closer + farther)

    def live_one_step(self, sense: tuple, action: int,
                      ate: bool, hurt: bool, approach: int = 0) -> None:
        # lo anunciado se lee antes de ver accion y resultado:
        # la historia aun termina en lo sentido de este latido
        announced = self.announced_direction(action)
        error = abs(approach - announced) / 2
        self.surprise = (self.surprise + error) / 2
        self._surprise_sum += self.surprise
        self._surprise_n += 1
        GradientStoreOrganism.live_one_step(
            self, sense, action, ate, hurt, approach)

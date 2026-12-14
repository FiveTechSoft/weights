"""Dudar de lo que paso: sorpresa sostenida (ronda 82).

Una frase: cuando lo anunciado se cumple, manda el almacen;
cuando lo anunciado falla sostenido, manda lo que acaba de
pasar.

La 81 dejo medido que la duda por margen compra el nivel 5
(80,3 comidas) y cobra el nivel 4 (99,5, puerta 100): el margen
entre acciones no distingue dudar porque el mundo miente de
dudar porque aun no se sabe, y el almacen tambien duda donde el
olor dice la verdad. Esta pieza, sobre el GradientStoreOrganism
de la 80 sin tocar clases 69-81, mide la duda contra lo que
paso: antes del resultado el almacen anuncia el valor de la
accion hecha; al llegar el resultado (comer 1, doler -1,
acercarse 0,1, alejarse -0,1, nada 0, las escalas de la 78) el
error |paso - anunciado| alimenta una sorpresa sostenida que se
parte por la mitad con cada latido, s = (s + error) / 2. El
peso del gradiente sigue a esa sorpresa con las escalas ya
medidas en la 80/81: 0,1 si s <= 0,1 (lo anunciado se cumple a
escala de acercarse), 0,3 si s >= 0,3 (falla sostenido), lineal
entre medias, sin constantes nuevas. Sorpresa y peso medio son
estado vivo y no se serializan, como el ayer de la 80: el
recien nacido empieza sin sorpresa y la aprende viviendo. La
serializacion es la de la 79.

Medido en la ronda 82 (2880 pruebas, protocolo de la 81 con
brazos grad01/duda por margen/sorpresa y controles recien
nacido sorpresa sin nada y gradiente solo 67; protocolo de la
77 repetido): el candidato cruza el nivel 5 (sobrevive 100 %,
come 68,1, 3,38 dolores) y no pierde la puerta de la 77, bytes
entrenados 3232, pero el nivel 4 queda en 99,5 comidas (puerta
100, como la duda por margen), la suma 4+5 (167,6) no alcanza
al gradiente solo (194,2) y la herencia inmediata es 0,79x
porque el recien nacido sorpresa sin nada ya come 92,2 en
nivel 5. La sorpresa media apenas distingue los mundos: 0,147
en nivel 4 frente a 0,158 en nivel 5, pesos medios 0,147 y
0,154, frente a 0,207 y 0,246 del margen de la 81. Veredicto
parcial bajo la puerta pre-declarada: el error contra el valor
anunciado esta dominado por la varianza propia del resultado
(comer o no es un suceso, no una esperanza), y esa sorpresa no
dice si el mundo miente; distingue menos que el margen que
venia a sustituir, aunque cobra menos en nivel 5 (68,1 frente
a 80,3) sin ganar el 4. Siguiente pieza: sorpresa solo sobre
la direccion anunciada (acercarse o alejarse, sin el suceso de
comer), o declarar el fuerte de la 80 y medir el aporte del
almacen donde si aporta.
"""

from __future__ import annotations

from engine.nano_gradient import GradientStoreOrganism
from engine.nano_organism import OUTCOME_VALUE
from engine.nano_pruned import PrunedRelearnNanoStore
from engine.nano_trust import MAGIC
from engine.seed_organism import ACTIONS


class SurpriseGradientStoreOrganism(GradientStoreOrganism):
    """Almacen grueso mas gradiente que pesa segun la sorpresa."""

    def __init__(self, seed: int = 0, epsilon: float = 0.1,
                 store: PrunedRelearnNanoStore | None = None,
                 learn: bool = True):
        super().__init__(seed=seed, epsilon=epsilon, store=store,
                         learn=learn)
        self.surprise = 0.0
        self._weight_sum = 0.0
        self._weight_n = 0
        self._surprise_sum = 0.0
        self._surprise_n = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True):
        """Un recien nacido que hereda el almacen, sin sorpresa."""
        assert data[:4] == MAGIC, "no es un organismo con confianza"
        return cls(seed=seed, epsilon=epsilon, learn=learn,
                   store=PrunedRelearnNanoStore.from_bytes(data[7:]))

    def surprise_weight(self, surprise: float) -> float:
        """0,1 si lo anunciado se cumple, 0,3 si falla sostenido."""
        if surprise <= 0.1:
            return 0.1
        if surprise >= 0.3:
            return 0.3
        return 0.1 + 0.2 * (surprise - 0.1) / 0.2

    @property
    def mean_weight(self) -> float:
        """Peso medio del gradiente en las decisiones tomadas."""
        if self._weight_n == 0:
            return 0.0
        return self._weight_sum / self._weight_n

    @property
    def mean_surprise(self) -> float:
        """Sorpresa sostenida media tras cada resultado vivido."""
        if self._surprise_n == 0:
            return 0.0
        return self._surprise_sum / self._surprise_n

    def act(self, sense: tuple) -> int:
        self._see(self._sense_symbol(sense))
        if self._rng.random() < self.epsilon:
            return self._rng.choice(ACTIONS)
        weight = self.surprise_weight(self.surprise)
        self._weight_sum += weight
        self._weight_n += 1
        self.grad_weight = weight
        values = [self._action_value(action)
                  + self._gradient_bonus(action, sense[2])
                  for action in ACTIONS]
        best = max(values)
        tied = [action for action, value in zip(ACTIONS, values)
                if value >= best - 1e-12]
        return self._rng.choice(tied)

    def live_one_step(self, sense: tuple, action: int,
                      ate: bool, hurt: bool, approach: int = 0) -> None:
        # lo anunciado se lee antes de ver accion y resultado:
        # la historia aun termina en lo sentido de este latido
        announced = self._action_value(action)
        outcome = 0 if ate else 1 if hurt else \
            2 if approach > 0 else 3 if approach < 0 else 4
        error = abs(OUTCOME_VALUE[outcome] - announced)
        self.surprise = (self.surprise + error) / 2
        self._surprise_sum += self.surprise
        self._surprise_n += 1
        super().live_one_step(sense, action, ate, hurt, approach)

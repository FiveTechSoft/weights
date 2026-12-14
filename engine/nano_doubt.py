"""El gradiente pesa segun la duda del almacen (ronda 81).

Una frase: cuando el almacen sabe, manda el almacen; cuando
duda, manda lo que acaba de pasar.

La 80 dejo medido que el gradiente sumando 0,1 casi basta en el
nivel 5 (59,4 comidas, puerta 60) sin perder el nivel 4, y que
el fuerte 0,3 cruza las clausulas de nivel (98,0 en nivel 5)
pero el almacen apenas anade sobre el recien nacido con
gradiente. Esta pieza, sobre el GradientStoreOrganism de la 80
sin tocar clases 69-80, hace el peso depender de la duda: el
margen entre la mejor y la segunda accion segun el valor
anunciado del almacen. Margen grande, el almacen sabe y el
gradiente pesa 0,1; margen cero, duda del todo y pesa 0,3;
entre medias lineal, peso = 0,1 + 0,2 * max(0, 1 - margen/0,3),
con las escalas ya medidas en la 80 y sin constantes nuevas.
Atribucion: duda_binaria, interruptor 0,3 si margen < 0,1.
El peso medio usado se registra como estado vivo para contar
cuanto dudo el almacen en cada mundo; no se serializa, como el
ayer de la 80. La serializacion es la de la 79.

Medido en la ronda 81 (3240 pruebas, protocolo de la 80 con
brazos grad01/grad03/duda/duda_binaria y controles recien
nacido duda sin nada y gradiente solo 67; protocolo de la 77
repetido): el candidato duda cruza el nivel 5 (sobrevive
100 %, come 80,3, 2,98 dolores, peso medio 0,246) y no pierde
la puerta de la 77, bytes entrenados 3241, pero el nivel 4
queda en 99,5 comidas (puerta 100, peso medio 0,207: el
almacen tambien duda donde el olor dice la verdad y el
gradiente le roba comidas al almacen que si sabia), la suma
4+5 (179,7) no alcanza al gradiente solo (194,2) y la herencia
inmediata es 0,81x porque el recien nacido duda sin nada ya
come 98,9 en nivel 5. La binaria conserva el nivel 4 (113,2)
pero no cruza el 5 (59,5, como el 0,1 fijo). Veredicto parcial
bajo la puerta pre-declarada: la duda lineal compra el nivel 5
sin llegar al fuerte y cobra en el 4; el margen no distingue
dudar porque el mundo miente de dudar porque aun no se sabe.
Siguiente pieza: duda medida contra lo que paso (sorpresa
sostenida del resultado anunciado) en vez de margen entre
acciones, o declarar el fuerte y aceptar que el almacen aporta
en nivel 4 y en herencia de reglas, no en comidas de nivel 5.
"""

from __future__ import annotations

from engine.nano_gradient import GradientStoreOrganism
from engine.nano_pruned import PrunedRelearnNanoStore
from engine.nano_trust import MAGIC
from engine.seed_organism import ACTIONS


class DoubtGradientStoreOrganism(GradientStoreOrganism):
    """Almacen grueso mas gradiente que pesa segun la duda."""

    def __init__(self, seed: int = 0, epsilon: float = 0.1,
                 store: PrunedRelearnNanoStore | None = None,
                 learn: bool = True, binary: bool = False):
        super().__init__(seed=seed, epsilon=epsilon, store=store,
                         learn=learn)
        self.binary = binary
        self._weight_sum = 0.0
        self._weight_n = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   binary: bool = False):
        """Un recien nacido que hereda el almacen, sin ayer."""
        assert data[:4] == MAGIC, "no es un organismo con confianza"
        return cls(seed=seed, epsilon=epsilon, learn=learn,
                   binary=binary,
                   store=PrunedRelearnNanoStore.from_bytes(data[7:]))

    def doubt_weight(self, margin: float) -> float:
        """0,1 si el almacen sabe, 0,3 si duda del todo."""
        if self.binary:
            return 0.3 if margin < 0.1 else 0.1
        return 0.1 + 0.2 * max(0.0, 1.0 - margin / 0.3)

    @property
    def mean_weight(self) -> float:
        """Peso medio del gradiente en las decisiones tomadas."""
        if self._weight_n == 0:
            return 0.0
        return self._weight_sum / self._weight_n

    def act(self, sense: tuple) -> int:
        self._see(self._sense_symbol(sense))
        if self._rng.random() < self.epsilon:
            return self._rng.choice(ACTIONS)
        store_values = [self._action_value(action)
                        for action in ACTIONS]
        ranked = sorted(store_values, reverse=True)
        margin = ranked[0] - ranked[1]
        weight = self.doubt_weight(margin)
        self._weight_sum += weight
        self._weight_n += 1
        self.grad_weight = weight
        values = [value + self._gradient_bonus(action, sense[2])
                  for action, value in zip(ACTIONS, store_values)]
        best = max(values)
        tied = [action for action, value in zip(ACTIONS, values)
                if value >= best - 1e-12]
        return self._rng.choice(tied)

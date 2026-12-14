"""Lo que acaba de pasar pesa en la accion (ronda 80).

Una frase: el organismo almacen de alfabeto grueso de la 79, con la
regla de la bacteria de la 67 como sumando en el valor de cada
accion: repite si te acercaste, gira si te alejaste, huye del
peligro sentido.

La 79 dejo medido que el alfabeto grueso resuelve los bytes
(5763 -> 3546) sin perder vida y que callar el olor no basta en el
nivel 5 (44,5 comidas, puerta 60): al callarlo se pierde tambien la
direccion que el 70 % de las veces era verdad, y el almacen no
tiene el gradiente de un paso que al gradiente le basta para comer
97,5 sin dolerse. Esta pieza no calla nada: el olor siempre cruza
la membrana (trust_sense=False, como el brazo coarse) y lo que
acaba de pasar solo empuja la eleccion con la escala de acercarse
que ya usa el resultado anunciado (0,1), sin constantes nuevas.
El almacen sigue votando; ayer desempata, no manda entero.

Ultima accion y ultimo approach son estado vivo de un paso y no se
serializan (como las rachas de la 73): el recien nacido empieza
sin ayer y lo aprende en el primer latido. La serializacion es la
de la 79. Atribuciones declaradas: grad_weak (0,05), grad_strong
(0,3, la escala de alivio de la huella 65) y grad_no_flee (sin el
sumando de huida).

Medido en la ronda 80 (3960 pruebas, protocolo de la 79 con brazos
coarse/candidato79/grad/weak/strong/no_flee; protocolo de la 77
repetido): el candidato (0,1) no pierde el nivel 4 (sobrevive
100 %, come 113,7, 2,45 dolores) ni la puerta de la 77
(estructurada 1,024, azar 3,381, bytes 1408, edicion 100 %,
vueltas 0,442/0,181), baja los bytes entrenados a 3251 y en el
nivel 5 sube de 44,5 a 59,4 comidas con 3,67 dolores, pero la
puerta era 60 y la herencia inmediata queda 0,83x porque el recien
nacido sin nada, con el mismo gradiente, ya come 89,9 en nivel 5.
La atribucion fuerte (0,3) si cruza las clausulas de nivel: nivel
4 come 100,2 con 2,97 dolores y nivel 5 come 98,0 con 2,35,
bytes 3143; sin huida come mas (63,1) pero duele 6,57, la huida
compra los dolores. Veredicto parcial bajo la puerta
pre-declarada: lo que acaba de pasar si pesa y casi basta a 0,1;
a 0,3 el gradiente manda casi entero y el almacen apenas anade
sobre el recien nacido, que es lo que la herencia inmediata
mide. Siguiente pieza: declarar el peso fuerte como candidato y
medir que anade el almacen sobre el gradiente solo, o un peso que
crezca cuando el almacen duda.
"""

from __future__ import annotations

from engine.nano_pruned import PrunedRelearnNanoStore
from engine.nano_trust import MAGIC, TrustStoreOrganism
from engine.seed_organism import ACTIONS


class GradientStoreOrganism(TrustStoreOrganism):
    """Almacen grueso mas gradiente de un paso en la accion."""

    def __init__(self, seed: int = 0, epsilon: float = 0.1,
                 store: PrunedRelearnNanoStore | None = None,
                 learn: bool = True, grad_weight: float = 0.1,
                 flee: bool = True):
        super().__init__(seed=seed, epsilon=epsilon, store=store,
                         learn=learn, trust_sense=False, coarse=True)
        self.grad_weight = grad_weight
        self.flee = flee
        self._last_action = 0
        self._last_approach = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   grad_weight: float = 0.1, flee: bool = True):
        """Un recien nacido que hereda el almacen, sin ayer."""
        assert data[:4] == MAGIC, "no es un organismo con confianza"
        return cls(seed=seed, epsilon=epsilon, learn=learn,
                   grad_weight=grad_weight, flee=flee,
                   store=PrunedRelearnNanoStore.from_bytes(data[7:]))

    def _gradient_bonus(self, action: int, harm_dir: int) -> float:
        """Lo que acaba de pasar, en la escala de acercarse."""
        bonus = 0.0
        if self._last_action != 0:
            if self._last_approach > 0 and action == self._last_action:
                bonus += self.grad_weight   # te acercaste: repite
            elif self._last_approach < 0 \
                    and action == -self._last_action:
                bonus += self.grad_weight   # te alejaste: gira
        if self.flee and harm_dir != 0 and action == -harm_dir:
            bonus += self.grad_weight       # peligro cerca: huye
        return bonus

    def act(self, sense: tuple) -> int:
        self._see(self._sense_symbol(sense))
        if self._rng.random() < self.epsilon:
            return self._rng.choice(ACTIONS)
        values = [self._action_value(action)
                  + self._gradient_bonus(action, sense[2])
                  for action in ACTIONS]
        best = max(values)
        tied = [action for action, value in zip(ACTIONS, values)
                if value >= best - 1e-12]
        return self._rng.choice(tied)

    def live_one_step(self, sense: tuple, action: int,
                      ate: bool, hurt: bool, approach: int = 0) -> None:
        super().live_one_step(sense, action, ate, hurt, approach)
        self._last_action = action
        self._last_approach = approach

"""El almacen aprende a vivir: jugar, guardar, heredar (ronda 78).

Una frase: el organismo cuya unica memoria es el nano almacen de la
ronda 77, y lo aprendido jugando sobrevive a su cuerpo en bytes.

Hasta la 77 habia dos mundos: el organismo aprende jugando (65-68)
y el almacen guarda flujos de simbolos (69-77), pero lo que el
organismo aprende muere con el y lo que el almacen guarda nadie lo
usa para vivir. Esta pieza cierra el bucle sin tocar ninguna clase
anterior:

- cada latido se cuenta como tres simbolos que cruzan la membrana:
  lo sentido (18 combinaciones de olor, cerca y peligro), lo hecho
  (3 acciones) y lo que paso (comio, dolio, se acerco, se alejo,
  nada); alfabeto 26;
- el almacen (PrunedRelearnNanoStore, la 77 tal cual) observa la
  secuencia sentido-accion-resultado, como observaba digitos;
- para actuar, el organismo prueba cada accion en su contexto y
  elige la que el almacen anuncia con mejor resultado (comer 1,
  doler -1, acercarse 0,1, alejarse -0,1); empates al azar y
  exploracion epsilon declarada;
- sin huella de la 65: se limpia tras cada paso, el conocimiento
  vive solo en el almacen;
- serializar es to_bytes de la 77 y un recien nacido reconstruye
  con from_bytes: herencia de lo adquirido, sin genes escritos a
  mano. Congelado, usa los bytes sin actualizar conteos.

Medido en la ronda 78 (60 semillas, entrena jugando niveles 2-5,
recien nacido evalua en 4 y 5 con mundos nuevos; protocolo de la
77 repetido): el recien nacido con bytes sobrevive 100 % en el
nivel 4 y come 119,5 por 1000 pasos, mas que el gradiente (96,7),
con 2,55 dolores; en el nivel 5, olor mentiroso, sobrevive 98,3 %
pero come 43,3 (puerta 60; gradiente 97,5) con 5,88 dolores: el
almacen cree al olor sentido y el gradiente no. Herencia inmediata
1,23x el recien nacido sin nada (puerta 1,5x) y bytes 5763 de media
(puerta 4096): alfabeto 26 y contextos de latido guardan mas filas
que un mundo de digitos. La puerta de la 77 se repite entera
(estructurada 1,024, azar 3,381, bytes 1408, edicion 100 %, vueltas
0,442/0,181). Veredicto parcial bajo la puerta pre-declarada: la
herencia funciona donde el olor dice la verdad; donde miente, pide
no creer al sentido o podar el alfabeto de latidos.
"""

from __future__ import annotations

from engine.nano_pruned import PrunedRelearnNanoStore
from engine.seed_organism import ACTIONS, Organism

ALPHABET = 26
ACTION_BASE = 18
OUTCOME_BASE = 21
# comio, dolio, se acerco, se alejo, nada
OUTCOME_VALUE = (1.0, -1.0, 0.1, -0.1, 0.0)


def sense_symbol(sense: tuple) -> int:
    """Lo sentido como un simbolo: olor, cerca y peligro en uno."""
    food_dir, near, harm_dir = sense
    return (food_dir + 1) * 6 + near * 3 + (harm_dir + 1)


def action_symbol(action: int) -> int:
    return ACTION_BASE + action + 1


def outcome_symbol(ate: bool, hurt: bool, approach: int) -> int:
    if ate:
        return OUTCOME_BASE
    if hurt:
        return OUTCOME_BASE + 1
    if approach > 0:
        return OUTCOME_BASE + 2
    if approach < 0:
        return OUTCOME_BASE + 3
    return OUTCOME_BASE + 4


class StoreOrganism(Organism):
    """Un organismo cuya unica memoria es el nano almacen."""

    def __init__(self, seed: int = 0, epsilon: float = 0.1,
                 store: PrunedRelearnNanoStore | None = None,
                 learn: bool = True):
        super().__init__(seed=seed, curiosity=0.0)
        self.epsilon = epsilon
        self.learn = learn
        self.store = store if store is not None else \
            PrunedRelearnNanoStore(alphabet=ALPHABET)

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True):
        """Un recien nacido que hereda lo aprendido en bytes."""
        return cls(seed=seed, epsilon=epsilon, learn=learn,
                   store=PrunedRelearnNanoStore.from_bytes(data))

    def to_bytes(self) -> bytes:
        """Lo aprendido jugando, guardado para el que venga."""
        if self.learn:
            self.store._write_rules()
        return self.store.to_bytes()

    def _see(self, symbol: int) -> None:
        if self.learn:
            self.store.observe(symbol)
        else:
            # congelado: el contexto avanza, los conteos no
            self.store.history.append(symbol)
            if len(self.store.history) > 64:
                self.store.history = self.store.history[-64:]

    def _action_value(self, action: int) -> float:
        context = tuple(self.store.history[-2:]
                        + [action_symbol(action)])
        dist = self.store.predict(context)
        return sum(dist[OUTCOME_BASE + i] * value
                   for i, value in enumerate(OUTCOME_VALUE))

    def act(self, sense: tuple) -> int:
        self._see(sense_symbol(sense))
        if self._rng.random() < self.epsilon:
            return self._rng.choice(ACTIONS)
        values = [self._action_value(action) for action in ACTIONS]
        best = max(values)
        tied = [action for action, value in zip(ACTIONS, values)
                if value >= best - 1e-12]
        return self._rng.choice(tied)

    def live_one_step(self, sense: tuple, action: int,
                      ate: bool, hurt: bool, approach: int = 0) -> None:
        super().live_one_step(sense, action, ate, hurt, approach)
        # sin huella de la 65: el conocimiento vive solo en el almacen
        self.trace.clear()
        self._recent.clear()
        self._tried.clear()
        self._see(action_symbol(action))
        self._see(outcome_symbol(ate, hurt, approach))
        # las reglas se escriben cada 50 latidos, no en cada uno:
        # recorrer todas las filas por paso no es simple ni vivo
        if self.learn and self.steps % 50 == 0:
            self.store._write_rules()

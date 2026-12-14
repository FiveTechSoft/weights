"""No creer al sentido cuando miente (ronda 79).

Una frase: el organismo de la 78 con una confianza en el olor, como
la de longitud de la 75 pero para el sentido, y un alfabeto de
latidos mas grueso para que lo aprendido ocupe menos.

La ronda 78 dejo medido que la herencia funciona donde el olor dice
la verdad (nivel 4: 119,5 comidas, supervivencia 100 %) y cuesta
donde miente (nivel 5: 43,3 comidas, 5,88 dolores, bytes 5763):
el almacen cree al olor sentido y el gradiente no. Dos piezas
simples sobre la 78, sin tocar ninguna clase anterior:

- confianza por sentido: empieza en 1; el paso que confirma al
  olor la duplica hasta 1 y el que lo desmiente la parte por la
  mitad, suelo 1/16. Solo si supera 0,5 el olor cruza la membrana
  al almacen; si no, lo sentido se cuenta con olor 0. No creer al
  sentido cuando miente, y volver a creerle en cuanto dice la
  verdad. Se serializa en 1 byte contado y se hereda.
- alfabeto grueso: lo sentido sin "cerca" (olor x peligro, 9
  simbolos en vez de 18); alfabeto total 17 en vez de 26, y cada
  fila guardada ocupa menos bytes.

Lo demas es la 78 tal cual: almacen de la 77 como unica memoria,
latido sentido-accion-resultado, actuar por el mejor resultado
anunciado, sin huella de la 65, reglas cada 50 latidos.

Medido en la ronda 79 (3240 pruebas, protocolo de la 78 con brazos
base/trust/coarse/candidato; protocolo de la 77 repetido): el
candidato no pierde el nivel 4 (sobrevive 100 %, come 120,1, 3,12
dolores) ni la puerta de la 77 (estructurada 1,024, azar 3,381,
bytes 1408, edicion 100 %, vueltas 0,442/0,181), y el alfabeto
grueso baja los bytes de 5763 a 3546 sin perder comidas. Pero el
nivel 5 apenas se mueve: candidato 44,5 comidas (puerta 60) y
6,87 dolores (puerta 5), bytes 4161 (puerta 4096) porque la
confianza crea contextos con olor 0 que tambien se guardan, y
herencia inmediata 1,21x (puerta 1,5x). La confianza sola sube a
45,1 comidas pero duele mas (7,6) y ocupa 6644 bytes. Veredicto
parcial bajo la puerta pre-declarada: podar el alfabeto si compra
sitio sin perder vida; no creer al sentido, en esta forma, no
basta donde el olor miente, porque al callar el olor el almacen
pierde tambien la direccion que el 70 % de las veces era verdad y
no tiene el gradiente de un paso que al gradiente le basta.
"""

from __future__ import annotations

from engine.nano_organism import OUTCOME_VALUE
from engine.nano_pruned import PrunedRelearnNanoStore
from engine.seed_organism import ACTIONS, Organism

MAGIC = b"TRST"


class TrustStoreOrganism(Organism):
    """El organismo almacen que aprende a no creer al olor."""

    def __init__(self, seed: int = 0, epsilon: float = 0.1,
                 store: PrunedRelearnNanoStore | None = None,
                 learn: bool = True, trust_sense: bool = True,
                 coarse: bool = True, smell_trust: float = 1.0):
        super().__init__(seed=seed, curiosity=0.0)
        self.epsilon = epsilon
        self.learn = learn
        self.trust_sense = trust_sense
        self.coarse = coarse
        self.smell_trust = smell_trust
        self.alphabet = 17 if coarse else 26
        self.action_base = 9 if coarse else 18
        self.outcome_base = 12 if coarse else 21
        self.store = store if store is not None else \
            PrunedRelearnNanoStore(alphabet=self.alphabet)

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True):
        """Un recien nacido que hereda almacen y confianza."""
        assert data[:4] == MAGIC, "no es un organismo con confianza"
        trust = data[4] / 100.0
        coarse = bool(data[5])
        trust_sense = bool(data[6])
        return cls(seed=seed, epsilon=epsilon, learn=learn,
                   coarse=coarse, trust_sense=trust_sense,
                   smell_trust=trust,
                   store=PrunedRelearnNanoStore.from_bytes(data[7:]))

    def to_bytes(self) -> bytes:
        if self.learn:
            self.store._write_rules()
        head = MAGIC + bytes([round(100 * self.smell_trust),
                              int(self.coarse), int(self.trust_sense)])
        return head + self.store.to_bytes()

    def _believed_dir(self, food_dir: int) -> int:
        if self.trust_sense and self.smell_trust <= 0.5:
            return 0
        return food_dir

    def _sense_symbol(self, sense: tuple) -> int:
        food_dir, near, harm_dir = sense
        believed = self._believed_dir(food_dir)
        if self.coarse:
            return (believed + 1) * 3 + (harm_dir + 1)
        return (believed + 1) * 6 + near * 3 + (harm_dir + 1)

    def _see(self, symbol: int) -> None:
        if self.learn:
            self.store.observe(symbol)
        else:
            self.store.history.append(symbol)
            if len(self.store.history) > 64:
                self.store.history = self.store.history[-64:]

    def _action_value(self, action: int) -> float:
        context = tuple(self.store.history[-2:]
                        + [self.action_base + action + 1])
        dist = self.store.predict(context)
        return sum(dist[self.outcome_base + i] * value
                   for i, value in enumerate(OUTCOME_VALUE))

    def act(self, sense: tuple) -> int:
        self._see(self._sense_symbol(sense))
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
        self.trace.clear()
        self._recent.clear()
        self._tried.clear()
        # la confianza en el olor: lo que acaba de pasar manda
        food_dir = sense[0]
        if self.trust_sense and food_dir != 0 and action != 0 \
                and approach != 0:
            smell_right = (action == food_dir) == (approach > 0)
            if smell_right:
                self.smell_trust = min(1.0, self.smell_trust * 2)
            else:
                self.smell_trust = max(1 / 16, self.smell_trust / 2)
        self._see(self.action_base + action + 1)
        outcome = 0 if ate else 1 if hurt else \
            2 if approach > 0 else 3 if approach < 0 else 4
        self._see(self.outcome_base + outcome)
        if self.learn and self.steps % 50 == 0:
            self.store._write_rules()

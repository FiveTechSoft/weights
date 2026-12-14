"""El hambre empuja a moverse (ronda 87).

Una frase: saciado manda el almacen; hambriento, quedarse
quieto deja de ganar por anunciar nada.

La 86 dejo medido que recordar la identidad de la baya evita
dolores (9,22 frente a 52,45 sin clase) pero el organismo se
muere de hambre evitando (supervivencia 1,7 %, aptitud -6,85
frente a -4,77 del gradiente solo): con la venenosa como baya
mas cercana, quedarse anuncia nada (0) y alejarse anuncia
alejarse (-0,1), y el valor de un paso prefiere esperar hasta
que el hambre mata. El hambre esta dentro de la membrana
desde la ronda 65 y hasta hoy no pesaba en la accion del
organismo almacen.

Esta pieza, sobre el IdentityStoreOrganism de la 86 sin tocar
clases 65-86, cambia una sola cosa al elegir: moverse suma
hambre * 0,3 al valor de la accion, la escala de alivio de la
huella de la 65 y el peso fuerte del gradiente de la 80, sin
constantes nuevas. Es la frase de la 66 --con hambre, no
comer es morir seguro-- pero empujando a moverse, no hacia el
olor: aqui lo sentido puede ser la venenosa, y nadie le dice
al organismo que clase es cual. El hambre es estado vivo del
cuerpo y no se serializa; la serializacion es la de la 86.
Todo lo demas es la 86: clase en el sentido, dolor a -2,
sorpresa de direccion, peso del gradiente segun la duda,
almacen de la 77 y byte de duda heredado.

Atribuciones declaradas: hambre_olor (la forma literal de la
66, hacia la direccion sentida suma hambre * 0,1),
alejarse_vale (alejarse vale 0 en vez de -0,1 en el valor
anunciado, la otra via que dejo la 86), base86 (hambre no
empuja) y sin_clase_hambre (la misma pieza sin guardar la
clase, sobre el organismo de la 85).

Medido en la ronda 87 (3720 pruebas, protocolo de la 86 sin
ablandar el mundo; protocolo de la 77 repetido): el hambre
mueve, pero no basta y cobra en dolores. En bayas el
candidato sobrevive 8,3 % (puerta 90 %), come 18,55 con
15,52 dolores y aptitud -8,32, por debajo del gradiente solo
(-4,77) y de base86 desde los mismos bytes (-5,55,
supervivencia 3,3 %, 10,88 comidas, 9,05 dolores): empuja a
moverse y a comer mas, pero tambien a dolerse mas. La
identidad sigue siendo la causa de evitar dolores (15,52
frente a 61,32 de sin_clase_hambre y 57,07 de
clase_revuelta, aptitudes -34,32 y -32,93), pero el heredero
queda por debajo del fresh en bayas (aptitud 12,08,
supervivencia 40 %, 19,02 comidas, 13,47 dolores) y la
herencia completa no pasa (valor200 -6,28 frente a -4,32).
hambre_olor es peor (-11,55: empuja hacia la venenosa) y
alejarse_vale se esconde muriendo pronto (supervivencia 0 %,
4,48 comidas, aptitud -2,88). Invertido no cruza
(supervivencia 45 %, aptitud -11,07). Nivel 4 queda en
97,43 comidas (puerta 100; nivel 5: 95,65, dolores
1,85/1,90, supervivencia 100 %), bytes entrenados 5345
(puerta 4096). No pierde la puerta de la 77 (estructurada
1,024, azar 3,381, bytes 1408, edicion 100 %, vueltas
0,442/0,181). Veredicto negativo bajo la puerta
pre-declarada: empujar a moverse sin direccion recordada no
convierte la cautela en vida; siguiente pieza, que el hambre
empuje hacia la clase recordada como buena o rebaje el precio
del dolor cuando quedarse mata, no solo que se mueva.
"""

from __future__ import annotations

from engine.nano_fitness import FitnessStoreOrganism
from engine.nano_identity import IdentityStoreOrganism
from engine.nano_organism import OUTCOME_VALUE
from engine.nano_pruned import PrunedRelearnNanoStore
from engine.nano_trust import MAGIC
from engine.seed_organism import ACTIONS


class HungerPushMixin:
    """El hambre pesa en la accion: moverse suma hambre * 0,3."""

    def __init__(self, *args, hunger_mode: str = "move",
                 away_value: float = -0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.hunger_mode = hunger_mode
        self.away_value = away_value

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   hunger_mode: str = "move",
                   away_value: float = -0.1, **kwargs):
        """Un recien nacido que hereda almacen y duda, con hambre."""
        assert data[:4] == MAGIC, "no es un organismo con confianza"
        assert len(data) > 8, "faltan los bytes de la herencia"
        org = cls(seed=seed, epsilon=epsilon, learn=learn,
                  hunger_mode=hunger_mode, away_value=away_value,
                  store=PrunedRelearnNanoStore.from_bytes(data[7:-1]),
                  **kwargs)
        org.surprise = data[-1] / 255.0
        return org

    def _hunger_bonus(self, action: int, sense: tuple) -> float:
        """Cuanto empuja el hambre a esta accion, segun el brazo."""
        if self.hunger_mode == "move" and action != 0:
            return self.hunger * 0.3
        if self.hunger_mode == "smell" and sense[0] != 0 \
                and action == sense[0]:
            return self.hunger * 0.1
        return 0.0

    def _action_value(self, action: int) -> float:
        if self.away_value == OUTCOME_VALUE[3]:
            return super()._action_value(action)
        # atribucion alejarse_vale: alejarse no castiga
        context = tuple(self.store.history[-2:]
                        + [self.action_base + action + 1])
        dist = self.store.predict(context)
        values = (OUTCOME_VALUE[0], -self.pain_value,
                  OUTCOME_VALUE[2], self.away_value,
                  OUTCOME_VALUE[4])
        return sum(dist[self.outcome_base + i] * value
                   for i, value in enumerate(values))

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
                  + self._hunger_bonus(action, sense)
                  for action in ACTIONS]
        best = max(values)
        tied = [action for action, value in zip(ACTIONS, values)
                if value >= best - 1e-12]
        return self._rng.choice(tied)


class HungryIdentityStoreOrganism(HungerPushMixin,
                                  IdentityStoreOrganism):
    """Identidad 86 con el hambre empujando a moverse."""


class HungryFitnessStoreOrganism(HungerPushMixin,
                                 FitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase_hambre."""

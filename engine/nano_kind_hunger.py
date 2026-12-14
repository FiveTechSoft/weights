"""El hambre empuja segun la clase recordada (ronda 88).

Una frase: saciado manda el almacen; hambriento, el hambre
amplifica lo que el almacen recuerda de lo sentido.

La 87 dejo medido que empujar a moverse sin direccion
recordada convierte la cautela en comidas y en dolores, no en
vida (bayas: supervivencia 8,3 %, aptitud -8,32 frente a
-4,77 del gradiente solo). Esta pieza, sobre el organismo de
la 87 sin tocar clases 65-87, cambia una sola cosa al elegir:
el valor recordado de lo sentido es v = P(comer) - 2*P(doler),
leido de la distribucion que el almacen anuncia para moverse
hacia lo sentido en el contexto actual, y el hambre lo
amplifica con direccion: hacia lo sentido suma hambre * v,
en contra suma -hambre * v, quedarse nada. El 2 es el precio
del dolor de la 85; sin constantes nuevas y sin que nadie
diga que clase es cual. Si lo sentido anuncia comer, el
hambre tira hacia ello; si anuncia doler, empuja alejandose,
que en el anillo es tambien acercarse a la otra baya por el
otro lado. Si el almacen no anuncia ni comer ni doler, el
hambre no empuja: no inventa direccion. El hambre y v son
estado vivo y no se serializan; la serializacion es la de la
86/87. Todo lo demas es la 87: clase en el sentido, dolor a
-2, sorpresa de direccion, peso del gradiente segun la duda,
almacen de la 77 y byte de duda heredado.

Atribuciones declaradas: base87 (el hambre empuja a moverse
sin direccion), base86 (el hambre no empuja), dolor_rebaja
(la otra via que dejo la 87: el precio del dolor en la accion
se rebaja con el hambre, dolor * (1 - hambre), sin empuje) y
sin_clase (la misma pieza sin guardar la clase, sobre el
organismo de la 85).

Medido en la ronda 88 (3720 pruebas, protocolo de la 86/87
sin ablandar el mundo; protocolo de la 77 repetido): la
direccion recordada, en esta forma, no basta y el candidato
se muere entero en bayas. Supervivencia 0 % (puerta 90 %),
9,28 comidas, 7,28 dolores, aptitud -5,28, por debajo del
gradiente solo (-4,77) aunque por encima de sin_clase
(-37,82, 61,72 dolores) y clase_revuelta (-32,63): la
identidad sigue evitando dolores, pero amplificar v con el
hambre no convierte la cautela en vida, y entrenar con la
pieza deja un almacen peor (base86 desde los mismos bytes:
supervivencia 3,3 %, aptitud -7,98; base87: 25 %, -5,62). La
atribucion dolor_rebaja, desde los mismos bytes, si se mueve:
supervivencia 60 %, 38,52 comidas, 33,10 dolores, aptitud
2,32, por encima del gradiente solo; rebajar el precio del
dolor cuando quedarse mata compra vida pagando dolores, como
dolor1 en la 86 pero solo con hambre. El heredero queda bajo
el fresh en bayas (aptitud 14,88, supervivencia 26,7 %) y la
herencia completa no pasa (valor200 -4,02 frente a -2,02;
dolores200 5,30 frente a 3,93). Invertido no cruza
(supervivencia 18,3 %, aptitud -20,73). Nivel 4 queda en
96,97 comidas (puerta 100; nivel 5: 95,08, dolores
1,68/1,68, supervivencia 100 % en ambos) y bytes entrenados
5327 (puerta 4096). No pierde la puerta de la 77
(estructurada 1,024, azar 3,381, bytes 1408, edicion 100 %,
vueltas 0,442/0,181). Veredicto negativo bajo la puerta
pre-declarada. Siguiente pieza que pide: declarar
dolor_rebaja como candidato y entrenar con el precio del
dolor cayendo con el hambre, midiendo si la vida que compra
se hereda y a que coste en dolores.
"""

from __future__ import annotations

from engine.nano_hunger import (HungryFitnessStoreOrganism,
                                HungryIdentityStoreOrganism)
from engine.nano_organism import OUTCOME_VALUE
from engine.nano_pruned import PrunedRelearnNanoStore
from engine.nano_trust import MAGIC


class KindHungerMixin:
    """El hambre amplifica la clase recordada, con direccion."""

    def __init__(self, *args, hunger_mode: str = "kind",
                 pain_hunger: bool = False, **kwargs):
        super().__init__(*args, hunger_mode=hunger_mode, **kwargs)
        self.pain_hunger = pain_hunger
        self._kind_cache: tuple | None = None
        self._kind_value = 0.0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   hunger_mode: str = "kind",
                   pain_hunger: bool = False, **kwargs):
        """Un recien nacido que hereda almacen y duda, con hambre."""
        assert data[:4] == MAGIC, "no es un organismo con confianza"
        assert len(data) > 8, "faltan los bytes de la herencia"
        org = cls(seed=seed, epsilon=epsilon, learn=learn,
                  hunger_mode=hunger_mode, pain_hunger=pain_hunger,
                  store=PrunedRelearnNanoStore.from_bytes(data[7:-1]),
                  **kwargs)
        org.surprise = data[-1] / 255.0
        return org

    def remembered_value(self, sense: tuple) -> float:
        """v = P(comer) - 2*P(doler) hacia lo sentido, segun el almacen.

        Se lee de la distribucion anunciada para moverse hacia
        lo sentido en el contexto actual; acercarse y alejarse
        no entran, porque la clase decide comer o doler, no la
        direccion de un paso. Sin direccion sentida, v = 0.
        """
        if sense[0] == 0:
            return 0.0
        key = (self.steps, tuple(self.store.history[-2:]), sense[0])
        if self._kind_cache != key:
            context = tuple(self.store.history[-2:]
                            + [self.action_base + sense[0] + 1])
            # sin evidencia en el almacen no hay direccion que
            # inventar: la distribucion uniforme no es memoria
            evidence = sum(self.store.counts[3].get(context, ())) \
                + sum(self.store.counts[2].get(context[-2:], ()))
            if evidence == 0:
                self._kind_value = 0.0
                self._kind_cache = key
                return self._kind_value
            dist = self.store.predict(context)
            self._kind_value = dist[self.outcome_base] \
                - self.pain_value * dist[self.outcome_base + 1]
            self._kind_cache = key
        return self._kind_value

    def _hunger_bonus(self, action: int, sense: tuple) -> float:
        """Cuanto empuja el hambre a esta accion, segun el brazo."""
        if self.hunger_mode == "kind":
            if sense[0] == 0 or action == 0:
                return 0.0
            value = self.remembered_value(sense)
            return self.hunger * value if action == sense[0] \
                else -self.hunger * value
        return super()._hunger_bonus(action, sense)

    def _action_value(self, action: int) -> float:
        if not self.pain_hunger:
            return super()._action_value(action)
        # atribucion dolor_rebaja: hambriento, el dolor se rebaja
        context = tuple(self.store.history[-2:]
                        + [self.action_base + action + 1])
        dist = self.store.predict(context)
        pain = self.pain_value * (1.0 - self.hunger)
        values = (OUTCOME_VALUE[0], -pain) + OUTCOME_VALUE[2:]
        return sum(dist[self.outcome_base + i] * value
                   for i, value in enumerate(values))


class KindHungryIdentityStoreOrganism(KindHungerMixin,
                                      HungryIdentityStoreOrganism):
    """Identidad 86 con el hambre empujando segun la clase."""


class KindHungryFitnessStoreOrganism(KindHungerMixin,
                                     HungryFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

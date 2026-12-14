"""La clase cruza la membrana: dos bayas (ronda 86).

Una frase: lo sentido tiene identidad, y recordarla debe pagar
en aptitud, no solo en comidas.

La 85 dejo medido que en los mundos 4/5 el gradiente solo ya
es casi optimo en aptitud: seguir el cambio y huir siempre no
deja hueco que el almacen llene en aptitud. Esta ronda pone un
mundo simple donde el gradiente no basta porque lo que importa
no es el cambio de un paso sino la clase de lo sentido: dos
bayas en un anillo, una que alimenta y una venenosa, y lo que
cruza la membrana es la direccion de la mas cercana y su clase.
La clase se siente igual para todos; el gradiente solo recibe
el mismo sentido y no tiene memoria para usarla. Nadie le dice
al almacen que clase es la venenosa: lo aprende viviendo, y el
brazo invertido comprueba que aprende el significado.

La pieza, sobre el FitnessStoreOrganism de la 85 sin tocar
clases 65-85, cambia una sola cosa: el simbolo de lo sentido
guarda la clase (segundo hueco) cuando no hay peligro sentido.
Seis simbolos sin peligro (direccion x clase) y seis con
peligro (direccion x lado del peligro; la clase no cruza
cuando el peligro manda): 12 simbolos de sentido, alfabeto 20
en vez de 17. En los mundos 1-5 el segundo hueco es "cerca".
Todo lo demas es la 85: sorpresa de direccion, peso del
gradiente segun la duda, dolor a -2, almacen de la 77 y byte
de duda heredado. Sin constantes nuevas.

Medido en la ronda 86 (3480 pruebas, entrenamiento mixto
niveles 2/bayas/3/bayas/4/5, brazos candidato/dolor1/
sin_clase/clase_revuelta/fresh/gradiente e invertido;
protocolo de la 77 repetido): la clase si se usa y si es la
causa, pero el organismo se muere de hambre evitando. En
bayas el candidato come 10,75 con 9,22 dolores y aptitud
-6,85, muy por encima de sin_clase (-27,50, 52,45 dolores)
y de clase_revuelta (-31,58, 62,93 dolores), pero por
debajo del gradiente solo (-4,77) y con supervivencia de
solo 1,7 %: con la venenosa como baya mas cercana,
quedarse quieto anuncia nada (0) y alejarse anuncia
alejarse (-0,1), asi que el valor de un paso prefiere
esperar y el hambre mata; dolor1 vive mas (60 %) comiendo
64,58 y doliendose 60,45, con peor aptitud (-26,32). El
mundo declarado es letal para todos (gradiente y fresh
sobreviven 0 %). Invertido no cruza (-19,37 frente a
-4,77), herencia en bayas no pasa (valor200 -4,68 frente
a -2,23 del fresh), nivel 4 queda en 97,67 comidas
(puerta 100; nivel 5: 95,32, dolores 1,78/1,85,
supervivencia 100 %), bytes entrenados 5246 (puerta
4096): guardar la clase tambien guarda "cerca" en los
mundos viejos y el alfabeto 20 cuesta sitio. No pierde la
puerta de la 77 (estructurada 1,024, azar 3,381, bytes
1408, edicion 100 %, vueltas 0,442/0,181). Veredicto
negativo bajo la puerta pre-declarada: recordar la
identidad evita dolores, pero sin que el hambre pese en
la accion el organismo prefiere no moverse y se muere;
siguiente pieza: que el hambre empuje cuando quedarse
mata, como en la ronda 66, o valorar alejarse de la
venenosa como acercarse a la buena.
"""

from __future__ import annotations

import random

from engine.nano_fitness import FitnessStoreOrganism
from engine.nano_pruned import PrunedRelearnNanoStore
from engine.seed_organism import Organism


class IdentityWorld:
    """Dos bayas en un anillo: una alimenta, una es venenosa.

    Lo que cruza la membrana: (direccion de la baya mas cercana,
    clase de esa baya, peligro = 0). La clase venenosa es
    poison_kind (1 por defecto; 0 en el mundo invertido). Con
    shuffle_kind la clase sentida es azar en cada latido, aunque
    la venenosa sigue doliendo: control de atribucion.
    """

    def __init__(self, seed: int = 0, size: int = 21,
                 poison_kind: int = 1, shuffle_kind: bool = False):
        self.size = size
        self.poison_kind = poison_kind
        self.shuffle_kind = shuffle_kind
        self._rng = random.Random(seed + 86000)
        self.pos = size // 2
        self.good = self._place()
        self.poison = self._place(exclude=self.good)
        self._tick = 0

    def _place(self, exclude: int | None = None) -> int:
        while True:
            side = self._rng.choice((-1, 1))
            spot = (self.pos + side * self._rng.randint(4, 8)) \
                % self.size
            if spot != exclude and spot != self.pos:
                return spot

    def _nearest(self) -> tuple[int, int, int]:
        """(posicion, clase, distancia) de la baya mas cercana."""
        options = []
        for spot, kind in ((self.good, 1 - self.poison_kind),
                           (self.poison, self.poison_kind)):
            east = (spot - self.pos) % self.size
            dist = min(east, self.size - east)
            options.append((dist, spot, kind))
        dist, spot, kind = min(options)
        return spot, kind, dist

    def sense(self) -> tuple:
        spot, kind, _ = self._nearest()
        east = (spot - self.pos) % self.size
        direction = 0 if east == 0 else \
            (1 if east <= self.size // 2 else -1)
        if self.shuffle_kind:
            kind = self._rng.randrange(2)
        return (direction, kind, 0)

    def step(self, organism: Organism) -> None:
        sense = self.sense()
        action = organism.act(sense)
        spot, _, dist_before = self._nearest()
        self.pos = (self.pos + action) % self.size
        east = (spot - self.pos) % self.size
        dist_after = min(east, self.size - east)
        approach = (dist_after < dist_before) - \
            (dist_after > dist_before)
        ate = self.pos == self.good
        hurt = self.pos == self.poison
        organism.live_one_step(sense, action, ate, hurt, approach)
        if ate:
            self.good = self._place(exclude=self.poison)
        if hurt:
            self.poison = self._place(exclude=self.good)
        self._tick += 1


class IdentityStoreOrganism(FitnessStoreOrganism):
    """El organismo de la 85 que guarda la clase de lo sentido."""

    def __init__(self, seed: int = 0, epsilon: float = 0.1,
                 store: PrunedRelearnNanoStore | None = None,
                 learn: bool = True, pain_value: float = 2.0,
                 hard_flee: bool = False):
        super().__init__(seed=seed, epsilon=epsilon, store=store,
                         learn=learn, pain_value=pain_value,
                         hard_flee=hard_flee)
        self.alphabet = 20
        self.action_base = 12
        self.outcome_base = 15
        if store is None:
            self.store = PrunedRelearnNanoStore(alphabet=self.alphabet)

    def _sense_symbol(self, sense: tuple) -> int:
        food_dir, kind, harm_dir = sense
        if harm_dir == 0:
            # sin peligro, la clase cruza la membrana
            return (food_dir + 1) * 2 + (1 if kind else 0)
        # con peligro, el peligro manda y la clase no cruza
        return 6 + (food_dir + 1) * 2 + (1 if harm_dir > 0 else 0)

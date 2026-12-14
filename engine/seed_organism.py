"""El primer organismo (ronda 65, roadmap seccion 21).

Eres el primer organismo vivo, tan simple que interacciona y empieza
a adquirir conocimiento. Observa, interactua y aprende. Y repite.

Todo lo que hay aqui se puede decir como lo diria un organismo minimo:

- Una membrana. Dentro, el hambre. Fuera, el mundo. Solo cruzan dos
  cosas: lo que siente (olor a comida a un lado o al otro, peligro
  cerca) y lo que hace (moverse hacia un lado, hacia el otro, o
  quedarse quieto).
- El hambre crece con el tiempo. Comer la sacia. El dano duele y
  aumenta el hambre. Si el hambre llega al limite, muere.
- Una huella. Tras cada interaccion queda en su memoria que paso
  cuando, sintiendo eso, hizo eso: cuanto alivio o cuanto dolor vino.
  La proxima vez que sienta lo mismo, hara lo que le alivio.
- Curiosidad. Lo que nunca ha probado, lo prueba.

Nada mas. Sin gradiente, sin corpus, sin donante, sin lenguaje.
El conocimiento no se le mete: queda como huella de haber vivido.
"""

from __future__ import annotations

import random

ACTIONS = (-1, 0, 1)  # alejarse a un lado, quedarse, ir al otro


class Organism:
    """Un ser minimo: siente, se mueve, come o duele, y recuerda."""

    def __init__(self, seed: int = 0, curiosity: float = 0.05):
        self.hunger = 0.3          # dentro de la membrana
        self.alive = True
        self.meals = 0
        self.pains = 0
        self.steps = 0
        self.curiosity = curiosity
        self._rng = random.Random(seed)
        # La huella: (lo que sentia, lo que hizo) -> [alivio total, veces]
        self.trace: dict[tuple, list] = {}
        # Lo que acaba de hacer, aun fresco: si ahora come o duele,
        # el alivio o el dolor tiñe esos pasos recientes, mas el
        # ultimo, menos los de antes. Asi sabe que camino le alimento.
        self._recent: list[tuple] = []
        self._tried: set = set()

    def act(self, sense: tuple) -> int:
        """Siente el mundo y se mueve. Lo no probado se prueba."""
        untried = [a for a in ACTIONS if (sense, a) not in self._tried]
        if untried and self._rng.random() < 0.3:
            return self._rng.choice(untried)
        if self._rng.random() < self.curiosity:
            return self._rng.choice(ACTIONS)
        # Hace lo que mas alivio le trajo cuando sintio esto.
        best, best_relief = 0, None
        for a in ACTIONS:
            entry = self.trace.get((sense, a))
            # Lo que aun no le ha dado ni alivio ni dolor, lo imagina
            # bueno: la esperanza del organismo que aun no sabe.
            relief = self._value(0.0 if entry is None else entry[0],
                                 sense, a)
            if best_relief is None or relief > best_relief:
                best, best_relief = a, relief
        return best

    def _value(self, relief: float, sense: tuple, action: int) -> float:
        """Cuanto pesa una huella al elegir. En la ronda 65, lo que es."""
        return relief

    def live_one_step(self, sense: tuple, action: int,
                      ate: bool, hurt: bool, approach: int = 0) -> None:
        """El mundo responde: come, duele, o nada. Y queda la huella."""
        before = self.hunger
        self.hunger += 0.005        # el tiempo da hambre
        if ate:
            self.hunger = 0.0      # saciedad
            self.meals += 1
        if hurt:
            self.hunger += 0.15    # el dano duele
            self.pains += 1
        self.hunger = min(self.hunger, 1.0)
        if self.hunger >= 1.0:
            self.alive = False
        self._tried.add((sense, action))
        self._recent.append((sense, action))
        self._recent = self._recent[-10:]
        # Es la senal con la que una bacteria sigue un gradiente.
        # Acercarse al olor alivia ya, y solo tiñe el paso que lo hizo.
        if approach != 0:
            entry = self.trace.setdefault((sense, action), [0.0, 0])
            entry[0] += 0.3 * (0.1 * approach - entry[0])
            entry[1] += 1
        event = (before if ate else 0.0) - (0.15 if hurt else 0.0)
        if event != 0.0:
            for age, (s, a) in enumerate(reversed(self._recent)):
                entry = self.trace.setdefault((s, a), [0.0, 0])
                # La huella se refresca: lo reciente pesa mas que lo viejo.
                entry[0] += 0.3 * (event * (0.7 ** age) - entry[0])
                entry[1] += 1
        self.steps += 1


class HungryOrganism(Organism):
    """El siguiente paso (ronda 66): el hambre ensena a arriesgar.

    La ronda 65 aprendio la cautela pero no a vivir: junto al peligro
    evito el dolor y se quedo sin comer. Todo ser vivo hace esto otro:
    saciado, manda la huella; hambriento, manda cada vez mas la nariz,
    porque no comer es morir seguro. Una sola frase: con hambre, el
    olor tira mas fuerte. Moverse hacia el olor suma hambre por 0,1,
    la escala de alivio por acercarse que ya usa desde la ronda 65;
    sin constantes nuevas. (La primera forma probada, que la huella
    de dolor pesara en proporcion a lo saciado, era matematicamente
    inerte: escalar todas las huellas negativas por el mismo factor
    no cambia que accion gana. Cifras identicas, declarado.)

    El tiron del olor no es una constante en el codigo: es un rasgo
    del organismo, heredable y mutable, para que pueda evolucionar
    o mutar adaptativamente cuando el mundo cambie (Antonio). Hoy
    vale 0,1 en todos; manana, un hijo parecido pero no igual puede
    tirar mas o menos fuerte, y el mundo dira cual vive.
    """

    def __init__(self, seed: int = 0, curiosity: float = 0.05,
                 smell_pull: float = 0.1):
        super().__init__(seed=seed, curiosity=curiosity)
        self.smell_pull = smell_pull  # cuanto tira el olor con hambre

    def _value(self, relief: float, sense: tuple, action: int) -> float:
        if sense[0] != 0 and action == sense[0]:
            return relief + self.hunger * self.smell_pull
        return relief

    def mutate(self, amount: float = 0.02) -> "HungryOrganism":
        """Un hijo parecido, no igual: el rasgo cambia un poco."""
        pull = max(0.0, self.smell_pull
                   + self._rng.uniform(-amount, amount))
        return HungryOrganism(seed=self._rng.randrange(1 << 30),
                              curiosity=self.curiosity, smell_pull=pull)


class RandomMover(Organism):
    """Control: se mueve al azar, sin huella."""

    def act(self, sense: tuple) -> int:
        return self._rng.choice(ACTIONS)


class ReflexMover(Organism):
    """Control: reflejo puro, siempre hacia el olor, sin memoria."""

    def act(self, sense: tuple) -> int:
        return sense[0] if sense[0] != 0 else self._rng.choice((-1, 1))


class World:
    """Un mundo minimo en una linea: comida a un lado, peligro a veces.

    sense() es lo unico que cruza la membrana hacia dentro:
    (olor a comida: -1 izquierda, 0 aqui, 1 derecha;
     peligro cerca: -1, 0, 1). El organismo no ve el mundo entero.
    """

    def __init__(self, level: int, seed: int = 0, size: int = 21):
        self.level = level
        self.size = size
        self._rng = random.Random(seed + 1000 * level)
        self.pos = size // 2
        self.food = self._place_food(first=True)
        self.harm = None
        self._tick = 0
        self._side = 1

    def _place_food(self, first: bool = False) -> int:
        if self.level == 1:
            return (self.pos + 6) % self.size  # siempre al este
        if self.level == 3 and not first:
            self._side = -self._side        # cambia de lado tras comer
            return (self.pos + self._side * 6) % self.size
        side = self._rng.choice((-1, 1))
        return (self.pos + side * self._rng.randint(4, 8)) % self.size

    def sense(self) -> tuple:
        # Mundo en anillo: el este es dar la vuelta por la derecha.
        east = (self.food - self.pos) % self.size
        food_dir = 0 if east == 0 else (1 if east <= self.size // 2 else -1)
        if self.level == 5 and self._rng.random() < 0.3:
            food_dir = -food_dir            # el olor miente a veces
        harm_dir = 0
        if self.harm is not None:
            east = (self.harm - self.pos) % self.size
            if east == 0:
                harm_dir = 0
            elif east <= 2:
                harm_dir = 1
            elif east >= self.size - 2:
                harm_dir = -1
        near = 1 if min(east, self.size - east) <= 2 else 0
        return (food_dir, near, harm_dir)

    def step(self, organism: Organism) -> None:
        """Un latido: siente, se mueve, el mundo responde."""
        sense = self.sense()
        action = organism.act(sense)
        dist_before = min((self.food - self.pos) % self.size,
                          (self.pos - self.food) % self.size)
        self.pos = (self.pos + action) % self.size
        dist_after = min((self.food - self.pos) % self.size,
                         (self.pos - self.food) % self.size)
        approach = (dist_after < dist_before) - (dist_after > dist_before)
        ate = self.pos == self.food
        hurt = self.harm is not None and self.pos == self.harm
        organism.live_one_step(sense, action, ate, hurt, approach)
        if ate:
            self.food = self._place_food()
        self._tick += 1
        if self.level >= 4:
            # Un peligro patrulla junto a la comida, va y viene.
            offset = 2 if (self._tick // 6) % 2 == 0 else -2
            self.harm = (self.food + offset) % self.size


def live_in_world(organism: Organism, level: int, steps: int = 1000,
                  seed: int = 0) -> dict:
    """Vivir: observar, interactuar, aprender. Y repetir.

    Devuelve si sobrevivio, cuantas veces comio, cuanto le dolio y
    cuantos pasos tardo por comida en la primera y segunda mitad
    (si baja, ha aprendido; si no, solo ha tenido suerte).
    """
    world = World(level=level, seed=seed)
    meal_steps = []
    last_meal = 0
    for t in range(1, steps + 1):
        meals_before = organism.meals
        world.step(organism)
        if organism.meals > meals_before:
            meal_steps.append(t - last_meal)
            last_meal = t
        if not organism.alive:
            break
    half = len(meal_steps) // 2
    first = meal_steps[:half] or meal_steps
    second = meal_steps[half:] or meal_steps
    # Observar al observador (ronda 66): como aprende durante la vida,
    # pasos por comida en cuartos, no solo en mitades.
    quarters = []
    for q in range(4):
        chunk = meal_steps[q * len(meal_steps) // 4:
                           (q + 1) * len(meal_steps) // 4]
        quarters.append((sum(chunk) / len(chunk)) if chunk else None)
    return {
        "alive": organism.alive,
        "steps_lived": organism.steps,
        "meals": organism.meals,
        "pains": organism.pains,
        "steps_per_meal_first": (sum(first) / len(first)) if first else None,
        "steps_per_meal_second": (sum(second) / len(second)) if second else None,
        "steps_per_meal_quarters": quarters,
        "trace_size": len(organism.trace),
    }

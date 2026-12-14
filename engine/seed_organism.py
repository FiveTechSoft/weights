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


class GradientOrganism(Organism):
    """El algoritmo basico ganador (ronda 67): comparar ahora con antes.

    De 30 posibilidades verificadas en los mundos 1-5, la mas efectiva
    entre las simples fue esta, la de la bacteria: repite si te
    acercaste, gira si te alejaste, huye del peligro sentido. No cree
    al olor, cree a lo que acaba de pasar; por eso atraviesa el olor
    mentiroso y no se hace dano. Sin tabla, sin huella larga: memoria
    de un paso.

    En un mundo sin direccion de olor, solo intensidad, compara la
    intensidad de ahora con un nivel interno que persigue lentamente
    lo sentido, como la metilacion de E. coli: responde al cambio,
    no a lo absoluto, y vuelve a su ritmo tras cualquier salto de
    escala. Medido en la ronda 67, el nivel interno no aporto frente
    a comparar solo con el paso anterior (5/10 y 22,4 comidas frente
    a 4/10 y 30,7 en el mundo sin direccion): queda retirado como
    defecto y solo como variante declarada (methylation=True). La velocidad de adaptacion y la banda muerta
    son rasgos heredables y mutables, para evolucionar adaptativamente.
    """

    def __init__(self, seed: int = 0, adapt_rate: float = 0.2,
                 deadband: float = 0.02, methylation: bool = False,
                 smell_pull: float = 0.0, flee_weight: float = 1.0,
                 persist: float = 0.0):
        super().__init__(seed=seed, curiosity=0.0)
        self.adapt_rate = adapt_rate    # cuanto persigue el nivel interno
        self.deadband = deadband        # cambio relativo que ni fu ni fa
        self.methylation = methylation
        # Pesos simples (ronda 68), defectos = conducta de la 67:
        self.smell_pull = smell_pull    # cuanto tira el olor (0: nada)
        self.flee_weight = flee_weight  # cuanto huye (1: siempre)
        self.persist = persist          # pasos malos que aguanta (0)
        self._dir = 1
        self._last_approach = 0
        self._bad_streak = 0
        self._level = None              # nivel interno (metilacion)
        self._last_intensity = None

    def _maybe_turn(self, worse: bool) -> None:
        """Gira si empeora mas pasos seguidos de los que aguanta."""
        if worse:
            self._bad_streak += 1
            if self._bad_streak > self.persist:
                self._dir = -self._dir
                self._bad_streak = 0
        else:
            self._bad_streak = 0

    def _flees(self, harm_dir: int) -> bool:
        # Con hambre extrema y poco miedo, arriesga junto al peligro.
        return harm_dir != 0 and self.flee_weight >= self.hunger

    def act(self, sense: tuple) -> int:
        if len(sense) == 3:
            # Mundos 1-5: (olor, cerca, peligro). Lo que acaba de pasar.
            self._maybe_turn(self._last_approach < 0)
            if self._flees(sense[2]):
                return -sense[2]
            if sense[0] != 0 and self.smell_pull > 0 \
                    and self._rng.random() < self.smell_pull:
                return sense[0]         # la nariz tira
            return self._dir
        # Mundo sin direccion: (intensidad, peligro). Solo el cambio.
        intensity, harm_dir = sense
        if self._level is None:
            self._level = intensity
            self._last_intensity = intensity
        reference = self._level if self.methylation \
            else self._last_intensity
        change = (intensity - reference) / max(reference, 1e-9)
        self._maybe_turn(change < -self.deadband)
        self._level += self.adapt_rate * (intensity - self._level)
        self._last_intensity = intensity
        if self._flees(harm_dir):
            return -harm_dir
        return self._dir

    def live_one_step(self, sense: tuple, action: int,
                      ate: bool, hurt: bool, approach: int = 0) -> None:
        super().live_one_step(sense, action, ate, hurt, approach)
        self._last_approach = approach
        if action != 0:
            self._dir = action

    def traits(self) -> dict:
        """Los cinco rasgos heredables, en una frase cada uno."""
        return {"adapt_rate": self.adapt_rate, "deadband": self.deadband,
                "smell_pull": self.smell_pull,
                "flee_weight": self.flee_weight, "persist": self.persist}

    def clone(self) -> "GradientOrganism":
        """Un hijo igual en rasgos, con otra suerte."""
        return GradientOrganism(
            seed=self._rng.randrange(1 << 30),
            methylation=self.methylation, **self.traits())

    def mutate(self, amount: float = 0.05) -> "GradientOrganism":
        """Un hijo parecido, no igual: los rasgos cambian un poco."""
        u = self._rng.uniform
        return GradientOrganism(
            seed=self._rng.randrange(1 << 30),
            adapt_rate=min(0.9, max(0.01,
                                    self.adapt_rate + u(-amount, amount))),
            deadband=min(0.2, max(0.0, self.deadband
                                  + u(-amount / 5, amount / 5))),
            methylation=self.methylation,
            smell_pull=min(1.0, max(0.0,
                                    self.smell_pull + u(-amount, amount))),
            flee_weight=min(1.0, max(0.0,
                                     self.flee_weight + u(-amount, amount))),
            persist=min(4.0, max(0.0,
                                 self.persist + u(-amount * 4, amount * 4))))


class AbsoluteSmellOrganism(GradientOrganism):
    """Control: cree al olor absoluto, no al cambio.

    Sigue mientras la intensidad supera un umbral fijo; si no, gira.
    Si el mundo cambia la escala del olor, su umbral deja de decir
    nada: es el organismo sin adaptacion, para comparar.
    """

    def __init__(self, seed: int = 0, threshold: float = 0.15):
        super().__init__(seed=seed)
        self.threshold = threshold

    def act(self, sense: tuple) -> int:
        intensity, harm_dir = sense
        if intensity < self.threshold:
            self._dir = -self._dir
        if harm_dir != 0:
            return -harm_dir
        return self._dir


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


class IntensityWorld:
    """Mundo sin direccion de olor (ronda 67): quitar ayudas.

    Una linea con paredes. Solo cruza la membrana la intensidad del
    olor, escala/(1+distancia) con ruido, y el peligro cercano. Nadie
    le dice a que lado esta la comida: tiene que descubrirlo
    comparando ahora con antes. La escala cambia x10 a mitad de vida
    y x0,1 despues, como un mundo que de pronto huele mas fuerte o
    mas debil sin que la comida se mueva.
    """

    def __init__(self, seed: int = 0, size: int = 41):
        self.size = size
        self._rng = random.Random(seed + 7000)
        self.pos = size // 2
        self.food = self._place_food()
        self.harm = None
        self._tick = 0

    def _place_food(self) -> int:
        side = self._rng.choice((-1, 1))
        dist = self._rng.randint(6, 14)
        return min(self.size - 1, max(0, self.pos + side * dist))

    def _scale(self) -> float:
        if self._tick < 500:
            return 1.0
        if self._tick < 750:
            return 10.0
        return 0.1

    def sense(self) -> tuple:
        dist = abs(self.food - self.pos)
        intensity = self._scale() / (1 + dist)
        intensity *= self._rng.uniform(0.8, 1.2)   # el aire tiembla
        harm_dir = 0
        if self.harm is not None and 0 < abs(self.harm - self.pos) <= 2:
            harm_dir = 1 if self.harm > self.pos else -1
        return (intensity, harm_dir)

    def step(self, organism: Organism) -> None:
        sense = self.sense()
        action = organism.act(sense)
        dist_before = abs(self.food - self.pos)
        self.pos = min(self.size - 1, max(0, self.pos + action))
        dist_after = abs(self.food - self.pos)
        approach = (dist_after < dist_before) - (dist_after > dist_before)
        ate = self.pos == self.food
        hurt = self.harm is not None and self.pos == self.harm
        organism.live_one_step(sense, action, ate, hurt, approach)
        if ate:
            self.food = self._place_food()
        self._tick += 1
        offset = 2 if (self._tick // 6) % 2 == 0 else -2
        self.harm = min(self.size - 1, max(0, self.food + offset))


def live_in_intensity_world(organism: Organism, steps: int = 1000,
                            seed: int = 0) -> dict:
    """Vivir sin direccion: solo intensidad que cambia de escala."""
    world = IntensityWorld(seed=seed)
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
    return {
        "alive": organism.alive,
        "steps_lived": organism.steps,
        "meals": organism.meals,
        "pains": organism.pains,
        "steps_per_meal_first": (sum(first) / len(first)) if first else None,
        "steps_per_meal_second": (sum(second) / len(second)) if second else None,
    }


def _fitness(result: dict) -> float:
    """Comer manda, dolerse cuesta, morir cuesta mas."""
    return result["meals"] - 2 * result["pains"] \
        + (50 if result["alive"] else 0)


def evolve_population(schedule: list, seed: int = 0, population: int = 16,
                      steps: int = 500, selection: bool = True,
                      mutation: bool = True) -> dict:
    """Seleccion sobre rasgos mutables (ronda 68), entre generaciones.

    schedule: mundo de cada generacion, ("nivel", 1-5) o
    ("intensidad",). La poblacion inicial nace con variacion de pie
    (rangos declarados en round68/PLAN.md); cada generacion vive,
    la mitad mejor son padres, los 2 mejores pasan tal cual y el
    resto son hijos mutados (o copias, o de padres al azar, segun
    los controles). Lo aprendido no esta en un individuo: esta en
    que rasgos quedan cuando el mundo ha seleccionado.
    """
    rng = random.Random(seed + 68000)
    pop = [GradientOrganism(
        seed=rng.randrange(1 << 30),
        adapt_rate=rng.uniform(0.02, 0.6), deadband=rng.uniform(0, 0.1),
        smell_pull=rng.uniform(0, 0.6), flee_weight=rng.uniform(0.3, 1),
        persist=rng.uniform(0, 2)) for _ in range(population)]
    history = []
    for gen, world_spec in enumerate(schedule):
        results = []
        for slot, org in enumerate(pop):
            world_seed = seed * 100000 + gen * 1000 + slot
            if world_spec[0] == "intensidad":
                res = live_in_intensity_world(org, steps=steps,
                                              seed=world_seed)
            else:
                res = live_in_world(org, level=world_spec[1],
                                    steps=steps, seed=world_seed)
            results.append(res)
        history.append({
            "generation": gen, "world": world_spec,
            "meals": sum(r["meals"] for r in results) / population,
            "pains": sum(r["pains"] for r in results) / population,
            "alive": sum(r["alive"] for r in results) / population,
            "fitness": sum(_fitness(r) for r in results) / population,
            "traits": {k: sum(o.traits()[k] for o in pop) / population
                       for k in pop[0].traits()},
        })
        if gen == len(schedule) - 1:
            break
        ranked = sorted(range(population),
                        key=lambda i: _fitness(results[i]), reverse=True)
        parents = [pop[i] for i in ranked[:population // 2]] \
            if selection else pop
        next_pop = [pop[i].clone() for i in ranked[:2]] if selection \
            else [rng.choice(pop).clone() for _ in range(2)]
        while len(next_pop) < population:
            parent = rng.choice(parents)
            next_pop.append(parent.mutate() if mutation
                            else parent.clone())
        pop = next_pop
    return {"history": history,
            "final_traits": [o.traits() for o in pop]}

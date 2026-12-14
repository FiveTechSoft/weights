"""Ronda 65: el primer organismo. Observa, interactua, aprende, repite."""
from engine.seed_organism import Organism, RandomMover, World, live_in_world


def test_hunger_grows_and_eating_satiates():
    org = Organism()
    org.live_one_step((1, 0, 0), 1, ate=False, hurt=False)
    assert org.hunger > 0.3
    org.live_one_step((0, 1, 0), 1, ate=True, hurt=False)
    assert org.hunger == 0.0 and org.meals == 1


def test_pain_hurts_and_leaves_a_trace():
    org = Organism()
    org.live_one_step((1, 0, 1), 1, ate=False, hurt=True)
    assert org.pains == 1
    assert org.trace[((1, 0, 1), 1)][0] < 0  # la huella dice: eso dolio


def test_relief_leaves_a_positive_trace():
    org = Organism()
    org.hunger = 0.8
    org.live_one_step((1, 1, 0), 1, ate=True, hurt=False)
    assert org.trace[((1, 1, 0), 1)][0] > 0


def test_membrane_sense_is_only_smell_and_danger():
    world = World(level=1, seed=0)
    sense = world.sense()
    assert len(sense) == 3
    assert sense[0] == 1  # la comida huele al este


def test_learns_to_eat_in_the_simplest_world():
    org = Organism(seed=0)
    result = live_in_world(org, level=1, steps=1000, seed=0)
    assert result["alive"]
    assert result["meals"] > 100
    # Ha aprendido: tarda menos por comida en la segunda mitad.
    assert result["steps_per_meal_second"] < result["steps_per_meal_first"]


def test_beats_moving_at_random():
    org = live_in_world(Organism(seed=0), level=2, steps=1000, seed=0)
    rnd = live_in_world(RandomMover(seed=0), level=2, steps=1000, seed=0)
    assert org["meals"] > 10 * max(rnd["meals"], 1)


def test_trace_grows_with_experience():
    org = Organism(seed=0)
    live_in_world(org, level=1, steps=200, seed=0)
    small = len(org.trace)
    live_in_world(org, level=2, steps=200, seed=0)
    assert len(org.trace) >= small > 0


def test_dies_if_it_never_eats():
    org = Organism()
    for _ in range(300):
        org.live_one_step((1, 0, 0), 0, ate=False, hurt=False)
        if not org.alive:
            break
    assert not org.alive

"""Ronda 85: el dolor vale en la accion lo que vale en la aptitud."""

import unittest

from engine.nano_fitness import FitnessStoreOrganism
from engine.seed_organism import World


def live(org, level, steps, seed, revive=False):
    world = World(level=level, seed=seed)
    for _ in range(steps):
        world.step(org)
        if not org.alive:
            if not revive:
                break
            org.alive = True
            org.hunger = 0.3


class FakeStore:
    """Almacen de mentira: anuncia siempre la misma distribucion."""

    def __init__(self, dist):
        self.history = [0, 0]
        self._dist = dist

    def predict(self, context):
        return self._dist


class TestNanoFitness(unittest.TestCase):
    def test_pain_costs_double_by_default(self):
        # la escala de la aptitud de la ronda 68, sin constantes nuevas
        org = FitnessStoreOrganism(seed=0, epsilon=0.0)
        self.assertEqual(org.pain_value, 2.0)
        self.assertFalse(org.hard_flee)

    def test_action_value_prices_pain_at_fitness_scale(self):
        # anuncia doler seguro: vale -2, no -1 como en la 84
        org = FitnessStoreOrganism(seed=0, epsilon=0.0)
        dist = [0.0] * 17
        dist[org.outcome_base + 1] = 1.0
        org.store = FakeStore(dist)
        self.assertEqual(org._action_value(1), -2.0)
        org.pain_value = 1.0
        self.assertEqual(org._action_value(1), -1.0)
        org.pain_value = 3.0
        self.assertEqual(org._action_value(1), -3.0)

    def test_other_outcomes_keep_their_value(self):
        org = FitnessStoreOrganism(seed=0, epsilon=0.0)
        dist = [0.0] * 17
        dist[org.outcome_base] = 0.5        # comer
        dist[org.outcome_base + 2] = 0.5    # acercarse
        org.store = FakeStore(dist)
        self.assertAlmostEqual(org._action_value(0), 0.55)

    def test_pain_price_is_not_serialized(self):
        # es como valora, no lo que sabe: mismos bytes a cualquier precio
        org = FitnessStoreOrganism(seed=3, epsilon=0.1, pain_value=2.0)
        live(org, 5, 500, seed=3, revive=True)
        data = org.to_bytes()
        newborn = FitnessStoreOrganism.from_bytes(
            data, seed=4, pain_value=3.0)
        self.assertEqual(newborn.pain_value, 3.0)
        self.assertAlmostEqual(newborn.surprise, org.surprise,
                               delta=1 / 255)
        self.assertEqual(len(data),
                         len(org.store.to_bytes()) + 7 + 1)

    def test_hard_flee_obeys_the_sensed_danger(self):
        org = FitnessStoreOrganism(seed=0, epsilon=0.0,
                                   pain_value=1.0, hard_flee=True)
        self.assertEqual(org.act((1, 0, 1)), -1)
        self.assertEqual(org.act((-1, 0, -1)), 1)

    def test_without_hard_flee_danger_does_not_command(self):
        org = FitnessStoreOrganism(seed=0, epsilon=0.0)
        action = org.act((1, 0, 1))
        self.assertIn(action, (-1, 0, 1))

    def test_store_is_the_only_memory(self):
        org = FitnessStoreOrganism(seed=0, epsilon=0.1)
        live(org, 4, 300, seed=0, revive=True)
        self.assertEqual(org.trace, {})
        self.assertEqual(org._recent, [])
        self.assertEqual(org._tried, set())

    def test_lives_and_eats_where_smell_lies(self):
        org = FitnessStoreOrganism(seed=1, epsilon=0.1)
        for level in (2, 3, 4, 5):
            live(org, level, 1000, seed=1, revive=True)
        newborn = FitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=2, epsilon=0.02)
        live(newborn, 5, 1000, seed=55002)
        self.assertTrue(newborn.alive)
        self.assertGreater(newborn.meals, 30)


if __name__ == "__main__":
    unittest.main()

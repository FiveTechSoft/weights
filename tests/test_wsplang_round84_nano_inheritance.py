"""Ronda 84: heredar tambien la duda, un byte mas."""

import unittest

from engine.nano_direction import DirectionSurpriseStoreOrganism
from engine.nano_inheritance import (InheritedDirectionStoreOrganism,
                                     inheritance_value)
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


class TestNanoInheritance(unittest.TestCase):
    def test_value_counts_meals_minus_double_pains(self):
        # la aptitud de la ronda 68 sin el termino de supervivencia
        self.assertEqual(inheritance_value(10, 3), 4)
        self.assertEqual(inheritance_value(0, 0), 0)
        self.assertLess(inheritance_value(5, 4),
                        inheritance_value(5, 1))

    def test_fresh_organism_starts_without_doubt(self):
        org = InheritedDirectionStoreOrganism(seed=0, epsilon=0.0)
        self.assertEqual(org.surprise, 0.0)
        self.assertAlmostEqual(org.surprise_weight(org.surprise), 0.1)

    def test_doubt_is_one_counted_byte(self):
        org = InheritedDirectionStoreOrganism(seed=3, epsilon=0.1)
        live(org, 5, 500, seed=3, revive=True)
        data = org.to_bytes()
        direction = DirectionSurpriseStoreOrganism.from_bytes(
            data[:-1], seed=4)
        self.assertEqual(direction.surprise, 0.0)
        self.assertEqual(len(data),
                         len(org.store.to_bytes()) + 7 + 1)

    def test_newborn_inherits_the_parents_doubt(self):
        org = InheritedDirectionStoreOrganism(seed=3, epsilon=0.1)
        live(org, 5, 500, seed=3, revive=True)
        newborn = InheritedDirectionStoreOrganism.from_bytes(
            org.to_bytes(), seed=4)
        self.assertAlmostEqual(newborn.surprise, org.surprise,
                               delta=1 / 255)
        self.assertEqual(newborn.store.alphabet, 17)
        self.assertEqual(newborn._last_action, 0)
        self.assertGreater(
            sum(sum(row) for length in newborn.store.counts
                for row in length.values()), 0)

    def test_inherited_doubt_raises_the_gradient_weight(self):
        org = InheritedDirectionStoreOrganism(seed=0, epsilon=0.0)
        org.surprise = 0.3
        newborn = InheritedDirectionStoreOrganism.from_bytes(
            org.to_bytes(), seed=1, epsilon=0.0)
        self.assertAlmostEqual(newborn.surprise, 0.3, delta=1 / 255)
        self.assertAlmostEqual(
            newborn.surprise_weight(newborn.surprise), 0.3,
            delta=0.01)

    def test_doubt_byte_is_clamped(self):
        org = InheritedDirectionStoreOrganism(seed=0, epsilon=0.0)
        org.surprise = 2.0
        newborn = InheritedDirectionStoreOrganism.from_bytes(
            org.to_bytes(), seed=1)
        self.assertEqual(newborn.surprise, 1.0)

    def test_store_is_the_only_memory(self):
        org = InheritedDirectionStoreOrganism(seed=0, epsilon=0.1)
        live(org, 4, 300, seed=0, revive=True)
        self.assertEqual(org.trace, {})
        self.assertEqual(org._recent, [])
        self.assertEqual(org._tried, set())

    def test_candidate_lives_in_lying_world(self):
        org = InheritedDirectionStoreOrganism(seed=1, epsilon=0.1)
        live(org, 5, 1000, seed=1, revive=True)
        self.assertGreater(org.meals, 30)
        self.assertGreaterEqual(org.mean_weight, 0.1)
        self.assertLessEqual(org.mean_weight, 0.3 + 1e-9)


if __name__ == "__main__":
    unittest.main()

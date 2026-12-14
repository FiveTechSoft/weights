"""Ronda 82: dudar de lo que paso, sorpresa sostenida."""

import unittest

from engine.nano_surprise import SurpriseGradientStoreOrganism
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


class TestNanoSurprise(unittest.TestCase):
    def test_weight_endpoints_and_linear_middle(self):
        org = SurpriseGradientStoreOrganism(seed=0, epsilon=0.0)
        # lo anunciado se cumple: manda el almacen, peso 0,1
        self.assertAlmostEqual(org.surprise_weight(0.0), 0.1)
        self.assertAlmostEqual(org.surprise_weight(0.1), 0.1)
        # falla sostenido: manda lo que acaba de pasar, peso 0,3
        self.assertAlmostEqual(org.surprise_weight(0.3), 0.3)
        self.assertAlmostEqual(org.surprise_weight(1.0), 0.3)
        # entre medias, lineal
        self.assertAlmostEqual(org.surprise_weight(0.2), 0.2)

    def test_surprise_halves_each_heartbeat(self):
        org = SurpriseGradientStoreOrganism(seed=0, epsilon=0.0)
        org.act((1, 0, 0))
        # anuncia cerca de 0 sin saber; comer (1) sorprende ~1
        org.live_one_step((1, 0, 0), 1, ate=True, hurt=False,
                          approach=1)
        first = org.surprise
        self.assertGreater(first, 0.3)
        # un resultado que se cumple parte la sorpresa por la mitad
        announced = org._action_value(0)
        org.live_one_step((0, 0, 0), 0, ate=False, hurt=False,
                          approach=0)
        self.assertLess(org.surprise, first)
        self.assertAlmostEqual(
            org.surprise, (first + abs(announced)) / 2, places=6)

    def test_fresh_organism_starts_without_surprise(self):
        org = SurpriseGradientStoreOrganism(seed=0, epsilon=0.0)
        self.assertEqual(org.surprise, 0.0)
        self.assertEqual(org.mean_surprise, 0.0)
        org.act((1, 0, 0))
        # sin sorpresa vivida el peso es el del almacen, 0,1
        self.assertAlmostEqual(org.mean_weight, 0.1)

    def test_bytes_carry_store_not_surprise(self):
        org = SurpriseGradientStoreOrganism(seed=3, epsilon=0.1)
        live(org, 5, 500, seed=3, revive=True)
        newborn = SurpriseGradientStoreOrganism.from_bytes(
            org.to_bytes(), seed=4)
        self.assertEqual(newborn.store.alphabet, 17)
        self.assertEqual(newborn._last_action, 0)
        self.assertEqual(newborn.surprise, 0.0)
        self.assertEqual(newborn.mean_weight, 0.0)
        self.assertGreater(
            sum(sum(row) for length in newborn.store.counts
                for row in length.values()), 0)

    def test_store_is_the_only_memory(self):
        org = SurpriseGradientStoreOrganism(seed=0, epsilon=0.1)
        live(org, 4, 300, seed=0, revive=True)
        self.assertEqual(org.trace, {})
        self.assertEqual(org._recent, [])
        self.assertEqual(org._tried, set())

    def test_candidate_lives_in_lying_world(self):
        org = SurpriseGradientStoreOrganism(seed=1, epsilon=0.1)
        live(org, 5, 1000, seed=1, revive=True)
        self.assertGreater(org.meals, 30)
        self.assertGreaterEqual(org.mean_weight, 0.1)
        self.assertLessEqual(org.mean_weight, 0.3 + 1e-9)
        self.assertGreater(org.mean_surprise, 0.0)


if __name__ == "__main__":
    unittest.main()

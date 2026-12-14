"""Ronda 80: lo que acaba de pasar pesa en la accion."""

import unittest

from engine.nano_gradient import GradientStoreOrganism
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


class TestNanoGradient(unittest.TestCase):
    def test_coarse_and_smell_always_crosses(self):
        org = GradientStoreOrganism(seed=0, epsilon=0.0)
        self.assertTrue(org.coarse)
        self.assertFalse(org.trust_sense)
        self.assertEqual(org.alphabet, 17)
        # el olor nunca se calla, mienta lo que mienta
        for _ in range(10):
            org.live_one_step((1, 0, 0), 1, False, False, approach=-1)
        self.assertEqual(org._believed_dir(1), 1)

    def test_repeat_if_closer_turn_if_farther(self):
        org = GradientStoreOrganism(seed=0, epsilon=0.0)
        org.live_one_step((0, 0, 0), 1, False, False, approach=1)
        self.assertEqual(org._gradient_bonus(1, 0), 0.1)
        self.assertEqual(org._gradient_bonus(-1, 0), 0.0)
        org.live_one_step((0, 0, 0), 1, False, False, approach=-1)
        self.assertEqual(org._gradient_bonus(-1, 0), 0.1)
        self.assertEqual(org._gradient_bonus(1, 0), 0.0)
        self.assertEqual(org._gradient_bonus(0, 0), 0.0)

    def test_flee_bonus_and_no_flee_arm(self):
        org = GradientStoreOrganism(seed=0, epsilon=0.0)
        self.assertEqual(org._gradient_bonus(-1, 1), 0.1)
        self.assertEqual(org._gradient_bonus(1, 1), 0.0)
        no_flee = GradientStoreOrganism(seed=0, epsilon=0.0,
                                        flee=False)
        self.assertEqual(no_flee._gradient_bonus(-1, 1), 0.0)

    def test_no_yesterday_no_bonus(self):
        org = GradientStoreOrganism(seed=0, epsilon=0.0)
        for action in (-1, 0, 1):
            self.assertEqual(org._gradient_bonus(action, 0), 0.0)

    def test_bytes_carry_store_not_yesterday(self):
        org = GradientStoreOrganism(seed=3, epsilon=0.1)
        live(org, 5, 500, seed=3, revive=True)
        newborn = GradientStoreOrganism.from_bytes(
            org.to_bytes(), seed=4)
        self.assertEqual(newborn.store.alphabet, 17)
        self.assertEqual(newborn._last_action, 0)
        self.assertEqual(newborn._last_approach, 0)
        self.assertGreater(
            sum(sum(row) for length in newborn.store.counts
                for row in length.values()), 0)

    def test_store_is_the_only_memory(self):
        org = GradientStoreOrganism(seed=0, epsilon=0.1)
        live(org, 4, 300, seed=0, revive=True)
        self.assertEqual(org.trace, {})
        self.assertEqual(org._recent, [])
        self.assertEqual(org._tried, set())

    def test_candidate_lives_in_lying_world(self):
        org = GradientStoreOrganism(seed=1, epsilon=0.1)
        for level in (2, 3, 4, 5):
            live(org, level, 1000, seed=1, revive=True)
        newborn = GradientStoreOrganism.from_bytes(
            org.to_bytes(), seed=1, epsilon=0.02)
        live(newborn, 5, 1000, seed=55001)
        self.assertTrue(newborn.alive)
        self.assertGreater(newborn.meals, 20)


if __name__ == "__main__":
    unittest.main()

"""Ronda 86: la clase cruza la membrana, dos bayas."""

import unittest

from engine.nano_identity import IdentityStoreOrganism, IdentityWorld
from engine.seed_organism import GradientOrganism, World


def live(org, world, steps, revive=False):
    for _ in range(steps):
        world.step(org)
        if not org.alive:
            if not revive:
                break
            org.alive = True
            org.hunger = 0.3


class TestIdentityWorld(unittest.TestCase):
    def test_sense_carries_direction_and_kind(self):
        world = IdentityWorld(seed=0)
        direction, kind, harm = world.sense()
        self.assertIn(direction, (-1, 0, 1))
        self.assertIn(kind, (0, 1))
        self.assertEqual(harm, 0)

    def test_poison_kind_is_the_kind_that_hurts(self):
        for poison_kind in (0, 1):
            world = IdentityWorld(seed=1, poison_kind=poison_kind)
            spot, kind, _ = world._nearest()
            if spot == world.poison:
                self.assertEqual(kind, poison_kind)
            else:
                self.assertEqual(kind, 1 - poison_kind)

    def test_berries_are_distinct_and_not_on_the_organism(self):
        for seed in range(20):
            world = IdentityWorld(seed=seed)
            self.assertNotEqual(world.good, world.poison)
            self.assertNotEqual(world.good, world.pos)
            self.assertNotEqual(world.poison, world.pos)

    def test_gradient_lives_in_the_berry_world(self):
        org = GradientOrganism(seed=0)
        live(org, IdentityWorld(seed=0), 1000)
        self.assertGreater(org.meals + org.pains, 0)


class TestIdentityStoreOrganism(unittest.TestCase):
    def test_alphabet_and_bases(self):
        org = IdentityStoreOrganism(seed=0, epsilon=0.0)
        self.assertEqual(org.alphabet, 20)
        self.assertEqual(org.action_base, 12)
        self.assertEqual(org.outcome_base, 15)
        self.assertEqual(org.store.alphabet, 20)
        self.assertEqual(org.pain_value, 2.0)

    def test_kind_changes_the_sense_symbol_without_danger(self):
        org = IdentityStoreOrganism(seed=0, epsilon=0.0)
        self.assertNotEqual(org._sense_symbol((1, 0, 0)),
                            org._sense_symbol((1, 1, 0)))
        self.assertNotEqual(org._sense_symbol((-1, 0, 0)),
                            org._sense_symbol((1, 0, 0)))

    def test_danger_commands_and_kind_does_not_cross(self):
        org = IdentityStoreOrganism(seed=0, epsilon=0.0)
        self.assertEqual(org._sense_symbol((1, 0, 1)),
                         org._sense_symbol((1, 1, 1)))
        self.assertNotEqual(org._sense_symbol((1, 0, 1)),
                            org._sense_symbol((1, 0, -1)))

    def test_inheritance_round_trip_keeps_alphabet_and_doubt(self):
        org = IdentityStoreOrganism(seed=3, epsilon=0.1)
        live(org, IdentityWorld(seed=3), 500, revive=True)
        data = org.to_bytes()
        newborn = IdentityStoreOrganism.from_bytes(
            data, seed=4, epsilon=0.02)
        self.assertEqual(newborn.store.alphabet, 20)
        self.assertEqual(newborn.action_base, 12)
        self.assertAlmostEqual(newborn.surprise, org.surprise,
                               delta=1 / 255)
        live(newborn, IdentityWorld(seed=86004), 1000)
        self.assertGreater(newborn.steps, 0)

    def test_store_is_the_only_memory(self):
        org = IdentityStoreOrganism(seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0), 300, revive=True)
        self.assertEqual(org.trace, {})
        self.assertEqual(org._recent, [])
        self.assertEqual(org._tried, set())

    def test_lives_in_old_levels_too(self):
        org = IdentityStoreOrganism(seed=1, epsilon=0.1)
        for level in (2, 3, 4, 5):
            live(org, World(level=level, seed=1), 1000, revive=True)
        newborn = IdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=2, epsilon=0.02)
        live(newborn, World(level=5, seed=55002), 1000)
        self.assertTrue(newborn.alive)
        self.assertGreater(newborn.meals, 30)


if __name__ == "__main__":
    unittest.main()

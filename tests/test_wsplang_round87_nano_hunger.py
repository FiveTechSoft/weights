"""Ronda 87: el hambre empuja a moverse, dos bayas."""

import unittest

from engine.nano_hunger import (HungryFitnessStoreOrganism,
                                HungryIdentityStoreOrganism)
from engine.nano_identity import IdentityWorld
from engine.seed_organism import World


def live(org, world, steps, revive=False):
    for _ in range(steps):
        world.step(org)
        if not org.alive:
            if not revive:
                break
            org.alive = True
            org.hunger = 0.3


class TestHungerBonus(unittest.TestCase):
    def test_moving_sums_hunger_times_point_three(self):
        org = HungryIdentityStoreOrganism(seed=0, epsilon=0.0)
        org.hunger = 0.5
        self.assertAlmostEqual(org._hunger_bonus(1, (1, 1, 0)), 0.15)
        self.assertAlmostEqual(org._hunger_bonus(-1, (1, 1, 0)), 0.15)
        self.assertEqual(org._hunger_bonus(0, (1, 1, 0)), 0.0)

    def test_satiated_hunger_does_not_push(self):
        org = HungryIdentityStoreOrganism(seed=0, epsilon=0.0)
        org.hunger = 0.0
        self.assertEqual(org._hunger_bonus(1, (1, 0, 0)), 0.0)

    def test_smell_arm_is_the_literal_round66_form(self):
        org = HungryIdentityStoreOrganism(
            seed=0, epsilon=0.0, hunger_mode="smell")
        org.hunger = 0.5
        self.assertAlmostEqual(org._hunger_bonus(1, (1, 1, 0)), 0.05)
        self.assertEqual(org._hunger_bonus(-1, (1, 1, 0)), 0.0)
        self.assertEqual(org._hunger_bonus(0, (1, 1, 0)), 0.0)

    def test_base86_arm_hunger_does_not_push(self):
        org = HungryIdentityStoreOrganism(
            seed=0, epsilon=0.0, hunger_mode="none")
        org.hunger = 0.9
        for action in (-1, 0, 1):
            self.assertEqual(org._hunger_bonus(action, (1, 1, 0)), 0.0)


class TestHungryIdentityStoreOrganism(unittest.TestCase):
    def test_alphabet_and_bases_unchanged_from_round86(self):
        org = HungryIdentityStoreOrganism(seed=0, epsilon=0.0)
        self.assertEqual(org.alphabet, 20)
        self.assertEqual(org.action_base, 12)
        self.assertEqual(org.outcome_base, 15)
        self.assertEqual(org.store.alphabet, 20)
        self.assertEqual(org.pain_value, 2.0)

    def test_kind_still_crosses_the_membrane(self):
        org = HungryIdentityStoreOrganism(seed=0, epsilon=0.0)
        self.assertNotEqual(org._sense_symbol((1, 0, 0)),
                            org._sense_symbol((1, 1, 0)))

    def test_inheritance_round_trip_keeps_doubt_and_hunger_mode(self):
        org = HungryIdentityStoreOrganism(seed=3, epsilon=0.1)
        live(org, IdentityWorld(seed=3), 500, revive=True)
        data = org.to_bytes()
        newborn = HungryIdentityStoreOrganism.from_bytes(
            data, seed=4, epsilon=0.02)
        self.assertEqual(newborn.store.alphabet, 20)
        self.assertEqual(newborn.hunger_mode, "move")
        self.assertAlmostEqual(newborn.surprise, org.surprise,
                               delta=1 / 255)
        live(newborn, IdentityWorld(seed=86004), 1000)
        self.assertGreater(newborn.steps, 0)

    def test_store_is_the_only_memory(self):
        org = HungryIdentityStoreOrganism(seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0), 300, revive=True)
        self.assertEqual(org.trace, {})
        self.assertEqual(org._recent, [])
        self.assertEqual(org._tried, set())

    def test_no_kind_arm_keeps_coarse_alphabet(self):
        org = HungryFitnessStoreOrganism(seed=0, epsilon=0.1)
        self.assertEqual(org.alphabet, 17)
        live(org, IdentityWorld(seed=0), 300, revive=True)
        newborn = HungryFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=1, epsilon=0.02)
        self.assertEqual(newborn.store.alphabet, 17)
        self.assertEqual(newborn.hunger_mode, "move")

    def test_lives_in_old_levels_too(self):
        org = HungryIdentityStoreOrganism(seed=1, epsilon=0.1)
        for level in (2, 3, 4, 5):
            live(org, World(level=level, seed=1), 1000, revive=True)
        newborn = HungryIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=2, epsilon=0.02)
        live(newborn, World(level=5, seed=55002), 1000)
        self.assertTrue(newborn.alive)
        self.assertGreater(newborn.meals, 30)


if __name__ == "__main__":
    unittest.main()

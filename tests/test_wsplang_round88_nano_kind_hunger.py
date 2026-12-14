"""Ronda 88: el hambre empuja segun la clase recordada, dos bayas."""

import unittest

from engine.nano_identity import IdentityWorld
from engine.nano_kind_hunger import (KindHungryFitnessStoreOrganism,
                                     KindHungryIdentityStoreOrganism)
from engine.seed_organism import World


def live(org, world, steps, revive=False):
    for _ in range(steps):
        world.step(org)
        if not org.alive:
            if not revive:
                break
            org.alive = True
            org.hunger = 0.3


def teach(org, sense, outcome, times=40):
    """Repetir sentido-accion-resultado: la clase queda recordada."""
    for _ in range(times):
        org.store.observe(org._sense_symbol(sense))
        org.store.observe(org.action_base + sense[0] + 1)
        org.store.observe(org.outcome_base + outcome)


class TestKindHungerBonus(unittest.TestCase):
    def test_fresh_store_invents_no_direction(self):
        org = KindHungryIdentityStoreOrganism(seed=0, epsilon=0.0)
        org.hunger = 0.9
        org._see(org._sense_symbol((1, 1, 0)))
        self.assertEqual(org.remembered_value((1, 1, 0)), 0.0)
        self.assertEqual(org._hunger_bonus(1, (1, 1, 0)), 0.0)
        self.assertEqual(org._hunger_bonus(-1, (1, 1, 0)), 0.0)

    def test_hunger_pulls_toward_the_kind_that_fed(self):
        org = KindHungryIdentityStoreOrganism(seed=0, epsilon=0.0)
        teach(org, (1, 0, 0), outcome=0)  # hacia la clase 0: comer
        org._see(org._sense_symbol((1, 0, 0)))
        self.assertGreater(org.remembered_value((1, 0, 0)), 0.0)
        org.hunger = 0.5
        self.assertGreater(org._hunger_bonus(1, (1, 0, 0)), 0.0)
        self.assertLess(org._hunger_bonus(-1, (1, 0, 0)), 0.0)
        self.assertEqual(org._hunger_bonus(0, (1, 0, 0)), 0.0)

    def test_hunger_pushes_away_from_the_kind_that_hurt(self):
        org = KindHungryIdentityStoreOrganism(seed=0, epsilon=0.0)
        teach(org, (1, 1, 0), outcome=1)  # hacia la clase 1: doler
        org._see(org._sense_symbol((1, 1, 0)))
        self.assertLess(org.remembered_value((1, 1, 0)), 0.0)
        org.hunger = 0.5
        self.assertLess(org._hunger_bonus(1, (1, 1, 0)), 0.0)
        self.assertGreater(org._hunger_bonus(-1, (1, 1, 0)), 0.0)

    def test_satiated_hunger_does_not_push(self):
        org = KindHungryIdentityStoreOrganism(seed=0, epsilon=0.0)
        teach(org, (1, 1, 0), outcome=1)
        org._see(org._sense_symbol((1, 1, 0)))
        org.hunger = 0.0
        self.assertEqual(org._hunger_bonus(-1, (1, 1, 0)), 0.0)

    def test_no_sensed_direction_no_push(self):
        org = KindHungryIdentityStoreOrganism(seed=0, epsilon=0.0)
        org.hunger = 0.9
        self.assertEqual(org.remembered_value((0, 1, 0)), 0.0)
        self.assertEqual(org._hunger_bonus(1, (0, 1, 0)), 0.0)

    def test_base87_and_base86_arms_unchanged(self):
        move = KindHungryIdentityStoreOrganism(
            seed=0, epsilon=0.0, hunger_mode="move")
        move.hunger = 0.5
        self.assertAlmostEqual(move._hunger_bonus(-1, (1, 1, 0)), 0.15)
        none = KindHungryIdentityStoreOrganism(
            seed=0, epsilon=0.0, hunger_mode="none")
        none.hunger = 0.9
        self.assertEqual(none._hunger_bonus(-1, (1, 1, 0)), 0.0)

    def test_pain_rebaja_arm_lowers_pain_price_with_hunger(self):
        org = KindHungryIdentityStoreOrganism(
            seed=0, epsilon=0.0, hunger_mode="none", pain_hunger=True)
        teach(org, (1, 1, 0), outcome=1)
        org._see(org._sense_symbol((1, 1, 0)))
        org.hunger = 0.0
        satiated = org._action_value(1)
        org.hunger = 0.9
        self.assertGreater(org._action_value(1), satiated)


class TestKindHungryIdentityStoreOrganism(unittest.TestCase):
    def test_alphabet_and_bases_unchanged_from_round86(self):
        org = KindHungryIdentityStoreOrganism(seed=0, epsilon=0.0)
        self.assertEqual(org.alphabet, 20)
        self.assertEqual(org.action_base, 12)
        self.assertEqual(org.outcome_base, 15)
        self.assertEqual(org.store.alphabet, 20)
        self.assertEqual(org.pain_value, 2.0)
        self.assertEqual(org.hunger_mode, "kind")

    def test_inheritance_round_trip_keeps_doubt_and_mode(self):
        org = KindHungryIdentityStoreOrganism(seed=3, epsilon=0.1)
        live(org, IdentityWorld(seed=3), 500, revive=True)
        data = org.to_bytes()
        newborn = KindHungryIdentityStoreOrganism.from_bytes(
            data, seed=4, epsilon=0.02)
        self.assertEqual(newborn.store.alphabet, 20)
        self.assertEqual(newborn.hunger_mode, "kind")
        self.assertAlmostEqual(newborn.surprise, org.surprise,
                               delta=1 / 255)
        live(newborn, IdentityWorld(seed=86004), 1000)
        self.assertGreater(newborn.steps, 0)

    def test_store_is_the_only_memory(self):
        org = KindHungryIdentityStoreOrganism(seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0), 300, revive=True)
        self.assertEqual(org.trace, {})
        self.assertEqual(org._recent, [])
        self.assertEqual(org._tried, set())

    def test_no_kind_arm_keeps_coarse_alphabet(self):
        org = KindHungryFitnessStoreOrganism(seed=0, epsilon=0.1)
        self.assertEqual(org.alphabet, 17)
        live(org, IdentityWorld(seed=0), 300, revive=True)
        newborn = KindHungryFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=1, epsilon=0.02)
        self.assertEqual(newborn.store.alphabet, 17)
        self.assertEqual(newborn.hunger_mode, "kind")

    def test_lives_in_old_levels_too(self):
        org = KindHungryIdentityStoreOrganism(seed=1, epsilon=0.1)
        for level in (2, 3, 4, 5):
            live(org, World(level=level, seed=1), 1000, revive=True)
        newborn = KindHungryIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=2, epsilon=0.02)
        live(newborn, World(level=5, seed=55002), 1000)
        self.assertTrue(newborn.alive)
        self.assertGreater(newborn.meals, 30)


if __name__ == "__main__":
    unittest.main()

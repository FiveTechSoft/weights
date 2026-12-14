"""Ronda 89: el precio del dolor cae con el hambre, dos bayas."""

import unittest

from engine.nano_identity import IdentityWorld
from engine.nano_pain_discount import (
    PainDiscountFitnessStoreOrganism,
    PainDiscountIdentityStoreOrganism)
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


class TestPainDiscountPrice(unittest.TestCase):
    def test_satiated_pain_costs_the_fitness_price(self):
        org = PainDiscountIdentityStoreOrganism(seed=0, epsilon=0.0)
        org.hunger = 0.0
        self.assertEqual(org.effective_pain_price(), 2.0)

    def test_price_falls_with_hunger_to_zero(self):
        org = PainDiscountIdentityStoreOrganism(seed=0, epsilon=0.0)
        org.hunger = 0.5
        self.assertEqual(org.effective_pain_price(), 1.0)
        org.hunger = 1.0
        self.assertEqual(org.effective_pain_price(), 0.0)

    def test_no_hunger_push_in_any_direction(self):
        org = PainDiscountIdentityStoreOrganism(seed=0, epsilon=0.0)
        org.hunger = 0.9
        self.assertEqual(org.hunger_mode, "none")
        for action in (-1, 0, 1):
            self.assertEqual(
                org._hunger_bonus(action, (1, 1, 0)), 0.0)

    def test_hungry_action_toward_pain_announces_more(self):
        org = PainDiscountIdentityStoreOrganism(seed=0, epsilon=0.0)
        teach(org, (1, 1, 0), outcome=1)  # hacia la clase 1: doler
        org._see(org._sense_symbol((1, 1, 0)))
        org.hunger = 0.0
        satiated = org._action_value(1)
        org.hunger = 0.9
        self.assertGreater(org._action_value(1), satiated)

    def test_discount_does_not_change_eating_value(self):
        org = PainDiscountIdentityStoreOrganism(seed=0, epsilon=0.0)
        teach(org, (1, 0, 0), outcome=0)  # hacia la clase 0: comer
        org._see(org._sense_symbol((1, 0, 0)))
        org.hunger = 0.0
        satiated = org._action_value(1)
        org.hunger = 0.9
        self.assertAlmostEqual(org._action_value(1), satiated,
                               delta=0.05)

    def test_sin_rebaja_arm_keeps_full_price(self):
        org = PainDiscountIdentityStoreOrganism(
            seed=0, epsilon=0.0, pain_discount=False)
        org.hunger = 0.9
        self.assertEqual(org.effective_pain_price(), 2.0)
        teach(org, (1, 1, 0), outcome=1)
        org._see(org._sense_symbol((1, 1, 0)))
        hungry = org._action_value(1)
        org.hunger = 0.0
        self.assertEqual(org._action_value(1), hungry)


class TestPainDiscountIdentityStoreOrganism(unittest.TestCase):
    def test_alphabet_and_bases_unchanged_from_round86(self):
        org = PainDiscountIdentityStoreOrganism(seed=0, epsilon=0.0)
        self.assertEqual(org.alphabet, 20)
        self.assertEqual(org.action_base, 12)
        self.assertEqual(org.outcome_base, 15)
        self.assertEqual(org.store.alphabet, 20)
        self.assertEqual(org.pain_value, 2.0)
        self.assertTrue(org.pain_discount)

    def test_inheritance_round_trip_keeps_doubt_and_discount(self):
        org = PainDiscountIdentityStoreOrganism(seed=3, epsilon=0.1)
        live(org, IdentityWorld(seed=3), 500, revive=True)
        data = org.to_bytes()
        newborn = PainDiscountIdentityStoreOrganism.from_bytes(
            data, seed=4, epsilon=0.02)
        self.assertEqual(newborn.store.alphabet, 20)
        self.assertTrue(newborn.pain_discount)
        self.assertEqual(newborn.hunger_mode, "none")
        self.assertAlmostEqual(newborn.surprise, org.surprise,
                               delta=1 / 255)
        live(newborn, IdentityWorld(seed=86004), 1000)
        self.assertGreater(newborn.steps, 0)

    def test_store_is_the_only_memory(self):
        org = PainDiscountIdentityStoreOrganism(seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0), 300, revive=True)
        self.assertEqual(org.trace, {})
        self.assertEqual(org._recent, [])
        self.assertEqual(org._tried, set())

    def test_no_kind_arm_keeps_coarse_alphabet(self):
        org = PainDiscountFitnessStoreOrganism(seed=0, epsilon=0.1)
        self.assertEqual(org.alphabet, 17)
        live(org, IdentityWorld(seed=0), 300, revive=True)
        newborn = PainDiscountFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=1, epsilon=0.02)
        self.assertEqual(newborn.store.alphabet, 17)
        self.assertTrue(newborn.pain_discount)

    def test_lives_in_old_levels_too(self):
        org = PainDiscountIdentityStoreOrganism(seed=1, epsilon=0.1)
        for level in (2, 3, 4, 5):
            live(org, World(level=level, seed=1), 1000, revive=True)
        newborn = PainDiscountIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=2, epsilon=0.02)
        live(newborn, World(level=5, seed=55002), 1000)
        self.assertTrue(newborn.alive)
        self.assertGreater(newborn.meals, 30)


if __name__ == "__main__":
    unittest.main()

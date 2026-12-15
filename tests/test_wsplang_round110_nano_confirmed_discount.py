"""Ronda 110: nacer sin la rebaja hasta que el mundo confirme."""

import unittest

from engine.nano_confirmed_discount import (
    ConfirmedDiscountFitnessStoreOrganism,
    ConfirmedDiscountIdentityStoreOrganism)
from engine.nano_identity import IdentityWorld
from engine.nano_relation import RelationMixtureBudgetedNanoStore
from engine.nano_relation_organism import (
    RelationIdentityStoreOrganism)
from engine.seed_organism import World


def live(org, world, steps, revive=False):
    for _ in range(steps):
        world.step(org)
        if not org.alive:
            if not revive:
                break
            org.alive = True
            org.hunger = 0.3


def trained(seed=0):
    org = ConfirmedDiscountIdentityStoreOrganism(
        seed=seed, epsilon=0.1)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    return org


class TestConfirmedDiscount(unittest.TestCase):
    def test_candidate_shape_is_round107(self):
        org = ConfirmedDiscountIdentityStoreOrganism(
            seed=0, epsilon=0.0)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)

    def test_training_bytes_are_round107_bytes(self):
        a = trained(1)
        b = RelationIdentityStoreOrganism(seed=1, epsilon=0.1)
        live(b, IdentityWorld(seed=1), 1000, revive=True)
        live(b, World(level=4, seed=1), 1000, revive=True)
        self.assertEqual(a.to_bytes(), b.to_bytes())

    def test_not_born_from_bytes_keeps_discount(self):
        org = ConfirmedDiscountIdentityStoreOrganism(
            seed=0, epsilon=0.0)
        self.assertEqual(org.discount_birth, "always")
        self.assertTrue(org.discount_confirmed)
        org.hunger = 0.9
        self.assertAlmostEqual(org.effective_pain_price(),
                               org.pain_value * 0.1)

    def test_heir_born_without_discount(self):
        data = trained(0).to_bytes()
        heir = ConfirmedDiscountIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertEqual(heir.discount_birth, "confirm")
        self.assertFalse(heir.discount_confirmed)
        self.assertIsNone(heir.confirm_step)
        heir.hunger = 0.9
        self.assertEqual(heir.effective_pain_price(),
                         heir.pain_value)

    def test_first_own_meal_confirms(self):
        data = trained(0).to_bytes()
        heir = ConfirmedDiscountIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        heir.live_one_step((1, 0, 0), 1, False, True, 0)
        self.assertFalse(heir.discount_confirmed)
        heir.live_one_step((1, 0, 0), 1, True, False, 1)
        self.assertTrue(heir.discount_confirmed)
        self.assertEqual(heir.confirm_step, heir.steps)
        heir.hunger = 0.9
        self.assertAlmostEqual(heir.effective_pain_price(),
                               heir.pain_value * 0.1)

    def test_always_is_round107_heir(self):
        data = trained(0).to_bytes()
        heir = ConfirmedDiscountIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, discount_birth="always")
        self.assertTrue(heir.discount_confirmed)
        heir.hunger = 0.9
        self.assertAlmostEqual(heir.effective_pain_price(),
                               heir.pain_value * 0.1)

    def test_never_never_confirms(self):
        data = trained(0).to_bytes()
        heir = ConfirmedDiscountIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, discount_birth="never")
        heir.live_one_step((1, 0, 0), 1, True, False, 1)
        self.assertFalse(heir.discount_confirmed)
        self.assertIsNone(heir.confirm_step)
        heir.hunger = 0.9
        self.assertEqual(heir.effective_pain_price(),
                         heir.pain_value)

    def test_unknown_birth_rejected(self):
        data = trained(0).to_bytes()
        with self.assertRaises(ValueError):
            ConfirmedDiscountIdentityStoreOrganism.from_bytes(
                data, seed=0, discount_birth="quizas")

    def test_confirmation_not_serialized(self):
        data = trained(0).to_bytes()
        heir = ConfirmedDiscountIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        heir.live_one_step((1, 0, 0), 1, True, False, 1)
        self.assertTrue(heir.discount_confirmed)
        grandchild = \
            ConfirmedDiscountIdentityStoreOrganism.from_bytes(
                heir.to_bytes(), seed=0, epsilon=0.02)
        self.assertFalse(grandchild.discount_confirmed)

    def test_fitness_variant_has_no_kind(self):
        org = ConfirmedDiscountFitnessStoreOrganism(
            seed=0, epsilon=0.0)
        self.assertFalse(org.keep_kind)
        data = org.to_bytes()
        heir = ConfirmedDiscountFitnessStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertFalse(heir.discount_confirmed)
        heir.live_one_step((1, 0, 0), 1, True, False, 1)
        self.assertTrue(heir.discount_confirmed)


if __name__ == "__main__":
    unittest.main()

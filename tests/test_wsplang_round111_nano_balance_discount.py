"""Ronda 111: confirmacion por balance, no por una comida."""

import unittest

from engine.nano_balance_discount import (
    BalanceDiscountFitnessStoreOrganism,
    BalanceDiscountIdentityStoreOrganism)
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
    org = BalanceDiscountIdentityStoreOrganism(
        seed=seed, epsilon=0.1)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    return org


class TestBalanceDiscount(unittest.TestCase):
    def test_candidate_shape_is_round107(self):
        org = BalanceDiscountIdentityStoreOrganism(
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
        org = BalanceDiscountIdentityStoreOrganism(
            seed=0, epsilon=0.0)
        self.assertEqual(org.discount_birth, "always")
        self.assertTrue(org.discount_confirmed)
        org.hunger = 0.9
        self.assertAlmostEqual(org.effective_pain_price(),
                               org.pain_value * 0.1)

    def test_heir_born_without_discount(self):
        data = trained(0).to_bytes()
        heir = BalanceDiscountIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertEqual(heir.discount_birth, "balance")
        self.assertFalse(heir.discount_confirmed)
        self.assertIsNone(heir.confirm_step)
        self.assertEqual((heir.meals_seen, heir.pains_seen), (0, 0))
        heir.hunger = 0.9
        self.assertEqual(heir.effective_pain_price(),
                         heir.pain_value)

    def test_one_meal_does_not_confirm_when_balance_tied(self):
        data = trained(0).to_bytes()
        heir = BalanceDiscountIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        heir.live_one_step((1, 0, 0), 1, False, True, 0)
        heir.live_one_step((1, 0, 0), 1, True, False, 1)
        # una comida y un dolor: balance a cero, sin confirmar
        self.assertFalse(heir.discount_confirmed)
        self.assertIsNone(heir.confirm_step)
        heir.hunger = 0.9
        self.assertEqual(heir.effective_pain_price(),
                         heir.pain_value)

    def test_positive_balance_confirms(self):
        data = trained(0).to_bytes()
        heir = BalanceDiscountIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        heir.live_one_step((1, 0, 0), 1, False, True, 0)
        heir.live_one_step((1, 0, 0), 1, True, False, 1)
        heir.live_one_step((1, 0, 0), 1, True, False, 1)
        self.assertTrue(heir.discount_confirmed)
        self.assertEqual(heir.confirm_step, heir.steps)
        self.assertEqual((heir.meals_seen, heir.pains_seen), (2, 1))
        heir.hunger = 0.9
        self.assertAlmostEqual(heir.effective_pain_price(),
                               heir.pain_value * 0.1)

    def test_confirm_arm_is_round110_heir(self):
        data = trained(0).to_bytes()
        heir = BalanceDiscountIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, discount_birth="confirm")
        heir.live_one_step((1, 0, 0), 1, False, True, 0)
        self.assertFalse(heir.discount_confirmed)
        heir.live_one_step((1, 0, 0), 1, True, False, 1)
        self.assertTrue(heir.discount_confirmed)

    def test_always_is_round107_heir(self):
        data = trained(0).to_bytes()
        heir = BalanceDiscountIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, discount_birth="always")
        self.assertTrue(heir.discount_confirmed)
        heir.hunger = 0.9
        self.assertAlmostEqual(heir.effective_pain_price(),
                               heir.pain_value * 0.1)

    def test_never_never_confirms(self):
        data = trained(0).to_bytes()
        heir = BalanceDiscountIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, discount_birth="never")
        heir.live_one_step((1, 0, 0), 1, True, False, 1)
        heir.live_one_step((1, 0, 0), 1, True, False, 1)
        self.assertFalse(heir.discount_confirmed)
        self.assertIsNone(heir.confirm_step)
        heir.hunger = 0.9
        self.assertEqual(heir.effective_pain_price(),
                         heir.pain_value)

    def test_unknown_birth_rejected(self):
        data = trained(0).to_bytes()
        with self.assertRaises(ValueError):
            BalanceDiscountIdentityStoreOrganism.from_bytes(
                data, seed=0, discount_birth="quizas")

    def test_confirmation_not_serialized(self):
        data = trained(0).to_bytes()
        heir = BalanceDiscountIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        heir.live_one_step((1, 0, 0), 1, True, False, 1)
        self.assertTrue(heir.discount_confirmed)
        grandchild = \
            BalanceDiscountIdentityStoreOrganism.from_bytes(
                heir.to_bytes(), seed=0, epsilon=0.02)
        self.assertFalse(grandchild.discount_confirmed)
        self.assertEqual(
            (grandchild.meals_seen, grandchild.pains_seen), (0, 0))

    def test_fitness_variant_has_no_kind(self):
        org = BalanceDiscountFitnessStoreOrganism(
            seed=0, epsilon=0.0)
        self.assertFalse(org.keep_kind)
        data = org.to_bytes()
        heir = BalanceDiscountFitnessStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertFalse(heir.discount_confirmed)
        heir.live_one_step((1, 0, 0), 1, False, True, 0)
        heir.live_one_step((1, 0, 0), 1, True, False, 1)
        self.assertFalse(heir.discount_confirmed)
        heir.live_one_step((1, 0, 0), 1, True, False, 1)
        self.assertTrue(heir.discount_confirmed)


if __name__ == "__main__":
    unittest.main()

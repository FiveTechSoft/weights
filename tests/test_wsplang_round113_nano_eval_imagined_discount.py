"""Ronda 113: imaginacion rebajada solo en el heredero."""

import unittest

from engine.nano_eval_imagined_discount import (
    EvalImaginedDiscountFitnessStoreOrganism,
    EvalImaginedDiscountIdentityStoreOrganism)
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


def trained(seed=0, **kwargs):
    org = EvalImaginedDiscountIdentityStoreOrganism(
        seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    return org


class TestEvalImaginedDiscount(unittest.TestCase):
    def test_candidate_shape_is_round107(self):
        org = EvalImaginedDiscountIdentityStoreOrganism(
            seed=0, epsilon=0.0)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.eval_imagined_discount)

    def test_parent_imagines_at_whole_price(self):
        org = EvalImaginedDiscountIdentityStoreOrganism(
            seed=0, epsilon=0.0)
        self.assertFalse(org.imagined_discount)
        org.hunger = 0.9
        self.assertEqual(org.imagined_pain_value(), -2.0)

    def test_training_bytes_are_round107(self):
        a = trained(1)
        b = RelationIdentityStoreOrganism(seed=1, epsilon=0.1)
        live(b, IdentityWorld(seed=1), 1000, revive=True)
        live(b, World(level=4, seed=1), 1000, revive=True)
        self.assertEqual(a.to_bytes(), b.to_bytes())

    def test_heir_turns_piece_on_at_birth(self):
        data = trained(0).to_bytes()
        heir = EvalImaginedDiscountIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertTrue(heir.imagined_discount)
        self.assertTrue(heir.eval_imagined_discount)
        heir.hunger = 0.9
        self.assertAlmostEqual(heir.imagined_pain_value(), -0.2)
        self.assertAlmostEqual(
            heir.imagined_pain_value(),
            -heir.effective_pain_price())

    def test_piece_off_heir_is_round107(self):
        data = trained(0).to_bytes()
        heir = EvalImaginedDiscountIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02,
            eval_imagined_discount=False)
        self.assertFalse(heir.imagined_discount)
        heir.hunger = 0.9
        self.assertEqual(heir.imagined_pain_value(), -2.0)

    def test_satiated_heir_price_is_whole(self):
        heir = EvalImaginedDiscountIdentityStoreOrganism.from_bytes(
            trained(0).to_bytes(), seed=0, epsilon=0.02)
        heir.hunger = 0.0
        self.assertEqual(heir.imagined_pain_value(), -2.0)

    def test_heir_imagine_samples_current_price(self):
        heir = EvalImaginedDiscountIdentityStoreOrganism.from_bytes(
            trained(0).to_bytes(), seed=0, epsilon=0.02)
        heir.hunger = 0.5
        heir._imagined_values = None
        heir._imagine()
        self.assertEqual(heir.imagined_prices, [1.0])
        self.assertIsNotNone(heir._imagined_values)

    def test_parent_imagine_samples_nothing(self):
        org = trained(0)
        org._imagined_values = None
        org._imagine()
        self.assertEqual(org.imagined_prices, [])
        self.assertIsNotNone(org._imagined_values)

    def test_resaved_bytes_keep_round107_shape(self):
        data = trained(0).to_bytes()
        heir = EvalImaginedDiscountIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertLessEqual(len(heir.to_bytes()), 4096)
        grandchild = (
            EvalImaginedDiscountIdentityStoreOrganism.from_bytes(
                heir.to_bytes(), seed=0, epsilon=0.02))
        self.assertTrue(grandchild.imagined_discount)

    def test_fitness_variant_has_no_kind(self):
        org = EvalImaginedDiscountFitnessStoreOrganism(
            seed=0, epsilon=0.0)
        self.assertFalse(org.keep_kind)
        self.assertFalse(org.imagined_discount)
        heir = EvalImaginedDiscountFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertFalse(heir.keep_kind)
        self.assertTrue(heir.imagined_discount)
        heir.hunger = 0.9
        self.assertAlmostEqual(heir.imagined_pain_value(), -0.2)


if __name__ == "__main__":
    unittest.main()

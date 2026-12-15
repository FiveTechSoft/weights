"""Ronda 112: la mirada imaginada rebaja el dolor como el paso."""

import unittest

from engine.nano_identity import IdentityWorld
from engine.nano_imagined_discount import (
    ImaginedDiscountFitnessStoreOrganism,
    ImaginedDiscountIdentityStoreOrganism)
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
    org = ImaginedDiscountIdentityStoreOrganism(
        seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    return org


class TestImaginedDiscount(unittest.TestCase):
    def test_candidate_shape_is_round107(self):
        org = ImaginedDiscountIdentityStoreOrganism(
            seed=0, epsilon=0.0)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.imagined_discount)

    def test_imagined_price_is_the_step_price(self):
        org = ImaginedDiscountIdentityStoreOrganism(
            seed=0, epsilon=0.0)
        org.hunger = 0.3
        self.assertAlmostEqual(org.imagined_pain_value(), -1.4)
        org.hunger = 0.9
        self.assertAlmostEqual(org.imagined_pain_value(), -0.2)
        self.assertAlmostEqual(
            org.imagined_pain_value(),
            -org.effective_pain_price())

    def test_satiated_imagined_price_is_whole(self):
        org = ImaginedDiscountIdentityStoreOrganism(
            seed=0, epsilon=0.0)
        org.hunger = 0.0
        self.assertEqual(org.imagined_pain_value(), -2.0)

    def test_piece_off_is_round107_price(self):
        org = ImaginedDiscountIdentityStoreOrganism(
            seed=0, epsilon=0.0, imagined_discount=False)
        org.hunger = 0.9
        self.assertEqual(org.imagined_pain_value(), -2.0)

    def test_piece_off_training_bytes_are_round107(self):
        a = trained(1, imagined_discount=False)
        b = RelationIdentityStoreOrganism(seed=1, epsilon=0.1)
        live(b, IdentityWorld(seed=1), 1000, revive=True)
        live(b, World(level=4, seed=1), 1000, revive=True)
        self.assertEqual(a.to_bytes(), b.to_bytes())

    def test_imagine_samples_the_current_price(self):
        org = trained(0)
        org.imagined_prices.clear()
        org.hunger = 0.5
        org._imagined_values = None
        org._imagine()
        self.assertEqual(org.imagined_prices, [1.0])
        self.assertIsNotNone(org._imagined_values)
        self.assertEqual(len(org._imagined_values),
                         org.action_base)

    def test_piece_off_imagine_samples_nothing(self):
        org = trained(0, imagined_discount=False)
        org._imagined_values = None
        org._imagine()
        self.assertEqual(org.imagined_prices, [])
        self.assertIsNotNone(org._imagined_values)

    def test_heir_inherits_piece_and_bytes(self):
        data = trained(0).to_bytes()
        heir = ImaginedDiscountIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertTrue(heir.imagined_discount)
        self.assertEqual(heir.imagined_prices, [])
        heir.hunger = 0.9
        self.assertAlmostEqual(heir.imagined_pain_value(), -0.2)
        off = ImaginedDiscountIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, imagined_discount=False)
        self.assertEqual(off.imagined_pain_value(), -2.0)

    def test_imagined_future_uses_discounted_values(self):
        org = trained(0)
        org.hunger = 0.9
        org._imagined_values = None
        org.store.history.append(0)
        hungry = org.imagined_future(0, 1)
        org.hunger = 0.0
        org._imagined_values = None
        satiated = org.imagined_future(0, 1)
        # hambriento, lo imaginado castiga menos el dolor
        self.assertGreaterEqual(hungry, satiated)

    def test_fitness_variant_has_no_kind(self):
        org = ImaginedDiscountFitnessStoreOrganism(
            seed=0, epsilon=0.0)
        self.assertFalse(org.keep_kind)
        org.hunger = 0.9
        self.assertAlmostEqual(org.imagined_pain_value(), -0.2)
        heir = ImaginedDiscountFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertFalse(heir.keep_kind)
        self.assertTrue(heir.imagined_discount)


if __name__ == "__main__":
    unittest.main()

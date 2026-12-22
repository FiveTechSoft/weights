"""Ronda 165: el heredero espera solo donde la clase manda."""

import unittest

from engine.nano_heir_side_wait_bit import (
    HeirSideWaitBitFitnessStoreOrganism,
    HeirSideWaitBitIdentityStoreOrganism)
from engine.nano_inherited_halved_bit import (
    InheritedHalvedBitIdentityStoreOrganism)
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


def trained(seed=0,
            cls=HeirSideWaitBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


class TestHeirSideWait(unittest.TestCase):
    def test_candidate_shape_is_round164_plus_heir_wait(self):
        org = HeirSideWaitBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, InheritedHalvedBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.heir_side_wait_bit)
        self.assertTrue(org.inherited_halved_bit)
        self.assertTrue(org.pain_wait_bit)
        self.assertFalse(org.born_from_bytes)
        self.assertEqual(org.heir_side_wait_skips, 0)

    def test_off_is_round164_byte_for_byte(self):
        a = trained(1, heir_side_wait_bit=False)
        b = trained(1, cls=InheritedHalvedBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.heir_side_wait_skips, 0)

    def test_training_is_round164_byte_for_byte(self):
        # Entrenando es fresh: espera como la 164.
        a = trained(2)
        b = trained(2, cls=InheritedHalvedBitIdentityStoreOrganism)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.heir_side_wait_skips, 0)

    def test_no_new_bytes_and_heir_born_inherited(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = HeirSideWaitBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.heir_side_wait_bit)
        self.assertTrue(heir.born_from_bytes)
        self.assertEqual(heir.heir_side_wait_skips, 0)
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)

    def test_heir_skips_wait_only_without_side(self):
        heir = HeirSideWaitBitIdentityStoreOrganism.from_bytes(
            trained(0).to_bytes(), seed=0, epsilon=0.02)
        heir.hunger = 0.3
        heir.pain_wait_pending = 3
        heir.danger_sensed = True
        self.assertFalse(heir._side_active())
        action = heir.act((1, 0, 0))
        self.assertNotEqual(action, 0)
        self.assertEqual(heir.heir_side_wait_skips, 1)
        # La espera sigue pendiente, no se gasta.
        self.assertEqual(heir.pain_wait_pending, 3)
        self.assertEqual(heir.pain_wait_steps, 0)

    def test_heir_waits_where_side_active(self):
        heir = HeirSideWaitBitIdentityStoreOrganism.from_bytes(
            trained(0).to_bytes(), seed=0, epsilon=0.02)
        heir.hunger = 0.3
        heir.pain_wait_pending = 3
        heir.danger_sensed = False
        self.assertTrue(heir._side_active())
        action = heir.act((1, 0, 0))
        self.assertEqual(action, 0)
        self.assertEqual(heir.heir_side_wait_skips, 0)
        self.assertEqual(heir.pain_wait_pending, 2)
        self.assertEqual(heir.pain_wait_steps, 1)

    def test_fresh_waits_even_without_side(self):
        org = HeirSideWaitBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        org.hunger = 0.3
        org.pain_wait_pending = 3
        org.danger_sensed = True
        action = org.act((1, 0, 0))
        self.assertEqual(action, 0)
        self.assertEqual(org.heir_side_wait_skips, 0)
        self.assertEqual(org.pain_wait_pending, 2)

    def test_frozen_does_not_skip(self):
        org = trained(0)
        frozen = HeirSideWaitBitIdentityStoreOrganism \
            .from_bytes(org.to_bytes(), seed=0, epsilon=0.02,
                        learn=False)
        frozen.hunger = 0.3
        frozen.pain_wait_pending = 3
        frozen.danger_sensed = True
        frozen.act((1, 0, 0))
        self.assertEqual(frozen.heir_side_wait_skips, 0)
        self.assertEqual(frozen.pain_wait_pending, 3)

    def test_without_kind_inert(self):
        org = HeirSideWaitBitFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.side_kind_shares(),
                         ((0.0, 0.0), (0.0, 0.0)))
        live(org, World(level=5, seed=0), 200, revive=True)
        self.assertEqual(org.heir_side_wait_skips, 0)
        self.assertEqual(org.pain_wait_steps, 0)


if __name__ == "__main__":
    unittest.main()

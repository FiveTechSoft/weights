"""Ronda 183: partir otra vez solo heredero."""

import unittest

from engine.nano_again_halved_bit import (
    AGAIN_HALVED_STREAK,
    AgainHalvedBitIdentityStoreOrganism)
from engine.nano_heir_again_halved_bit import (
    HeirAgainHalvedBitFitnessStoreOrganism,
    HeirAgainHalvedBitIdentityStoreOrganism)
from engine.nano_halved_counts_bit import (
    LongDriftingSideKindWorld)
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


def trained(seed=0, cls=HeirAgainHalvedBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


class TestHeirAgainHalved(unittest.TestCase):
    def test_candidate_shape_is_round182(self):
        org = HeirAgainHalvedBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, AgainHalvedBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.heir_again_halved_bit)
        self.assertTrue(org.again_halved_bit)
        self.assertTrue(org.late_streak_bonus_bit)
        self.assertTrue(org.fresh_streak_calm_dice_bit)
        self.assertTrue(org.heir_adult_dice_bit)
        self.assertFalse(org.born_from_bytes)
        self.assertEqual(org.again_halved_counts, 0)
        self.assertEqual(org.heir_again_halved_counts, 0)
        self.assertEqual(AGAIN_HALVED_STREAK, 24)
        
    def test_off_is_round182_byte_for_byte(self):
        a = trained(1, heir_again_halved_bit=False)
        b = trained(
            1, cls=AgainHalvedBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        fresh = HeirAgainHalvedBitIdentityStoreOrganism(
            seed=1, epsilon=0.02, heir_again_halved_bit=False)
        base = AgainHalvedBitIdentityStoreOrganism(
            seed=1, epsilon=0.02)
        live(fresh, LongDriftingSideKindWorld(seed=86001),
             1000, revive=True)
        live(base, LongDriftingSideKindWorld(seed=86001),
             1000, revive=True)
        self.assertEqual(fresh.meals, base.meals)
        self.assertEqual(fresh.pains, base.pains)
        self.assertEqual(fresh.again_halved_counts, 0)

    def test_training_is_round182_byte_for_byte(self):
        a = trained(2)
        b = trained(
            2, cls=AgainHalvedBitIdentityStoreOrganism)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.again_halved_counts, 0)

    def test_no_new_bytes_and_episode_does_not_travel(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = HeirAgainHalvedBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.heir_again_halved_bit)
        self.assertTrue(heir.again_halved_bit)
        self.assertTrue(heir.born_from_bytes)
        self.assertEqual(heir.no_exit_streak, 0)
        self.assertEqual(heir.again_halved_counts, 0)
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)

    def test_fresh_does_not_halve_again_in_long_streak(self):
        org = HeirAgainHalvedBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        org.own_side_counts = [
            [[10, 4], [6, 2]], [[8, 0], [2, 12]]]
        org.no_exit_streak = AGAIN_HALVED_STREAK
        org.live_one_step((0, 0, 1), 0, False, False)
        self.assertEqual(org.again_halved_counts, 0)
        self.assertEqual(org.heir_again_halved_counts, 0)
        self.assertFalse(org.again_halved_bit)
        # La base fresh si parte a racha 24: las cuentas
        # quedan a mitad, no a un cuarto como en la 182.
        self.assertEqual(
            org.own_side_counts,
            [[[5, 2], [3, 1]], [[4, 0], [1, 6]]])

    def test_below_streak_does_not_enter(self):
        org = HeirAgainHalvedBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        org.no_exit_streak = AGAIN_HALVED_STREAK - 1
        org.live_one_step((0, 0, 1), 0, False, False)
        self.assertEqual(org.again_halved_counts, 0)

    def test_heir_enters_too(self):
        heir = HeirAgainHalvedBitIdentityStoreOrganism.from_bytes(
            trained(0).to_bytes(), seed=0, epsilon=0.02)
        heir.no_exit_streak = AGAIN_HALVED_STREAK
        heir.live_one_step((0, 0, 1), 0, False, False)
        self.assertEqual(heir.again_halved_counts, 1)
        self.assertEqual(heir.heir_again_halved_counts, 1)
        # Una vez por episodio: no parte otra vez.
        heir.live_one_step((0, 0, 1), 0, False, False)
        self.assertEqual(heir.again_halved_counts, 1)

    def test_training_epsilon_does_not_enter(self):
        org = HeirAgainHalvedBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.no_exit_streak = AGAIN_HALVED_STREAK
        org.live_one_step((0, 0, 1), 0, False, False)
        self.assertEqual(org.again_halved_counts, 0)

    def test_frozen_does_not_enter(self):
        org = HeirAgainHalvedBitIdentityStoreOrganism(
            seed=0, epsilon=0.02, learn=False)
        org.no_exit_streak = AGAIN_HALVED_STREAK
        org.live_one_step((0, 0, 1), 0, False, False)
        self.assertEqual(org.again_halved_counts, 0)

    def test_without_kind_inert(self):
        org = HeirAgainHalvedBitFitnessStoreOrganism(
            seed=0, epsilon=0.02)
        self.assertFalse(org.keep_kind)
        org.no_exit_streak = AGAIN_HALVED_STREAK
        org.live_one_step((0, 0, 1), 0, False, False)
        self.assertEqual(org.again_halved_counts, 0)

    def test_heir_lives_in_long_drift(self):
        org = HeirAgainHalvedBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        live(org, LongDriftingSideKindWorld(seed=86000),
             1000, revive=True)
        self.assertGreater(org.meals + org.pains, 0)


if __name__ == "__main__":
    unittest.main()

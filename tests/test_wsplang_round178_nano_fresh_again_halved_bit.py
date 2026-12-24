"""Ronda 178: el fresh parte otra vez a racha 36."""

import unittest

from engine.nano_fresh_again_halved_bit import (
    FRESH_AGAIN_HALVED_STREAK,
    FreshAgainHalvedBitFitnessStoreOrganism,
    FreshAgainHalvedBitIdentityStoreOrganism)
from engine.nano_fresh_streak_calm_dice_bit import (
    FreshStreakCalmDiceBitIdentityStoreOrganism)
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


def trained(seed=0, cls=FreshAgainHalvedBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


def step_at_streak(org, streak):
    org.no_exit_streak = streak
    org.live_one_step((0, 0, 1), 0, False, False)
    org.no_exit_streak = streak


class TestFreshAgainHalved(unittest.TestCase):
    def test_candidate_shape_is_round177_fresh_only(self):
        org = FreshAgainHalvedBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, FreshStreakCalmDiceBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.fresh_again_halved_bit)
        self.assertTrue(org.fresh_streak_calm_dice_bit)
        self.assertTrue(org.heir_adult_dice_bit)
        self.assertFalse(org.born_from_bytes)
        self.assertEqual(org.fresh_again_halved_counts, 0)
        self.assertEqual(FRESH_AGAIN_HALVED_STREAK, 36)

    def test_off_is_round177_byte_for_byte(self):
        a = trained(1, fresh_again_halved_bit=False)
        b = trained(
            1, cls=FreshStreakCalmDiceBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        fresh = FreshAgainHalvedBitIdentityStoreOrganism(
            seed=1, epsilon=0.02, fresh_again_halved_bit=False)
        base = FreshStreakCalmDiceBitIdentityStoreOrganism(
            seed=1, epsilon=0.02)
        live(fresh, LongDriftingSideKindWorld(seed=86001),
             1000, revive=True)
        live(base, LongDriftingSideKindWorld(seed=86001),
             1000, revive=True)
        self.assertEqual(fresh.meals, base.meals)
        self.assertEqual(fresh.pains, base.pains)
        self.assertEqual(fresh.fresh_again_halved_counts, 0)

    def test_training_is_round177_byte_for_byte(self):
        a = trained(2)
        b = trained(
            2, cls=FreshStreakCalmDiceBitIdentityStoreOrganism)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.fresh_again_halved_counts, 0)

    def test_no_new_bytes_and_episode_does_not_travel(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = FreshAgainHalvedBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.fresh_again_halved_bit)
        self.assertTrue(heir.born_from_bytes)
        self.assertEqual(heir.no_exit_streak, 0)
        self.assertEqual(heir.fresh_again_halved_counts, 0)
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)

    def test_fresh_halves_once_per_episode(self):
        org = FreshAgainHalvedBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        org.own_side_counts = [[[8, 4], [6, 2]],
                               [[10, 0], [3, 5]]]
        step_at_streak(org, FRESH_AGAIN_HALVED_STREAK)
        self.assertEqual(org.fresh_again_halved_counts, 1)
        self.assertEqual(org.own_side_counts,
                         [[[2, 1], [1, 0]], [[2, 0], [0, 1]]])
        step_at_streak(org, FRESH_AGAIN_HALVED_STREAK + 5)
        self.assertEqual(org.fresh_again_halved_counts, 1)
        step_at_streak(org, 0)
        step_at_streak(org, FRESH_AGAIN_HALVED_STREAK)
        self.assertEqual(org.fresh_again_halved_counts, 2)

    def test_below_streak_does_not_enter(self):
        org = FreshAgainHalvedBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        step_at_streak(org, FRESH_AGAIN_HALVED_STREAK - 1)
        self.assertEqual(org.fresh_again_halved_counts, 0)

    def test_heir_does_not_enter(self):
        heir = FreshAgainHalvedBitIdentityStoreOrganism.from_bytes(
            trained(0).to_bytes(), seed=0, epsilon=0.02)
        step_at_streak(heir, FRESH_AGAIN_HALVED_STREAK)
        self.assertEqual(heir.fresh_again_halved_counts, 0)

    def test_training_epsilon_does_not_enter(self):
        org = FreshAgainHalvedBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        step_at_streak(org, FRESH_AGAIN_HALVED_STREAK)
        self.assertEqual(org.fresh_again_halved_counts, 0)

    def test_frozen_does_not_enter(self):
        org = FreshAgainHalvedBitIdentityStoreOrganism(
            seed=0, epsilon=0.02, learn=False)
        step_at_streak(org, FRESH_AGAIN_HALVED_STREAK)
        self.assertEqual(org.fresh_again_halved_counts, 0)

    def test_without_kind_inert(self):
        org = FreshAgainHalvedBitFitnessStoreOrganism(
            seed=0, epsilon=0.02)
        self.assertFalse(org.keep_kind)
        step_at_streak(org, FRESH_AGAIN_HALVED_STREAK)
        self.assertEqual(org.fresh_again_halved_counts, 0)

    def test_fresh_lives_in_long_drift(self):
        org = FreshAgainHalvedBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        live(org, LongDriftingSideKindWorld(seed=86000),
             1000, revive=True)
        self.assertGreater(org.meals + org.pains, 0)


if __name__ == "__main__":
    unittest.main()

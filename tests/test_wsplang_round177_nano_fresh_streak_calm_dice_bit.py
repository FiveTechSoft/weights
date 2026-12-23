"""Ronda 177: dados tranquilos en racha solo fresh."""

import unittest

from engine.nano_fresh_streak_calm_dice_bit import (
    FRESH_STREAK_CALM_DICE_SCALE,
    FRESH_STREAK_CALM_DICE_STREAK,
    FreshStreakCalmDiceBitFitnessStoreOrganism,
    FreshStreakCalmDiceBitIdentityStoreOrganism)
from engine.nano_streak_calm_dice_bit import (
    StreakCalmDiceBitIdentityStoreOrganism)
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


def trained(seed=0, cls=FreshStreakCalmDiceBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


class TestFreshStreakCalmDice(unittest.TestCase):
    def test_candidate_shape_is_round176_fresh_only(self):
        org = FreshStreakCalmDiceBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, StreakCalmDiceBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.fresh_streak_calm_dice_bit)
        self.assertTrue(org.streak_calm_dice_bit)
        self.assertTrue(org.heir_adult_dice_bit)
        self.assertTrue(org.heir_age_bonus_bit)
        self.assertTrue(org.fresh_age_bonus_bit)
        self.assertTrue(org.heir_age_dice_bit)
        self.assertFalse(org.born_from_bytes)
        self.assertEqual(org.fresh_streak_calm_dice_steps, 0)
        self.assertEqual(FRESH_STREAK_CALM_DICE_STREAK, 4)
        self.assertEqual(FRESH_STREAK_CALM_DICE_SCALE, 0.8)

    def test_off_is_round176_byte_for_byte(self):
        a = trained(1, fresh_streak_calm_dice_bit=False)
        b = trained(
            1, cls=StreakCalmDiceBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        fresh = FreshStreakCalmDiceBitIdentityStoreOrganism(
            seed=1, epsilon=0.02, fresh_streak_calm_dice_bit=False)
        base = StreakCalmDiceBitIdentityStoreOrganism(
            seed=1, epsilon=0.02)
        live(fresh, World(level=5, seed=1), 600, revive=True)
        live(base, World(level=5, seed=1), 600, revive=True)
        self.assertEqual(fresh.meals, base.meals)
        self.assertEqual(fresh.pains, base.pains)
        self.assertEqual(fresh.fresh_streak_calm_dice_steps, 0)

    def test_training_is_round176_byte_for_byte(self):
        # Entrenando epsilon 0,1: tira como la 176.
        a = trained(2)
        b = trained(
            2, cls=StreakCalmDiceBitIdentityStoreOrganism)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.fresh_streak_calm_dice_steps, 0)

    def test_no_new_bytes_and_streak_does_not_travel(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = FreshStreakCalmDiceBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.fresh_streak_calm_dice_bit)
        self.assertFalse(heir.streak_calm_dice_bit)
        self.assertTrue(heir.born_from_bytes)
        self.assertEqual(heir.no_exit_streak, 0)
        self.assertEqual(heir.fresh_streak_calm_dice_steps, 0)
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)

    def test_heir_does_not_enter(self):
        heir = FreshStreakCalmDiceBitIdentityStoreOrganism.from_bytes(
            trained(0).to_bytes(), seed=0, epsilon=0.02)
        heir.no_exit_streak = FRESH_STREAK_CALM_DICE_STREAK
        heir.act((0, 0, 1))
        self.assertEqual(heir.fresh_streak_calm_dice_steps, 0)
        self.assertEqual(heir.epsilon, 0.02)

    def test_off_heir_enters_like_round176(self):
        heir = FreshStreakCalmDiceBitIdentityStoreOrganism.from_bytes(
            trained(0).to_bytes(), seed=0, epsilon=0.02,
            fresh_streak_calm_dice_bit=False)
        self.assertTrue(heir.streak_calm_dice_bit)
        heir.no_exit_streak = FRESH_STREAK_CALM_DICE_STREAK
        heir.act((0, 0, 1))
        self.assertEqual(heir.fresh_streak_calm_dice_steps, 1)

    def test_fresh_enters_too(self):
        fresh = FreshStreakCalmDiceBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        fresh.no_exit_streak = FRESH_STREAK_CALM_DICE_STREAK
        fresh.act((0, 0, 1))
        self.assertEqual(fresh.fresh_streak_calm_dice_steps, 1)
        self.assertEqual(fresh.epsilon, 0.02)

    def test_training_epsilon_does_not_enter(self):
        org = FreshStreakCalmDiceBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.no_exit_streak = FRESH_STREAK_CALM_DICE_STREAK
        org.act((0, 0, 1))
        self.assertEqual(org.fresh_streak_calm_dice_steps, 0)

    def test_frozen_does_not_enter(self):
        org = FreshStreakCalmDiceBitIdentityStoreOrganism.from_bytes(
            trained(0).to_bytes(), seed=0, epsilon=0.02,
            learn=False)
        org.no_exit_streak = FRESH_STREAK_CALM_DICE_STREAK
        org.act((0, 0, 1))
        self.assertEqual(org.fresh_streak_calm_dice_steps, 0)

    def test_without_kind_inert(self):
        org = FreshStreakCalmDiceBitFitnessStoreOrganism.from_bytes(
            trained(0, cls=FreshStreakCalmDiceBitFitnessStoreOrganism)
            .to_bytes(), seed=0, epsilon=0.02)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.side_kind_shares(),
                         ((0.0, 0.0), (0.0, 0.0)))
        org.no_exit_streak = FRESH_STREAK_CALM_DICE_STREAK
        org.act((0, 0, 1))
        self.assertEqual(org.fresh_streak_calm_dice_steps, 0)

    def test_fresh_lives_and_dose_counts(self):
        org = FreshStreakCalmDiceBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        live(org, LongDriftingSideKindWorld(seed=86000),
             1000, revive=True)
        self.assertGreater(org.fresh_streak_calm_dice_steps, 0)


if __name__ == "__main__":
    unittest.main()

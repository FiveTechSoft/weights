"""Ronda 181: en racha larga la regla suena a mitad."""

import unittest

from engine.nano_late_streak_bonus_bit import (
    LATE_STREAK_BONUS_SCALE,
    LATE_STREAK_BONUS_STREAK,
    LateStreakBonusBitFitnessStoreOrganism,
    LateStreakBonusBitIdentityStoreOrganism)
from engine.nano_deep_streak_bonus_bit import (
    DeepStreakBonusBitIdentityStoreOrganism)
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


def trained(seed=0, cls=LateStreakBonusBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


class TestLateStreakBonus(unittest.TestCase):
    def test_candidate_shape_is_round180_streak(self):
        org = LateStreakBonusBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, DeepStreakBonusBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.late_streak_bonus_bit)
        self.assertFalse(org.deep_streak_bonus_bit)
        self.assertFalse(org.streak_bonus_bit)
        self.assertTrue(org.fresh_streak_calm_dice_bit)
        self.assertTrue(org.heir_adult_dice_bit)
        self.assertFalse(org.born_from_bytes)
        self.assertEqual(org.late_streak_bonus_steps, 0)
        self.assertEqual(LATE_STREAK_BONUS_STREAK, 12)
        self.assertEqual(LATE_STREAK_BONUS_SCALE, 0.5)

    def test_off_is_round180_byte_for_byte(self):
        a = trained(1, late_streak_bonus_bit=False)
        b = trained(
            1, cls=DeepStreakBonusBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        fresh = LateStreakBonusBitIdentityStoreOrganism(
            seed=1, epsilon=0.02, late_streak_bonus_bit=False)
        base = DeepStreakBonusBitIdentityStoreOrganism(
            seed=1, epsilon=0.02)
        live(fresh, LongDriftingSideKindWorld(seed=86001),
             1000, revive=True)
        live(base, LongDriftingSideKindWorld(seed=86001),
             1000, revive=True)
        self.assertEqual(fresh.meals, base.meals)
        self.assertEqual(fresh.pains, base.pains)
        self.assertEqual(fresh.late_streak_bonus_steps, 0)

    def test_training_is_round180_byte_for_byte(self):
        a = trained(2)
        b = trained(
            2, cls=DeepStreakBonusBitIdentityStoreOrganism)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.late_streak_bonus_steps, 0)

    def test_no_new_bytes_and_episode_does_not_travel(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = LateStreakBonusBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.late_streak_bonus_bit)
        self.assertTrue(heir.born_from_bytes)
        self.assertEqual(heir.no_exit_streak, 0)
        self.assertEqual(heir.late_streak_bonus_steps, 0)
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)

    def test_bonus_attenuated_in_streak(self):
        org = LateStreakBonusBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        org.no_exit_streak = LATE_STREAK_BONUS_STREAK
        org._late_streak_bonus_active = True
        base = DeepStreakBonusBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        base.no_exit_streak = LATE_STREAK_BONUS_STREAK
        for action in (0, 1, 2, 3):
            self.assertAlmostEqual(
                org.kind_bit_bonus(action),
                base.kind_bit_bonus(action)
                * LATE_STREAK_BONUS_SCALE)
        org._late_streak_bonus_active = False
        for action in (0, 1, 2, 3):
            self.assertEqual(org.kind_bit_bonus(action),
                             base.kind_bit_bonus(action))

    def test_act_counts_dose_in_streak(self):
        org = LateStreakBonusBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        org.no_exit_streak = LATE_STREAK_BONUS_STREAK
        org.act((0, 0, 1))
        self.assertEqual(org.late_streak_bonus_steps, 1)
        self.assertFalse(org._late_streak_bonus_active)

    def test_below_streak_does_not_enter(self):
        org = LateStreakBonusBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        org.no_exit_streak = LATE_STREAK_BONUS_STREAK - 1
        org.act((0, 0, 1))
        self.assertEqual(org.late_streak_bonus_steps, 0)

    def test_heir_enters_too(self):
        heir = LateStreakBonusBitIdentityStoreOrganism.from_bytes(
            trained(0).to_bytes(), seed=0, epsilon=0.02)
        heir.no_exit_streak = LATE_STREAK_BONUS_STREAK
        heir.act((0, 0, 1))
        self.assertEqual(heir.late_streak_bonus_steps, 1)

    def test_training_epsilon_does_not_enter(self):
        org = LateStreakBonusBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.no_exit_streak = LATE_STREAK_BONUS_STREAK
        org.act((0, 0, 1))
        self.assertEqual(org.late_streak_bonus_steps, 0)

    def test_frozen_does_not_enter(self):
        org = LateStreakBonusBitIdentityStoreOrganism(
            seed=0, epsilon=0.02, learn=False)
        org.no_exit_streak = LATE_STREAK_BONUS_STREAK
        org.act((0, 0, 1))
        self.assertEqual(org.late_streak_bonus_steps, 0)

    def test_without_kind_inert(self):
        org = LateStreakBonusBitFitnessStoreOrganism(
            seed=0, epsilon=0.02)
        self.assertFalse(org.keep_kind)
        org.no_exit_streak = LATE_STREAK_BONUS_STREAK
        org.act((0, 0, 1))
        self.assertEqual(org.late_streak_bonus_steps, 0)

    def test_heir_lives_in_long_drift(self):
        org = LateStreakBonusBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        live(org, LongDriftingSideKindWorld(seed=86000),
             1000, revive=True)
        self.assertGreater(org.meals + org.pains, 0)


if __name__ == "__main__":
    unittest.main()

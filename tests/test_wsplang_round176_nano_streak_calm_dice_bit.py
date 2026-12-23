"""Ronda 176: dados tranquilos en racha."""

import unittest

from engine.nano_heir_adult_dice_bit import (
    HeirAdultDiceBitIdentityStoreOrganism)
from engine.nano_streak_calm_dice_bit import (
    STREAK_CALM_DICE_SCALE,
    STREAK_CALM_DICE_STREAK,
    StreakCalmDiceBitFitnessStoreOrganism,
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


def trained(seed=0, cls=StreakCalmDiceBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


class TestStreakCalmDice(unittest.TestCase):
    def test_candidate_shape_is_round175_plus_calm_dice(self):
        org = StreakCalmDiceBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, HeirAdultDiceBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.streak_calm_dice_bit)
        self.assertTrue(org.heir_adult_dice_bit)
        self.assertTrue(org.heir_age_bonus_bit)
        self.assertTrue(org.fresh_age_bonus_bit)
        self.assertTrue(org.heir_age_dice_bit)
        self.assertFalse(org.born_from_bytes)
        self.assertEqual(org.streak_calm_dice_steps, 0)
        self.assertEqual(STREAK_CALM_DICE_STREAK, 4)
        self.assertEqual(STREAK_CALM_DICE_SCALE, 0.8)

    def test_off_is_round175_byte_for_byte(self):
        a = trained(1, streak_calm_dice_bit=False)
        b = trained(
            1, cls=HeirAdultDiceBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        fresh = StreakCalmDiceBitIdentityStoreOrganism(
            seed=1, epsilon=0.02, streak_calm_dice_bit=False)
        base = HeirAdultDiceBitIdentityStoreOrganism(
            seed=1, epsilon=0.02)
        live(fresh, World(level=5, seed=1), 600, revive=True)
        live(base, World(level=5, seed=1), 600, revive=True)
        self.assertEqual(fresh.meals, base.meals)
        self.assertEqual(fresh.pains, base.pains)
        self.assertEqual(fresh.streak_calm_dice_steps, 0)

    def test_training_is_round175_byte_for_byte(self):
        # Entrenando epsilon 0,1: tira como la 175.
        a = trained(2)
        b = trained(
            2, cls=HeirAdultDiceBitIdentityStoreOrganism)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.streak_calm_dice_steps, 0)

    def test_no_new_bytes_and_streak_does_not_travel(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = StreakCalmDiceBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.streak_calm_dice_bit)
        self.assertTrue(heir.born_from_bytes)
        self.assertEqual(heir.no_exit_streak, 0)
        self.assertEqual(heir.streak_calm_dice_steps, 0)
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)

    def test_calm_dice_scale_from_streak_4(self):
        heir = StreakCalmDiceBitIdentityStoreOrganism.from_bytes(
            trained(0).to_bytes(), seed=0, epsilon=0.02)
        orig = HeirAdultDiceBitIdentityStoreOrganism.act
        seen = []

        def spy(org, sense):
            seen.append(org.epsilon)
            return orig(org, sense)

        HeirAdultDiceBitIdentityStoreOrganism.act = spy
        try:
            heir.no_exit_streak = STREAK_CALM_DICE_STREAK - 1
            heir.act((0, 0, 1))
            heir.no_exit_streak = STREAK_CALM_DICE_STREAK
            heir.act((0, 0, 1))
        finally:
            HeirAdultDiceBitIdentityStoreOrganism.act = orig
        self.assertEqual(seen[0], 0.02)
        self.assertAlmostEqual(
            seen[1], 0.02 * STREAK_CALM_DICE_SCALE)
        self.assertEqual(heir.epsilon, 0.02)
        self.assertEqual(heir.streak_calm_dice_steps, 1)

    def test_fresh_enters_too(self):
        fresh = StreakCalmDiceBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        fresh.no_exit_streak = STREAK_CALM_DICE_STREAK
        fresh.act((0, 0, 1))
        self.assertEqual(fresh.streak_calm_dice_steps, 1)
        self.assertEqual(fresh.epsilon, 0.02)

    def test_training_epsilon_does_not_enter(self):
        org = StreakCalmDiceBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.no_exit_streak = STREAK_CALM_DICE_STREAK
        org.act((0, 0, 1))
        self.assertEqual(org.streak_calm_dice_steps, 0)

    def test_frozen_does_not_enter(self):
        org = StreakCalmDiceBitIdentityStoreOrganism.from_bytes(
            trained(0).to_bytes(), seed=0, epsilon=0.02,
            learn=False)
        org.no_exit_streak = STREAK_CALM_DICE_STREAK
        org.act((0, 0, 1))
        self.assertEqual(org.streak_calm_dice_steps, 0)

    def test_without_kind_inert(self):
        org = StreakCalmDiceBitFitnessStoreOrganism.from_bytes(
            trained(0, cls=StreakCalmDiceBitFitnessStoreOrganism)
            .to_bytes(), seed=0, epsilon=0.02)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.side_kind_shares(),
                         ((0.0, 0.0), (0.0, 0.0)))
        org.no_exit_streak = STREAK_CALM_DICE_STREAK
        org.act((0, 0, 1))
        self.assertEqual(org.streak_calm_dice_steps, 0)

    def test_heir_lives_and_dose_counts(self):
        org = StreakCalmDiceBitIdentityStoreOrganism.from_bytes(
            trained(2).to_bytes(), seed=2, epsilon=0.02)
        live(org, LongDriftingSideKindWorld(seed=86002),
             1000, revive=True)
        self.assertGreater(org.streak_calm_dice_steps, 0)


if __name__ == "__main__":
    unittest.main()

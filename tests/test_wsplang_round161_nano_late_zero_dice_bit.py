"""Ronda 161: sin salida doce latidos, no tirar dados."""

import unittest

from engine.nano_zero_dice_bit import (
    ZeroDiceBitIdentityStoreOrganism)
from engine.nano_late_zero_dice_bit import (
    LATE_ZERO_DICE_STREAK,
    LateZeroDiceBitFitnessStoreOrganism,
    LateZeroDiceBitIdentityStoreOrganism)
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


def trained(seed=0, cls=LateZeroDiceBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


class TestLateZeroDice(unittest.TestCase):
    def test_candidate_shape_is_round160_plus_late_zero_dice(self):
        org = LateZeroDiceBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, ZeroDiceBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.late_zero_dice_bit)
        self.assertTrue(org.pain_wait_bit)
        self.assertFalse(org.calm_dice_bit)
        self.assertFalse(org.zero_dice_bit)
        self.assertEqual(org.late_zero_dice_steps, 0)
        self.assertEqual(LATE_ZERO_DICE_STREAK, 12)

    def test_off_is_round160_byte_for_byte(self):
        a = trained(1, late_zero_dice_bit=False)
        b = trained(1, cls=ZeroDiceBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.pain_wait_steps, b.pain_wait_steps)
        self.assertEqual(a.late_zero_dice_steps, 0)

    def test_no_new_bytes_and_heir_born_without_streak(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = LateZeroDiceBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.late_zero_dice_bit)
        self.assertTrue(heir.pain_wait_bit)
        self.assertFalse(heir.calm_dice_bit)
        self.assertFalse(heir.zero_dice_bit)
        self.assertEqual(heir.late_zero_dice_steps, 0)
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)

    def test_streak_twelve_zeroes_epsilon_and_restores(self):
        org = LateZeroDiceBitIdentityStoreOrganism(
            seed=0, epsilon=0.5)
        org.no_exit_streak = LATE_ZERO_DICE_STREAK
        org.act((1, 0, 0))
        self.assertEqual(org.late_zero_dice_steps, 1)
        self.assertEqual(org.epsilon, 0.5)

    def test_short_streak_keeps_dice(self):
        org = LateZeroDiceBitIdentityStoreOrganism(
            seed=0, epsilon=0.5)
        org.no_exit_streak = LATE_ZERO_DICE_STREAK - 1
        org.act((1, 0, 0))
        self.assertEqual(org.late_zero_dice_steps, 0)
        self.assertEqual(org.epsilon, 0.5)

    def test_frozen_does_not_zero_dice(self):
        org = LateZeroDiceBitIdentityStoreOrganism(
            seed=0, epsilon=0.5, learn=False)
        org.no_exit_streak = LATE_ZERO_DICE_STREAK
        org.act((1, 0, 0))
        self.assertEqual(org.late_zero_dice_steps, 0)
        self.assertEqual(org.epsilon, 0.5)

    def test_without_kind_inert(self):
        org = LateZeroDiceBitFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.side_kind_shares(),
                         ((0.0, 0.0), (0.0, 0.0)))
        live(org, LongDriftingSideKindWorld(seed=0), 200,
             revive=True)
        self.assertEqual(org.own_side_counts,
                         [[[0, 0], [0, 0]], [[0, 0], [0, 0]]])
        self.assertEqual(org.local_writes, 0)
        self.assertEqual(org.pain_wait_steps, 0)
        self.assertEqual(org.late_zero_dice_steps, 0)


if __name__ == "__main__":
    unittest.main()

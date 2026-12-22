"""Ronda 163: esperar mas antes de partir las cuentas."""

import unittest

from engine.nano_gentle_rule_bit import (
    GentleRuleBitIdentityStoreOrganism)
from engine.nano_halved_counts_bit import (
    LongDriftingSideKindWorld)
from engine.nano_identity import IdentityWorld
from engine.nano_late_halved_counts_bit import (
    LATE_HALVED_COUNTS_STREAK,
    LateHalvedCountsBitFitnessStoreOrganism,
    LateHalvedCountsBitIdentityStoreOrganism)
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
            cls=LateHalvedCountsBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


class TestLateHalvedCounts(unittest.TestCase):
    def test_candidate_shape_is_round162_plus_late_halving(self):
        org = LateHalvedCountsBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, GentleRuleBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.late_halved_counts_bit)
        self.assertFalse(org.halved_counts_bit)
        self.assertTrue(org.gentle_rule_bit)
        self.assertTrue(org.late_zero_dice_bit)
        self.assertEqual(org.late_halved_counts, 0)
        self.assertEqual(LATE_HALVED_COUNTS_STREAK, 24)

    def test_off_is_round162_byte_for_byte(self):
        a = trained(1, late_halved_counts_bit=False)
        b = trained(1, cls=GentleRuleBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertTrue(a.halved_counts_bit)
        self.assertEqual(a.late_halved_counts, 0)

    def test_no_new_bytes_and_heir_born_late(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = LateHalvedCountsBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.late_halved_counts_bit)
        self.assertFalse(heir.halved_counts_bit)
        self.assertEqual(heir.late_halved_counts, 0)
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)

    def test_halves_once_at_streak_24_not_12(self):
        org = LateHalvedCountsBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        org.own_side_counts = [
            [[10, 4], [6, 2]], [[8, 0], [2, 12]]]
        sense = (0, 0, 0)
        org.no_exit_streak = 12
        org.live_one_step(sense, 0, False, False)
        self.assertEqual(org.late_halved_counts, 0)
        self.assertEqual(org.own_side_counts,
                         [[[10, 4], [6, 2]], [[8, 0], [2, 12]]])
        org.no_exit_streak = 24
        org.live_one_step(sense, 0, False, False)
        self.assertEqual(org.late_halved_counts, 1)
        self.assertEqual(org.own_side_counts,
                         [[[5, 2], [3, 1]], [[4, 0], [1, 6]]])
        org.no_exit_streak = 30
        org.live_one_step(sense, 0, False, False)
        self.assertEqual(org.late_halved_counts, 1)
        org.no_exit_streak = 0
        org.live_one_step(sense, 0, False, False)
        org.no_exit_streak = 24
        org.live_one_step(sense, 0, False, False)
        self.assertEqual(org.late_halved_counts, 2)

    def test_frozen_does_not_halve(self):
        org = trained(0)
        frozen = LateHalvedCountsBitIdentityStoreOrganism \
            .from_bytes(org.to_bytes(), seed=0, epsilon=0.02,
                        learn=False)
        before = [[list(pair) for pair in side]
                  for side in frozen.own_side_counts]
        frozen.no_exit_streak = 24
        frozen.live_one_step((0, 0, 0), 0, False, False)
        self.assertEqual(frozen.late_halved_counts, 0)
        self.assertEqual(frozen.own_side_counts, before)

    def test_without_kind_inert(self):
        org = LateHalvedCountsBitFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.side_kind_shares(),
                         ((0.0, 0.0), (0.0, 0.0)))
        live(org, LongDriftingSideKindWorld(seed=0), 200,
             revive=True)
        self.assertEqual(org.own_side_counts,
                         [[[0, 0], [0, 0]], [[0, 0], [0, 0]]])
        self.assertEqual(org.late_halved_counts, 0)
        self.assertEqual(org.gentle_rule_steps, 0)


if __name__ == "__main__":
    unittest.main()

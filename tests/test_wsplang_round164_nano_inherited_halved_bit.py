"""Ronda 164: lo heredado se parte antes que lo propio."""

import unittest

from engine.nano_halved_counts_bit import (
    LongDriftingSideKindWorld)
from engine.nano_identity import IdentityWorld
from engine.nano_inherited_halved_bit import (
    INHERITED_HALVED_STREAK,
    OWN_HALVED_STREAK,
    InheritedHalvedBitFitnessStoreOrganism,
    InheritedHalvedBitIdentityStoreOrganism)
from engine.nano_late_halved_counts_bit import (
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
            cls=InheritedHalvedBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


class TestInheritedHalved(unittest.TestCase):
    def test_candidate_shape_is_round163_plus_birth_halving(self):
        org = InheritedHalvedBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, LateHalvedCountsBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.inherited_halved_bit)
        self.assertFalse(org.late_halved_counts_bit)
        self.assertFalse(org.halved_counts_bit)
        self.assertTrue(org.gentle_rule_bit)
        self.assertFalse(org.born_from_bytes)
        self.assertEqual(org.inherited_halved_counts, 0)
        self.assertEqual(INHERITED_HALVED_STREAK, 12)
        self.assertEqual(OWN_HALVED_STREAK, 24)

    def test_off_is_round163_byte_for_byte(self):
        a = trained(1, inherited_halved_bit=False)
        b = trained(1, cls=LateHalvedCountsBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertTrue(a.late_halved_counts_bit)
        self.assertEqual(a.inherited_halved_counts, 0)

    def test_no_new_bytes_and_heir_born_inherited(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = InheritedHalvedBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.inherited_halved_bit)
        self.assertTrue(heir.born_from_bytes)
        self.assertFalse(heir.late_halved_counts_bit)
        self.assertEqual(heir.inherited_halved_counts, 0)
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)

    def test_heir_halves_at_12_fresh_at_24(self):
        counts = [[[10, 4], [6, 2]], [[8, 0], [2, 12]]]
        fresh = InheritedHalvedBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        fresh.own_side_counts = [
            [list(pair) for pair in side] for side in counts]
        fresh.no_exit_streak = 12
        fresh.live_one_step((0, 0, 0), 0, False, False)
        self.assertEqual(fresh.inherited_halved_counts, 0)
        self.assertEqual(fresh.own_side_counts, counts)
        fresh.no_exit_streak = 24
        fresh.live_one_step((0, 0, 0), 0, False, False)
        self.assertEqual(fresh.inherited_halved_counts, 1)
        self.assertEqual(fresh.own_side_counts,
                         [[[5, 2], [3, 1]], [[4, 0], [1, 6]]])
        heir = InheritedHalvedBitIdentityStoreOrganism.from_bytes(
            trained(0).to_bytes(), seed=0, epsilon=0.02)
        heir.own_side_counts = [
            [list(pair) for pair in side] for side in counts]
        heir.no_exit_streak = 12
        heir.live_one_step((0, 0, 0), 0, False, False)
        self.assertEqual(heir.inherited_halved_counts, 1)
        self.assertEqual(heir.own_side_counts,
                         [[[5, 2], [3, 1]], [[4, 0], [1, 6]]])
        heir.no_exit_streak = 30
        heir.live_one_step((0, 0, 0), 0, False, False)
        self.assertEqual(heir.inherited_halved_counts, 1)
        heir.no_exit_streak = 0
        heir.live_one_step((0, 0, 0), 0, False, False)
        heir.no_exit_streak = 12
        heir.live_one_step((0, 0, 0), 0, False, False)
        self.assertEqual(heir.inherited_halved_counts, 2)

    def test_frozen_does_not_halve(self):
        org = trained(0)
        frozen = InheritedHalvedBitIdentityStoreOrganism \
            .from_bytes(org.to_bytes(), seed=0, epsilon=0.02,
                        learn=False)
        before = [[list(pair) for pair in side]
                  for side in frozen.own_side_counts]
        frozen.no_exit_streak = 12
        frozen.live_one_step((0, 0, 0), 0, False, False)
        self.assertEqual(frozen.inherited_halved_counts, 0)
        self.assertEqual(frozen.own_side_counts, before)

    def test_without_kind_inert(self):
        org = InheritedHalvedBitFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.side_kind_shares(),
                         ((0.0, 0.0), (0.0, 0.0)))
        live(org, LongDriftingSideKindWorld(seed=0), 200,
             revive=True)
        self.assertEqual(org.own_side_counts,
                         [[[0, 0], [0, 0]], [[0, 0], [0, 0]]])
        self.assertEqual(org.inherited_halved_counts, 0)
        self.assertEqual(org.gentle_rule_steps, 0)


if __name__ == "__main__":
    unittest.main()

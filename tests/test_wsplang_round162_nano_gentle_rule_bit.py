"""Ronda 162: confiar un poco menos en la regla escrita."""

import unittest

from engine.nano_late_zero_dice_bit import (
    LateZeroDiceBitIdentityStoreOrganism)
from engine.nano_gentle_rule_bit import (
    GENTLE_RULE_SCALE,
    GentleRuleBitFitnessStoreOrganism,
    GentleRuleBitIdentityStoreOrganism)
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


def trained(seed=0, cls=GentleRuleBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


class TestGentleRule(unittest.TestCase):
    def test_candidate_shape_is_round161_plus_gentle_rule(self):
        org = GentleRuleBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, LateZeroDiceBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.gentle_rule_bit)
        self.assertTrue(org.late_zero_dice_bit)
        self.assertTrue(org.pain_wait_bit)
        self.assertFalse(org.calm_dice_bit)
        self.assertFalse(org.zero_dice_bit)
        self.assertEqual(org.gentle_rule_steps, 0)
        self.assertEqual(GENTLE_RULE_SCALE, 0.9)

    def test_off_is_round161_byte_for_byte(self):
        a = trained(1, gentle_rule_bit=False)
        b = trained(1, cls=LateZeroDiceBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.late_zero_dice_steps,
                         b.late_zero_dice_steps)
        self.assertEqual(a.gentle_rule_steps, 0)

    def test_no_new_bytes_and_heir_born_gentle(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = GentleRuleBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.gentle_rule_bit)
        self.assertTrue(heir.late_zero_dice_bit)
        self.assertEqual(heir.gentle_rule_steps, 0)
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)

    def test_bonus_is_nine_tenths_of_round161(self):
        org = trained(0)
        base = GentleRuleBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02,
            gentle_rule_bit=False)
        heir = GentleRuleBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        for org2 in (base, heir):
            org2.store.history = [4]
            org2.hunger = 0.5
        checked = 0
        for action in (-1, 0, 1):
            want = base.kind_bit_bonus(action)
            got = heir.kind_bit_bonus(action)
            self.assertAlmostEqual(got, 0.9 * want)
            if want != 0.0:
                checked += 1
        self.assertGreater(checked, 0)
        self.assertEqual(heir.gentle_rule_steps, checked)
        self.assertEqual(base.gentle_rule_steps, 0)

    def test_frozen_still_hears_gentle_rule(self):
        org = trained(0)
        frozen = GentleRuleBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02, learn=False)
        base = GentleRuleBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02, learn=False,
            gentle_rule_bit=False)
        for org2 in (base, frozen):
            org2.store.history = [4]
            org2.hunger = 0.5
        for action in (-1, 0, 1):
            self.assertAlmostEqual(
                frozen.kind_bit_bonus(action),
                0.9 * base.kind_bit_bonus(action))

    def test_without_kind_inert(self):
        org = GentleRuleBitFitnessStoreOrganism(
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
        self.assertEqual(org.gentle_rule_steps, 0)


if __name__ == "__main__":
    unittest.main()

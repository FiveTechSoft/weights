"""Ronda 187: atenuacion graduada por repeticion."""

import unittest

from engine.nano_heir_graded_hurt_bonus_bit import (
    HEIR_GRADED_HURT_COUNT,
    HEIR_GRADED_HURT_EXTRA,
    HeirGradedHurtBonusBitFitnessStoreOrganism,
    HeirGradedHurtBonusBitIdentityStoreOrganism)
from engine.nano_heir_repeat_hurt_bonus_bit import (
    HeirRepeatHurtBonusBitIdentityStoreOrganism)
from engine.nano_heir_recent_hurt_bonus_bit import (
    HEIR_RECENT_HURT_WINDOW)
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


def trained(seed=0,
            cls=HeirGradedHurtBonusBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


def heir(seed=0, **kwargs):
    return HeirGradedHurtBonusBitIdentityStoreOrganism \
        .from_bytes(trained(seed).to_bytes(), seed=seed,
                    epsilon=0.02, **kwargs)


class TestHeirDeeperHurtBonus(unittest.TestCase):
    def test_candidate_shape_is_round186(self):
        org = HeirGradedHurtBonusBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, HeirRepeatHurtBonusBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.heir_graded_hurt_bonus_bit)
        self.assertTrue(org.heir_recent_hurt_bonus_bit)
        self.assertTrue(org.heir_again_halved_bit)
        self.assertTrue(org.again_halved_bit)
        self.assertTrue(org.late_streak_bonus_bit)
        self.assertTrue(org.fresh_streak_calm_dice_bit)
        self.assertFalse(org.born_from_bytes)
        self.assertEqual(org.heir_graded_hurt_bonus_steps, 0)
        self.assertEqual(HEIR_RECENT_HURT_WINDOW, 5)
        self.assertEqual(HEIR_GRADED_HURT_COUNT, 2)
        self.assertAlmostEqual(HEIR_GRADED_HURT_EXTRA, 6.0 / 7.0)

    def test_off_is_round186_byte_for_byte(self):
        a = trained(1, heir_graded_hurt_bonus_bit=False)
        b = trained(
            1, cls=HeirRepeatHurtBonusBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        off = heir(1, heir_graded_hurt_bonus_bit=False)
        base = HeirRepeatHurtBonusBitIdentityStoreOrganism \
            .from_bytes(b.to_bytes(), seed=1, epsilon=0.02)
        live(off, LongDriftingSideKindWorld(seed=86001),
             1000, revive=True)
        live(base, LongDriftingSideKindWorld(seed=86001),
             1000, revive=True)
        self.assertEqual(off.meals, base.meals)
        self.assertEqual(off.pains, base.pains)
        self.assertEqual(off.heir_graded_hurt_bonus_steps, 0)

    def test_training_is_round186_byte_for_byte(self):
        a = trained(2)
        b = trained(
            2, cls=HeirRepeatHurtBonusBitIdentityStoreOrganism)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.heir_graded_hurt_bonus_steps, 0)

    def test_no_new_bytes_and_hurt_does_not_travel(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        born = heir(0)
        self.assertEqual(len(born.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(born.heir_graded_hurt_bonus_bit)
        self.assertTrue(born.born_from_bytes)
        self.assertEqual(born.heir_graded_hurt_bonus_steps, 0)
        self.assertEqual(born.own_side_counts,
                         org.own_side_counts)
        self.assertFalse(born._heir_graded())

    def test_heir_attenuates_after_hurt(self):
        org = heir(0)
        for _ in range(HEIR_GRADED_HURT_COUNT):
            org.live_one_step((0, 0, 1), 0, False, True)
        self.assertTrue(org._heir_graded())
        self.assertTrue(org._heir_graded())
        before = org.heir_graded_hurt_bonus_steps
        org.act((0, 0, 1))
        self.assertEqual(
            org.heir_graded_hurt_bonus_steps, before + 1)
        self.assertFalse(org._heir_graded_active)

    def test_window_expires(self):
        org = heir(0)
        org.live_one_step((0, 0, 1), 0, False, True)
        for _ in range(HEIR_RECENT_HURT_WINDOW + 1):
            org.live_one_step((0, 0, 1), 0, False, False)
        self.assertFalse(org._heir_graded())

    def test_fresh_and_training_do_not_enter(self):
        fresh = HeirGradedHurtBonusBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        fresh.live_one_step((0, 0, 1), 0, False, True)
        self.assertFalse(fresh._heir_graded())
        fresh.act((0, 0, 1))
        self.assertEqual(fresh.heir_graded_hurt_bonus_steps, 0)

    def test_frozen_does_not_enter(self):
        org = heir(0, learn=False)
        org.live_one_step((0, 0, 1), 0, False, True)
        self.assertFalse(org._heir_graded())
        org.act((0, 0, 1))
        self.assertEqual(org.heir_graded_hurt_bonus_steps, 0)

    def test_without_kind_inert(self):
        org = HeirGradedHurtBonusBitFitnessStoreOrganism(
            seed=0, epsilon=0.02)
        org.born_from_bytes = True
        self.assertFalse(org.keep_kind)
        org.live_one_step((0, 0, 1), 0, False, True)
        self.assertFalse(org._heir_graded())
        org.act((0, 0, 1))
        self.assertEqual(org.heir_graded_hurt_bonus_steps, 0)

    def test_bonus_is_scaled_while_active(self):
        org = heir(0)
        org._heir_graded_active = True
        scaled = org.kind_bit_bonus(0)
        org._heir_graded_active = False
        plain = org.kind_bit_bonus(0)
        self.assertAlmostEqual(
            scaled, plain * HEIR_GRADED_HURT_EXTRA)

    def test_heir_lives_in_long_drift(self):
        org = heir(0)
        live(org, LongDriftingSideKindWorld(seed=87000),
             1000, revive=True)
        self.assertGreater(org.meals + org.pains, 0)
        self.assertGreater(org.heir_graded_hurt_bonus_steps, 0)


if __name__ == "__main__":
    unittest.main()

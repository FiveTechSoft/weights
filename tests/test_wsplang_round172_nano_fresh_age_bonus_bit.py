"""Ronda 172: el fresh adulto escucha la regla mas bajo."""

import unittest

from engine.nano_fresh_age_bonus_bit import (
    FRESH_AGE_BONUS_SCALE,
    FRESH_AGE_BONUS_STEP,
    FreshAgeBonusBitFitnessStoreOrganism,
    FreshAgeBonusBitIdentityStoreOrganism)
from engine.nano_halved_counts_bit import (
    LongDriftingSideKindWorld)
from engine.nano_heir_hurt_probe_bit import (
    HeirHurtProbeBitIdentityStoreOrganism)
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


def trained(seed=0, cls=FreshAgeBonusBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


class TestFreshAgeBonus(unittest.TestCase):
    def test_candidate_shape_is_round171_plus_age_bonus(self):
        org = FreshAgeBonusBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, HeirHurtProbeBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.fresh_age_bonus_bit)
        self.assertTrue(org.heir_hurt_probe_bit)
        self.assertTrue(org.heir_dice_bit)
        self.assertFalse(org.born_from_bytes)
        self.assertEqual(org.fresh_age_bonus_steps, 0)
        self.assertEqual(org.adult_steps, 0)
        self.assertEqual(FRESH_AGE_BONUS_STEP, 500)
        self.assertEqual(FRESH_AGE_BONUS_SCALE, 0.95)

    def test_off_is_round171_byte_for_byte(self):
        a = trained(1, fresh_age_bonus_bit=False)
        b = trained(
            1, cls=HeirHurtProbeBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        fresh = FreshAgeBonusBitIdentityStoreOrganism(
            seed=1, epsilon=0.02, fresh_age_bonus_bit=False)
        base = HeirHurtProbeBitIdentityStoreOrganism(
            seed=1, epsilon=0.02)
        live(fresh, World(level=5, seed=1), 600, revive=True)
        live(base, World(level=5, seed=1), 600, revive=True)
        self.assertEqual(fresh.meals, base.meals)
        self.assertEqual(fresh.pains, base.pains)
        self.assertEqual(fresh.fresh_age_bonus_steps, 0)

    def test_training_is_round171_byte_for_byte(self):
        # Entrenando explora mucho: escucha como la 171.
        a = trained(2)
        b = trained(
            2, cls=HeirHurtProbeBitIdentityStoreOrganism)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.adult_steps, 0)
        self.assertEqual(a.fresh_age_bonus_steps, 0)

    def test_no_new_bytes_and_age_does_not_travel(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = FreshAgeBonusBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.fresh_age_bonus_bit)
        self.assertTrue(heir.born_from_bytes)
        self.assertEqual(heir.adult_steps, 0)
        self.assertEqual(heir.fresh_age_bonus_steps, 0)
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)

    def test_adult_fresh_attenuates_from_step_500(self):
        org = FreshAgeBonusBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        off = FreshAgeBonusBitIdentityStoreOrganism(
            seed=0, epsilon=0.02, fresh_age_bonus_bit=False)
        for o in (org, off):
            o.own_side_counts = [[[0, 4], [4, 0]],
                                 [[1, 3], [4, 0]]]
            o.hunger = 0.5
            o.danger_sensed = False
            o.store.history.append(4)
        org.adult_steps = FRESH_AGE_BONUS_STEP - 1
        self.assertEqual(org.kind_bit_bonus(1),
                         off.kind_bit_bonus(1))
        org.adult_steps = FRESH_AGE_BONUS_STEP
        self.assertAlmostEqual(
            org.kind_bit_bonus(1),
            off.kind_bit_bonus(1) * FRESH_AGE_BONUS_SCALE)

    def test_age_clock_counts_only_adult_steps(self):
        org = FreshAgeBonusBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        org.live_one_step((0, 0, 1), 0, False, False)
        self.assertEqual(org.adult_steps, 1)
        young = FreshAgeBonusBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        young.live_one_step((0, 0, 1), 0, False, False)
        self.assertEqual(young.adult_steps, 0)

    def test_heir_does_not_enter(self):
        heir = FreshAgeBonusBitIdentityStoreOrganism.from_bytes(
            trained(0).to_bytes(), seed=0, epsilon=0.02)
        live(heir, World(level=5, seed=0), 600, revive=True)
        self.assertEqual(heir.adult_steps, 0)
        self.assertEqual(heir.fresh_age_bonus_steps, 0)

    def test_frozen_does_not_enter(self):
        org = FreshAgeBonusBitIdentityStoreOrganism(
            seed=0, epsilon=0.02, learn=False)
        live(org, World(level=5, seed=0), 600, revive=True)
        self.assertEqual(org.adult_steps, 0)
        self.assertEqual(org.fresh_age_bonus_steps, 0)

    def test_without_kind_inert(self):
        org = FreshAgeBonusBitFitnessStoreOrganism(
            seed=0, epsilon=0.02)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.side_kind_shares(),
                         ((0.0, 0.0), (0.0, 0.0)))
        live(org, World(level=5, seed=0), 600, revive=True)
        self.assertEqual(org.adult_steps, 0)
        self.assertEqual(org.fresh_age_bonus_steps, 0)

    def test_fresh_lives_and_dose_counts(self):
        org = FreshAgeBonusBitIdentityStoreOrganism(
            seed=2, epsilon=0.02)
        live(org, LongDriftingSideKindWorld(seed=86002),
             1000, revive=True)
        self.assertEqual(org.adult_steps, 1000)
        self.assertGreater(org.fresh_age_bonus_steps, 0)


if __name__ == "__main__":
    unittest.main()

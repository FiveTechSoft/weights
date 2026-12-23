"""Ronda 175: el heredero adulto tira dados aun mas altos."""

import unittest

from engine.nano_heir_adult_dice_bit import (
    HEIR_ADULT_DICE_SCALE,
    HEIR_ADULT_DICE_STEP,
    HeirAdultDiceBitFitnessStoreOrganism,
    HeirAdultDiceBitIdentityStoreOrganism)
from engine.nano_heir_age_bonus_bit import (
    HeirAgeBonusBitIdentityStoreOrganism)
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


def trained(seed=0, cls=HeirAdultDiceBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


class TestHeirAdultDice(unittest.TestCase):
    def test_candidate_shape_is_round174_plus_adult_dice(self):
        org = HeirAdultDiceBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, HeirAgeBonusBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.heir_adult_dice_bit)
        self.assertTrue(org.heir_age_bonus_bit)
        self.assertTrue(org.fresh_age_bonus_bit)
        self.assertTrue(org.heir_age_dice_bit)
        self.assertTrue(org.heir_dice_bit)
        self.assertFalse(org.born_from_bytes)
        self.assertEqual(org.heir_adult_dice_steps, 0)
        self.assertEqual(org.heir_age_steps, 0)
        self.assertEqual(HEIR_ADULT_DICE_STEP, 500)
        self.assertEqual(HEIR_ADULT_DICE_SCALE, 1.2)

    def test_off_is_round174_byte_for_byte(self):
        a = trained(1, heir_adult_dice_bit=False)
        b = trained(
            1, cls=HeirAgeBonusBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        fresh = HeirAdultDiceBitIdentityStoreOrganism(
            seed=1, epsilon=0.02, heir_adult_dice_bit=False)
        base = HeirAgeBonusBitIdentityStoreOrganism(
            seed=1, epsilon=0.02)
        live(fresh, World(level=5, seed=1), 600, revive=True)
        live(base, World(level=5, seed=1), 600, revive=True)
        self.assertEqual(fresh.meals, base.meals)
        self.assertEqual(fresh.pains, base.pains)
        self.assertEqual(fresh.heir_adult_dice_steps, 0)

    def test_training_is_round174_byte_for_byte(self):
        # Entrenando no nacio de bytes: escucha como la 174.
        a = trained(2)
        b = trained(
            2, cls=HeirAgeBonusBitIdentityStoreOrganism)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.heir_age_steps, 0)
        self.assertEqual(a.heir_adult_dice_steps, 0)

    def test_no_new_bytes_and_age_does_not_travel(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = HeirAdultDiceBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.heir_adult_dice_bit)
        self.assertTrue(heir.born_from_bytes)
        self.assertEqual(heir.heir_age_steps, 0)
        self.assertEqual(heir.heir_adult_dice_steps, 0)
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)

    def test_adult_heir_scales_dice_from_step_500(self):
        heir = HeirAdultDiceBitIdentityStoreOrganism.from_bytes(
            trained(0).to_bytes(), seed=0, epsilon=0.02)
        orig = HeirAgeBonusBitIdentityStoreOrganism.act
        seen = []
        def spy(org, sense):
            seen.append(org.epsilon)
            return orig(org, sense)
        HeirAgeBonusBitIdentityStoreOrganism.act = spy
        try:
            heir.heir_age_steps = HEIR_ADULT_DICE_STEP - 1
            heir.act((0, 0, 1))
            heir.heir_age_steps = HEIR_ADULT_DICE_STEP
            heir.act((0, 0, 1))
        finally:
            HeirAgeBonusBitIdentityStoreOrganism.act = orig
        self.assertEqual(seen[0], 0.02)
        self.assertAlmostEqual(
            seen[1], 0.02 * HEIR_ADULT_DICE_SCALE)
        self.assertEqual(heir.epsilon, 0.02)
        self.assertEqual(heir.heir_adult_dice_steps, 1)

    def test_age_clock_counts_only_heir_steps(self):
        heir = HeirAdultDiceBitIdentityStoreOrganism.from_bytes(
            trained(0).to_bytes(), seed=0, epsilon=0.02)
        heir.live_one_step((0, 0, 1), 0, False, False)
        self.assertEqual(heir.heir_age_steps, 1)
        fresh = HeirAdultDiceBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        fresh.live_one_step((0, 0, 1), 0, False, False)
        self.assertEqual(fresh.heir_age_steps, 0)

    def test_fresh_does_not_enter(self):
        fresh = HeirAdultDiceBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        live(fresh, World(level=5, seed=0), 600, revive=True)
        self.assertEqual(fresh.heir_age_steps, 0)
        self.assertEqual(fresh.heir_adult_dice_steps, 0)

    def test_frozen_does_not_enter(self):
        org = HeirAdultDiceBitIdentityStoreOrganism.from_bytes(
            trained(0).to_bytes(), seed=0, epsilon=0.02,
            learn=False)
        live(org, World(level=5, seed=0), 600, revive=True)
        self.assertEqual(org.heir_age_steps, 0)
        self.assertEqual(org.heir_adult_dice_steps, 0)

    def test_without_kind_inert(self):
        org = HeirAdultDiceBitFitnessStoreOrganism.from_bytes(
            trained(0, cls=HeirAdultDiceBitFitnessStoreOrganism)
            .to_bytes(), seed=0, epsilon=0.02)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.side_kind_shares(),
                         ((0.0, 0.0), (0.0, 0.0)))
        live(org, World(level=5, seed=0), 600, revive=True)
        self.assertEqual(org.heir_age_steps, 0)
        self.assertEqual(org.heir_adult_dice_steps, 0)

    def test_heir_lives_and_dose_counts(self):
        org = HeirAdultDiceBitIdentityStoreOrganism.from_bytes(
            trained(2).to_bytes(), seed=2, epsilon=0.02)
        live(org, LongDriftingSideKindWorld(seed=86002),
             1000, revive=True)
        self.assertEqual(org.heir_age_steps, 1000)
        self.assertGreater(org.heir_adult_dice_steps, 0)


if __name__ == "__main__":
    unittest.main()

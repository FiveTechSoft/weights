"""Ronda 167: la regla del heredero habla mas alto."""

import unittest

from engine.nano_heir_danger_dice_bit import (
    HeirDangerDiceBitIdentityStoreOrganism)
from engine.nano_heir_kind_bonus_bit import (
    HEIR_KIND_BONUS_SCALE,
    HeirKindBonusBitFitnessStoreOrganism,
    HeirKindBonusBitIdentityStoreOrganism)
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
            cls=HeirKindBonusBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


class TestHeirKindBonus(unittest.TestCase):
    def test_candidate_shape_is_round166_plus_bonus(self):
        org = HeirKindBonusBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, HeirDangerDiceBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.heir_kind_bonus_bit)
        self.assertTrue(org.heir_danger_dice_bit)
        self.assertTrue(org.heir_side_wait_bit)
        self.assertFalse(org.born_from_bytes)
        self.assertEqual(org.heir_kind_bonus_steps, 0)
        self.assertEqual(HEIR_KIND_BONUS_SCALE, 1.05)

    def test_off_is_round166_byte_for_byte(self):
        a = trained(1, heir_kind_bonus_bit=False)
        b = trained(1, cls=HeirDangerDiceBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        heir = HeirKindBonusBitIdentityStoreOrganism.from_bytes(
            a.to_bytes(), seed=1, epsilon=0.02,
            heir_kind_bonus_bit=False)
        base = HeirDangerDiceBitIdentityStoreOrganism.from_bytes(
            b.to_bytes(), seed=1, epsilon=0.02)
        for action in range(4):
            self.assertEqual(heir.kind_bit_bonus(action),
                             base.kind_bit_bonus(action))
        self.assertEqual(heir.heir_kind_bonus_steps, 0)

    def test_training_is_round166_byte_for_byte(self):
        # Entrenando es fresh: bonus como la 166.
        a = trained(2)
        b = trained(2, cls=HeirDangerDiceBitIdentityStoreOrganism)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.heir_kind_bonus_steps, 0)

    def test_no_new_bytes_and_heir_born_inherited(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = HeirKindBonusBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.heir_kind_bonus_bit)
        self.assertTrue(heir.born_from_bytes)
        self.assertEqual(heir.heir_kind_bonus_steps, 0)
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)

    def test_heir_bonus_scaled_by_105(self):
        data = trained(0).to_bytes()
        heir = HeirKindBonusBitIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        base = HeirDangerDiceBitIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        scaled = 0
        for action in range(8):
            expected = base.kind_bit_bonus(action)
            got = heir.kind_bit_bonus(action)
            self.assertAlmostEqual(
                got, expected * HEIR_KIND_BONUS_SCALE)
            scaled += 1
        self.assertEqual(heir.heir_kind_bonus_steps, scaled)

    def test_fresh_bonus_not_scaled(self):
        org = HeirKindBonusBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        base = HeirDangerDiceBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        for action in range(4):
            self.assertEqual(org.kind_bit_bonus(action),
                             base.kind_bit_bonus(action))
        self.assertEqual(org.heir_kind_bonus_steps, 0)

    def test_frozen_does_not_enter(self):
        data = trained(0).to_bytes()
        frozen = HeirKindBonusBitIdentityStoreOrganism \
            .from_bytes(data, seed=0, epsilon=0.02,
                        learn=False)
        base = HeirDangerDiceBitIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, learn=False)
        for action in range(4):
            self.assertEqual(frozen.kind_bit_bonus(action),
                             base.kind_bit_bonus(action))
        self.assertEqual(frozen.heir_kind_bonus_steps, 0)

    def test_without_kind_inert(self):
        org = HeirKindBonusBitFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.side_kind_shares(),
                         ((0.0, 0.0), (0.0, 0.0)))
        live(org, World(level=5, seed=0), 200, revive=True)
        heir = HeirKindBonusBitFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        live(heir, World(level=5, seed=0), 200, revive=True)
        self.assertEqual(heir.heir_kind_bonus_steps, 0)

    def test_heir_lives_and_dose_counts(self):
        heir = HeirKindBonusBitIdentityStoreOrganism.from_bytes(
            trained(0).to_bytes(), seed=0, epsilon=0.02)
        live(heir, World(level=5, seed=0), 200, revive=True)
        self.assertGreater(heir.heir_kind_bonus_steps, 0)


if __name__ == "__main__":
    unittest.main()

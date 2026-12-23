"""Ronda 169: el heredero parte sus cuentas antes."""

import unittest

from engine.nano_heir_dice_bit import (
    HeirDiceBitIdentityStoreOrganism)
from engine.nano_heir_early_halved_bit import (
    HEIR_EARLY_HALVED_STREAK,
    HeirEarlyHalvedBitFitnessStoreOrganism,
    HeirEarlyHalvedBitIdentityStoreOrganism)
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


def trained(seed=0, cls=HeirEarlyHalvedBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


class TestHeirEarlyHalved(unittest.TestCase):
    def test_candidate_shape_is_round168_plus_early_halved(self):
        org = HeirEarlyHalvedBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, HeirDiceBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.heir_early_halved_bit)
        self.assertTrue(org.heir_dice_bit)
        self.assertTrue(org.heir_danger_dice_bit)
        self.assertTrue(org.heir_side_wait_bit)
        self.assertFalse(org.born_from_bytes)
        self.assertEqual(org.heir_early_halved_counts, 0)
        self.assertEqual(HEIR_EARLY_HALVED_STREAK, 10)

    def test_off_is_round168_byte_for_byte(self):
        a = trained(1, heir_early_halved_bit=False)
        b = trained(
            1, cls=HeirDiceBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        heir = HeirEarlyHalvedBitIdentityStoreOrganism.from_bytes(
            a.to_bytes(), seed=1, epsilon=0.02,
            heir_early_halved_bit=False)
        base = HeirDiceBitIdentityStoreOrganism.from_bytes(
            b.to_bytes(), seed=1, epsilon=0.02)
        live(heir, World(level=5, seed=1), 200, revive=True)
        live(base, World(level=5, seed=1), 200, revive=True)
        self.assertEqual(heir.meals, base.meals)
        self.assertEqual(heir.pains, base.pains)
        self.assertEqual(heir.heir_early_halved_counts, 0)

    def test_training_is_round168_byte_for_byte(self):
        # Entrenando es fresh: parte como la 168.
        a = trained(2)
        b = trained(
            2, cls=HeirDiceBitIdentityStoreOrganism)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.heir_early_halved_counts, 0)

    def test_no_new_bytes_and_heir_born_inherited(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = HeirEarlyHalvedBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.heir_early_halved_bit)
        self.assertTrue(heir.born_from_bytes)
        self.assertEqual(heir.heir_early_halved_counts, 0)
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)

    def test_heir_halves_at_streak_10_once(self):
        data = trained(0).to_bytes()
        heir = HeirEarlyHalvedBitIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        heir.own_side_counts = [[[8, 4], [2, 6]],
                                [[10, 0], [4, 4]]]
        heir.no_exit_streak = 9
        heir.live_one_step((1, 0, 1), 0, False, False)
        # live_one_step puede mover la racha; se fuerza
        # el episodio y se comprueba el partido una vez
        heir.no_exit_streak = 10
        heir._heir_early_halved_episode = False
        before = [[list(pair) for pair in side]
                  for side in heir.own_side_counts]
        heir.live_one_step((1, 0, 1), 0, False, False)
        heir.no_exit_streak = 12
        heir.live_one_step((1, 0, 1), 0, False, False)
        self.assertEqual(heir.heir_early_halved_counts, 1)
        self.assertEqual(
            heir.own_side_counts,
            [[[pair[0] // 2, pair[1] // 2] for pair in side]
             for side in before])

    def test_fresh_does_not_enter(self):
        org = HeirEarlyHalvedBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        live(org, World(level=5, seed=0), 200, revive=True)
        self.assertEqual(org.heir_early_halved_counts, 0)
        self.assertEqual(org.epsilon, 0.02)

    def test_frozen_does_not_enter(self):
        data = trained(0).to_bytes()
        frozen = HeirEarlyHalvedBitIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, learn=False)
        live(frozen, World(level=5, seed=0), 200, revive=True)
        self.assertEqual(frozen.heir_early_halved_counts, 0)

    def test_without_kind_inert(self):
        org = HeirEarlyHalvedBitFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.side_kind_shares(),
                         ((0.0, 0.0), (0.0, 0.0)))
        live(org, World(level=5, seed=0), 200, revive=True)
        heir = HeirEarlyHalvedBitFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        live(heir, World(level=5, seed=0), 200, revive=True)
        self.assertEqual(heir.heir_early_halved_counts, 0)

    def test_heir_lives_and_dose_counts(self):
        heir = HeirEarlyHalvedBitIdentityStoreOrganism.from_bytes(
            trained(0).to_bytes(), seed=0, epsilon=0.02)
        live(heir, LongDriftingSideKindWorld(seed=86000),
             1000, revive=True)
        self.assertGreater(heir.heir_early_halved_counts, 0)


if __name__ == "__main__":
    unittest.main()

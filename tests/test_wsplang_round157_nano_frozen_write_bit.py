"""Ronda 157: sin salida sostenida, no reescribir."""

import unittest

from engine.nano_calm_dice_bit import (
    CalmDiceBitIdentityStoreOrganism)
from engine.nano_frozen_write_bit import (
    FROZEN_WRITE_STREAK,
    FrozenWriteBitFitnessStoreOrganism,
    FrozenWriteBitIdentityStoreOrganism)
from engine.nano_halved_counts_bit import (
    LongDriftingSideKindWorld)
from engine.nano_identity import IdentityWorld
from engine.nano_relation import RelationMixtureBudgetedNanoStore
from engine.nano_relation_organism import (
    RelationIdentityStoreOrganism)
from engine.nano_sustained_probe_bit import (
    SUSTAINED_NO_EXIT_STEPS)
from engine.seed_organism import World


def live(org, world, steps, revive=False):
    for _ in range(steps):
        world.step(org)
        if not org.alive:
            if not revive:
                break
            org.alive = True
            org.hunger = 0.3


def trained(seed=0, cls=FrozenWriteBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


def contradiction_org(**kwargs):
    """Clase 0 confirmada como comida; llega un dolor."""
    org = FrozenWriteBitIdentityStoreOrganism(
        seed=0, epsilon=0.1, **kwargs)
    org.own_side_counts = [[[10, 0], [0, 10]],
                           [[10, 0], [0, 10]]]
    org.side_cell_confirmed = [[True, True], [True, True]]
    return org


class TestFrozenWrite(unittest.TestCase):
    def test_candidate_shape_is_round156_plus_frozen(self):
        org = FrozenWriteBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, CalmDiceBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.frozen_write_bit)
        self.assertTrue(org.calm_dice_bit)
        self.assertTrue(org.early_doubled_probe_bit)
        self.assertTrue(org.doubled_probe_bit)
        self.assertTrue(org.halved_counts_bit)
        self.assertTrue(org.sustained_probe_bit)
        self.assertEqual(FROZEN_WRITE_STREAK,
                         SUSTAINED_NO_EXIT_STEPS)
        self.assertEqual(org.frozen_write_steps, 0)
        self.assertEqual(org.no_exit_streak, 0)

    def test_off_is_round156_byte_for_byte(self):
        a = trained(1, frozen_write_bit=False)
        b = trained(1, cls=CalmDiceBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.local_writes, b.local_writes)
        self.assertEqual(a.halved_counts, b.halved_counts)
        self.assertEqual(a.calm_dice_steps, b.calm_dice_steps)
        self.assertEqual(a.frozen_write_steps, 0)

    def test_no_new_bytes_and_heir_born_without_streak(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = FrozenWriteBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.frozen_write_bit)
        self.assertTrue(heir.calm_dice_bit)
        self.assertEqual(heir.frozen_write_steps, 0)
        self.assertEqual(heir.no_exit_streak, 0)
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)

    def test_write_frozen_from_sustained_streak(self):
        org = contradiction_org()
        org.no_exit_streak = FROZEN_WRITE_STREAK - 1
        org.live_one_step((1, 0, 0), 1, ate=False, hurt=True)
        self.assertEqual(org.local_writes, 1)
        self.assertEqual(org.frozen_write_steps, 0)

        org = contradiction_org()
        org.no_exit_streak = FROZEN_WRITE_STREAK
        org.live_one_step((1, 0, 0), 1, ate=False, hurt=True)
        self.assertEqual(org.local_writes, 0)
        self.assertEqual(org.frozen_write_steps, 1)
        # manda la escritura entera de la 145: las dos
        # clases se reescriben, no solo la sentida
        self.assertEqual(org.inversion_writes, 1)
        self.assertEqual(org.own_side_counts,
                         [[[0, 10], [10, 0]],
                          [[0, 11], [10, 0]]])
        self.assertTrue(org.local_kind_bit)

    def test_off_does_not_freeze(self):
        org = contradiction_org(frozen_write_bit=False)
        org.no_exit_streak = FROZEN_WRITE_STREAK
        org.live_one_step((1, 0, 0), 1, ate=False, hurt=True)
        self.assertEqual(org.local_writes, 1)
        self.assertEqual(org.frozen_write_steps, 0)

    def test_calm_dice_still_intact(self):
        org = contradiction_org()
        org.no_exit_streak = 4
        org.act((1, 0, 0))
        self.assertEqual(org.calm_dice_steps, 1)
        self.assertEqual(org.epsilon, 0.1)

    def test_frozen_does_not_freeze(self):
        org = contradiction_org(learn=False)
        org.no_exit_streak = FROZEN_WRITE_STREAK
        org.live_one_step((1, 0, 0), 1, ate=False, hurt=True)
        self.assertEqual(org.frozen_write_steps, 0)

    def test_without_kind_inert(self):
        org = FrozenWriteBitFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.side_kind_shares(),
                         ((0.0, 0.0), (0.0, 0.0)))
        live(org, LongDriftingSideKindWorld(seed=0), 200,
             revive=True)
        self.assertEqual(org.own_side_counts,
                         [[[0, 0], [0, 0]], [[0, 0], [0, 0]]])
        self.assertEqual(org.local_writes, 0)
        self.assertEqual(org.calm_dice_steps, 0)
        self.assertEqual(org.frozen_write_steps, 0)
        self.assertEqual(org.no_exit_streak, 0)


if __name__ == "__main__":
    unittest.main()

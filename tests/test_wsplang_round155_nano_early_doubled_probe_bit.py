"""Ronda 155: sin salida cuatro latidos,
probar el doble de fuerte."""

import unittest

from engine.nano_doubled_probe_bit import (
    DOUBLED_PROBE_STREAK,
    DoubledProbeBitIdentityStoreOrganism)
from engine.nano_early_doubled_probe_bit import (
    EARLY_DOUBLED_PROBE_STREAK,
    EarlyDoubledProbeBitFitnessStoreOrganism,
    EarlyDoubledProbeBitIdentityStoreOrganism)
from engine.nano_halved_counts_bit import (
    HALVED_COUNTS_STREAK,
    HalvedCountsBitIdentityStoreOrganism,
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


def trained(seed=0, cls=EarlyDoubledProbeBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


def probe_org(**kwargs):
    """Clase 0 sin salida: izquierda peor que derecha."""
    org = EarlyDoubledProbeBitIdentityStoreOrganism(
        seed=0, epsilon=0.1, **kwargs)
    org.own_side_counts = [[[0, 10], [10, 0]],
                           [[2, 4], [10, 0]]]
    org.side_cell_confirmed = [[True, True], [True, True]]
    org.store.history = [4]  # direccion +1, clase 0
    org.hunger = 0.2
    return org


class TestEarlyDoubledProbe(unittest.TestCase):
    def test_candidate_shape_is_round154_plus_early_doubling(self):
        org = EarlyDoubledProbeBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, DoubledProbeBitIdentityStoreOrganism)
        self.assertIsInstance(
            org, HalvedCountsBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.early_doubled_probe_bit)
        self.assertTrue(org.doubled_probe_bit)
        self.assertTrue(org.halved_counts_bit)
        self.assertTrue(org.sustained_probe_bit)
        self.assertEqual(DOUBLED_PROBE_STREAK,
                         HALVED_COUNTS_STREAK)
        self.assertEqual(DOUBLED_PROBE_STREAK,
                         2 * SUSTAINED_NO_EXIT_STEPS)
        self.assertEqual(EARLY_DOUBLED_PROBE_STREAK,
                         SUSTAINED_NO_EXIT_STEPS - 2)
        self.assertEqual(org.early_doubled_probe_steps, 0)
        self.assertEqual(org.doubled_probe_steps, 0)
        self.assertEqual(org.no_exit_streak, 0)

    def test_off_is_round154_byte_for_byte(self):
        a = trained(1, early_doubled_probe_bit=False)
        b = trained(1, cls=DoubledProbeBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.probe_steps, b.probe_steps)
        self.assertEqual(a.halved_counts, b.halved_counts)
        self.assertEqual(a.doubled_probe_steps,
                         b.doubled_probe_steps)
        self.assertEqual(a.early_doubled_probe_steps, 0)

    def test_no_new_bytes_and_heir_born_without_streak(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = EarlyDoubledProbeBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.early_doubled_probe_bit)
        self.assertTrue(heir.doubled_probe_bit)
        self.assertEqual(heir.early_doubled_probe_steps, 0)
        self.assertEqual(heir.doubled_probe_steps, 0)
        self.assertEqual(heir.no_exit_streak, 0)
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)

    def test_bonus_doubles_from_four_steps(self):
        org = probe_org()
        org.no_exit_streak = EARLY_DOUBLED_PROBE_STREAK - 1
        single = org.kind_bit_bonus(1)
        self.assertNotEqual(single, 0.0)
        self.assertEqual(org.early_doubled_probe_steps, 0)
        org.no_exit_streak = EARLY_DOUBLED_PROBE_STREAK
        self.assertEqual(org.kind_bit_bonus(1), 2.0 * single)
        self.assertEqual(org.early_doubled_probe_steps, 1)
        self.assertEqual(org.kind_bit_bonus(-1),
                         -2.0 * single)
        org.no_exit_streak = SUSTAINED_NO_EXIT_STEPS
        probe = org.kind_bit_bonus(1)
        org.no_exit_streak = DOUBLED_PROBE_STREAK
        # a racha 12 el duplicado de la 154 ya va
        # dentro: cuadruple de la prueba sostenida
        self.assertEqual(org.kind_bit_bonus(1), 2.0 * probe)

    def test_off_does_not_double_early(self):
        org = probe_org(early_doubled_probe_bit=False)
        org.no_exit_streak = EARLY_DOUBLED_PROBE_STREAK
        single = probe_org()
        single.no_exit_streak = EARLY_DOUBLED_PROBE_STREAK - 1
        self.assertEqual(org.kind_bit_bonus(1),
                         single.kind_bit_bonus(1))
        self.assertEqual(org.early_doubled_probe_steps, 0)

    def test_halving_still_intact(self):
        org = probe_org()
        for _ in range(HALVED_COUNTS_STREAK):
            org.live_one_step((1, 0, 0), 0, ate=False,
                              hurt=False)
        self.assertEqual(org.halved_counts, 1)
        self.assertEqual(org.own_side_counts,
                         [[[0, 5], [5, 0]], [[1, 2], [5, 0]]])

    def test_local_write_still_intact(self):
        org = EarlyDoubledProbeBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.own_side_counts = [[[10, 0], [0, 10]],
                               [[10, 0], [0, 10]]]
        org.side_cell_confirmed = [[True, True], [True, True]]
        org.live_one_step((1, 0, 0), 1, ate=False, hurt=True)
        self.assertEqual(org.local_writes, 1)
        self.assertEqual(org.own_side_counts[0],
                         [[0, 10], [0, 10]])
        self.assertEqual(org.own_side_counts[1],
                         [[0, 11], [0, 10]])

    def test_frozen_does_not_double(self):
        org = probe_org(learn=False)
        org.no_exit_streak = DOUBLED_PROBE_STREAK
        off = probe_org(learn=False,
                        early_doubled_probe_bit=False)
        off.no_exit_streak = DOUBLED_PROBE_STREAK
        self.assertEqual(org.kind_bit_bonus(1),
                         off.kind_bit_bonus(1))
        self.assertEqual(org.early_doubled_probe_steps, 0)

    def test_without_kind_inert(self):
        org = EarlyDoubledProbeBitFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.side_kind_shares(),
                         ((0.0, 0.0), (0.0, 0.0)))
        live(org, LongDriftingSideKindWorld(seed=0), 200,
             revive=True)
        self.assertEqual(org.own_side_counts,
                         [[[0, 0], [0, 0]], [[0, 0], [0, 0]]])
        self.assertEqual(org.probe_steps, 0)
        self.assertEqual(org.local_writes, 0)
        self.assertEqual(org.halved_counts, 0)
        self.assertEqual(org.doubled_probe_steps, 0)
        self.assertEqual(org.early_doubled_probe_steps, 0)
        self.assertEqual(org.no_exit_streak, 0)


if __name__ == "__main__":
    unittest.main()

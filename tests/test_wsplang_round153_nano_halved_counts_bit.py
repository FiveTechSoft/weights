"""Ronda 153: sin salida el doble de sostenida,
partir las cuentas."""

import unittest

from engine.nano_halved_counts_bit import (
    HALVED_COUNTS_STREAK,
    HalvedCountsBitFitnessStoreOrganism,
    HalvedCountsBitIdentityStoreOrganism,
    LongDriftingSideKindWorld)
from engine.nano_identity import IdentityWorld
from engine.nano_no_exit_bit import DriftingSideKindWorld
from engine.nano_relation import RelationMixtureBudgetedNanoStore
from engine.nano_relation_organism import (
    RelationIdentityStoreOrganism)
from engine.nano_sustained_probe_bit import (
    SUSTAINED_NO_EXIT_STEPS,
    SustainedProbeBitIdentityStoreOrganism)
from engine.seed_organism import World


def live(org, world, steps, revive=False):
    for _ in range(steps):
        world.step(org)
        if not org.alive:
            if not revive:
                break
            org.alive = True
            org.hunger = 0.3


def trained(seed=0, cls=HalvedCountsBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


def probe_org(**kwargs):
    """Clase 0 sin salida: izquierda peor que derecha."""
    org = HalvedCountsBitIdentityStoreOrganism(
        seed=0, epsilon=0.1, **kwargs)
    org.own_side_counts = [[[0, 10], [10, 0]],
                           [[2, 4], [10, 0]]]
    org.side_cell_confirmed = [[True, True], [True, True]]
    org.store.history = [4]  # direccion +1, clase 0
    return org


class TestHalvedCounts(unittest.TestCase):
    def test_candidate_shape_is_round152_plus_halving(self):
        org = HalvedCountsBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, SustainedProbeBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.halved_counts_bit)
        self.assertTrue(org.sustained_probe_bit)
        self.assertEqual(HALVED_COUNTS_STREAK,
                         2 * SUSTAINED_NO_EXIT_STEPS)
        self.assertEqual(org.halved_counts, 0)
        self.assertEqual(org.no_exit_streak, 0)

    def test_long_world_drifts_350_to_650(self):
        world = LongDriftingSideKindWorld(seed=0)
        self.assertEqual(world.drift_steps, (350, 650))
        self.assertIsInstance(world, DriftingSideKindWorld)

    def test_off_is_round152_byte_for_byte(self):
        a = trained(1, halved_counts_bit=False)
        b = trained(1, cls=SustainedProbeBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.probe_steps, b.probe_steps)
        self.assertEqual(a.halved_counts, 0)

    def test_no_new_bytes_and_heir_born_without_episode(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = HalvedCountsBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.halved_counts_bit)
        self.assertEqual(heir.halved_counts, 0)
        self.assertEqual(heir.no_exit_streak, 0)
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)

    def test_halves_at_double_streak_once_per_episode(self):
        org = probe_org()
        for _ in range(HALVED_COUNTS_STREAK - 1):
            org.live_one_step((1, 0, 0), 0, ate=False,
                              hurt=False)
        self.assertEqual(org.halved_counts, 0)
        self.assertEqual(org.own_side_counts[0][0], [0, 10])
        org.live_one_step((1, 0, 0), 0, ate=False, hurt=False)
        self.assertEqual(org.no_exit_streak,
                         HALVED_COUNTS_STREAK)
        self.assertEqual(org.halved_counts, 1)
        self.assertEqual(org.own_side_counts,
                         [[[0, 5], [5, 0]], [[1, 2], [5, 0]]])
        # Sigue sin salida: no se parte otra vez en el episodio.
        for _ in range(6):
            org.live_one_step((1, 0, 0), 0, ate=False,
                              hurt=False)
        self.assertEqual(org.halved_counts, 1)
        # Con salida se reinicia el episodio.
        org.own_side_counts[1][0] = [10, 0]
        org.live_one_step((1, 0, 0), 0, ate=False, hurt=False)
        self.assertEqual(org.no_exit_streak, 0)

    def test_probe_still_opens_at_six(self):
        org = probe_org()
        org.hunger = 0.2
        org.no_exit_streak = SUSTAINED_NO_EXIT_STEPS
        self.assertNotEqual(org.kind_bit_bonus(1), 0.0)
        self.assertEqual(org.probe_steps, 1)
        self.assertEqual(org.halved_counts, 0)

    def test_local_write_still_intact(self):
        org = HalvedCountsBitIdentityStoreOrganism(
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

    def test_frozen_does_not_halve(self):
        org = probe_org(learn=False)
        org.no_exit_streak = HALVED_COUNTS_STREAK
        org.live_one_step((1, 0, 0), 0, ate=False, hurt=False)
        self.assertEqual(org.halved_counts, 0)
        self.assertEqual(org.own_side_counts[0][0], [0, 10])

    def test_off_does_not_halve(self):
        org = probe_org(halved_counts_bit=False)
        for _ in range(HALVED_COUNTS_STREAK + 2):
            org.live_one_step((1, 0, 0), 0, ate=False,
                              hurt=False)
        self.assertEqual(org.halved_counts, 0)

    def test_without_kind_inert(self):
        org = HalvedCountsBitFitnessStoreOrganism(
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
        self.assertEqual(org.no_exit_streak, 0)


if __name__ == "__main__":
    unittest.main()

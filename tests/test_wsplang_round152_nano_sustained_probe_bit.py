"""Ronda 152: sin salida sostenida seis latidos,
probar el lado menos malo."""

import unittest

from engine.nano_early_probe_bit import (
    EarlyProbeBitIdentityStoreOrganism)
from engine.nano_identity import IdentityWorld
from engine.nano_no_exit_bit import DriftingSideKindWorld
from engine.nano_relation import RelationMixtureBudgetedNanoStore
from engine.nano_relation_organism import (
    RelationIdentityStoreOrganism)
from engine.nano_sustained_probe_bit import (
    SUSTAINED_NO_EXIT_STEPS,
    SustainedProbeBitFitnessStoreOrganism,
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


def trained(seed=0, cls=SustainedProbeBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


def probe_org(**kwargs):
    """Clase 0 sin salida: izquierda peor que derecha."""
    org = SustainedProbeBitIdentityStoreOrganism(
        seed=0, epsilon=0.1, **kwargs)
    org.own_side_counts = [[[0, 10], [10, 0]],
                           [[2, 4], [10, 0]]]
    org.side_cell_confirmed = [[True, True], [True, True]]
    org.store.history = [4]  # direccion +1, clase 0
    return org


class TestSustainedProbe(unittest.TestCase):
    def test_candidate_shape_is_round151_plus_streak(self):
        org = SustainedProbeBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, EarlyProbeBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.sustained_probe_bit)
        self.assertTrue(org.early_probe_bit)
        self.assertTrue(org.local_kind_bit)
        self.assertEqual(SUSTAINED_NO_EXIT_STEPS, 6)
        self.assertEqual(org.no_exit_streak, 0)
        self.assertEqual(org.probe_steps, 0)
        self.assertEqual(org.local_writes, 0)

    def test_off_is_round151_byte_for_byte(self):
        a = trained(1, sustained_probe_bit=False)
        b = trained(1, cls=EarlyProbeBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.probe_steps, b.probe_steps)

    def test_no_new_bytes_and_heir_born_without_streak(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = SustainedProbeBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.sustained_probe_bit)
        self.assertEqual(heir.no_exit_streak, 0)
        self.assertEqual(heir.probe_steps, 0)
        self.assertEqual(heir.local_writes, 0)
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)

    def test_sustained_no_exit_probes_less_bad_side(self):
        org = probe_org()
        org.hunger = 0.2
        org.no_exit_streak = SUSTAINED_NO_EXIT_STEPS
        shares = org.side_kind_shares()
        expected = 0.3 * (shares[1][0] - shares[0][0]) / 2
        self.assertGreater(expected, 0.0)
        self.assertAlmostEqual(org.kind_bit_bonus(1), expected)
        self.assertAlmostEqual(org.kind_bit_bonus(-1), -expected)
        self.assertEqual(org.probe_steps, 1)
        self.assertEqual(org.no_exit_silenced, 0)

    def test_unsustained_keeps_round150_silence(self):
        org = probe_org()
        org.hunger = 0.9
        org.no_exit_streak = SUSTAINED_NO_EXIT_STEPS - 1
        self.assertEqual(org.kind_bit_bonus(1), 0.0)
        self.assertEqual(org.kind_bit_bonus(-1), 0.0)
        self.assertEqual(org.no_exit_silenced, 1)
        self.assertEqual(org.probe_steps, 0)

    def test_unsustained_below_silence_no_probe(self):
        org = probe_org()
        org.hunger = 0.2
        org.no_exit_streak = 0
        org.kind_bit_bonus(1)
        self.assertEqual(org.probe_steps, 0)
        self.assertEqual(org.no_exit_silenced, 0)

    def test_off_probes_without_streak_like_round151(self):
        org = probe_org(sustained_probe_bit=False)
        org.hunger = 0.2
        org.no_exit_streak = 0
        self.assertNotEqual(org.kind_bit_bonus(1), 0.0)
        self.assertEqual(org.probe_steps, 1)

    def test_streak_counts_and_resets(self):
        org = probe_org()
        # Latidos sentidos sin salida en la clase 0.
        for _ in range(3):
            org.live_one_step((1, 0, 0), 0, ate=False,
                              hurt=False)
        self.assertEqual(org.no_exit_streak, 3)
        # Con salida en la clase 0 la racha se reinicia.
        org.own_side_counts[1][0] = [10, 0]
        org.live_one_step((1, 0, 0), 0, ate=False, hurt=False)
        self.assertEqual(org.no_exit_streak, 0)

    def test_local_write_still_intact(self):
        org = SustainedProbeBitIdentityStoreOrganism(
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

    def test_frozen_does_not_probe(self):
        org = probe_org(learn=False)
        org.hunger = 0.9
        org.no_exit_streak = SUSTAINED_NO_EXIT_STEPS
        org.kind_bit_bonus(1)
        self.assertEqual(org.probe_steps, 0)
        self.assertEqual(org.no_exit_silenced, 0)

    def test_without_kind_inert(self):
        org = SustainedProbeBitFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.side_kind_shares(),
                         ((0.0, 0.0), (0.0, 0.0)))
        live(org, DriftingSideKindWorld(seed=0), 200,
             revive=True)
        self.assertEqual(org.own_side_counts,
                         [[[0, 0], [0, 0]], [[0, 0], [0, 0]]])
        self.assertEqual(org.probe_steps, 0)
        self.assertEqual(org.local_writes, 0)
        self.assertEqual(org.no_exit_streak, 0)


if __name__ == "__main__":
    unittest.main()

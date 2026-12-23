"""Ronda 170: el heredero prueba un latido antes."""

import unittest

from engine.nano_heir_early_halved_bit import (
    HeirEarlyHalvedBitIdentityStoreOrganism)
from engine.nano_heir_sustained_probe_bit import (
    HEIR_SUSTAINED_PROBE_STREAK,
    HeirSustainedProbeBitFitnessStoreOrganism,
    HeirSustainedProbeBitIdentityStoreOrganism)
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


def trained(seed=0, cls=HeirSustainedProbeBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


class TestHeirSustainedProbe(unittest.TestCase):
    def test_candidate_shape_is_round169_plus_sustained_probe(self):
        org = HeirSustainedProbeBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, HeirEarlyHalvedBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.heir_sustained_probe_bit)
        self.assertTrue(org.heir_dice_bit)
        self.assertTrue(org.heir_danger_dice_bit)
        self.assertTrue(org.heir_side_wait_bit)
        self.assertFalse(org.born_from_bytes)
        self.assertEqual(org.heir_sustained_probe_steps, 0)
        self.assertEqual(HEIR_SUSTAINED_PROBE_STREAK, 5)

    def test_off_is_round169_byte_for_byte(self):
        a = trained(1, heir_sustained_probe_bit=False)
        b = trained(
            1, cls=HeirEarlyHalvedBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        heir = HeirSustainedProbeBitIdentityStoreOrganism.from_bytes(
            a.to_bytes(), seed=1, epsilon=0.02,
            heir_sustained_probe_bit=False)
        base = HeirEarlyHalvedBitIdentityStoreOrganism.from_bytes(
            b.to_bytes(), seed=1, epsilon=0.02)
        live(heir, World(level=5, seed=1), 200, revive=True)
        live(base, World(level=5, seed=1), 200, revive=True)
        self.assertEqual(heir.meals, base.meals)
        self.assertEqual(heir.pains, base.pains)
        self.assertEqual(heir.heir_sustained_probe_steps, 0)

    def test_training_is_round169_byte_for_byte(self):
        # Entrenando es fresh: prueba como la 169.
        a = trained(2)
        b = trained(
            2, cls=HeirEarlyHalvedBitIdentityStoreOrganism)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.heir_sustained_probe_steps, 0)

    def test_no_new_bytes_and_heir_born_inherited(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = HeirSustainedProbeBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.heir_sustained_probe_bit)
        self.assertTrue(heir.born_from_bytes)
        self.assertEqual(heir.heir_sustained_probe_steps, 0)
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)

    def test_heir_probes_at_streak_5(self):
        data = trained(0).to_bytes()
        heir = HeirSustainedProbeBitIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        off = HeirSustainedProbeBitIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02,
            heir_sustained_probe_bit=False)
        for org in (heir, off):
            # sin salida en la clase 0: ambas celdas <= 0
            org.own_side_counts = [[[0, 4], [4, 0]],
                                   [[1, 3], [4, 0]]]
            org.hunger = 0.5
            org.danger_sensed = False
            org.store.history.append(4)
            org.no_exit_streak = 5
        self.assertNotEqual(heir.kind_bit_bonus(1),
                            off.kind_bit_bonus(1))
        self.assertGreater(heir.heir_sustained_probe_steps, 0)
        self.assertEqual(off.heir_sustained_probe_steps, 0)
        # a racha 4 todavia calla como la 169
        heir.no_exit_streak = 4
        off.no_exit_streak = 4
        self.assertEqual(heir.kind_bit_bonus(1),
                         off.kind_bit_bonus(1))

    def test_fresh_does_not_enter(self):
        org = HeirSustainedProbeBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        live(org, World(level=5, seed=0), 200, revive=True)
        self.assertEqual(org.heir_sustained_probe_steps, 0)
        self.assertEqual(org.epsilon, 0.02)

    def test_frozen_does_not_enter(self):
        data = trained(0).to_bytes()
        frozen = HeirSustainedProbeBitIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, learn=False)
        live(frozen, World(level=5, seed=0), 200, revive=True)
        self.assertEqual(frozen.heir_sustained_probe_steps, 0)

    def test_without_kind_inert(self):
        org = HeirSustainedProbeBitFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.side_kind_shares(),
                         ((0.0, 0.0), (0.0, 0.0)))
        live(org, World(level=5, seed=0), 200, revive=True)
        heir = HeirSustainedProbeBitFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        live(heir, World(level=5, seed=0), 200, revive=True)
        self.assertEqual(heir.heir_sustained_probe_steps, 0)

    def test_heir_lives_and_dose_counts(self):
        heir = HeirSustainedProbeBitIdentityStoreOrganism.from_bytes(
            trained(0).to_bytes(), seed=0, epsilon=0.02)
        live(heir, LongDriftingSideKindWorld(seed=86000),
             1000, revive=True)
        self.assertGreater(heir.heir_sustained_probe_steps, 0)


if __name__ == "__main__":
    unittest.main()

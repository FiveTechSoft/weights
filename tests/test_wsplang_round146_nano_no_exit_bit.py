"""Ronda 146: la ley deriva, sin salida el hambre calla."""

import unittest

from engine.nano_identity import IdentityWorld
from engine.nano_kind_bit import KIND_BIT_WEIGHT
from engine.nano_no_exit_bit import (
    NO_EXIT_HUNGER,
    DriftingSideKindWorld,
    NoExitBitFitnessStoreOrganism,
    NoExitBitIdentityStoreOrganism)
from engine.nano_relation import RelationMixtureBudgetedNanoStore
from engine.nano_relation_organism import (
    RelationIdentityStoreOrganism)
from engine.nano_written_inversion_bit import (
    WrittenInversionBitIdentityStoreOrganism)
from engine.seed_organism import World


def live(org, world, steps, revive=False):
    for _ in range(steps):
        world.step(org)
        if not org.alive:
            if not revive:
                break
            org.alive = True
            org.hunger = 0.3


def trained(seed=0, cls=NoExitBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


def no_exit_org(**kwargs):
    """Clase 1 negativa por ambos lados, clase 0 positiva."""
    org = NoExitBitIdentityStoreOrganism(
        seed=0, epsilon=0.1, **kwargs)
    org.own_side_counts = [[[10, 0], [0, 10]],
                           [[10, 0], [0, 10]]]
    org.side_cell_confirmed = [[True, True], [True, True]]
    return org


class TestNoExit(unittest.TestCase):
    def test_candidate_shape_is_round145_plus_silence(self):
        org = NoExitBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, WrittenInversionBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.no_exit_bit)
        self.assertTrue(org.written_inversion_bit)
        self.assertEqual(org.no_exit_silenced, 0)
        self.assertEqual(NO_EXIT_HUNGER, 0.5)

    def test_off_is_round145_byte_for_byte(self):
        a = trained(1, no_exit_bit=False)
        b = trained(
            1, cls=WrittenInversionBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.own_kind_counts, b.own_kind_counts)
        self.assertEqual(a.own_near_counts, b.own_near_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.no_exit_silenced, 0)

    def test_no_new_bytes(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = NoExitBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.no_exit_bit)
        self.assertEqual(heir.no_exit_silenced, 0)
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)

    def test_no_exit_silences_when_hungry(self):
        org = no_exit_org()
        org.hunger = NO_EXIT_HUNGER
        # direccion +1, clase 1: historia 5
        org.store.history = [5]
        self.assertEqual(org.kind_bit_bonus(1), 0.0)
        self.assertEqual(org.kind_bit_bonus(-1), 0.0)
        self.assertEqual(org.no_exit_silenced, 1)

    def test_no_exit_rules_below_half_hunger(self):
        org = no_exit_org()
        org.hunger = NO_EXIT_HUNGER - 0.01
        org.store.history = [5]
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), -KIND_BIT_WEIGHT)
        self.assertEqual(org.no_exit_silenced, 0)

    def test_with_an_exit_the_rule_rules_hungry(self):
        org = no_exit_org()
        org.hunger = 0.9
        # clase 0 positiva por ambos lados: historia 4
        org.store.history = [4]
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), KIND_BIT_WEIGHT)
        self.assertEqual(org.no_exit_silenced, 0)

    def test_one_positive_side_is_an_exit(self):
        org = no_exit_org()
        org.own_side_counts[0][1] = [10, 0]
        org.hunger = 0.9
        org.store.history = [5]
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), -KIND_BIT_WEIGHT)
        self.assertEqual(org.no_exit_silenced, 0)

    def test_zero_cells_are_not_no_exit(self):
        org = NoExitBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.hunger = 0.9
        org.store.history = [5]
        self.assertEqual(org.kind_bit_bonus(1), 0.0)
        self.assertEqual(org.no_exit_silenced, 0)

    def test_drift_world_endpoints(self):
        world = DriftingSideKindWorld(seed=0)
        org = NoExitBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        live(org, world, 399, revive=True)
        self.assertFalse(world.flip)
        live(org, world, 201, revive=True)
        self.assertTrue(world.flip)
        live(org, world, 100, revive=True)
        self.assertTrue(world.flip)

    def test_fresh_lives_in_drifting_law_better_than_base(self):
        cand = NoExitBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        live(cand, DriftingSideKindWorld(seed=86000), 1000)
        base = NoExitBitIdentityStoreOrganism(
            seed=0, epsilon=0.02, no_exit_bit=False)
        live(base, DriftingSideKindWorld(seed=86000), 1000)
        self.assertGreater(cand.meals, base.meals)
        self.assertGreater(cand.no_exit_silenced, 0)

    def test_frozen_does_not_silence(self):
        org = no_exit_org(learn=False)
        org.hunger = 0.9
        org.store.history = [5]
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), -KIND_BIT_WEIGHT)
        self.assertEqual(org.no_exit_silenced, 0)

    def test_without_kind_inert(self):
        org = NoExitBitFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.side_kind_shares(),
                         ((0.0, 0.0), (0.0, 0.0)))
        live(org, DriftingSideKindWorld(seed=0), 200,
             revive=True)
        self.assertEqual(org.own_side_counts,
                         [[[0, 0], [0, 0]], [[0, 0], [0, 0]]])
        self.assertEqual(org.no_exit_silenced, 0)


if __name__ == "__main__":
    unittest.main()

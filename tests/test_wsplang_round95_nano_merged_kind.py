"""Ronda 95: la clase no cruza cuando la direccion es cero."""

import unittest

from engine.nano_identity import IdentityWorld
from engine.nano_merged_kind import (
    MergedKindFitnessStoreOrganism,
    MergedKindIdentityStoreOrganism)
from engine.nano_pruned_beat import PrunedBeatIdentityStoreOrganism
from engine.seed_organism import World


def live(org, world, steps, revive=False):
    for _ in range(steps):
        world.step(org)
        if not org.alive:
            if not revive:
                break
            org.alive = True
            org.hunger = 0.3


class TestMergedKind(unittest.TestCase):
    def test_candidate_shape(self):
        org = MergedKindIdentityStoreOrganism(seed=0, epsilon=0.0)
        self.assertTrue(org.merge_dir0)
        self.assertEqual(org.prune, "food_dir")
        self.assertEqual(org.alphabet, 15)
        self.assertEqual(org.action_base, 7)
        self.assertEqual(org.outcome_base, 10)
        self.assertEqual(org.store.alphabet, 15)
        self.assertTrue(org.lookahead)

    def test_kind_merges_only_at_zero_direction(self):
        org = MergedKindIdentityStoreOrganism(seed=0, epsilon=0.0)
        # alineado, la clase no cruza
        self.assertEqual(org._sense_symbol((0, 0, 0)),
                         org._sense_symbol((0, 1, 0)))
        self.assertEqual(org._sense_symbol((0, 1, 0)), 2)
        # a un lado, la clase sigue distinguiendo
        self.assertNotEqual(org._sense_symbol((-1, 0, 0)),
                            org._sense_symbol((-1, 1, 0)))
        self.assertNotEqual(org._sense_symbol((1, 0, 0)),
                            org._sense_symbol((1, 1, 0)))
        symbols = {org._sense_symbol((d, k, 0))
                   for d in (-1, 0, 1) for k in (0, 1)}
        self.assertEqual(symbols, {0, 1, 2, 3, 4})

    def test_with_danger_only_the_side_crosses(self):
        org = MergedKindIdentityStoreOrganism(seed=0, epsilon=0.0)
        east = {org._sense_symbol((d, k, 1))
                for d in (-1, 0, 1) for k in (0, 1)}
        west = {org._sense_symbol((d, k, -1))
                for d in (-1, 0, 1) for k in (0, 1)}
        self.assertEqual(east, {6})
        self.assertEqual(west, {5})

    def test_no_merge_is_round94(self):
        org = MergedKindIdentityStoreOrganism(
            seed=0, epsilon=0.0, merge_dir0=False)
        base = PrunedBeatIdentityStoreOrganism(seed=0, epsilon=0.0)
        self.assertEqual(org.alphabet, 16)
        self.assertEqual(org.action_base, 8)
        self.assertEqual(org.outcome_base, 11)
        for sense in [(1, 1, 0), (-1, 0, 1), (0, 1, -1), (0, 0, 0)]:
            self.assertEqual(org._sense_symbol(sense),
                             base._sense_symbol(sense))

    def test_merge_without_prune_is_solo_dir0(self):
        org = MergedKindIdentityStoreOrganism(
            seed=0, epsilon=0.0, prune="none")
        self.assertEqual(org.alphabet, 19)
        self.assertEqual(org.action_base, 11)
        self.assertEqual(org.outcome_base, 14)
        # fundida en cero, con peligro direccion x lado entero
        self.assertEqual(org._sense_symbol((0, 0, 0)),
                         org._sense_symbol((0, 1, 0)))
        self.assertNotEqual(org._sense_symbol((1, 0, 1)),
                            org._sense_symbol((1, 0, -1)))
        self.assertNotEqual(org._sense_symbol((1, 0, 1)),
                            org._sense_symbol((-1, 0, 1)))

    def test_no_kind_shape_unchanged(self):
        org = MergedKindFitnessStoreOrganism(seed=0, epsilon=0.0)
        self.assertEqual(org.alphabet, 13)
        self.assertEqual(org.action_base, 5)
        self.assertEqual(org.outcome_base, 8)
        self.assertEqual(org._sense_symbol((1, 0, 0)), 2)
        self.assertEqual(org._sense_symbol((1, 1, 0)), 2)
        self.assertEqual(org._sense_symbol((-1, 0, 1)), 4)
        self.assertEqual(org._sense_symbol((1, 0, -1)), 3)

    def test_unknown_prune_is_rejected(self):
        with self.assertRaises(ValueError):
            MergedKindIdentityStoreOrganism(seed=0, prune="clase")

    def test_bytes_round_trip_and_form_must_match(self):
        org = MergedKindIdentityStoreOrganism(seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0), 500, revive=True)
        live(org, World(level=4, seed=0), 500, revive=True)
        data = org.to_bytes()
        heir = MergedKindIdentityStoreOrganism.from_bytes(
            data, seed=1, epsilon=0.02)
        self.assertEqual(heir.alphabet, 15)
        self.assertEqual(heir.action_base, 7)
        self.assertEqual(heir.outcome_base, 10)
        self.assertEqual(heir.store.alphabet, 15)
        # los bytes de una forma no se leen con otra
        with self.assertRaises(ValueError):
            MergedKindIdentityStoreOrganism.from_bytes(
                data, seed=1, merge_dir0=False)
        with self.assertRaises(ValueError):
            MergedKindIdentityStoreOrganism.from_bytes(
                data, seed=1, prune="none")

    def test_heir_lives_in_berries_and_levels(self):
        org = MergedKindIdentityStoreOrganism(seed=0, epsilon=0.1)
        for spec in (2, "bayas", 3, "bayas", 4, 5):
            world = IdentityWorld(seed=0) if spec == "bayas" \
                else World(level=spec, seed=0)
            live(org, world, 1000, revive=True)
        heir = MergedKindIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=1, epsilon=0.02)
        live(heir, IdentityWorld(seed=86000), 1000)
        self.assertGreater(heir.meals, 0)
        heir2 = MergedKindIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=1, epsilon=0.02)
        live(heir2, World(level=4, seed=54000), 1000)
        self.assertTrue(heir2.alive)
        self.assertGreater(heir2.meals, 0)

    def test_imagined_table_uses_merged_senses(self):
        org = MergedKindIdentityStoreOrganism(seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0), 500, revive=True)
        org._imagine()
        self.assertEqual(len(org._imagined_values), 7)
        for sense in range(7):
            for action in (-1, 0, 1):
                row = org._imagined_transitions[sense, action]
                self.assertEqual(len(row), 7)
                self.assertAlmostEqual(sum(row), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()

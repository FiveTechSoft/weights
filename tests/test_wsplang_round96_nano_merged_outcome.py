"""Ronda 96: "nada" y alejarse son el mismo simbolo."""

import unittest

from engine.nano_identity import IdentityWorld
from engine.nano_merged_kind import MergedKindIdentityStoreOrganism
from engine.nano_merged_outcome import (
    MERGED_OUTCOME_VALUE,
    MergedOutcomeFitnessStoreOrganism,
    MergedOutcomeIdentityStoreOrganism)
from engine.seed_organism import World


def live(org, world, steps, revive=False):
    for _ in range(steps):
        world.step(org)
        if not org.alive:
            if not revive:
                break
            org.alive = True
            org.hunger = 0.3


class TestMergedOutcome(unittest.TestCase):
    def test_candidate_shape(self):
        org = MergedOutcomeIdentityStoreOrganism(
            seed=0, epsilon=0.0)
        self.assertTrue(org.merge_outcome)
        self.assertTrue(org.merge_dir0)
        self.assertEqual(org.prune, "food_dir")
        self.assertEqual(org.alphabet, 14)
        self.assertEqual(org.action_base, 7)
        self.assertEqual(org.outcome_base, 10)
        self.assertEqual(org.store.alphabet, 14)
        self.assertTrue(org.lookahead)
        self.assertEqual(MERGED_OUTCOME_VALUE,
                         (1.0, -1.0, 0.1, -0.1))

    def test_nothing_and_retreat_are_one_symbol(self):
        org = MergedOutcomeIdentityStoreOrganism(
            seed=0, epsilon=0.0)
        self.assertEqual(org.outcome_index(True, False, 0), 0)
        self.assertEqual(org.outcome_index(False, True, 0), 1)
        self.assertEqual(org.outcome_index(False, False, 1), 2)
        self.assertEqual(org.outcome_index(False, False, -1), 3)
        # quedarse sin que pase nada cruza como alejarse
        self.assertEqual(org.outcome_index(False, False, 0), 3)
        # y la cadena, que cuenta "nada" en el quinto hueco,
        # lo ve fundido en la historia del almacen
        org._see(org.outcome_base + 4)
        self.assertEqual(org.store.history[-1],
                         org.outcome_base + 3)

    def test_no_symbol_leaves_the_alphabet(self):
        org = MergedOutcomeIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        live(org, World(level=4, seed=0), 1000, revive=True)
        live(org, World(level=5, seed=0), 1000, revive=True)
        self.assertTrue(all(0 <= s < 14
                            for s in org.store.history))

    def test_no_merge_is_round95(self):
        org = MergedOutcomeIdentityStoreOrganism(
            seed=0, epsilon=0.0, merge_outcome=False)
        base = MergedKindIdentityStoreOrganism(
            seed=0, epsilon=0.0)
        self.assertEqual(org.alphabet, 15)
        self.assertEqual(org.action_base, 7)
        self.assertEqual(org.outcome_base, 10)
        self.assertEqual(org.outcome_index(False, False, 0), 4)
        for sense in [(1, 1, 0), (-1, 0, 1), (0, 1, -1),
                      (0, 0, 0)]:
            self.assertEqual(org._sense_symbol(sense),
                             base._sense_symbol(sense))

    def test_merge_without_prunes_is_solo_resultado(self):
        org = MergedOutcomeIdentityStoreOrganism(
            seed=0, epsilon=0.0, merge_dir0=False,
            prune="none")
        self.assertEqual(org.alphabet, 19)
        self.assertEqual(org.action_base, 12)
        self.assertEqual(org.outcome_base, 15)
        self.assertEqual(org.outcome_index(False, False, 0), 3)

    def test_no_kind_shape(self):
        org = MergedOutcomeFitnessStoreOrganism(
            seed=0, epsilon=0.0)
        self.assertEqual(org.alphabet, 12)
        self.assertEqual(org.action_base, 5)
        self.assertEqual(org.outcome_base, 8)
        self.assertEqual(org.store.alphabet, 12)
        self.assertEqual(org.outcome_index(False, False, 0), 3)

    def test_bytes_round_trip_and_form_must_match(self):
        org = MergedOutcomeIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0), 500, revive=True)
        live(org, World(level=4, seed=0), 500, revive=True)
        data = org.to_bytes()
        heir = MergedOutcomeIdentityStoreOrganism.from_bytes(
            data, seed=1, epsilon=0.02)
        self.assertEqual(heir.alphabet, 14)
        self.assertEqual(heir.action_base, 7)
        self.assertEqual(heir.outcome_base, 10)
        self.assertEqual(heir.store.alphabet, 14)
        # los bytes de una forma no se leen con otra
        with self.assertRaises(ValueError):
            MergedOutcomeIdentityStoreOrganism.from_bytes(
                data, seed=1, merge_outcome=False)
        with self.assertRaises(ValueError):
            MergedOutcomeIdentityStoreOrganism.from_bytes(
                data, seed=1, merge_dir0=False)
        with self.assertRaises(ValueError):
            MergedOutcomeIdentityStoreOrganism.from_bytes(
                data, seed=1, prune="none")

    def test_heir_lives_in_berries_and_levels(self):
        org = MergedOutcomeIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        for spec in (2, "bayas", 3, "bayas", 4, 5):
            world = IdentityWorld(seed=0) if spec == "bayas" \
                else World(level=spec, seed=0)
            live(org, world, 1000, revive=True)
        heir = MergedOutcomeIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=1, epsilon=0.02)
        live(heir, IdentityWorld(seed=86000), 1000)
        self.assertGreater(heir.meals, 0)
        heir2 = MergedOutcomeIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=1, epsilon=0.02)
        live(heir2, World(level=4, seed=54000), 1000)
        self.assertTrue(heir2.alive)
        self.assertGreater(heir2.meals, 0)

    def test_imagined_table_uses_merged_outcomes(self):
        org = MergedOutcomeIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0), 500, revive=True)
        org._imagine()
        self.assertEqual(len(org._imagined_values), 7)
        for sense in range(7):
            for action in (-1, 0, 1):
                row = org._imagined_transitions[sense, action]
                self.assertEqual(len(row), 7)
                self.assertAlmostEqual(sum(row), 1.0, places=6)

    def test_announced_direction_reads_merged_symbol(self):
        org = MergedOutcomeIdentityStoreOrganism(
            seed=0, epsilon=0.0)
        org._see(org._sense_symbol((1, 0, 0)))
        announced = org.announced_direction(1)
        self.assertGreaterEqual(announced, -1.0)
        self.assertLessEqual(announced, 1.0)


if __name__ == "__main__":
    unittest.main()

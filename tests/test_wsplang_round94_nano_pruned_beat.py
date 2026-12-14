"""Ronda 94: podar el alfabeto de latidos sin perder la clase."""

import unittest

from engine.nano_identity import IdentityWorld
from engine.nano_lookahead import LookaheadIdentityStoreOrganism
from engine.nano_pruned_beat import (
    PrunedBeatFitnessStoreOrganism, PrunedBeatIdentityStoreOrganism)
from engine.seed_organism import World


def live(org, world, steps, revive=False):
    for _ in range(steps):
        world.step(org)
        if not org.alive:
            if not revive:
                break
            org.alive = True
            org.hunger = 0.3


class TestPrunedBeat(unittest.TestCase):
    def test_candidate_shape(self):
        org = PrunedBeatIdentityStoreOrganism(seed=0, epsilon=0.0)
        self.assertEqual(org.prune, "food_dir")
        self.assertEqual(org.alphabet, 16)
        self.assertEqual(org.action_base, 8)
        self.assertEqual(org.outcome_base, 11)
        self.assertEqual(org.store.alphabet, 16)
        self.assertTrue(org.lookahead)

    def test_kind_is_kept_without_danger(self):
        org = PrunedBeatIdentityStoreOrganism(seed=0, epsilon=0.0)
        # sin peligro, direccion x clase entera, como la 86
        symbols = {(d, k): org._sense_symbol((d, k, 0))
                   for d in (-1, 0, 1) for k in (0, 1)}
        self.assertEqual(len(set(symbols.values())), 6)
        self.assertEqual(symbols[1, 1], 5)
        self.assertEqual(symbols[-1, 0], 0)
        # la clase distingue en la misma direccion
        self.assertNotEqual(symbols[1, 0], symbols[1, 1])

    def test_with_danger_only_the_side_crosses(self):
        org = PrunedBeatIdentityStoreOrganism(seed=0, epsilon=0.0)
        # con peligro no cruza ni la clase ni la comida:
        # solo el lado del peligro, 2 simbolos
        east = {org._sense_symbol((d, k, 1))
                for d in (-1, 0, 1) for k in (0, 1)}
        west = {org._sense_symbol((d, k, -1))
                for d in (-1, 0, 1) for k in (0, 1)}
        self.assertEqual(east, {7})
        self.assertEqual(west, {6})

    def test_berry_beat_is_the_round91_beat(self):
        # en bayas nunca hay peligro: simbolo a simbolo, el
        # latido sin peligro es el de la 86/91
        org = PrunedBeatIdentityStoreOrganism(seed=0, epsilon=0.0)
        base = LookaheadIdentityStoreOrganism(seed=0, epsilon=0.0)
        for d in (-1, 0, 1):
            for k in (0, 1):
                self.assertEqual(org._sense_symbol((d, k, 0)),
                                 base._sense_symbol((d, k, 0)))

    def test_harm_side_prune_is_the_other_dimension(self):
        org = PrunedBeatIdentityStoreOrganism(
            seed=0, epsilon=0.0, prune="harm_side")
        self.assertEqual(org.alphabet, 17)
        self.assertEqual(org.action_base, 9)
        self.assertEqual(org.outcome_base, 12)
        # con peligro cruza la comida y no el lado
        self.assertEqual(org._sense_symbol((1, 0, 1)),
                         org._sense_symbol((1, 1, -1)))
        self.assertNotEqual(org._sense_symbol((1, 0, 1)),
                            org._sense_symbol((-1, 0, 1)))

    def test_no_prune_is_round91(self):
        org = PrunedBeatIdentityStoreOrganism(
            seed=0, epsilon=0.0, prune="none")
        base = LookaheadIdentityStoreOrganism(seed=0, epsilon=0.0)
        self.assertEqual(org.alphabet, 20)
        self.assertEqual(org.action_base, 12)
        self.assertEqual(org.outcome_base, 15)
        for sense in [(1, 1, 0), (-1, 0, 1), (0, 1, -1)]:
            self.assertEqual(org._sense_symbol(sense),
                             base._sense_symbol(sense))

    def test_no_kind_shape(self):
        org = PrunedBeatFitnessStoreOrganism(seed=0, epsilon=0.0)
        self.assertEqual(org.alphabet, 13)
        self.assertEqual(org.action_base, 5)
        self.assertEqual(org.outcome_base, 8)
        # sin clase: direccion sin peligro, lado con peligro
        self.assertEqual(org._sense_symbol((1, 0, 0)), 2)
        self.assertEqual(org._sense_symbol((1, 1, 0)), 2)
        self.assertEqual(org._sense_symbol((-1, 0, 1)), 4)
        self.assertEqual(org._sense_symbol((1, 0, -1)), 3)

    def test_unknown_prune_is_rejected(self):
        with self.assertRaises(ValueError):
            PrunedBeatIdentityStoreOrganism(seed=0, prune="clase")

    def test_bytes_round_trip_and_prune_must_match(self):
        org = PrunedBeatIdentityStoreOrganism(seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0), 500, revive=True)
        live(org, World(level=4, seed=0), 500, revive=True)
        data = org.to_bytes()
        heir = PrunedBeatIdentityStoreOrganism.from_bytes(
            data, seed=1, epsilon=0.02)
        self.assertEqual(heir.alphabet, 16)
        self.assertEqual(heir.action_base, 8)
        self.assertEqual(heir.outcome_base, 11)
        self.assertEqual(heir.store.alphabet, 16)
        # los bytes de una poda no se leen con otra
        with self.assertRaises(ValueError):
            PrunedBeatIdentityStoreOrganism.from_bytes(
                data, seed=1, prune="none")
        with self.assertRaises(ValueError):
            PrunedBeatIdentityStoreOrganism.from_bytes(
                data, seed=1, prune="harm_side")

    def test_heir_lives_in_berries_and_levels(self):
        org = PrunedBeatIdentityStoreOrganism(seed=0, epsilon=0.1)
        for spec in (2, "bayas", 3, "bayas", 4, 5):
            world = IdentityWorld(seed=0) if spec == "bayas" \
                else World(level=spec, seed=0)
            live(org, world, 1000, revive=True)
        heir = PrunedBeatIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=1, epsilon=0.02)
        live(heir, IdentityWorld(seed=86000), 1000)
        self.assertGreater(heir.meals, 0)
        heir2 = PrunedBeatIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=1, epsilon=0.02)
        live(heir2, World(level=4, seed=54000), 1000)
        self.assertTrue(heir2.alive)
        self.assertGreater(heir2.meals, 0)

    def test_imagined_table_uses_pruned_senses(self):
        org = PrunedBeatIdentityStoreOrganism(seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0), 500, revive=True)
        org._imagine()
        self.assertEqual(len(org._imagined_values), 8)
        self.assertTrue(all(0 <= s < 8 for s, _a
                            in org._imagined_transitions))


if __name__ == "__main__":
    unittest.main()

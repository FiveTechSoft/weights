"""Ronda 120: la mirada imaginada compone el estado."""

import unittest

from engine.nano_composed_gaze import (
    ComposedGazeFitnessStoreOrganism,
    ComposedGazeIdentityStoreOrganism)
from engine.nano_identity import IdentityWorld
from engine.nano_lookahead import IMAGINED_VALUE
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


def trained(seed=0, **kwargs):
    org = ComposedGazeIdentityStoreOrganism(
        seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    return org


class TestComposedGaze(unittest.TestCase):
    def test_candidate_shape_is_round107(self):
        org = ComposedGazeIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.composed_gaze)

    def test_previous_outcome_at_birth_is_nothing(self):
        org = ComposedGazeIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertEqual(org._previous_outcome(),
                         len(IMAGINED_VALUE) - 1)

    def test_previous_outcome_reads_history(self):
        org = trained(0)
        # la historia termina en resultado tras el latido
        org.store.history = [org.outcome_base + 2, 0]
        self.assertEqual(org._previous_outcome(), 2)
        org.store.history = [org.outcome_base, 0]
        self.assertEqual(org._previous_outcome(), 0)
        # sin resultado anterior, nada
        org.store.history = [0]
        self.assertEqual(org._previous_outcome(),
                         len(IMAGINED_VALUE) - 1)

    def test_imagined_table_has_sixty_states(self):
        org = trained(0)
        org._imagine()
        self.assertEqual(len(org._composed_values), 60)
        self.assertEqual(len(org._composed_transitions), 60 * 3)
        for row in org._composed_transitions.values():
            self.assertEqual(len(row), 60)
            self.assertAlmostEqual(sum(row), 1.0, places=6)

    def test_imagined_future_depends_on_previous(self):
        org = trained(0)
        org._imagine()
        futures = []
        for previous in range(len(IMAGINED_VALUE)):
            org.store.history = [org.outcome_base + previous, 0]
            futures.append(org.imagined_future(0, 1))
        # componer no es decorar: el estado anterior mueve
        # lo imaginado en algun sentido o accion
        self.assertGreater(max(futures) - min(futures), 0.0)

    def test_off_is_round107_gaze(self):
        org = trained(0, composed_gaze=False)
        self.assertFalse(org.composed_gaze)
        org._imagine()
        self.assertIsNone(org._composed_values)
        self.assertEqual(len(org._imagined_values),
                         org.action_base)

    def test_off_training_bytes_are_round107(self):
        a = trained(1, composed_gaze=False)
        b = RelationIdentityStoreOrganism(seed=1, epsilon=0.1)
        live(b, IdentityWorld(seed=1), 1000, revive=True)
        live(b, World(level=4, seed=1), 1000, revive=True)
        self.assertEqual(a.to_bytes(), b.to_bytes())

    def test_heir_inherits_piece_and_learns(self):
        data = trained(0).to_bytes()
        heir = ComposedGazeIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertTrue(heir.composed_gaze)
        before = len(heir.store.history)
        live(heir, IdentityWorld(seed=86000), 200, revive=True)
        self.assertGreater(len(heir.store.history), before)
        self.assertTrue(heir.learn)
        self.assertIsNotNone(heir.mean_abs_imagined_future)
        self.assertGreaterEqual(
            heir.mean_abs_imagined_future, 0.0)
        self.assertGreater(heir.imagined_refreshes, 0)

    def test_piece_off_heir_uses_old_gaze(self):
        data = trained(0).to_bytes()
        off = ComposedGazeIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, composed_gaze=False)
        self.assertFalse(off.composed_gaze)
        live(off, IdentityWorld(seed=86000), 200, revive=True)
        self.assertIsNone(off._composed_values)
        self.assertIsNotNone(off._imagined_values)

    def test_fitness_variant_no_kind(self):
        org = ComposedGazeFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertTrue(org.composed_gaze)
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        heir = ComposedGazeFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertTrue(heir.composed_gaze)

    def test_heir_lives_in_berries(self):
        data = trained(2).to_bytes()
        heir = ComposedGazeIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        live(heir, IdentityWorld(seed=86002), 1000)
        self.assertGreater(heir.meals + heir.pains, 0)


if __name__ == "__main__":
    unittest.main()

"""Ronda 121: la mirada compuesta solo en el heredero."""

import unittest

from engine.nano_composed_gaze import (
    ComposedGazeIdentityStoreOrganism)
from engine.nano_eval_composed_gaze import (
    EvalComposedGazeFitnessStoreOrganism,
    EvalComposedGazeIdentityStoreOrganism)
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


def trained(seed=0, **kwargs):
    org = EvalComposedGazeIdentityStoreOrganism(
        seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    return org


class TestEvalComposedGaze(unittest.TestCase):
    def test_candidate_shape_is_round107(self):
        org = EvalComposedGazeIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertIsInstance(
            org, ComposedGazeIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.eval_composed_gaze)

    def test_parent_imagines_like_round107(self):
        org = trained(0)
        self.assertFalse(org.composed_gaze)
        org._imagine()
        self.assertIsNone(org._composed_values)
        self.assertEqual(len(org._imagined_values),
                         org.action_base)

    def test_parent_bytes_are_round107(self):
        a = trained(1)
        b = RelationIdentityStoreOrganism(seed=1, epsilon=0.1)
        live(b, IdentityWorld(seed=1), 1000, revive=True)
        live(b, World(level=4, seed=1), 1000, revive=True)
        self.assertEqual(a.to_bytes(), b.to_bytes())

    def test_heir_turns_piece_on_at_birth(self):
        data = trained(0).to_bytes()
        heir = EvalComposedGazeIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertTrue(heir.eval_composed_gaze)
        self.assertTrue(heir.composed_gaze)
        heir._imagine()
        self.assertEqual(len(heir._composed_values), 60)
        self.assertEqual(len(heir._composed_transitions), 60 * 3)
        for row in heir._composed_transitions.values():
            self.assertEqual(len(row), 60)
            self.assertAlmostEqual(sum(row), 1.0, places=6)

    def test_piece_off_heir_is_round107(self):
        data = trained(0).to_bytes()
        off = EvalComposedGazeIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, eval_composed_gaze=False)
        self.assertFalse(off.eval_composed_gaze)
        self.assertFalse(off.composed_gaze)
        live(off, IdentityWorld(seed=86000), 200, revive=True)
        self.assertIsNone(off._composed_values)
        self.assertIsNotNone(off._imagined_values)

    def test_fresh_imagines_like_round107(self):
        org = EvalComposedGazeIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        self.assertFalse(org.composed_gaze)
        live(org, IdentityWorld(seed=86000), 200, revive=True)
        self.assertIsNone(org._composed_values)

    def test_heir_learns_and_imagines(self):
        data = trained(0).to_bytes()
        heir = EvalComposedGazeIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        before = len(heir.store.history)
        live(heir, IdentityWorld(seed=86000), 200, revive=True)
        self.assertGreater(len(heir.store.history), before)
        self.assertTrue(heir.learn)
        self.assertIsNotNone(heir.mean_abs_imagined_future)
        self.assertGreaterEqual(
            heir.mean_abs_imagined_future, 0.0)
        self.assertGreater(heir.imagined_refreshes, 0)

    def test_heir_future_depends_on_previous(self):
        data = trained(0).to_bytes()
        heir = EvalComposedGazeIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        heir._imagine()
        futures = []
        for previous in range(5):
            heir.store.history = [heir.outcome_base + previous, 0]
            futures.append(heir.imagined_future(0, 1))
        self.assertGreater(max(futures) - min(futures), 0.0)

    def test_fitness_variant_no_kind(self):
        org = EvalComposedGazeFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertFalse(org.composed_gaze)
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        heir = EvalComposedGazeFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertTrue(heir.composed_gaze)

    def test_heir_lives_in_berries(self):
        data = trained(2).to_bytes()
        heir = EvalComposedGazeIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        live(heir, IdentityWorld(seed=86002), 1000)
        self.assertGreater(heir.meals + heir.pains, 0)


if __name__ == "__main__":
    unittest.main()

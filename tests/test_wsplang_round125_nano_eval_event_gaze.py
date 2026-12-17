"""Ronda 125: refrescar la mirada solo en el heredero."""

import unittest

from engine.nano_eval_event_gaze import (
    EvalEventGazeFitnessStoreOrganism,
    EvalEventGazeIdentityStoreOrganism)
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
    org = EvalEventGazeIdentityStoreOrganism(
        seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    return org


class TestEvalEventGaze(unittest.TestCase):
    def test_candidate_shape_is_round107(self):
        org = EvalEventGazeIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.eval_event_gaze)
        self.assertFalse(org.event_gaze)
        self.assertEqual(org.event_gaze_refreshes, 0)

    def test_parent_is_round107_byte_for_byte(self):
        a = trained(1)
        b = RelationIdentityStoreOrganism(seed=1, epsilon=0.1)
        live(b, IdentityWorld(seed=1), 1000, revive=True)
        live(b, World(level=4, seed=1), 1000, revive=True)
        self.assertEqual(a.event_gaze_refreshes, 0)
        self.assertEqual(a.to_bytes(), b.to_bytes())

    def test_parent_off_even_if_asked_on(self):
        org = EvalEventGazeIdentityStoreOrganism(
            seed=0, epsilon=0.02, event_gaze=True)
        self.assertFalse(org.event_gaze)
        org.live_one_step((1, 0, 0), 1, True, False, 0)
        self.assertEqual(org.event_gaze_refreshes, 0)

    def test_heir_turns_piece_on(self):
        data = trained(0).to_bytes()
        heir = EvalEventGazeIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertTrue(heir.eval_event_gaze)
        self.assertTrue(heir.event_gaze)
        heir.live_one_step((1, 0, 0), 1, False, False, 1)
        self.assertEqual(heir.event_gaze_refreshes, 0)
        heir.live_one_step((1, 0, 0), 1, True, False, 0)
        self.assertEqual(heir.event_gaze_refreshes, 1)
        heir.live_one_step((-1, 1, 0), -1, False, True, 0)
        self.assertEqual(heir.event_gaze_refreshes, 2)

    def test_piece_off_heir_is_round107(self):
        data = trained(0).to_bytes()
        off = EvalEventGazeIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, eval_event_gaze=False)
        self.assertFalse(off.eval_event_gaze)
        self.assertFalse(off.event_gaze)
        live(off, IdentityWorld(seed=86000), 200, revive=True)
        self.assertEqual(off.event_gaze_refreshes, 0)

    def test_frozen_heir_still_refreshes_gaze(self):
        # la mirada es estado vivo: refresca aunque no aprenda
        data = trained(0).to_bytes()
        heir = EvalEventGazeIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, learn=False)
        self.assertTrue(heir.event_gaze)
        heir.live_one_step((1, 0, 0), 1, True, False, 0)
        self.assertEqual(heir.event_gaze_refreshes, 1)

    def test_heir_event_invalidates_imagined_table(self):
        data = trained(0).to_bytes()
        heir = EvalEventGazeIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        heir.act((1, 0, 0))
        self.assertIsNotNone(heir._imagined_values)
        heir.live_one_step((1, 0, 0), 1, False, False, 1)
        self.assertIsNotNone(heir._imagined_values)
        heir.live_one_step((1, 0, 0), 1, True, False, 0)
        self.assertIsNone(heir._imagined_values)

    def test_heir_learns_and_refreshes(self):
        data = trained(0).to_bytes()
        heir = EvalEventGazeIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        before = len(heir.store.history)
        live(heir, IdentityWorld(seed=86000), 200, revive=True)
        self.assertGreater(len(heir.store.history), before)
        self.assertGreater(heir.event_gaze_refreshes, 0)

    def test_bytes_round_trip(self):
        data = trained(2).to_bytes()
        self.assertLessEqual(len(data), 4096)
        heir = EvalEventGazeIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        self.assertEqual(heir.store.alphabet, 20)

    def test_fitness_variant_no_kind(self):
        org = EvalEventGazeFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertFalse(org.event_gaze)
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        self.assertEqual(org.event_gaze_refreshes, 0)
        heir = EvalEventGazeFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertTrue(heir.event_gaze)
        live(heir, IdentityWorld(seed=86000), 200, revive=True)
        self.assertGreater(heir.event_gaze_refreshes, 0)

    def test_heir_lives_in_berries(self):
        data = trained(2).to_bytes()
        heir = EvalEventGazeIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        live(heir, IdentityWorld(seed=86002), 1000)
        self.assertGreater(heir.meals + heir.pains, 0)


if __name__ == "__main__":
    unittest.main()

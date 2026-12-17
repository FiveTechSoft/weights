"""Ronda 124: refrescar la mirada al comer o doler."""

import unittest

from engine.nano_event_gaze import (
    EventGazeFitnessStoreOrganism,
    EventGazeIdentityStoreOrganism)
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
    org = EventGazeIdentityStoreOrganism(
        seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    return org


class TestEventGaze(unittest.TestCase):
    def test_candidate_shape_is_round107(self):
        org = EventGazeIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.event_gaze)
        self.assertEqual(org.event_gaze_refreshes, 0)

    def test_piece_off_is_round107_byte_for_byte(self):
        a = trained(1, event_gaze=False)
        b = RelationIdentityStoreOrganism(seed=1, epsilon=0.1)
        live(b, IdentityWorld(seed=1), 1000, revive=True)
        live(b, World(level=4, seed=1), 1000, revive=True)
        self.assertEqual(a.event_gaze_refreshes, 0)
        self.assertEqual(a.to_bytes(), b.to_bytes())

    def test_event_invalidates_imagined_table(self):
        org = EventGazeIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        org.act((1, 0, 0))
        self.assertIsNotNone(org._imagined_values)
        org.live_one_step((1, 0, 0), 1, False, False, 1)
        self.assertEqual(org.event_gaze_refreshes, 0)
        self.assertIsNotNone(org._imagined_values)
        org.live_one_step((1, 0, 0), 1, True, False, 0)
        self.assertEqual(org.event_gaze_refreshes, 1)
        self.assertIsNone(org._imagined_values)
        org.act((1, 0, 0))
        self.assertIsNotNone(org._imagined_values)
        org.live_one_step((-1, 1, 0), -1, False, True, 0)
        self.assertEqual(org.event_gaze_refreshes, 2)
        self.assertIsNone(org._imagined_values)

    def test_piece_off_never_refreshes(self):
        org = EventGazeIdentityStoreOrganism(
            seed=0, epsilon=0.02, event_gaze=False)
        org.act((1, 0, 0))
        org.live_one_step((1, 0, 0), 1, True, False, 0)
        org.live_one_step((-1, 1, 0), -1, False, True, 0)
        self.assertEqual(org.event_gaze_refreshes, 0)
        self.assertIsNotNone(org._imagined_values)

    def test_heir_inherits_piece(self):
        data = trained(0).to_bytes()
        heir = EventGazeIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertTrue(heir.event_gaze)
        heir.live_one_step((1, 0, 0), 1, True, False, 0)
        self.assertEqual(heir.event_gaze_refreshes, 1)

    def test_piece_off_heir_is_round107(self):
        data = trained(0).to_bytes()
        off = EventGazeIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, event_gaze=False)
        self.assertFalse(off.event_gaze)
        live(off, IdentityWorld(seed=86000), 200, revive=True)
        self.assertEqual(off.event_gaze_refreshes, 0)

    def test_frozen_heir_still_refreshes_gaze(self):
        # la mirada es estado vivo: refresca aunque no aprenda
        data = trained(0).to_bytes()
        heir = EventGazeIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, learn=False)
        heir.live_one_step((1, 0, 0), 1, True, False, 0)
        self.assertEqual(heir.event_gaze_refreshes, 1)

    def test_heir_learns_and_refreshes(self):
        data = trained(0).to_bytes()
        heir = EventGazeIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        before = len(heir.store.history)
        live(heir, IdentityWorld(seed=86000), 200, revive=True)
        self.assertGreater(len(heir.store.history), before)
        self.assertGreater(heir.event_gaze_refreshes, 0)

    def test_bytes_round_trip(self):
        data = trained(2).to_bytes()
        self.assertLessEqual(len(data), 4096)
        heir = EventGazeIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        self.assertEqual(heir.store.alphabet, 20)

    def test_fitness_variant_no_kind(self):
        org = EventGazeFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        self.assertGreater(org.event_gaze_refreshes, 0)
        heir = EventGazeFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        live(heir, IdentityWorld(seed=86000), 200, revive=True)
        self.assertGreater(heir.event_gaze_refreshes, 0)

    def test_heir_lives_in_berries(self):
        data = trained(2).to_bytes()
        heir = EventGazeIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        live(heir, IdentityWorld(seed=86002), 1000)
        self.assertGreater(heir.meals + heir.pains, 0)


if __name__ == "__main__":
    unittest.main()

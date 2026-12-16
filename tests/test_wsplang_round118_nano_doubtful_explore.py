"""Ronda 118: explorar segun la duda."""

import unittest

from engine.nano_doubtful_explore import (
    DoubtfulExploreFitnessStoreOrganism,
    DoubtfulExploreIdentityStoreOrganism)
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
    org = DoubtfulExploreIdentityStoreOrganism(
        seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    return org


class TestDoubtfulExplore(unittest.TestCase):
    def test_candidate_shape_is_round107(self):
        org = DoubtfulExploreIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.doubtful_explore)

    def test_parent_keeps_blind_dice(self):
        org = DoubtfulExploreIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertEqual(org.epsilon, 0.1)
        live(org, IdentityWorld(seed=0), 100, revive=True)
        self.assertEqual(org.epsilon, 0.1)

    def test_fresh_keeps_blind_dice(self):
        # sin mapa si necesita explorar, como en la 107
        org = DoubtfulExploreIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        live(org, IdentityWorld(seed=0), 100, revive=True)
        self.assertEqual(org.epsilon, 0.02)
        self.assertEqual(org.mean_epsilon, 0.02)

    def test_heir_epsilon_is_ceiling_times_doubt(self):
        data = trained(0).to_bytes()
        heir = DoubtfulExploreIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertTrue(heir.doubtful_explore)
        self.assertAlmostEqual(
            heir.effective_epsilon(),
            0.02 * min(1.0, max(0.0, heir.surprise)))

    def test_no_doubt_no_dice_full_doubt_full_dice(self):
        data = trained(0).to_bytes()
        heir = DoubtfulExploreIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        heir.surprise = 0.0
        self.assertEqual(heir.effective_epsilon(), 0.0)
        heir.surprise = 1.0
        self.assertEqual(heir.effective_epsilon(), 0.02)
        heir.surprise = 0.5
        self.assertEqual(heir.effective_epsilon(), 0.01)

    def test_piece_off_heir_keeps_fixed_epsilon(self):
        data = trained(0).to_bytes()
        off = DoubtfulExploreIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, doubtful_explore=False)
        self.assertFalse(off.doubtful_explore)
        live(off, IdentityWorld(seed=86000), 100, revive=True)
        self.assertEqual(off.epsilon, 0.02)

    def test_training_bytes_are_round107(self):
        a = trained(1)
        b = RelationIdentityStoreOrganism(seed=1, epsilon=0.1)
        live(b, IdentityWorld(seed=1), 1000, revive=True)
        live(b, World(level=4, seed=1), 1000, revive=True)
        self.assertEqual(a.to_bytes(), b.to_bytes())

    def test_off_training_bytes_are_round107(self):
        a = trained(1, doubtful_explore=False)
        b = trained(1)
        self.assertEqual(a.to_bytes(), b.to_bytes())

    def test_heir_still_learns_and_pays_some_insurance(self):
        data = trained(0).to_bytes()
        heir = DoubtfulExploreIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        before = len(heir.store.history)
        live(heir, IdentityWorld(seed=86000), 200, revive=True)
        self.assertGreater(len(heir.store.history), before)
        self.assertTrue(heir.learn)
        self.assertGreaterEqual(heir.mean_epsilon, 0.0)
        self.assertLessEqual(heir.mean_epsilon, 0.02)

    def test_fitness_variant_no_kind(self):
        org = DoubtfulExploreFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertTrue(org.doubtful_explore)
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        data = org.to_bytes()
        heir = DoubtfulExploreFitnessStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertAlmostEqual(
            heir.effective_epsilon(),
            0.02 * min(1.0, max(0.0, heir.surprise)))

    def test_heir_lives_in_berries(self):
        data = trained(2).to_bytes()
        heir = DoubtfulExploreIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        live(heir, IdentityWorld(seed=86002), 1000)
        self.assertGreater(heir.meals + heir.pains, 0)
        self.assertLessEqual(heir.epsilon, 0.02)

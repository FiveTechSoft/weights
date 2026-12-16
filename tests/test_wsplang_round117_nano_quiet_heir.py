"""Ronda 117: el heredero no tira los dados."""

import unittest

from engine.nano_identity import IdentityWorld
from engine.nano_quiet_heir import (
    QuietHeirFitnessStoreOrganism,
    QuietHeirIdentityStoreOrganism)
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
    org = QuietHeirIdentityStoreOrganism(
        seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    return org


class TestQuietHeir(unittest.TestCase):
    def test_candidate_shape_is_round107(self):
        org = QuietHeirIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.quiet_heir)

    def test_parent_keeps_its_dice(self):
        org = QuietHeirIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertEqual(org.epsilon, 0.1)

    def test_fresh_keeps_its_dice(self):
        # sin mapa si necesita explorar, como en la 107
        org = QuietHeirIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        self.assertEqual(org.epsilon, 0.02)

    def test_heir_is_born_without_dice(self):
        data = trained(0).to_bytes()
        heir = QuietHeirIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertTrue(heir.quiet_heir)
        self.assertEqual(heir.epsilon, 0.0)

    def test_piece_off_heir_keeps_epsilon(self):
        data = trained(0).to_bytes()
        off = QuietHeirIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, quiet_heir=False)
        self.assertFalse(off.quiet_heir)
        self.assertEqual(off.epsilon, 0.02)

    def test_training_bytes_are_round107(self):
        a = trained(1)
        b = RelationIdentityStoreOrganism(seed=1, epsilon=0.1)
        live(b, IdentityWorld(seed=1), 1000, revive=True)
        live(b, World(level=4, seed=1), 1000, revive=True)
        self.assertEqual(a.to_bytes(), b.to_bytes())

    def test_off_training_bytes_are_round107(self):
        a = trained(1, quiet_heir=False)
        b = trained(1)
        self.assertEqual(a.to_bytes(), b.to_bytes())

    def test_heir_still_learns(self):
        data = trained(0).to_bytes()
        heir = QuietHeirIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        before = len(heir.store.history)
        live(heir, IdentityWorld(seed=86000), 50, revive=True)
        self.assertGreater(len(heir.store.history), before)
        self.assertTrue(heir.learn)

    def test_fitness_variant_no_kind(self):
        org = QuietHeirFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertTrue(org.quiet_heir)
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        data = org.to_bytes()
        heir = QuietHeirFitnessStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertEqual(heir.epsilon, 0.0)

    def test_heir_lives_in_berries(self):
        data = trained(2).to_bytes()
        heir = QuietHeirIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        live(heir, IdentityWorld(seed=86002), 1000)
        self.assertGreater(heir.meals + heir.pains, 0)
        self.assertEqual(heir.epsilon, 0.0)

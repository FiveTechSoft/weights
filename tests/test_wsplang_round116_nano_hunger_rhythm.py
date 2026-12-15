"""Ronda 116: el hambre sentida llega con ritmo."""

import unittest

from engine.nano_hunger_rhythm import (
    HungerRhythmFitnessStoreOrganism,
    HungerRhythmIdentityStoreOrganism)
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
    org = HungerRhythmIdentityStoreOrganism(
        seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    return org


class TestHungerRhythm(unittest.TestCase):
    def test_candidate_shape_is_round107(self):
        org = HungerRhythmIdentityStoreOrganism(
            seed=0, epsilon=0.0)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.hunger_rhythm)

    def test_felt_hunger_is_born_equal_to_body(self):
        org = HungerRhythmIdentityStoreOrganism(
            seed=0, epsilon=0.0)
        self.assertEqual(org.felt_hunger, org.hunger)
        self.assertAlmostEqual(
            org.effective_pain_price(),
            org.pain_value * (1.0 - org.hunger))

    def test_pain_spike_is_felt_by_halves(self):
        org = HungerRhythmIdentityStoreOrganism(
            seed=0, epsilon=0.0)
        org.hunger = 0.9
        # el pico corporal aun no se siente: precio de antes
        self.assertAlmostEqual(org.felt_hunger, 0.3)
        self.assertAlmostEqual(org.effective_pain_price(), 1.4)
        org.live_one_step((0, 0, 0), 0, False, False)
        self.assertAlmostEqual(org.hunger, 0.905)
        self.assertAlmostEqual(org.felt_hunger, 0.6025)

    def test_meal_satiation_lags_by_halves(self):
        org = HungerRhythmIdentityStoreOrganism(
            seed=0, epsilon=0.0)
        org.hunger = 0.8
        org.felt_hunger = 0.8
        org.live_one_step((0, 0, 0), 0, True, False)
        self.assertEqual(org.hunger, 0.0)
        self.assertAlmostEqual(org.felt_hunger, 0.4)
        # el empuje a moverse sigue un poco tras comer
        self.assertAlmostEqual(
            org._hunger_bonus(1, (0, 0, 0)), 0.12)
        self.assertAlmostEqual(org.waiting_price(), 0.12)

    def test_piece_off_reads_body_hunger(self):
        org = HungerRhythmIdentityStoreOrganism(
            seed=0, epsilon=0.0, hunger_rhythm=False)
        org.hunger = 0.9
        self.assertAlmostEqual(org.effective_pain_price(), 0.2)
        self.assertAlmostEqual(
            org._hunger_bonus(1, (0, 0, 0)), 0.27)
        org.live_one_step((0, 0, 0), 0, False, False)
        self.assertEqual(org.felt_hunger, org.hunger)

    def test_off_training_bytes_are_round107(self):
        a = trained(1, hunger_rhythm=False)
        b = RelationIdentityStoreOrganism(seed=1, epsilon=0.1)
        live(b, IdentityWorld(seed=1), 1000, revive=True)
        live(b, World(level=4, seed=1), 1000, revive=True)
        self.assertEqual(a.to_bytes(), b.to_bytes())

    def test_heir_is_born_with_own_rhythm(self):
        data = trained(0).to_bytes()
        heir = HungerRhythmIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertTrue(heir.hunger_rhythm)
        self.assertEqual(heir.felt_hunger, heir.hunger)
        off = HungerRhythmIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, hunger_rhythm=False)
        self.assertFalse(off.hunger_rhythm)

    def test_felt_gap_counts(self):
        org = HungerRhythmIdentityStoreOrganism(
            seed=0, epsilon=0.0)
        self.assertIsNone(org.mean_felt_gap)
        org.hunger = 0.9
        org.act((0, 0, 0))
        self.assertAlmostEqual(org.mean_felt_gap, 0.6)

    def test_fitness_variant_no_kind(self):
        org = HungerRhythmFitnessStoreOrganism(
            seed=0, epsilon=0.0)
        self.assertFalse(org.keep_kind)
        self.assertTrue(org.hunger_rhythm)

    def test_heir_lives_in_berries(self):
        data = trained(2).to_bytes()
        heir = HungerRhythmIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        live(heir, IdentityWorld(seed=86002), 1000)
        self.assertGreater(heir.meals + heir.pains, 0)
        self.assertIsNotNone(heir.mean_felt_gap)

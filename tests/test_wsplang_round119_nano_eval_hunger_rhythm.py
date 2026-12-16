"""Ronda 119: el ritmo del hambre solo en el heredero."""

import unittest

from engine.nano_eval_hunger_rhythm import (
    EvalHungerRhythmFitnessStoreOrganism,
    EvalHungerRhythmIdentityStoreOrganism)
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
    org = EvalHungerRhythmIdentityStoreOrganism(
        seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    return org


class TestEvalHungerRhythm(unittest.TestCase):
    def test_candidate_shape_is_round107(self):
        org = EvalHungerRhythmIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.eval_hunger_rhythm)

    def test_parent_feels_instantly(self):
        org = EvalHungerRhythmIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.hunger_rhythm)
        live(org, IdentityWorld(seed=0), 100, revive=True)
        self.assertFalse(org.hunger_rhythm)
        self.assertEqual(org.felt_hunger, org.hunger)

    def test_fresh_feels_instantly(self):
        # sin nacer de bytes siente como en la 107
        org = EvalHungerRhythmIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        live(org, IdentityWorld(seed=0), 100, revive=True)
        self.assertFalse(org.hunger_rhythm)
        self.assertEqual(org.felt_hunger, org.hunger)

    def test_heir_feels_with_rhythm(self):
        data = trained(0).to_bytes()
        heir = EvalHungerRhythmIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertTrue(heir.eval_hunger_rhythm)
        self.assertTrue(heir.hunger_rhythm)
        self.assertEqual(heir.felt_hunger, heir.hunger)

    def test_felt_hunger_approaches_by_halves(self):
        data = trained(0).to_bytes()
        heir = EvalHungerRhythmIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        heir.hunger = 0.3
        heir.felt_hunger = 0.3
        heir.live_one_step((0, 0), 0, ate=False, hurt=True)
        # el cuerpo suma dolor; lo sentido va a medias
        self.assertAlmostEqual(
            heir.felt_hunger, (0.3 + heir.hunger) / 2.0)
        self.assertLess(heir.felt_hunger, heir.hunger)

    def test_discount_and_push_read_felt_hunger(self):
        data = trained(0).to_bytes()
        heir = EvalHungerRhythmIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        heir.hunger = 0.9
        heir.felt_hunger = 0.3
        self.assertAlmostEqual(
            heir.effective_pain_price(),
            heir.pain_value * (1.0 - 0.3))
        self.assertAlmostEqual(
            heir.waiting_price(), 0.3 * 0.3)

    def test_piece_off_heir_feels_instantly(self):
        data = trained(0).to_bytes()
        off = EvalHungerRhythmIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02,
            eval_hunger_rhythm=False)
        self.assertFalse(off.eval_hunger_rhythm)
        self.assertFalse(off.hunger_rhythm)
        live(off, IdentityWorld(seed=86000), 100, revive=True)
        self.assertEqual(off.felt_hunger, off.hunger)

    def test_training_bytes_are_round107(self):
        a = trained(1)
        b = RelationIdentityStoreOrganism(seed=1, epsilon=0.1)
        live(b, IdentityWorld(seed=1), 1000, revive=True)
        live(b, World(level=4, seed=1), 1000, revive=True)
        self.assertEqual(a.to_bytes(), b.to_bytes())

    def test_off_training_bytes_are_round107(self):
        a = trained(1, eval_hunger_rhythm=False)
        b = trained(1)
        self.assertEqual(a.to_bytes(), b.to_bytes())

    def test_heir_still_learns(self):
        data = trained(0).to_bytes()
        heir = EvalHungerRhythmIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        before = len(heir.store.history)
        live(heir, IdentityWorld(seed=86000), 200, revive=True)
        self.assertGreater(len(heir.store.history), before)
        self.assertTrue(heir.learn)
        self.assertIsNotNone(heir.mean_felt_gap)
        self.assertGreaterEqual(heir.mean_felt_gap, 0.0)

    def test_fitness_variant_no_kind(self):
        org = EvalHungerRhythmFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertTrue(org.eval_hunger_rhythm)
        self.assertFalse(org.hunger_rhythm)
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        heir = EvalHungerRhythmFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertTrue(heir.hunger_rhythm)

    def test_heir_lives_in_berries(self):
        data = trained(2).to_bytes()
        heir = EvalHungerRhythmIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        live(heir, IdentityWorld(seed=86002), 1000)
        self.assertGreater(heir.meals + heir.pains, 0)


if __name__ == "__main__":
    unittest.main()

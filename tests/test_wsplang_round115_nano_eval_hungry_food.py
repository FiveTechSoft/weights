"""Ronda 115: comer segun el hambre solo en el heredero."""

import unittest

from engine.nano_eval_hungry_food import (
    EvalHungryFoodFitnessStoreOrganism,
    EvalHungryFoodIdentityStoreOrganism)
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
    org = EvalHungryFoodIdentityStoreOrganism(
        seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    return org


class TestEvalHungryFood(unittest.TestCase):
    def test_candidate_shape_is_round107(self):
        org = EvalHungryFoodIdentityStoreOrganism(
            seed=0, epsilon=0.0)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.eval_hungry_food)

    def test_parent_food_value_is_whole(self):
        org = EvalHungryFoodIdentityStoreOrganism(
            seed=0, epsilon=0.0)
        self.assertFalse(org.hungry_food)
        org.hunger = 0.9
        self.assertEqual(org.food_value(), 1.0)

    def test_training_bytes_are_round107(self):
        a = trained(1)
        b = RelationIdentityStoreOrganism(seed=1, epsilon=0.1)
        live(b, IdentityWorld(seed=1), 1000, revive=True)
        live(b, World(level=4, seed=1), 1000, revive=True)
        self.assertEqual(a.to_bytes(), b.to_bytes())

    def test_heir_turns_piece_on_at_birth(self):
        data = trained(0).to_bytes()
        heir = EvalHungryFoodIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertTrue(heir.hungry_food)
        self.assertTrue(heir.eval_hungry_food)
        heir.hunger = 0.9
        self.assertAlmostEqual(heir.food_value(), 1.9)

    def test_piece_off_heir_is_round107(self):
        data = trained(0).to_bytes()
        heir = EvalHungryFoodIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, eval_hungry_food=False)
        self.assertFalse(heir.hungry_food)
        heir.hunger = 0.9
        self.assertEqual(heir.food_value(), 1.0)

    def test_satiated_heir_food_is_whole(self):
        data = trained(0).to_bytes()
        heir = EvalHungryFoodIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        heir.hunger = 0.0
        self.assertEqual(heir.food_value(), 1.0)

    def test_heir_bonus_counts(self):
        data = trained(0).to_bytes()
        heir = EvalHungryFoodIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.0)
        heir.hunger = 0.8
        heir._action_value(0)
        self.assertIsNotNone(heir.mean_food_bonus)
        self.assertGreaterEqual(heir.mean_food_bonus, 0.0)

    def test_parent_bonus_never_counts(self):
        org = EvalHungryFoodIdentityStoreOrganism(
            seed=0, epsilon=0.0)
        org.hunger = 0.8
        org._action_value(0)
        self.assertIsNone(org.mean_food_bonus)

    def test_fitness_variant_no_kind(self):
        org = EvalHungryFoodFitnessStoreOrganism(
            seed=0, epsilon=0.0)
        self.assertFalse(org.keep_kind)
        self.assertFalse(org.hungry_food)

    def test_heir_lives_in_berries(self):
        data = trained(2).to_bytes()
        heir = EvalHungryFoodIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        live(heir, IdentityWorld(seed=86002), 1000)
        self.assertGreater(heir.meals + heir.pains, 0)

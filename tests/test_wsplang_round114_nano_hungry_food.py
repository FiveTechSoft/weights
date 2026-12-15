"""Ronda 114: comer vale segun el hambre."""

import unittest

from engine.nano_hungry_food import (
    HungryFoodFitnessStoreOrganism,
    HungryFoodIdentityStoreOrganism)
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
    org = HungryFoodIdentityStoreOrganism(
        seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    return org


class TestHungryFood(unittest.TestCase):
    def test_candidate_shape_is_round107(self):
        org = HungryFoodIdentityStoreOrganism(
            seed=0, epsilon=0.0)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.hungry_food)

    def test_food_value_follows_hunger(self):
        org = HungryFoodIdentityStoreOrganism(
            seed=0, epsilon=0.0)
        org.hunger = 0.0
        self.assertEqual(org.food_value(), 1.0)
        org.hunger = 0.8
        self.assertAlmostEqual(org.food_value(), 1.8)
        org.hunger = 1.0
        self.assertEqual(org.food_value(), 2.0)

    def test_piece_off_food_value_is_one(self):
        org = HungryFoodIdentityStoreOrganism(
            seed=0, epsilon=0.0, hungry_food=False)
        org.hunger = 0.9
        self.assertEqual(org.food_value(), 1.0)

    def test_piece_off_action_value_is_round107(self):
        off = HungryFoodIdentityStoreOrganism(
            seed=1, epsilon=0.0, hungry_food=False)
        base = RelationIdentityStoreOrganism(
            seed=1, epsilon=0.0)
        for hunger in (0.0, 0.5, 0.9):
            off.hunger = base.hunger = hunger
            for action in (-1, 0, 1):
                self.assertAlmostEqual(
                    off._action_value(action),
                    base._action_value(action))

    def test_satiated_action_value_is_round107(self):
        org = HungryFoodIdentityStoreOrganism(
            seed=1, epsilon=0.0)
        base = RelationIdentityStoreOrganism(
            seed=1, epsilon=0.0)
        org.hunger = base.hunger = 0.0
        for action in (-1, 0, 1):
            self.assertAlmostEqual(
                org._action_value(action),
                base._action_value(action))

    def test_bonus_is_hunger_times_eat_probability(self):
        org = trained(0)
        org.hunger = 0.8
        for action in (-1, 0, 1):
            context = tuple(org.store.history[-2:]
                            + [org.action_base + action + 1])
            p_eat = org.store.predict(context)[org.outcome_base]
            before = org.food_bonus_sum
            value = org._action_value(action)
            self.assertAlmostEqual(
                org.food_bonus_sum - before, 0.8 * p_eat)
            self.assertGreaterEqual(value, 0.0 - 3.0)

    def test_bonus_grows_with_hunger(self):
        org = trained(0)
        bonuses = []
        for hunger in (0.2, 0.6, 1.0):
            org.hunger = hunger
            before = org.food_bonus_sum
            org._action_value(1)
            bonuses.append(org.food_bonus_sum - before)
        self.assertLess(bonuses[0], bonuses[1])
        self.assertLess(bonuses[1], bonuses[2])

    def test_heir_keeps_piece_and_shape(self):
        data = trained(0).to_bytes()
        heir = HungryFoodIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertTrue(heir.hungry_food)
        self.assertLessEqual(len(heir.to_bytes()), 4096)
        grandchild = HungryFoodIdentityStoreOrganism.from_bytes(
            heir.to_bytes(), seed=0, epsilon=0.02)
        self.assertTrue(grandchild.hungry_food)

    def test_piece_off_heir_is_round107(self):
        data = trained(0, hungry_food=False).to_bytes()
        heir = HungryFoodIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, hungry_food=False)
        self.assertFalse(heir.hungry_food)
        heir.hunger = 0.9
        self.assertEqual(heir.food_value(), 1.0)

    def test_fitness_variant_has_no_kind(self):
        org = HungryFoodFitnessStoreOrganism(
            seed=0, epsilon=0.0)
        self.assertFalse(org.keep_kind)
        self.assertTrue(org.hungry_food)
        heir = HungryFoodFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertFalse(heir.keep_kind)
        self.assertTrue(heir.hungry_food)

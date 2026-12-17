"""Ronda 128: filtrar el gradiente solo en el heredero."""

import unittest

from engine.nano_eval_filtered_gradient import (
    EvalFilteredGradientFitnessStoreOrganism,
    EvalFilteredGradientIdentityStoreOrganism)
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
    org = EvalFilteredGradientIdentityStoreOrganism(
        seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    return org


def find_case(org, want_hurt):
    """(sentido, accion) donde el almacen anuncia lo pedido."""
    for sense in range(org.action_base):
        org.store.history = [sense]
        for action in (-1, 1):
            eat, hurt = org.announced_eat_hurt(action)
            if want_hurt and hurt > eat:
                return sense, action
            if not want_hurt and eat >= hurt:
                return sense, action
    return None


class TestEvalFilteredGradient(unittest.TestCase):
    def test_candidate_shape_is_round107(self):
        org = EvalFilteredGradientIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.eval_filtered_gradient)
        self.assertFalse(org.filtered_gradient)
        self.assertEqual(org.gradient_filtered, 0)

    def test_off_is_round107_byte_for_byte(self):
        a = trained(1)
        b = RelationIdentityStoreOrganism(seed=1, epsilon=0.1)
        live(b, IdentityWorld(seed=1), 1000, revive=True)
        live(b, World(level=4, seed=1), 1000, revive=True)
        self.assertEqual(a.gradient_filtered, 0)
        self.assertEqual(a.to_bytes(), b.to_bytes())

    def test_bonus_annulled_toward_announced_hurt(self):
        org = EvalFilteredGradientIdentityStoreOrganism.from_bytes(
            trained(0).to_bytes(), seed=0, epsilon=0.02)
        case = find_case(org, want_hurt=True)
        self.assertIsNotNone(case)
        sense, action = case
        org.store.history = [sense]
        org._last_action = action
        org._last_approach = 1
        org.grad_weight = 0.3
        before = org.gradient_filtered
        self.assertEqual(org._gradient_bonus(action, 0), 0.0)
        self.assertEqual(org.gradient_filtered, before + 1)

    def test_bonus_passes_toward_announced_food(self):
        org = EvalFilteredGradientIdentityStoreOrganism.from_bytes(
            trained(0).to_bytes(), seed=0, epsilon=0.02)
        case = find_case(org, want_hurt=False)
        self.assertIsNotNone(case)
        sense, action = case
        org.store.history = [sense]
        org._last_action = action
        org._last_approach = 1
        org.grad_weight = 0.3
        before = org.gradient_filtered
        self.assertEqual(org._gradient_bonus(action, 0), 0.3)
        self.assertEqual(org.gradient_filtered, before)

    def test_parent_bonus_never_filtered(self):
        org = trained(0)
        case = find_case(org, want_hurt=True)
        self.assertIsNotNone(case)
        sense, action = case
        org.store.history = [sense]
        org._last_action = action
        org._last_approach = 1
        org.grad_weight = 0.3
        self.assertEqual(org._gradient_bonus(action, 0), 0.3)
        self.assertEqual(org.gradient_filtered, 0)

    def test_no_bonus_no_filter(self):
        org = EvalFilteredGradientIdentityStoreOrganism.from_bytes(
            trained(0).to_bytes(), seed=0, epsilon=0.02)
        org._last_action = 0
        org._last_approach = 0
        before = org.gradient_filtered
        self.assertEqual(org._gradient_bonus(1, 0), 0.0)
        self.assertEqual(org.gradient_filtered, before)

    def test_heir_keeps_piece(self):
        data = trained(0).to_bytes()
        heir = EvalFilteredGradientIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertTrue(heir.eval_filtered_gradient)
        self.assertTrue(heir.filtered_gradient)
        live(heir, IdentityWorld(seed=86000), 200, revive=True)
        self.assertGreaterEqual(heir.gradient_filtered, 0)

    def test_heir_off(self):
        data = trained(0).to_bytes()
        heir = EvalFilteredGradientIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02,
            eval_filtered_gradient=False)
        self.assertFalse(heir.eval_filtered_gradient)
        self.assertFalse(heir.filtered_gradient)
        live(heir, IdentityWorld(seed=86000), 200, revive=True)
        self.assertEqual(heir.gradient_filtered, 0)

    def test_bytes_round_trip(self):
        data = trained(2).to_bytes()
        self.assertLessEqual(len(data), 4096)
        heir = EvalFilteredGradientIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        self.assertEqual(heir.store.alphabet, 20)

    def test_fitness_variant_no_kind(self):
        org = EvalFilteredGradientFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        heir = EvalFilteredGradientFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        live(heir, IdentityWorld(seed=86000), 200, revive=True)
        self.assertGreater(heir.meals + heir.pains, 0)

    def test_heir_lives_in_berries(self):
        data = trained(2).to_bytes()
        heir = EvalFilteredGradientIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        live(heir, IdentityWorld(seed=86002), 1000)
        self.assertGreater(heir.meals + heir.pains, 0)


if __name__ == "__main__":
    unittest.main()

"""Ronda 127: filtrar el gradiente solo ante dolor seguro."""

import unittest

from engine.nano_certain_filtered_gradient import (
    CertainFilteredGradientFitnessStoreOrganism,
    CertainFilteredGradientIdentityStoreOrganism)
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
    org = CertainFilteredGradientIdentityStoreOrganism(
        seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    return org


def find_case(org, mode):
    """(sentido, accion) donde el almacen anuncia lo pedido."""
    for prev in range(org.alphabet):
        for sense in range(org.action_base):
            org.store.history = [prev, sense]
            for action in (-1, 1):
                eat, hurt = org.announced_eat_hurt(action)
                ratio = hurt / (eat + hurt) if eat + hurt else 0
                if mode == "seguro" and ratio >= 0.8:
                    return [prev, sense], action
                if mode == "lejano" and eat < hurt and ratio < 0.8:
                    return [prev, sense], action
                if mode == "comida" and eat >= hurt:
                    return [prev, sense], action
    return None


class TestCertainFilteredGradient(unittest.TestCase):
    def test_candidate_shape_is_round107(self):
        org = CertainFilteredGradientIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.certain_filtered_gradient)
        self.assertEqual(org.gradient_filtered, 0)

    def test_off_is_round107_byte_for_byte(self):
        a = trained(1, certain_filtered_gradient=False)
        b = RelationIdentityStoreOrganism(seed=1, epsilon=0.1)
        live(b, IdentityWorld(seed=1), 1000, revive=True)
        live(b, World(level=4, seed=1), 1000, revive=True)
        self.assertEqual(a.gradient_filtered, 0)
        self.assertEqual(a.to_bytes(), b.to_bytes())

    def test_bonus_annulled_toward_certain_hurt(self):
        org = trained(0)
        case = find_case(org, "seguro")
        self.assertIsNotNone(case)
        history, action = case
        org.store.history = history
        org._last_action = action
        org._last_approach = 1
        org.grad_weight = 0.3
        before = org.gradient_filtered
        self.assertEqual(org._gradient_bonus(action, 0), 0.0)
        self.assertEqual(org.gradient_filtered, before + 1)

    def test_bonus_passes_toward_announced_food(self):
        org = trained(0)
        case = find_case(org, "comida")
        self.assertIsNotNone(case)
        history, action = case
        org.store.history = history
        org._last_action = action
        org._last_approach = 1
        org.grad_weight = 0.3
        before = org.gradient_filtered
        self.assertEqual(org._gradient_bonus(action, 0), 0.3)
        self.assertEqual(org.gradient_filtered, before)

    def test_bonus_passes_toward_distant_hurt(self):
        org = trained(0)
        case = find_case(org, "lejano")
        self.assertIsNotNone(case)
        history, action = case
        org.store.history = history
        org._last_action = action
        org._last_approach = 1
        org.grad_weight = 0.3
        before = org.gradient_filtered
        self.assertEqual(org._gradient_bonus(action, 0), 0.3)
        self.assertEqual(org.gradient_filtered, before)

    def test_off_bonus_never_filtered(self):
        org = trained(0, certain_filtered_gradient=False)
        case = find_case(org, "seguro")
        self.assertIsNotNone(case)
        history, action = case
        org.store.history = history
        org._last_action = action
        org._last_approach = 1
        org.grad_weight = 0.3
        self.assertEqual(org._gradient_bonus(action, 0), 0.3)
        self.assertEqual(org.gradient_filtered, 0)

    def test_no_bonus_no_filter(self):
        org = trained(0)
        org._last_action = 0
        org._last_approach = 0
        before = org.gradient_filtered
        self.assertEqual(org._gradient_bonus(1, 0), 0.0)
        self.assertEqual(org.gradient_filtered, before)

    def test_heir_keeps_piece(self):
        data = trained(0).to_bytes()
        heir = CertainFilteredGradientIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertTrue(heir.certain_filtered_gradient)
        live(heir, IdentityWorld(seed=86000), 200, revive=True)
        self.assertGreaterEqual(heir.gradient_filtered, 0)

    def test_heir_off(self):
        data = trained(0).to_bytes()
        heir = CertainFilteredGradientIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, certain_filtered_gradient=False)
        self.assertFalse(heir.certain_filtered_gradient)
        live(heir, IdentityWorld(seed=86000), 200, revive=True)
        self.assertEqual(heir.gradient_filtered, 0)

    def test_bytes_round_trip(self):
        data = trained(2).to_bytes()
        self.assertLessEqual(len(data), 4096)
        heir = CertainFilteredGradientIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        self.assertEqual(heir.store.alphabet, 20)

    def test_fitness_variant_no_kind(self):
        org = CertainFilteredGradientFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        heir = CertainFilteredGradientFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        live(heir, IdentityWorld(seed=86000), 200, revive=True)
        self.assertGreater(heir.meals + heir.pains, 0)

    def test_heir_lives_in_berries(self):
        data = trained(2).to_bytes()
        heir = CertainFilteredGradientIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        live(heir, IdentityWorld(seed=86002), 1000)
        self.assertGreater(heir.meals + heir.pains, 0)


if __name__ == "__main__":
    unittest.main()

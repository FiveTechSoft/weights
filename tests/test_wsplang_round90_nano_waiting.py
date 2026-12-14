"""Ronda 90: esperar tambien cuesta segun el hambre, dos bayas."""

import unittest

from engine.nano_identity import IdentityWorld
from engine.nano_waiting import (WaitingFitnessStoreOrganism,
                                 WaitingIdentityStoreOrganism)


def live(org, world, steps, revive=False):
    for _ in range(steps):
        world.step(org)
        if not org.alive:
            if not revive:
                break
            org.alive = True
            org.hunger = 0.3


class TestWaitingPrice(unittest.TestCase):
    def test_satiated_waiting_is_free(self):
        org = WaitingIdentityStoreOrganism(seed=0, epsilon=0.0)
        org.hunger = 0.0
        self.assertEqual(org.waiting_price(), 0.0)

    def test_waiting_price_grows_with_hunger(self):
        org = WaitingIdentityStoreOrganism(seed=0, epsilon=0.0)
        org.hunger = 0.5
        self.assertAlmostEqual(org.waiting_price(), 0.15)
        org.hunger = 1.0
        self.assertAlmostEqual(org.waiting_price(), 0.3)

    def test_moving_gains_what_waiting_loses(self):
        # forma relativa: moverse suma hambre * 0,3, quedarse no
        org = WaitingIdentityStoreOrganism(seed=0, epsilon=0.0)
        org.hunger = 0.9
        self.assertEqual(org.hunger_mode, "move")
        self.assertAlmostEqual(
            org._hunger_bonus(1, (1, 1, 0)), org.waiting_price())
        self.assertAlmostEqual(
            org._hunger_bonus(-1, (1, 1, 0)), org.waiting_price())
        self.assertEqual(org._hunger_bonus(0, (1, 1, 0)), 0.0)

    def test_pain_discount_of_round89_kept(self):
        org = WaitingIdentityStoreOrganism(seed=0, epsilon=0.0)
        org.hunger = 0.0
        self.assertEqual(org.effective_pain_price(), 2.0)
        org.hunger = 1.0
        self.assertEqual(org.effective_pain_price(), 0.0)

    def test_sin_espera_arm_waits_free(self):
        org = WaitingIdentityStoreOrganism(
            seed=0, epsilon=0.0, waiting_cost=False)
        org.hunger = 0.9
        self.assertEqual(org.waiting_price(), 0.0)
        self.assertEqual(org.hunger_mode, "none")
        for action in (-1, 0, 1):
            self.assertEqual(
                org._hunger_bonus(action, (1, 1, 0)), 0.0)
        # la rebaja de la 89 sigue en el brazo sin espera
        self.assertAlmostEqual(org.effective_pain_price(), 0.2)


class TestWaitingIdentityStoreOrganism(unittest.TestCase):
    def test_alphabet_and_bases_unchanged_from_round86(self):
        org = WaitingIdentityStoreOrganism(seed=0, epsilon=0.0)
        self.assertEqual(org.alphabet, 20)
        self.assertEqual(org.action_base, 12)
        self.assertEqual(org.outcome_base, 15)
        self.assertEqual(org.store.alphabet, 20)
        self.assertEqual(org.pain_value, 2.0)
        self.assertTrue(org.pain_discount)
        self.assertTrue(org.waiting_cost)

    def test_inheritance_round_trip_keeps_doubt_and_piece(self):
        org = WaitingIdentityStoreOrganism(seed=3, epsilon=0.1)
        live(org, IdentityWorld(seed=3), 500, revive=True)
        data = org.to_bytes()
        newborn = WaitingIdentityStoreOrganism.from_bytes(
            data, seed=4, epsilon=0.02)
        self.assertEqual(newborn.store.alphabet, 20)
        self.assertTrue(newborn.pain_discount)
        self.assertTrue(newborn.waiting_cost)
        self.assertEqual(newborn.hunger_mode, "move")
        self.assertAlmostEqual(newborn.surprise, org.surprise,
                               delta=1 / 255)
        live(newborn, IdentityWorld(seed=86004), 1000)
        self.assertGreater(newborn.steps, 0)

    def test_sin_espera_newborn_from_same_bytes(self):
        org = WaitingIdentityStoreOrganism(seed=3, epsilon=0.1)
        live(org, IdentityWorld(seed=3), 300, revive=True)
        newborn = WaitingIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=4, epsilon=0.02,
            waiting_cost=False)
        self.assertFalse(newborn.waiting_cost)
        self.assertEqual(newborn.hunger_mode, "none")

    def test_store_is_the_only_memory(self):
        org = WaitingIdentityStoreOrganism(seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0), 300, revive=True)
        self.assertEqual(org.trace, {})
        self.assertEqual(org._recent, [])
        self.assertEqual(org._tried, set())

    def test_no_kind_arm_keeps_coarse_alphabet(self):
        org = WaitingFitnessStoreOrganism(seed=0, epsilon=0.1)
        self.assertEqual(org.alphabet, 17)
        live(org, IdentityWorld(seed=0), 300, revive=True)
        newborn = WaitingFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=1, epsilon=0.02)
        self.assertEqual(newborn.store.alphabet, 17)
        self.assertTrue(newborn.waiting_cost)
        self.assertTrue(newborn.pain_discount)

"""Ronda 92: la mirada nace cautelosa hasta que el mundo la confirma."""

import unittest

from engine.nano_cautious import (GAZE_FLOOR,
                                  CautiousFitnessStoreOrganism,
                                  CautiousIdentityStoreOrganism)
from engine.nano_identity import IdentityWorld
from engine.nano_lookahead import LookaheadIdentityStoreOrganism


def live(org, world, steps, revive=False):
    for _ in range(steps):
        world.step(org)
        if not org.alive:
            if not revive:
                break
            org.alive = True
            org.hunger = 0.3


class TestCautiousGaze(unittest.TestCase):
    def test_gaze_is_born_at_the_floor(self):
        org = CautiousIdentityStoreOrganism(seed=0, epsilon=0.0)
        self.assertEqual(GAZE_FLOOR, 1 / 16)
        self.assertEqual(org.gaze_trust, GAZE_FLOOR)
        self.assertTrue(org.gaze_caution)
        self.assertTrue(org.lookahead)

    def test_imagined_future_weighs_by_trust(self):
        org = CautiousIdentityStoreOrganism(seed=0, epsilon=0.0)
        live(org, IdentityWorld(seed=0), 500, revive=True)
        org._imagine()
        row = org._imagined_transitions[4, 1]
        full = org.discount * sum(
            p * org._imagined_values[s] for s, p in enumerate(row))
        self.assertAlmostEqual(org.imagined_future(4, 1),
                               org.gaze_trust * full)
        org.gaze_trust = 1.0
        self.assertAlmostEqual(org.imagined_future(4, 1), full)

    def test_confirmation_doubles_and_contradiction_halves(self):
        org = CautiousIdentityStoreOrganism(seed=0, epsilon=0.0)
        # fila que anuncia seguro el sentido 4 (buena al este)
        row = [0.0] * 12
        row[4] = 1.0
        org._pending_row = row
        org.act((1, 0, 0))  # sentido 4: el mundo confirma
        self.assertEqual(org.gaze_trust, 2 * GAZE_FLOOR)
        org._pending_row = row
        org.act((-1, 1, 0))  # sentido 1: desmiente
        self.assertEqual(org.gaze_trust, GAZE_FLOOR)
        # el suelo no se cruza hacia abajo
        org._pending_row = row
        org.act((-1, 1, 0))
        self.assertEqual(org.gaze_trust, GAZE_FLOOR)

    def test_four_confirmations_make_the_gaze_whole(self):
        org = CautiousIdentityStoreOrganism(seed=0, epsilon=0.0)
        row = [0.0] * 12
        row[4] = 1.0
        for _ in range(4):
            org._pending_row = row
            org.act((1, 0, 0))
        self.assertEqual(org.gaze_trust, 1.0)
        org._pending_row = row
        org.act((1, 0, 0))
        self.assertEqual(org.gaze_trust, 1.0)

    def test_uniform_probability_counts_as_confirmation(self):
        org = CautiousIdentityStoreOrganism(seed=0, epsilon=0.0)
        org._pending_row = [1 / 12] * 12
        org.act((1, 0, 0))
        self.assertEqual(org.gaze_trust, 2 * GAZE_FLOOR)

    def test_sin_cautela_arm_is_round91(self):
        org = CautiousIdentityStoreOrganism(
            seed=0, epsilon=0.0, gaze_caution=False)
        self.assertEqual(org.gaze_trust, 1.0)
        live(org, IdentityWorld(seed=0), 300, revive=True)
        self.assertEqual(org.gaze_trust, 1.0)
        self.assertTrue(org.lookahead)
        self.assertTrue(org.waiting_cost)
        self.assertTrue(org.pain_discount)


class TestCautiousIdentityStoreOrganism(unittest.TestCase):
    def test_alphabet_and_bases_unchanged_from_round86(self):
        org = CautiousIdentityStoreOrganism(seed=0, epsilon=0.0)
        self.assertEqual(org.alphabet, 20)
        self.assertEqual(org.action_base, 12)
        self.assertEqual(org.outcome_base, 15)
        self.assertEqual(org.store.alphabet, 20)
        self.assertEqual(org.pain_value, 2.0)

    def test_newborn_inherits_store_not_trust(self):
        org = CautiousIdentityStoreOrganism(seed=3, epsilon=0.1)
        live(org, IdentityWorld(seed=3), 500, revive=True)
        org.gaze_trust = 1.0
        data = org.to_bytes()
        newborn = CautiousIdentityStoreOrganism.from_bytes(
            data, seed=4, epsilon=0.02)
        # hereda almacen y duda, pero la mirada nace cautelosa
        self.assertEqual(newborn.store.alphabet, 20)
        self.assertAlmostEqual(newborn.surprise, org.surprise,
                               delta=1 / 255)
        self.assertEqual(newborn.gaze_trust, GAZE_FLOOR)
        self.assertTrue(newborn.gaze_caution)
        self.assertTrue(newborn.lookahead)
        live(newborn, IdentityWorld(seed=86004), 1000)
        self.assertGreater(newborn.steps, 0)
        self.assertGreaterEqual(newborn.mean_gaze_trust, GAZE_FLOOR)
        self.assertLessEqual(newborn.mean_gaze_trust, 1.0)

    def test_sin_cautela_newborn_from_same_bytes(self):
        org = CautiousIdentityStoreOrganism(seed=3, epsilon=0.1)
        live(org, IdentityWorld(seed=3), 300, revive=True)
        newborn = CautiousIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=4, epsilon=0.02,
            gaze_caution=False)
        self.assertFalse(newborn.gaze_caution)
        self.assertEqual(newborn.gaze_trust, 1.0)
        # los bytes de la 91 sirven tal cual, sin formato nuevo
        plain = LookaheadIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=4, epsilon=0.02)
        self.assertTrue(plain.lookahead)

    def test_store_is_the_only_memory(self):
        org = CautiousIdentityStoreOrganism(seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0), 300, revive=True)
        self.assertEqual(org.trace, {})
        self.assertEqual(org._recent, [])
        self.assertEqual(org._tried, set())

    def test_no_kind_arm_keeps_coarse_alphabet(self):
        org = CautiousFitnessStoreOrganism(seed=0, epsilon=0.1)
        self.assertEqual(org.alphabet, 17)
        self.assertEqual(org.gaze_trust, GAZE_FLOOR)
        live(org, IdentityWorld(seed=0), 300, revive=True)
        org._imagine()
        self.assertEqual(len(org._imagined_values), 9)
        newborn = CautiousFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=1, epsilon=0.02)
        self.assertEqual(newborn.store.alphabet, 17)
        self.assertEqual(newborn.gaze_trust, GAZE_FLOOR)
        self.assertTrue(newborn.lookahead)
        self.assertTrue(newborn.waiting_cost)
        self.assertTrue(newborn.pain_discount)

"""Ronda 93: la cautela dura hasta acertar donde duele."""

import unittest

from engine.nano_cautious import GAZE_FLOOR
from engine.nano_identity import IdentityWorld
from engine.nano_lookahead import LookaheadIdentityStoreOrganism
from engine.nano_pain_caution import (
    PAIN_UNIFORM, PainCautionFitnessStoreOrganism,
    PainCautionIdentityStoreOrganism)


def live(org, world, steps, revive=False):
    for _ in range(steps):
        world.step(org)
        if not org.alive:
            if not revive:
                break
            org.alive = True
            org.hunger = 0.3


def hurt_step(org, announced):
    """Un latido que duele con lo anunciado fijado."""
    org.announced_pain = lambda action: announced
    org.act((1, 0, 0))
    org.live_one_step((1, 0, 0), 1, False, True, 1)


class TestPainCaution(unittest.TestCase):
    def test_gaze_is_born_at_the_floor(self):
        org = PainCautionIdentityStoreOrganism(seed=0, epsilon=0.0)
        self.assertEqual(org.gaze_trust, GAZE_FLOOR)
        self.assertTrue(org.pain_caution)
        self.assertTrue(org.lookahead)
        self.assertEqual(PAIN_UNIFORM, 1 / 5)

    def test_imagined_future_weighs_by_trust(self):
        org = PainCautionIdentityStoreOrganism(seed=0, epsilon=0.0)
        live(org, IdentityWorld(seed=0), 500, revive=True)
        org._imagine()
        row = org._imagined_transitions[4, 1]
        full = org.discount * sum(
            p * org._imagined_values[s] for s, p in enumerate(row))
        self.assertAlmostEqual(org.imagined_future(4, 1),
                               org.gaze_trust * full)
        org.gaze_trust = 1.0
        self.assertAlmostEqual(org.imagined_future(4, 1), full)

    def test_no_pain_no_exam_no_trust(self):
        org = PainCautionIdentityStoreOrganism(seed=0, epsilon=0.0)
        # acertar lo predecible no da confianza: sin dolor la
        # cautela dura entera, a diferencia de la 92
        for _ in range(50):
            org.act((1, 0, 0))
            org.live_one_step((1, 0, 0), 1, True, False, 1)
        self.assertEqual(org.gaze_trust, GAZE_FLOOR)
        self.assertEqual(org.pain_exams, 0)

    def test_foreseen_pain_doubles_surprise_halves(self):
        org = PainCautionIdentityStoreOrganism(seed=0, epsilon=0.0)
        hurt_step(org, 0.5)  # lo vio venir: confiar mas
        self.assertEqual(org.gaze_trust, 2 * GAZE_FLOOR)
        self.assertEqual(org.pain_exams, 1)
        self.assertEqual(org.pain_exams_right, 1)
        hurt_step(org, 0.0)  # sorpresa: confiar menos
        self.assertEqual(org.gaze_trust, GAZE_FLOOR)
        hurt_step(org, 0.0)  # el suelo no se cruza
        self.assertEqual(org.gaze_trust, GAZE_FLOOR)
        self.assertEqual(org.pain_exams, 3)
        self.assertEqual(org.pain_exams_right, 1)

    def test_uniform_pain_counts_as_foreseen(self):
        org = PainCautionIdentityStoreOrganism(seed=0, epsilon=0.0)
        hurt_step(org, PAIN_UNIFORM)
        self.assertEqual(org.gaze_trust, 2 * GAZE_FLOOR)

    def test_four_foreseen_pains_make_the_gaze_whole(self):
        org = PainCautionIdentityStoreOrganism(seed=0, epsilon=0.0)
        for _ in range(4):
            hurt_step(org, 0.5)
        self.assertEqual(org.gaze_trust, 1.0)
        hurt_step(org, 0.5)
        self.assertEqual(org.gaze_trust, 1.0)

    def test_sin_cautela_arm_is_round91(self):
        org = PainCautionIdentityStoreOrganism(
            seed=0, epsilon=0.0, pain_caution=False)
        self.assertEqual(org.gaze_trust, 1.0)
        live(org, IdentityWorld(seed=0), 300, revive=True)
        self.assertEqual(org.gaze_trust, 1.0)
        self.assertEqual(org.pain_exams, 0)
        self.assertTrue(org.lookahead)
        self.assertTrue(org.waiting_cost)
        self.assertTrue(org.pain_discount)


class TestPainCautionIdentityStoreOrganism(unittest.TestCase):
    def test_alphabet_and_bases_unchanged_from_round86(self):
        org = PainCautionIdentityStoreOrganism(seed=0, epsilon=0.0)
        self.assertEqual(org.alphabet, 20)
        self.assertEqual(org.action_base, 12)
        self.assertEqual(org.outcome_base, 15)
        self.assertEqual(org.store.alphabet, 20)
        self.assertEqual(org.pain_value, 2.0)

    def test_newborn_inherits_store_not_trust(self):
        org = PainCautionIdentityStoreOrganism(seed=3, epsilon=0.1)
        live(org, IdentityWorld(seed=3), 500, revive=True)
        org.gaze_trust = 1.0
        data = org.to_bytes()
        newborn = PainCautionIdentityStoreOrganism.from_bytes(
            data, seed=4, epsilon=0.02)
        # hereda almacen y duda, pero la mirada nace cautelosa
        self.assertEqual(newborn.store.alphabet, 20)
        self.assertAlmostEqual(newborn.surprise, org.surprise,
                               delta=1 / 255)
        self.assertEqual(newborn.gaze_trust, GAZE_FLOOR)
        self.assertTrue(newborn.pain_caution)
        self.assertTrue(newborn.lookahead)
        live(newborn, IdentityWorld(seed=86004), 1000)
        self.assertGreater(newborn.steps, 0)
        self.assertGreaterEqual(newborn.mean_gaze_trust, GAZE_FLOOR)
        self.assertLessEqual(newborn.mean_gaze_trust, 1.0)

    def test_sin_cautela_newborn_from_same_bytes(self):
        org = PainCautionIdentityStoreOrganism(seed=3, epsilon=0.1)
        live(org, IdentityWorld(seed=3), 300, revive=True)
        newborn = PainCautionIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=4, epsilon=0.02,
            pain_caution=False)
        self.assertFalse(newborn.pain_caution)
        self.assertEqual(newborn.gaze_trust, 1.0)
        # los bytes de la 91 sirven tal cual, sin formato nuevo
        plain = LookaheadIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=4, epsilon=0.02)
        self.assertTrue(plain.lookahead)

    def test_store_is_the_only_memory(self):
        org = PainCautionIdentityStoreOrganism(seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0), 300, revive=True)
        self.assertEqual(org.trace, {})
        self.assertEqual(org._recent, [])
        self.assertEqual(org._tried, set())

    def test_no_kind_arm_keeps_coarse_alphabet(self):
        org = PainCautionFitnessStoreOrganism(seed=0, epsilon=0.1)
        self.assertEqual(org.alphabet, 17)
        self.assertEqual(org.gaze_trust, GAZE_FLOOR)
        live(org, IdentityWorld(seed=0), 300, revive=True)
        org._imagine()
        self.assertEqual(len(org._imagined_values), 9)
        newborn = PainCautionFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=1, epsilon=0.02)
        self.assertEqual(newborn.store.alphabet, 17)
        self.assertEqual(newborn.gaze_trust, GAZE_FLOOR)
        self.assertTrue(newborn.lookahead)
        self.assertTrue(newborn.waiting_cost)
        self.assertTrue(newborn.pain_discount)

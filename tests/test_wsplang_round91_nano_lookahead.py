"""Ronda 91: mirar mas alla de un paso, imaginar desde el almacen."""

import unittest

from engine.nano_identity import IdentityWorld
from engine.nano_lookahead import (DISCOUNT, IMAGINED_VALUE,
                                   LookaheadFitnessStoreOrganism,
                                   LookaheadIdentityStoreOrganism)


def live(org, world, steps, revive=False):
    for _ in range(steps):
        world.step(org)
        if not org.alive:
            if not revive:
                break
            org.alive = True
            org.hunger = 0.3


class TestImaginedTable(unittest.TestCase):
    def test_discount_and_imagined_price_declared(self):
        self.assertEqual(DISCOUNT, 0.9)
        # comer, doler a precio de aptitud, acercarse, alejarse, nada
        self.assertEqual(IMAGINED_VALUE, (1.0, -2.0, 0.1, -0.1, 0.0))

    def test_table_covers_every_sense_and_action(self):
        org = LookaheadIdentityStoreOrganism(seed=0, epsilon=0.0)
        live(org, IdentityWorld(seed=0), 200, revive=True)
        org._imagine()
        self.assertEqual(len(org._imagined_values), 12)
        self.assertEqual(len(org._imagined_transitions), 12 * 3)
        for row in org._imagined_transitions.values():
            self.assertEqual(len(row), 12)
            self.assertAlmostEqual(sum(row), 1.0)

    def test_good_kind_sense_is_worth_more_than_poison(self):
        # clase 1 venenosa: sentido 4 = buena al este,
        # sentido 5 = venenosa al este
        org = LookaheadIdentityStoreOrganism(seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0), 2000, revive=True)
        org._imagine()
        self.assertGreater(org._imagined_values[4],
                           org._imagined_values[5])

    def test_sin_mirar_arm_imagines_nothing(self):
        org = LookaheadIdentityStoreOrganism(
            seed=0, epsilon=0.0, lookahead=False)
        live(org, IdentityWorld(seed=0), 100, revive=True)
        self.assertEqual(org.imagined_future(4, 1), 0.0)
        self.assertIsNone(org._imagined_values)
        # lo de la 90 sigue en el brazo sin mirar
        self.assertTrue(org.waiting_cost)
        self.assertTrue(org.pain_discount)

    def test_table_refreshes_every_fifty_beats(self):
        org = LookaheadIdentityStoreOrganism(seed=0, epsilon=0.0)
        org.imagined_future(4, 1)
        first = org._imagined_at_step
        org.steps += 49
        org.imagined_future(4, 1)
        self.assertEqual(org._imagined_at_step, first)
        org.steps += 1
        org.imagined_future(4, 1)
        self.assertEqual(org._imagined_at_step, first + 50)


class TestLookaheadIdentityStoreOrganism(unittest.TestCase):
    def test_alphabet_and_bases_unchanged_from_round86(self):
        org = LookaheadIdentityStoreOrganism(seed=0, epsilon=0.0)
        self.assertEqual(org.alphabet, 20)
        self.assertEqual(org.action_base, 12)
        self.assertEqual(org.outcome_base, 15)
        self.assertEqual(org.store.alphabet, 20)
        self.assertEqual(org.pain_value, 2.0)
        self.assertTrue(org.pain_discount)
        self.assertTrue(org.waiting_cost)
        self.assertTrue(org.lookahead)

    def test_inheritance_round_trip_keeps_doubt_and_piece(self):
        org = LookaheadIdentityStoreOrganism(seed=3, epsilon=0.1)
        live(org, IdentityWorld(seed=3), 500, revive=True)
        data = org.to_bytes()
        newborn = LookaheadIdentityStoreOrganism.from_bytes(
            data, seed=4, epsilon=0.02)
        self.assertEqual(newborn.store.alphabet, 20)
        self.assertTrue(newborn.pain_discount)
        self.assertTrue(newborn.waiting_cost)
        self.assertTrue(newborn.lookahead)
        self.assertEqual(newborn.hunger_mode, "move")
        self.assertAlmostEqual(newborn.surprise, org.surprise,
                               delta=1 / 255)
        # la tabla no se serializa: se reconstruye del almacen
        self.assertIsNone(newborn._imagined_values)
        live(newborn, IdentityWorld(seed=86004), 1000)
        self.assertGreater(newborn.steps, 0)
        self.assertIsNotNone(newborn._imagined_values)

    def test_sin_mirar_newborn_from_same_bytes(self):
        org = LookaheadIdentityStoreOrganism(seed=3, epsilon=0.1)
        live(org, IdentityWorld(seed=3), 300, revive=True)
        newborn = LookaheadIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=4, epsilon=0.02,
            lookahead=False)
        self.assertFalse(newborn.lookahead)
        self.assertTrue(newborn.waiting_cost)

    def test_store_is_the_only_memory(self):
        org = LookaheadIdentityStoreOrganism(seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0), 300, revive=True)
        self.assertEqual(org.trace, {})
        self.assertEqual(org._recent, [])
        self.assertEqual(org._tried, set())

    def test_no_kind_arm_keeps_coarse_alphabet(self):
        org = LookaheadFitnessStoreOrganism(seed=0, epsilon=0.1)
        self.assertEqual(org.alphabet, 17)
        live(org, IdentityWorld(seed=0), 300, revive=True)
        org._imagine()
        self.assertEqual(len(org._imagined_values), 9)
        newborn = LookaheadFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=1, epsilon=0.02)
        self.assertEqual(newborn.store.alphabet, 17)
        self.assertTrue(newborn.lookahead)
        self.assertTrue(newborn.waiting_cost)
        self.assertTrue(newborn.pain_discount)

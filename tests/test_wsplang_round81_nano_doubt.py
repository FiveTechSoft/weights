"""Ronda 81: el gradiente pesa segun la duda del almacen."""

import unittest

from engine.nano_doubt import DoubtGradientStoreOrganism
from engine.seed_organism import World


def live(org, level, steps, seed, revive=False):
    world = World(level=level, seed=seed)
    for _ in range(steps):
        world.step(org)
        if not org.alive:
            if not revive:
                break
            org.alive = True
            org.hunger = 0.3


class TestNanoDoubt(unittest.TestCase):
    def test_weight_endpoints_and_linear_middle(self):
        org = DoubtGradientStoreOrganism(seed=0, epsilon=0.0)
        # margen cero: duda del todo, peso fuerte de la 80
        self.assertAlmostEqual(org.doubt_weight(0.0), 0.3)
        # margen grande: el almacen sabe, peso de la 80 candidato
        self.assertAlmostEqual(org.doubt_weight(0.3), 0.1)
        self.assertAlmostEqual(org.doubt_weight(1.0), 0.1)
        # entre medias, lineal
        self.assertAlmostEqual(org.doubt_weight(0.15), 0.2)

    def test_binary_arm_is_a_switch(self):
        org = DoubtGradientStoreOrganism(seed=0, epsilon=0.0,
                                         binary=True)
        self.assertEqual(org.doubt_weight(0.05), 0.3)
        self.assertEqual(org.doubt_weight(0.1), 0.1)
        self.assertEqual(org.doubt_weight(0.5), 0.1)

    def test_fresh_store_doubts_and_weight_is_strong(self):
        # sin nada aprendido los valores empatan: margen ~0
        org = DoubtGradientStoreOrganism(seed=0, epsilon=0.0)
        org.act((1, 0, 0))
        self.assertGreater(org.mean_weight, 0.25)

    def test_mean_weight_records_decisions(self):
        org = DoubtGradientStoreOrganism(seed=0, epsilon=0.0)
        self.assertEqual(org.mean_weight, 0.0)
        for _ in range(5):
            org.act((0, 0, 0))
        self.assertGreaterEqual(org.mean_weight, 0.1)
        self.assertLessEqual(org.mean_weight, 0.3 + 1e-9)

    def test_bytes_carry_store_not_yesterday_or_weight(self):
        org = DoubtGradientStoreOrganism(seed=3, epsilon=0.1)
        live(org, 5, 500, seed=3, revive=True)
        newborn = DoubtGradientStoreOrganism.from_bytes(
            org.to_bytes(), seed=4)
        self.assertEqual(newborn.store.alphabet, 17)
        self.assertEqual(newborn._last_action, 0)
        self.assertEqual(newborn.mean_weight, 0.0)
        self.assertGreater(
            sum(sum(row) for length in newborn.store.counts
                for row in length.values()), 0)

    def test_binary_flag_survives_from_bytes_argument(self):
        org = DoubtGradientStoreOrganism(seed=3, epsilon=0.1,
                                         binary=True)
        live(org, 4, 200, seed=3, revive=True)
        newborn = DoubtGradientStoreOrganism.from_bytes(
            org.to_bytes(), seed=4, binary=True)
        self.assertTrue(newborn.binary)

    def test_store_is_the_only_memory(self):
        org = DoubtGradientStoreOrganism(seed=0, epsilon=0.1)
        live(org, 4, 300, seed=0, revive=True)
        self.assertEqual(org.trace, {})
        self.assertEqual(org._recent, [])
        self.assertEqual(org._tried, set())

    def test_candidate_lives_in_lying_world(self):
        org = DoubtGradientStoreOrganism(seed=1, epsilon=0.1)
        for level in (2, 3, 4, 5):
            live(org, level, 1000, seed=1, revive=True)
        newborn = DoubtGradientStoreOrganism.from_bytes(
            org.to_bytes(), seed=1, epsilon=0.02)
        live(newborn, 5, 1000, seed=55001)
        self.assertTrue(newborn.alive)
        # en el mundo que miente el almacen duda: peso sobre 0,1
        self.assertGreater(newborn.mean_weight, 0.1)

"""Ronda 137: el cerrojo de duda se reabre en la cota baja."""

import unittest

from engine.nano_doubt_latched_near_bit import (
    DoubtLatchedNearBitIdentityStoreOrganism)
from engine.nano_identity import IdentityWorld
from engine.nano_kind_bit import KIND_BIT_WEIGHT
from engine.nano_relation import RelationMixtureBudgetedNanoStore
from engine.nano_relation_organism import (
    RelationIdentityStoreOrganism)
from engine.nano_reopening_doubt_latch import (
    ReopeningDoubtLatchFitnessStoreOrganism,
    ReopeningDoubtLatchIdentityStoreOrganism)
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
    org = ReopeningDoubtLatchIdentityStoreOrganism(
        seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


class TestReopeningDoubtLatch(unittest.TestCase):
    def test_candidate_shape_is_round136(self):
        org = ReopeningDoubtLatchIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, DoubtLatchedNearBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.kind_bit)
        self.assertTrue(org.own_kind_bit)
        self.assertTrue(org.epoch_kind_bit)
        self.assertTrue(org.epoch_bit_travels)
        self.assertTrue(org.danger_silences_bit)
        self.assertTrue(org.two_world_bits)
        self.assertTrue(org.doubt_latched_near_bit)
        self.assertTrue(org.reopening_doubt_latch)
        # la rebaja proporcional de la 135 sigue apagada
        self.assertFalse(org.doubted_near_bit)
        self.assertEqual(org.own_kind_counts, [[0, 0], [0, 0]])
        self.assertEqual(org.own_near_counts, [[0, 0], [0, 0]])
        self.assertFalse(org.danger_sensed)
        self.assertFalse(org.doubt_latched)
        self.assertIsNone(org.doubt_latch_step)
        self.assertEqual(org.doubt_reopenings, 0)
        self.assertEqual(org.doubt_closed_steps, 0)
        self.assertEqual(org.surprise, 0.0)
        self.assertIsNone(org.mean_near_trust)

    def test_off_is_round136_byte_for_byte(self):
        a = trained(1, reopening_doubt_latch=False)
        b = DoubtLatchedNearBitIdentityStoreOrganism(
            seed=1, epsilon=0.1)
        live(b, IdentityWorld(seed=1), 1000, revive=True)
        live(b, World(level=4, seed=1), 1000, revive=True)
        live(b, World(level=5, seed=1), 1000, revive=True)
        self.assertEqual(a.own_kind_counts, b.own_kind_counts)
        self.assertEqual(a.own_near_counts, b.own_near_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.doubt_reopenings, 0)

    def test_no_new_bytes_and_latch_does_not_travel(self):
        org = trained(2)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = ReopeningDoubtLatchIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=2, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertFalse(heir.danger_sensed)
        self.assertFalse(heir.doubt_latched)
        self.assertIsNone(heir.doubt_latch_step)
        self.assertEqual(heir.doubt_reopenings, 0)
        self.assertEqual(heir.doubt_closed_steps, 0)
        self.assertEqual(
            heir.own_near_counts,
            [[min(255, c) for c in pair]
             for pair in org.own_near_counts])

    def test_latch_closes_high_and_reopens_low(self):
        org = ReopeningDoubtLatchIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.own_kind_counts = [[10, 0], [0, 10]]
        org.own_near_counts = [[10, 0], [0, 10]]
        org.surprise = 0.3  # duda entera
        org.store.history = [4]  # direccion +1, hueco 0
        # en bayas el bit de clase manda entero pese a la
        # duda: sin peligro el cerrojo no cierra
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), KIND_BIT_WEIGHT)
        self.assertFalse(org.doubt_latched)
        org.act((1, 0, 1))  # peligro sentido
        self.assertTrue(org.danger_sensed)
        org.store.history = [4]
        # tras el peligro, duda sobre la cota alta: calla
        self.assertAlmostEqual(org.kind_bit_bonus(1), 0.0)
        self.assertTrue(org.doubt_latched)
        self.assertIsNotNone(org.doubt_latch_step)
        # entre cotas conserva su estado: histeresis
        org.surprise = 0.2
        self.assertAlmostEqual(org.kind_bit_bonus(1), 0.0)
        self.assertTrue(org.doubt_latched)
        self.assertEqual(org.doubt_reopenings, 0)
        # en la cota baja reabre y manda entero otra vez
        org.surprise = 0.1
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), KIND_BIT_WEIGHT)
        self.assertFalse(org.doubt_latched)
        self.assertEqual(org.doubt_reopenings, 1)
        # entre cotas abierto tambien conserva su estado
        org.surprise = 0.2
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), KIND_BIT_WEIGHT)
        self.assertFalse(org.doubt_latched)
        # y puede volver a cerrar en la cota alta
        org.surprise = 0.3
        self.assertAlmostEqual(org.kind_bit_bonus(1), 0.0)
        self.assertTrue(org.doubt_latched)
        self.assertEqual(org.doubt_reopenings, 1)

    def test_below_high_bound_bit_rules_whole(self):
        org = ReopeningDoubtLatchIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.own_near_counts = [[10, 0], [0, 10]]
        org.act((1, 0, 1))  # peligro sentido, sin duda
        org.store.history = [4]
        org.surprise = 0.2  # entre cotas, abierto manda
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), KIND_BIT_WEIGHT)
        self.assertAlmostEqual(
            org.kind_bit_bonus(-1), -KIND_BIT_WEIGHT)
        self.assertFalse(org.doubt_latched)

    def test_counting_unchanged_by_latch(self):
        org = ReopeningDoubtLatchIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.own_kind_counts = [[10, 0], [0, 10]]
        org.own_near_counts = [[10, 0], [0, 10]]
        org.surprise = 0.3
        org.act((-1, 0, -1))
        org.store.history = [4]
        self.assertAlmostEqual(org.kind_bit_bonus(1), 0.0)
        self.assertTrue(org.doubt_latched)
        # la contradiccion reinicia la epoca de "cerca"
        # aunque el bit calle por el cerrojo
        org.live_one_step((1, 1, 0), 1, True, False, 1)
        self.assertEqual(org.own_near_counts[1], [1, 0])
        self.assertEqual(org.near_epoch_resets, [0, 1])
        self.assertEqual(org.own_kind_counts, [[10, 0], [0, 10]])

    def test_berries_never_latch(self):
        org = ReopeningDoubtLatchIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        self.assertFalse(org.danger_sensed)
        self.assertFalse(org.doubt_latched)
        self.assertEqual(org.doubt_reopenings, 0)
        self.assertEqual(org.doubt_closed_steps, 0)
        self.assertGreater(org.kind_bit_applied, 0)
        self.assertEqual(org.own_near_counts, [[0, 0], [0, 0]])
        self.assertIsNone(org.mean_near_trust)
        share0, share1 = org.kind_shares()
        self.assertGreater(share0, 0.0)
        self.assertLess(share1, 0.0)

    def test_training_learns_both_bits(self):
        org = trained(0)
        self.assertTrue(org.danger_sensed)
        self.assertEqual(org.own_kind_counts[0][1], 0)
        self.assertGreater(
            sum(sum(pair) for pair in org.own_near_counts), 0)
        self.assertIsNotNone(org.mean_near_trust)
        self.assertGreaterEqual(org.mean_near_trust, 0.0)
        self.assertLessEqual(org.mean_near_trust, 1.0)
        heir = ReopeningDoubtLatchIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertFalse(heir.danger_sensed)
        self.assertFalse(heir.doubt_latched)
        share0, share1 = heir.kind_shares()
        self.assertGreater(share0, 0.0)
        self.assertLess(share1, 0.0)

    def test_kind_bit_off_is_inert(self):
        org = trained(1, kind_bit=False)
        self.assertEqual(org.kind_bit_applied, 0)
        self.assertEqual(org.own_kind_counts, [[0, 0], [0, 0]])
        self.assertEqual(org.own_near_counts, [[0, 0], [0, 0]])
        org.store.history = [4]
        self.assertEqual(org.kind_bit_bonus(1), 0.0)

    def test_fitness_variant_no_kind_inert(self):
        org = ReopeningDoubtLatchFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        live(org, World(level=4, seed=0), 1000, revive=True)
        self.assertEqual(org.own_kind_counts, [[0, 0], [0, 0]])
        self.assertEqual(org.own_near_counts, [[0, 0], [0, 0]])
        self.assertEqual(org.kind_bit_applied, 0)
        data = org.to_bytes()
        self.assertEqual(list(data[-8:]), [0] * 8)
        heir = ReopeningDoubtLatchFitnessStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        live(heir, IdentityWorld(seed=86000), 200, revive=True)
        self.assertGreater(heir.meals + heir.pains, 0)

    def test_heir_lives_in_berries_and_levels(self):
        data = trained(2).to_bytes()
        heir = ReopeningDoubtLatchIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        live(heir, IdentityWorld(seed=86002), 1000)
        self.assertGreater(heir.meals + heir.pains, 0)
        self.assertFalse(heir.danger_sensed)
        self.assertFalse(heir.doubt_latched)
        heir5 = ReopeningDoubtLatchIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        live(heir5, World(level=5, seed=55002), 1000)
        self.assertGreater(heir5.meals + heir5.pains, 0)
        self.assertTrue(heir5.danger_sensed)
        self.assertIsNotNone(heir5.mean_near_trust)


if __name__ == "__main__":
    unittest.main()

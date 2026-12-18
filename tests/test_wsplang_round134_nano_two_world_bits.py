"""Ronda 134: dos conteos por mundo sentido."""

import unittest

from engine.nano_danger_silenced_bit import (
    DangerSilencedBitIdentityStoreOrganism)
from engine.nano_identity import IdentityWorld
from engine.nano_kind_bit import KIND_BIT_WEIGHT
from engine.nano_relation import RelationMixtureBudgetedNanoStore
from engine.nano_relation_organism import (
    RelationIdentityStoreOrganism)
from engine.nano_two_world_bits import (
    TwoWorldBitsFitnessStoreOrganism,
    TwoWorldBitsIdentityStoreOrganism)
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
    org = TwoWorldBitsIdentityStoreOrganism(
        seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


class TestTwoWorldBits(unittest.TestCase):
    def test_candidate_shape_is_round133(self):
        org = TwoWorldBitsIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, DangerSilencedBitIdentityStoreOrganism)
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
        # fresh sin bytes: los dos conteos a cero, sin cerrojo
        self.assertEqual(org.own_kind_counts, [[0, 0], [0, 0]])
        self.assertEqual(org.own_near_counts, [[0, 0], [0, 0]])
        self.assertEqual(org.kind_shares(), (0.0, 0.0))
        self.assertEqual(org.near_shares(), (0.0, 0.0))
        self.assertFalse(org.danger_sensed)
        self.assertIsNone(org.first_danger_step)

    def test_off_is_round133_byte_for_byte(self):
        a = trained(1, two_world_bits=False)
        b = DangerSilencedBitIdentityStoreOrganism(
            seed=1, epsilon=0.1)
        live(b, IdentityWorld(seed=1), 1000, revive=True)
        live(b, World(level=4, seed=1), 1000, revive=True)
        live(b, World(level=5, seed=1), 1000, revive=True)
        self.assertEqual(a.own_kind_counts, b.own_kind_counts)
        self.assertEqual(a.own_near_counts, [[0, 0], [0, 0]])
        self.assertEqual(a.to_bytes(), b.to_bytes())
        heir = TwoWorldBitsIdentityStoreOrganism.from_bytes(
            a.to_bytes(), seed=1, epsilon=0.02,
            two_world_bits=False)
        self.assertEqual(
            heir.own_kind_counts,
            [[min(255, c) for c in pair]
             for pair in a.own_kind_counts])
        self.assertEqual(heir.own_near_counts, [[0, 0], [0, 0]])

    def test_four_counted_bytes_more(self):
        org = trained(2)
        off = trained(2, two_world_bits=False)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        # el conteo de "cerca" viaja en 4 bytes contados
        self.assertEqual(
            list(org.to_bytes()[-4:]),
            [min(255, c) for pair in org.own_near_counts
             for c in pair])
        self.assertGreater(len(off.to_bytes()), 0)
        heir = TwoWorldBitsIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=2, epsilon=0.02)
        self.assertFalse(heir.danger_sensed)
        self.assertEqual(
            heir.own_near_counts,
            [[min(255, c) for c in pair]
             for pair in org.own_near_counts])
        self.assertEqual(
            heir.own_kind_counts,
            [[min(255, c) for c in pair]
             for pair in org.own_kind_counts])
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))

    def test_danger_switches_which_bit_rules(self):
        org = TwoWorldBitsIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.own_kind_counts = [[10, 0], [0, 10]]
        org.own_near_counts = [[0, 10], [10, 0]]
        org.store.history = [4]  # direccion +1, hueco 0
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), KIND_BIT_WEIGHT)
        org.act((1, 0, 1))  # peligro sentido a la derecha
        self.assertTrue(org.danger_sensed)
        # tras el cerrojo manda el bit de "cerca", no calla
        org.store.history = [4]
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), -KIND_BIT_WEIGHT)
        org.store.history = [5]  # direccion +1, hueco 1
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), KIND_BIT_WEIGHT)
        self.assertEqual(org.kind_shares(), (-1.0, 1.0))
        # y sigue contando como aplicacion
        applied = org.kind_bit_applied
        org.act((1, 0, 0))
        self.assertEqual(org.kind_bit_applied, applied + 1)

    def test_danger_counts_near_not_kind(self):
        org = TwoWorldBitsIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.own_kind_counts = [[10, 0], [0, 10]]
        org.own_near_counts = [[10, 0], [0, 10]]
        org.act((-1, 0, -1))  # peligro sentido a la izquierda
        self.assertTrue(org.danger_sensed)
        # la contradiccion reinicia la epoca de "cerca"
        # y el conteo de clase queda congelado
        org.live_one_step((1, 1, 0), 1, True, False, 1)
        self.assertEqual(org.own_near_counts[1], [1, 0])
        self.assertEqual(org.near_epoch_resets, [0, 1])
        self.assertEqual(org.own_kind_counts, [[10, 0], [0, 10]])
        self.assertEqual(org.epoch_resets, [0, 0])
        # lo que confirma se suma al conteo de "cerca"
        org.live_one_step((1, 0, 0), 1, True, False, 1)
        self.assertEqual(org.own_near_counts[0], [11, 0])
        self.assertEqual(org.own_kind_counts, [[10, 0], [0, 10]])

    def test_berries_never_latch_nor_count_near(self):
        org = TwoWorldBitsIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        self.assertFalse(org.danger_sensed)
        self.assertGreater(org.kind_bit_applied, 0)
        self.assertEqual(org.own_near_counts, [[0, 0], [0, 0]])
        share0, share1 = org.kind_shares()
        self.assertGreater(share0, 0.0)
        self.assertLess(share1, 0.0)

    def test_training_learns_both_bits(self):
        org = trained(0)
        # el peligro de la fase 4 cerro el cerrojo: el
        # conteo de clase queda limpio y el de "cerca"
        # se aprende en los niveles
        self.assertTrue(org.danger_sensed)
        self.assertEqual(
            org.own_kind_counts[0][1], 0)
        self.assertGreater(
            sum(sum(pair) for pair in org.own_near_counts), 0)
        heir = TwoWorldBitsIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertFalse(heir.danger_sensed)
        share0, share1 = heir.kind_shares()
        self.assertGreater(share0, 0.0)
        self.assertLess(share1, 0.0)
        heir.store.history = [4]
        self.assertGreater(heir.kind_bit_bonus(1), 0.0)

    def test_kind_bit_off_is_inert(self):
        org = trained(1, kind_bit=False)
        self.assertEqual(org.kind_bit_applied, 0)
        self.assertEqual(org.own_kind_counts, [[0, 0], [0, 0]])
        self.assertEqual(org.own_near_counts, [[0, 0], [0, 0]])
        org.store.history = [4]
        self.assertEqual(org.kind_bit_bonus(1), 0.0)

    def test_frozen_heir_switches_without_counting(self):
        org = TwoWorldBitsIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.own_kind_counts = [[5, 0], [0, 5]]
        org.own_near_counts = [[0, 5], [5, 0]]
        heir = TwoWorldBitsIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02, learn=False)
        self.assertEqual(heir.kind_shares(), (1.0, -1.0))
        heir.act((1, 0, 1))
        self.assertTrue(heir.danger_sensed)
        self.assertEqual(heir.kind_shares(), (-1.0, 1.0))
        heir.live_one_step((1, 1, 0), 1, True, False, 1)
        self.assertEqual(heir.own_kind_counts, [[5, 0], [0, 5]])
        self.assertEqual(heir.own_near_counts, [[0, 5], [5, 0]])
        self.assertEqual(heir.epoch_resets, [0, 0])
        self.assertEqual(heir.near_epoch_resets, [0, 0])

    def test_fitness_variant_no_kind_inert(self):
        org = TwoWorldBitsFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.kind_shares(), (0.0, 0.0))
        self.assertEqual(org.near_shares(), (0.0, 0.0))
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        live(org, World(level=4, seed=0), 1000, revive=True)
        self.assertEqual(org.own_kind_counts, [[0, 0], [0, 0]])
        self.assertEqual(org.own_near_counts, [[0, 0], [0, 0]])
        self.assertEqual(org.kind_bit_applied, 0)
        data = org.to_bytes()
        self.assertEqual(list(data[-8:]), [0] * 8)
        heir = TwoWorldBitsFitnessStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertFalse(heir.danger_sensed)
        live(heir, IdentityWorld(seed=86000), 200, revive=True)
        self.assertGreater(heir.meals + heir.pains, 0)

    def test_heir_lives_in_berries_and_levels(self):
        data = trained(2).to_bytes()
        heir = TwoWorldBitsIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        live(heir, IdentityWorld(seed=86002), 1000)
        self.assertGreater(heir.meals + heir.pains, 0)
        self.assertGreater(heir.kind_bit_applied, 0)
        self.assertFalse(heir.danger_sensed)
        heir5 = TwoWorldBitsIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        live(heir5, World(level=5, seed=55002), 1000)
        self.assertGreater(heir5.meals + heir5.pains, 0)
        self.assertTrue(heir5.danger_sensed)
        self.assertGreater(heir5.kind_bit_applied, 0)


if __name__ == "__main__":
    unittest.main()

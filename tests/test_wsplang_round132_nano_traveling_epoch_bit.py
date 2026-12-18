"""Ronda 132: el bit de la epoca viaja en los bytes."""

import unittest

from engine.nano_epoch_kind_bit import (
    EpochKindBitIdentityStoreOrganism)
from engine.nano_identity import IdentityWorld
from engine.nano_kind_bit import KIND_BIT_WEIGHT
from engine.nano_relation import RelationMixtureBudgetedNanoStore
from engine.nano_relation_organism import (
    RelationIdentityStoreOrganism)
from engine.nano_traveling_epoch_bit import (
    TravelingEpochBitFitnessStoreOrganism,
    TravelingEpochBitIdentityStoreOrganism)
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
    org = TravelingEpochBitIdentityStoreOrganism(
        seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    return org


class TestTravelingEpochBit(unittest.TestCase):
    def test_candidate_shape_is_round131(self):
        org = TravelingEpochBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(org, EpochKindBitIdentityStoreOrganism)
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
        # fresh sin bytes: nace a cero como la 131
        self.assertEqual(org.own_kind_counts, [[0, 0], [0, 0]])
        self.assertEqual(org.kind_shares(), (0.0, 0.0))

    def test_off_is_round131_byte_for_byte(self):
        a = trained(1, epoch_bit_travels=False)
        b = EpochKindBitIdentityStoreOrganism(seed=1, epsilon=0.1)
        live(b, IdentityWorld(seed=1), 1000, revive=True)
        live(b, World(level=4, seed=1), 1000, revive=True)
        self.assertEqual(a.own_kind_counts, b.own_kind_counts)
        self.assertEqual(a.kind_shares(), b.kind_shares())
        self.assertEqual(a.to_bytes(), b.to_bytes())
        heir = TravelingEpochBitIdentityStoreOrganism.from_bytes(
            a.to_bytes(), seed=1, epsilon=0.02,
            epoch_bit_travels=False)
        self.assertEqual(heir.own_kind_counts, [[0, 0], [0, 0]])
        self.assertEqual(heir.kind_shares(), (0.0, 0.0))

    def test_kind_bit_off_is_inert(self):
        org = trained(1, kind_bit=False)
        self.assertEqual(org.kind_bit_applied, 0)
        self.assertEqual(org.own_kind_counts, [[0, 0], [0, 0]])
        org.store.history = [4]
        self.assertEqual(org.kind_bit_bonus(1), 0.0)

    def test_suffix_is_four_capped_counted_bytes(self):
        org = TravelingEpochBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.own_kind_counts = [[300, 2], [1, 260]]
        data = org.to_bytes()
        self.assertEqual(list(data[-4:]), [255, 2, 1, 255])
        off = TravelingEpochBitIdentityStoreOrganism(
            seed=0, epsilon=0.1, epoch_bit_travels=False)
        self.assertEqual(len(data), len(off.to_bytes()) + 4)
        self.assertEqual(data[:-4], off.to_bytes())

    def test_heir_is_born_knowing_the_bit(self):
        org = trained(0)
        share0, share1 = org.kind_shares()
        self.assertGreater(share0, 0.0)
        self.assertLess(share1, 0.0)
        heir = TravelingEpochBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        # nace con el conteo del padre, capado a un byte
        self.assertEqual(
            heir.own_kind_counts,
            [[min(255, c) for c in pair]
             for pair in org.own_kind_counts])
        self.assertEqual(heir.epoch_resets, [0, 0])
        h0, h1 = heir.kind_shares()
        self.assertGreater(h0, 0.0)
        self.assertLess(h1, 0.0)
        # y el bonus ya manda desde el primer latido
        heir.store.history = [4]  # direccion +1, clase 0
        self.assertAlmostEqual(
            heir.kind_bit_bonus(1), KIND_BIT_WEIGHT * h0)
        self.assertGreater(heir.kind_bit_bonus(1), 0.0)
        heir.store.history = [5]  # direccion +1, clase 1
        self.assertAlmostEqual(
            heir.kind_bit_bonus(1), KIND_BIT_WEIGHT * h1)
        self.assertLess(heir.kind_bit_bonus(1), 0.0)

    def test_heir_share_keeps_magnitude(self):
        org = TravelingEpochBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.own_kind_counts = [[3, 1], [1, 3]]
        heir = TravelingEpochBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(heir.own_kind_counts, [[3, 1], [1, 3]])
        self.assertEqual(heir.kind_shares(), (0.5, -0.5))

    def test_epoch_reset_corrects_inherited_bit(self):
        org = TravelingEpochBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.own_kind_counts = [[10, 0], [0, 10]]
        heir = TravelingEpochBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(heir.kind_shares(), (1.0, -1.0))
        # el mundo cambio: la clase 1 de pronto alimenta
        heir.live_one_step((1, 1, 0), 1, True, False, 1)
        self.assertEqual(heir.own_kind_counts[1], [1, 0])
        self.assertEqual(heir.epoch_resets, [0, 1])
        self.assertEqual(heir.kind_shares(), (1.0, 1.0))

    def test_resaving_keeps_the_bit_traveling(self):
        data = trained(2).to_bytes()
        heir = TravelingEpochBitIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        grandchild = \
            TravelingEpochBitIdentityStoreOrganism.from_bytes(
                heir.to_bytes(), seed=2, epsilon=0.02)
        self.assertEqual(
            grandchild.own_kind_counts, heir.own_kind_counts)
        self.assertEqual(
            grandchild.kind_shares(), heir.kind_shares())

    def test_bytes_within_gate(self):
        data = trained(2).to_bytes()
        self.assertLessEqual(len(data), 4096)
        heir = TravelingEpochBitIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        self.assertEqual(heir.store.alphabet, 20)

    def test_frozen_heir_keeps_bit_without_counting(self):
        org = TravelingEpochBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.own_kind_counts = [[5, 0], [0, 5]]
        heir = TravelingEpochBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02, learn=False)
        self.assertEqual(heir.kind_shares(), (1.0, -1.0))
        heir.live_one_step((1, 1, 0), 1, True, False, 1)
        self.assertEqual(heir.own_kind_counts, [[5, 0], [0, 5]])
        self.assertEqual(heir.epoch_resets, [0, 0])

    def test_fitness_variant_no_kind_inert(self):
        org = TravelingEpochBitFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.kind_shares(), (0.0, 0.0))
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        self.assertEqual(org.own_kind_counts, [[0, 0], [0, 0]])
        self.assertEqual(org.kind_bit_applied, 0)
        data = org.to_bytes()
        # sin clase el sufijo viaja a cero
        self.assertEqual(list(data[-4:]), [0, 0, 0, 0])
        heir = TravelingEpochBitFitnessStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertEqual(heir.own_kind_counts, [[0, 0], [0, 0]])
        live(heir, IdentityWorld(seed=86000), 200, revive=True)
        self.assertGreater(heir.meals + heir.pains, 0)

    def test_heir_lives_in_berries(self):
        data = trained(2).to_bytes()
        heir = TravelingEpochBitIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        live(heir, IdentityWorld(seed=86002), 1000)
        self.assertGreater(heir.meals + heir.pains, 0)
        self.assertGreater(heir.kind_bit_applied, 0)


if __name__ == "__main__":
    unittest.main()

"""Ronda 131: el conteo propio se reinicia al contradecirse."""

import unittest

from engine.nano_epoch_kind_bit import (
    EpochKindBitFitnessStoreOrganism,
    EpochKindBitIdentityStoreOrganism)
from engine.nano_identity import IdentityWorld
from engine.nano_kind_bit import KIND_BIT_WEIGHT
from engine.nano_own_kind_bit import OwnKindBitIdentityStoreOrganism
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
    org = EpochKindBitIdentityStoreOrganism(
        seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    return org


class TestEpochKindBit(unittest.TestCase):
    def test_candidate_shape_is_round130(self):
        org = EpochKindBitIdentityStoreOrganism(seed=0, epsilon=0.1)
        self.assertIsInstance(org, OwnKindBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.kind_bit)
        self.assertTrue(org.own_kind_bit)
        self.assertTrue(org.epoch_kind_bit)
        self.assertEqual(org.own_kind_counts, [[0, 0], [0, 0]])
        self.assertEqual(org.epoch_resets, [0, 0])
        self.assertEqual(org.kind_shares(), (0.0, 0.0))

    def test_off_is_round130_byte_for_byte(self):
        a = trained(1, epoch_kind_bit=False)
        b = OwnKindBitIdentityStoreOrganism(seed=1, epsilon=0.1)
        live(b, IdentityWorld(seed=1), 1000, revive=True)
        live(b, World(level=4, seed=1), 1000, revive=True)
        self.assertEqual(a.epoch_resets, [0, 0])
        self.assertEqual(a.own_kind_counts, b.own_kind_counts)
        self.assertEqual(a.kind_shares(), b.kind_shares())
        self.assertEqual(a.to_bytes(), b.to_bytes())

    def test_kind_bit_off_is_round107(self):
        org = trained(1, kind_bit=False)
        self.assertEqual(org.kind_bit_applied, 0)
        self.assertEqual(org.epoch_resets, [0, 0])
        org.store.history = [4]
        self.assertEqual(org.kind_bit_bonus(1), 0.0)

    def test_contradiction_resets_epoch(self):
        org = EpochKindBitIdentityStoreOrganism(seed=0, epsilon=0.1)
        # la clase 1 primero alimenta dos veces: share +1
        org.live_one_step((1, 1, 0), 1, True, False, 1)
        org.live_one_step((-1, 1, 0), -1, True, False, 1)
        self.assertEqual(org.own_kind_counts, [[0, 0], [2, 0]])
        # y de pronto duele: la epoca anterior no manda
        org.live_one_step((1, 1, 0), 1, False, True, 1)
        self.assertEqual(org.own_kind_counts, [[0, 0], [0, 1]])
        self.assertEqual(org.kind_shares(), (0.0, -1.0))
        self.assertEqual(org.epoch_resets, [0, 1])
        # al reves en la clase 0: dolia y de pronto alimenta
        org.live_one_step((1, 0, 0), 1, False, True, 1)
        org.live_one_step((1, 0, 0), 1, True, False, 1)
        self.assertEqual(org.own_kind_counts, [[1, 0], [0, 1]])
        self.assertEqual(org.kind_shares(), (1.0, -1.0))
        self.assertEqual(org.epoch_resets, [1, 1])

    def test_confirmation_and_tie_increment_as_round130(self):
        org = EpochKindBitIdentityStoreOrganism(seed=0, epsilon=0.1)
        org.own_kind_counts = [[2, 1], [1, 1]]
        # confirma el signo positivo: se suma
        org.live_one_step((1, 0, 0), 1, True, False, 1)
        self.assertEqual(org.own_kind_counts[0], [3, 1])
        # share 0 en la clase 1: se suma, no reinicia
        org.live_one_step((1, 1, 0), 1, False, True, 1)
        self.assertEqual(org.own_kind_counts[1], [1, 2])
        self.assertEqual(org.epoch_resets, [0, 0])

    def test_only_own_decisive_toward_resets(self):
        org = EpochKindBitIdentityStoreOrganism(seed=0, epsilon=0.1)
        org.own_kind_counts = [[0, 0], [2, 0]]
        # no decisivo, alejarse, direccion 0 y con peligro
        # ni anotan ni reinician
        org.live_one_step((1, 1, 0), 1, False, False, 1)
        org.live_one_step((1, 1, 0), -1, False, True, -1)
        org.live_one_step((0, 1, 0), 0, False, True, 0)
        org.live_one_step((1, 1, 1), 1, False, True, 1)
        self.assertEqual(org.own_kind_counts, [[0, 0], [2, 0]])
        self.assertEqual(org.epoch_resets, [0, 0])

    def test_share_reads_poison_kind_from_own_life(self):
        # clase 1 envenena por defecto: cuota propia negativa
        org = EpochKindBitIdentityStoreOrganism(seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        share0, share1 = org.kind_shares()
        self.assertGreater(share0, 0.0)
        self.assertLess(share1, 0.0)

    def test_share_flips_when_poison_flips(self):
        org = EpochKindBitIdentityStoreOrganism(seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0, poison_kind=0),
             1000, revive=True)
        share0, share1 = org.kind_shares()
        self.assertLess(share0, 0.0)
        self.assertGreater(share1, 0.0)

    def test_bonus_toward_good_away_from_poison(self):
        org = EpochKindBitIdentityStoreOrganism(seed=0, epsilon=0.1)
        org.own_kind_counts = [[3, 1], [1, 3]]
        share0, share1 = org.kind_shares()
        self.assertEqual((share0, share1), (0.5, -0.5))
        # sentido 4: direccion +1, clase 0 (buena)
        org.store.history = [4]
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), KIND_BIT_WEIGHT * share0)
        self.assertAlmostEqual(
            org.kind_bit_bonus(-1), -KIND_BIT_WEIGHT * share0)
        self.assertEqual(org.kind_bit_bonus(0), 0.0)
        # sentido 1: direccion -1, clase 1 (venenosa)
        org.store.history = [1]
        self.assertAlmostEqual(
            org.kind_bit_bonus(-1), KIND_BIT_WEIGHT * share1)
        self.assertLess(org.kind_bit_bonus(-1), 0.0)
        self.assertGreater(org.kind_bit_bonus(1), 0.0)

    def test_heir_is_born_with_bit_at_zero(self):
        data = trained(0).to_bytes()
        heir = EpochKindBitIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        # el almacen heredado no reconstruye el bit
        self.assertEqual(heir.own_kind_counts, [[0, 0], [0, 0]])
        self.assertEqual(heir.epoch_resets, [0, 0])
        self.assertEqual(heir.kind_shares(), (0.0, 0.0))
        heir.store.history = [4]
        self.assertEqual(heir.kind_bit_bonus(1), 0.0)
        # y lo aprende de su propia vida en bayas
        live(heir, IdentityWorld(seed=86000), 1000, revive=True)
        share0, share1 = heir.kind_shares()
        self.assertGreater(share0, share1)
        self.assertGreater(heir.kind_bit_applied, 0)

    def test_frozen_does_not_count_or_reset(self):
        org = EpochKindBitIdentityStoreOrganism(
            seed=0, epsilon=0.1, learn=False)
        org.own_kind_counts = [[0, 0], [2, 0]]
        org.live_one_step((1, 1, 0), 1, False, True, 1)
        self.assertEqual(org.own_kind_counts, [[0, 0], [2, 0]])
        self.assertEqual(org.epoch_resets, [0, 0])

    def test_bytes_round_trip_no_new_bytes(self):
        data = trained(2).to_bytes()
        self.assertLessEqual(len(data), 4096)
        heir = EpochKindBitIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        self.assertEqual(heir.store.alphabet, 20)
        # el bit propio no viaja: re-guardar no lo anade
        live(heir, IdentityWorld(seed=86002), 200, revive=True)
        self.assertGreater(
            sum(sum(c) for c in heir.own_kind_counts), 0)

    def test_fitness_variant_no_kind_inert(self):
        org = EpochKindBitFitnessStoreOrganism(seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.kind_shares(), (0.0, 0.0))
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        self.assertEqual(org.own_kind_counts, [[0, 0], [0, 0]])
        self.assertEqual(org.epoch_resets, [0, 0])
        self.assertEqual(org.kind_bit_applied, 0)
        heir = EpochKindBitFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        live(heir, IdentityWorld(seed=86000), 200, revive=True)
        self.assertGreater(heir.meals + heir.pains, 0)

    def test_heir_lives_in_berries(self):
        data = trained(2).to_bytes()
        heir = EpochKindBitIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        live(heir, IdentityWorld(seed=86002), 1000)
        self.assertGreater(heir.meals + heir.pains, 0)
        self.assertGreater(heir.kind_bit_applied, 0)


if __name__ == "__main__":
    unittest.main()

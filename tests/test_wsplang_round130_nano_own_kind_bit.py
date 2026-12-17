"""Ronda 130: el bit contado solo con desenlaces propios."""

import unittest

from engine.nano_identity import IdentityWorld
from engine.nano_kind_bit import (
    KIND_BIT_WEIGHT, KindBitIdentityStoreOrganism)
from engine.nano_own_kind_bit import (
    OwnKindBitFitnessStoreOrganism,
    OwnKindBitIdentityStoreOrganism)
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
    org = OwnKindBitIdentityStoreOrganism(
        seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    return org


class TestOwnKindBit(unittest.TestCase):
    def test_candidate_shape_is_round129(self):
        org = OwnKindBitIdentityStoreOrganism(seed=0, epsilon=0.1)
        self.assertIsInstance(org, KindBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.kind_bit)
        self.assertTrue(org.own_kind_bit)
        self.assertEqual(org.own_kind_counts, [[0, 0], [0, 0]])
        self.assertEqual(org.kind_shares(), (0.0, 0.0))

    def test_off_is_round129_byte_for_byte(self):
        a = trained(1, own_kind_bit=False)
        b = KindBitIdentityStoreOrganism(seed=1, epsilon=0.1)
        live(b, IdentityWorld(seed=1), 1000, revive=True)
        live(b, World(level=4, seed=1), 1000, revive=True)
        self.assertEqual(a.own_kind_counts, [[0, 0], [0, 0]])
        self.assertEqual(a.kind_shares(), b.kind_shares())
        self.assertEqual(a.to_bytes(), b.to_bytes())

    def test_kind_bit_off_is_round107(self):
        org = trained(1, kind_bit=False)
        self.assertEqual(org.kind_bit_applied, 0)
        org.store.history = [4]
        self.assertEqual(org.kind_bit_bonus(1), 0.0)

    def test_counts_only_own_decisive_toward(self):
        org = OwnKindBitIdentityStoreOrganism(seed=0, epsilon=0.1)
        # hacia la clase 0 y come; hacia la clase 1 y duele
        org.live_one_step((1, 0, 0), 1, True, False, 1)
        org.live_one_step((-1, 1, 0), -1, False, True, 1)
        # no decisivo, alejarse, direccion 0 y con peligro
        # no anotan
        org.live_one_step((1, 0, 0), 1, False, False, 1)
        org.live_one_step((1, 1, 0), -1, False, True, -1)
        org.live_one_step((0, 1, 0), 0, False, True, 0)
        org.live_one_step((1, 1, 1), 1, False, True, 1)
        self.assertEqual(org.own_kind_counts, [[1, 0], [0, 1]])
        self.assertEqual(org.kind_shares(), (1.0, -1.0))

    def test_share_reads_poison_kind_from_own_life(self):
        # clase 1 envenena por defecto: cuota propia negativa
        org = OwnKindBitIdentityStoreOrganism(seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        share0, share1 = org.kind_shares()
        self.assertGreater(share0, 0.0)
        self.assertLess(share1, 0.0)
        self.assertGreater(
            sum(sum(c) for c in org.own_kind_counts), 0)

    def test_share_flips_when_poison_flips(self):
        org = OwnKindBitIdentityStoreOrganism(seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0, poison_kind=0),
             1000, revive=True)
        share0, share1 = org.kind_shares()
        self.assertLess(share0, 0.0)
        self.assertGreater(share1, 0.0)

    def test_bonus_toward_good_away_from_poison(self):
        org = OwnKindBitIdentityStoreOrganism(seed=0, epsilon=0.1)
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
        heir = OwnKindBitIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        # el almacen heredado no reconstruye el bit
        self.assertEqual(heir.own_kind_counts, [[0, 0], [0, 0]])
        self.assertEqual(heir.kind_shares(), (0.0, 0.0))
        heir.store.history = [4]
        self.assertEqual(heir.kind_bit_bonus(1), 0.0)
        # y lo aprende de su propia vida en bayas
        live(heir, IdentityWorld(seed=86000), 1000, revive=True)
        share0, share1 = heir.kind_shares()
        self.assertGreater(share0, share1)
        self.assertGreater(heir.kind_bit_applied, 0)

    def test_heir_off_reads_store_rows(self):
        data = trained(0).to_bytes()
        heir = OwnKindBitIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, own_kind_bit=False)
        base = KindBitIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertEqual(heir.kind_shares(), base.kind_shares())

    def test_frozen_does_not_count(self):
        org = OwnKindBitIdentityStoreOrganism(
            seed=0, epsilon=0.1, learn=False)
        org.live_one_step((1, 0, 0), 1, True, False, 1)
        self.assertEqual(org.own_kind_counts, [[0, 0], [0, 0]])

    def test_bytes_round_trip_no_new_bytes(self):
        data = trained(2).to_bytes()
        self.assertLessEqual(len(data), 4096)
        heir = OwnKindBitIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        self.assertEqual(heir.store.alphabet, 20)
        # el bit propio no viaja: re-guardar no lo anade
        live(heir, IdentityWorld(seed=86002), 200, revive=True)
        self.assertGreater(
            sum(sum(c) for c in heir.own_kind_counts), 0)

    def test_fitness_variant_no_kind_inert(self):
        org = OwnKindBitFitnessStoreOrganism(seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.kind_shares(), (0.0, 0.0))
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        self.assertEqual(org.own_kind_counts, [[0, 0], [0, 0]])
        self.assertEqual(org.kind_bit_applied, 0)
        heir = OwnKindBitFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        live(heir, IdentityWorld(seed=86000), 200, revive=True)
        self.assertGreater(heir.meals + heir.pains, 0)

    def test_heir_lives_in_berries(self):
        data = trained(2).to_bytes()
        heir = OwnKindBitIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        live(heir, IdentityWorld(seed=86002), 1000)
        self.assertGreater(heir.meals + heir.pains, 0)
        self.assertGreater(heir.kind_bit_applied, 0)


if __name__ == "__main__":
    unittest.main()

"""Ronda 129: el bit de la clase, escrito como regla."""

import unittest

from engine.nano_identity import IdentityWorld
from engine.nano_kind_bit import (
    KIND_BIT_WEIGHT, KindBitFitnessStoreOrganism,
    KindBitIdentityStoreOrganism)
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
    org = KindBitIdentityStoreOrganism(
        seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    return org


class TestKindBit(unittest.TestCase):
    def test_candidate_shape_is_round107(self):
        org = KindBitIdentityStoreOrganism(seed=0, epsilon=0.1)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.kind_bit)
        self.assertEqual(org.kind_bit_applied, 0)

    def test_off_is_round107_byte_for_byte(self):
        a = trained(1, kind_bit=False)
        b = RelationIdentityStoreOrganism(seed=1, epsilon=0.1)
        live(b, IdentityWorld(seed=1), 1000, revive=True)
        live(b, World(level=4, seed=1), 1000, revive=True)
        self.assertEqual(a.kind_bit_applied, 0)
        self.assertEqual(a.to_bytes(), b.to_bytes())

    def test_share_reads_poison_kind(self):
        # clase 1 envenena por defecto: su cuota es negativa
        # y la de la clase 0, positiva, leidas del almacen
        org = trained(0)
        share0, share1 = org.kind_shares()
        self.assertGreater(share0, 0.0)
        self.assertLess(share1, 0.0)
        self.assertLessEqual(abs(share0), 1.0)
        self.assertLessEqual(abs(share1), 1.0)

    def test_share_flips_when_poison_flips(self):
        org = KindBitIdentityStoreOrganism(seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0, poison_kind=0),
             1000, revive=True)
        share0, share1 = org.kind_shares()
        self.assertLess(share0, 0.0)
        self.assertGreater(share1, 0.0)

    def test_bonus_toward_good_away_from_poison(self):
        org = trained(0)
        share0, share1 = org.kind_shares()
        # sentido 4: direccion +1, clase 0 (buena)
        org.store.history = [4]
        org.steps += 1
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), KIND_BIT_WEIGHT * share0)
        self.assertAlmostEqual(
            org.kind_bit_bonus(-1), -KIND_BIT_WEIGHT * share0)
        self.assertEqual(org.kind_bit_bonus(0), 0.0)
        # sentido 1: direccion -1, clase 1 (venenosa)
        org.store.history = [1]
        org.steps += 1
        self.assertAlmostEqual(
            org.kind_bit_bonus(-1), KIND_BIT_WEIGHT * share1)
        self.assertLess(org.kind_bit_bonus(-1), 0.0)
        self.assertGreater(org.kind_bit_bonus(1), 0.0)

    def test_no_bonus_at_zero_direction_or_danger(self):
        org = trained(0)
        org.store.history = [2]  # direccion 0, clase 0
        org.steps += 1
        self.assertEqual(org.kind_bit_bonus(1), 0.0)
        self.assertEqual(org.kind_bit_bonus(-1), 0.0)
        org.store.history = [8]  # con peligro: clase no cruza
        org.steps += 1
        self.assertEqual(org.kind_bit_bonus(1), 0.0)
        self.assertEqual(org.kind_bit_bonus(-1), 0.0)

    def test_heir_rebuilds_bit_from_bytes(self):
        data = trained(0).to_bytes()
        heir = KindBitIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertTrue(heir.kind_bit)
        share0, share1 = heir.kind_shares()
        self.assertGreater(share0, share1)
        live(heir, IdentityWorld(seed=86000), 200, revive=True)
        self.assertGreater(heir.kind_bit_applied, 0)

    def test_heir_off(self):
        data = trained(0).to_bytes()
        heir = KindBitIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, kind_bit=False)
        self.assertFalse(heir.kind_bit)
        heir.store.history = [4]
        self.assertEqual(heir.kind_bit_bonus(1), 0.0)
        live(heir, IdentityWorld(seed=86000), 200, revive=True)
        self.assertEqual(heir.kind_bit_applied, 0)

    def test_bytes_round_trip(self):
        data = trained(2).to_bytes()
        self.assertLessEqual(len(data), 4096)
        heir = KindBitIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        self.assertEqual(heir.store.alphabet, 20)

    def test_fitness_variant_no_kind_inert(self):
        org = KindBitFitnessStoreOrganism(seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.kind_shares(), (0.0, 0.0))
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        self.assertEqual(org.kind_bit_applied, 0)
        heir = KindBitFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        live(heir, IdentityWorld(seed=86000), 200, revive=True)
        self.assertGreater(heir.meals + heir.pains, 0)

    def test_heir_lives_in_berries(self):
        data = trained(2).to_bytes()
        heir = KindBitIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        live(heir, IdentityWorld(seed=86002), 1000)
        self.assertGreater(heir.meals + heir.pains, 0)
        self.assertGreater(heir.kind_bit_applied, 0)


if __name__ == "__main__":
    unittest.main()

"""Ronda 139: la celda confirmada por vida propia manda entera."""

import unittest

from engine.nano_confirmed_side_bit import (
    ConfirmedSideBitFitnessStoreOrganism,
    ConfirmedSideBitIdentityStoreOrganism)
from engine.nano_identity import IdentityWorld
from engine.nano_kind_bit import KIND_BIT_WEIGHT
from engine.nano_relation import RelationMixtureBudgetedNanoStore
from engine.nano_relation_organism import (
    RelationIdentityStoreOrganism)
from engine.nano_side_kind_bit import (
    SideKindBitIdentityStoreOrganism, SideKindWorld)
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
    org = ConfirmedSideBitIdentityStoreOrganism(
        seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


class TestConfirmedSideBit(unittest.TestCase):
    def test_candidate_shape_is_round138(self):
        org = ConfirmedSideBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, SideKindBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.kind_bit)
        self.assertTrue(org.side_kind_bit)
        self.assertTrue(org.confirmed_side_bit)
        self.assertEqual(org.side_cell_confirmed,
                         [[False, False], [False, False]])
        self.assertEqual(org.own_side_counts,
                         [[[0, 0], [0, 0]], [[0, 0], [0, 0]]])

    def test_off_is_round138_byte_for_byte(self):
        a = trained(1, confirmed_side_bit=False)
        b = SideKindBitIdentityStoreOrganism(
            seed=1, epsilon=0.1)
        live(b, IdentityWorld(seed=1), 1000, revive=True)
        live(b, World(level=4, seed=1), 1000, revive=True)
        live(b, World(level=5, seed=1), 1000, revive=True)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.own_kind_counts, b.own_kind_counts)
        self.assertEqual(a.own_near_counts, b.own_near_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.side_cell_confirmed,
                         [[False, False], [False, False]])

    def test_no_new_bytes_and_heir_unconfirmed(self):
        org = trained(2)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = ConfirmedSideBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=2, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertEqual(
            heir.own_side_counts,
            [[[min(255, c) for c in pair] for pair in side]
             for side in org.own_side_counts])
        # la confirmacion no viaja: nace sin confirmar
        self.assertEqual(heir.side_cell_confirmed,
                         [[False, False], [False, False]])

    def test_unconfirmed_rebated_confirmed_whole(self):
        org = ConfirmedSideBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.own_side_counts = [[[0, 10], [10, 0]],
                               [[10, 0], [0, 10]]]
        org.hunger = 0.5
        org.store.history = [4]  # direccion +1, clase 0
        # sin confirmar: rebaja por hambre como la 138
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), KIND_BIT_WEIGHT * 0.5)
        self.assertAlmostEqual(
            org.kind_bit_bonus(-1), -KIND_BIT_WEIGHT * 0.5)
        # confirmada: manda entera aunque haya hambre
        org.side_cell_confirmed[1][0] = True
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), KIND_BIT_WEIGHT)
        org.hunger = 1.0
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), KIND_BIT_WEIGHT)
        # la celda vecina sigue sin confirmar y rebajada
        org.store.history = [5]  # direccion +1, clase 1
        self.assertAlmostEqual(org.kind_bit_bonus(1), 0.0)

    def test_fresh_pays_no_rebate(self):
        org = ConfirmedSideBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.hunger = 0.9
        # celdas a cero: share 0, no hay bonus que rebajar
        org.store.history = [4]
        self.assertAlmostEqual(org.kind_bit_bonus(1), 0.0)
        # primer desenlace propio confirma y manda entero
        org.live_one_step((1, 0, 0), 1, True, False, 1)
        self.assertTrue(org.side_cell_confirmed[1][0])
        org.store.history = [4]
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), KIND_BIT_WEIGHT)

    def test_confirmation_is_per_cell_decisive_toward(self):
        org = ConfirmedSideBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        # alejarse no confirma; sin desenlace tampoco
        org.live_one_step((1, 0, 0), -1, True, False, -1)
        org.live_one_step((1, 0, 0), 1, False, False, 1)
        self.assertEqual(org.side_cell_confirmed,
                         [[False, False], [False, False]])
        # doler hacia lo sentido confirma solo esa celda
        org.live_one_step((-1, 1, 0), -1, False, True, 1)
        self.assertEqual(org.side_cell_confirmed,
                         [[False, True], [False, False]])

    def test_contradiction_resets_and_confirms(self):
        org = ConfirmedSideBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.own_side_counts = [[[0, 10], [10, 0]],
                               [[10, 0], [0, 10]]]
        # comer donde lo heredado decia veneno: reinicia
        # la epoca de la celda y la confirma
        org.live_one_step((-1, 0, 0), -1, True, False, 1)
        self.assertEqual(org.own_side_counts[0][0], [1, 0])
        self.assertEqual(org.side_epoch_resets,
                         [[1, 0], [0, 0]])
        self.assertTrue(org.side_cell_confirmed[0][0])
        self.assertFalse(org.side_cell_confirmed[0][1])

    def test_danger_latch_stops_confirmation(self):
        org = ConfirmedSideBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.act((1, 0, 1))  # peligro sentido
        self.assertTrue(org.danger_sensed)
        org.live_one_step((1, 0, 0), 1, True, False, 1)
        self.assertEqual(org.side_cell_confirmed,
                         [[False, False], [False, False]])
        self.assertEqual(org.own_side_counts,
                         [[[0, 0], [0, 0]], [[0, 0], [0, 0]]])

    def test_frozen_does_not_confirm(self):
        org = ConfirmedSideBitIdentityStoreOrganism(
            seed=0, epsilon=0.1, learn=False)
        org.live_one_step((1, 0, 0), 1, True, False, 1)
        self.assertEqual(org.side_cell_confirmed,
                         [[False, False], [False, False]])

    def test_training_confirms_cells(self):
        org = ConfirmedSideBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        self.assertGreater(org.side_bit_applied, 0)
        shares = org.side_kind_shares()
        for side in (0, 1):
            self.assertGreater(shares[side][0], 0.0)
            self.assertLess(shares[side][1], 0.0)
            self.assertTrue(org.side_cell_confirmed[side][0])

    def test_fresh_learns_composition(self):
        org = ConfirmedSideBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        live(org, SideKindWorld(seed=86000), 1000)
        self.assertTrue(org.alive)
        self.assertGreater(org.meals, 60)
        shares = org.side_kind_shares()
        self.assertLess(shares[0][0], 0.0)
        self.assertGreater(shares[0][1], 0.0)
        self.assertGreater(shares[1][0], 0.0)
        self.assertLess(shares[1][1], 0.0)

    def test_without_kind_inert(self):
        org = ConfirmedSideBitFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.side_kind_shares(),
                         ((0.0, 0.0), (0.0, 0.0)))
        live(org, SideKindWorld(seed=0), 200, revive=True)
        self.assertEqual(org.own_side_counts,
                         [[[0, 0], [0, 0]], [[0, 0], [0, 0]]])
        self.assertEqual(org.side_cell_confirmed,
                         [[False, False], [False, False]])
        self.assertEqual(org.side_bit_applied, 0)


if __name__ == "__main__":
    unittest.main()

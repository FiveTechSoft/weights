"""Ronda 140: duda por ayuno sostenido."""

import unittest

from engine.nano_confirmed_side_bit import (
    ConfirmedSideBitIdentityStoreOrganism)
from engine.nano_fasting_doubt_bit import (
    FASTING_DOUBT_STEPS, FastingDoubtBitFitnessStoreOrganism,
    FastingDoubtBitIdentityStoreOrganism)
from engine.nano_identity import IdentityWorld
from engine.nano_kind_bit import KIND_BIT_WEIGHT
from engine.nano_relation import RelationMixtureBudgetedNanoStore
from engine.nano_relation_organism import (
    RelationIdentityStoreOrganism)
from engine.nano_side_kind_bit import SideKindWorld
from engine.seed_organism import World


def live(org, world, steps, revive=False):
    for _ in range(steps):
        world.step(org)
        if not org.alive:
            if not revive:
                break
            org.alive = True
            org.hunger = 0.3


def trained(seed=0, cls=FastingDoubtBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


class TestFastingDoubtBit(unittest.TestCase):
    def test_candidate_shape_is_round139(self):
        org = FastingDoubtBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, ConfirmedSideBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.kind_bit)
        self.assertTrue(org.side_kind_bit)
        self.assertTrue(org.confirmed_side_bit)
        self.assertTrue(org.fasting_doubt_bit)
        self.assertEqual(FASTING_DOUBT_STEPS, 50)
        self.assertEqual(org.fasting_steps, 0)
        self.assertEqual(org.side_cell_confirmed,
                         [[False, False], [False, False]])

    def test_off_is_round139_byte_for_byte(self):
        a = trained(1, fasting_doubt_bit=False)
        b = trained(1, cls=ConfirmedSideBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.own_kind_counts, b.own_kind_counts)
        self.assertEqual(a.own_near_counts, b.own_near_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.fasting_steps, 0)
        self.assertEqual(a.fasting_silenced, 0)

    def test_no_new_bytes_and_heir_born_without_fast(self):
        org = trained(2)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = FastingDoubtBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=2, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertEqual(heir.fasting_steps, 0)
        self.assertEqual(heir.side_cell_confirmed,
                         [[False, False], [False, False]])

    def test_unconfirmed_silenced_after_sustained_fast(self):
        org = FastingDoubtBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.own_side_counts = [[[0, 10], [10, 0]],
                               [[10, 0], [0, 10]]]
        org.hunger = 0.5
        org.store.history = [4]  # direccion +1, clase 0
        # antes del ayuno sostenido: la 139, rebajada
        org.fasting_steps = FASTING_DOUBT_STEPS - 1
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), KIND_BIT_WEIGHT * 0.5)
        # ayuno sostenido: la heredada sin confirmar calla
        org.fasting_steps = FASTING_DOUBT_STEPS
        self.assertAlmostEqual(org.kind_bit_bonus(1), 0.0)
        self.assertAlmostEqual(org.kind_bit_bonus(-1), 0.0)
        self.assertGreater(org.fasting_silenced, 0)

    def test_confirmed_never_silenced_by_fast(self):
        org = FastingDoubtBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.own_side_counts = [[[0, 10], [10, 0]],
                               [[10, 0], [0, 10]]]
        org.side_cell_confirmed[1][0] = True
        org.fasting_steps = 10 * FASTING_DOUBT_STEPS
        org.hunger = 0.9
        org.store.history = [4]
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), KIND_BIT_WEIGHT)

    def test_eating_resets_fast_hurting_does_not(self):
        org = FastingDoubtBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        for _ in range(FASTING_DOUBT_STEPS):
            org.live_one_step((1, 0, 0), 0, False, False, 0)
        self.assertEqual(org.fasting_steps, FASTING_DOUBT_STEPS)
        self.assertEqual(org.fasting_max, FASTING_DOUBT_STEPS)
        # doler no reinicia el ayuno
        org.live_one_step((-1, 1, 0), -1, False, True, 1)
        self.assertEqual(
            org.fasting_steps, FASTING_DOUBT_STEPS + 1)
        # comer si: la rebaja vuelve a las sin confirmar
        org.live_one_step((1, 0, 0), 1, True, False, 1)
        self.assertEqual(org.fasting_steps, 0)

    def test_trying_confirms_and_restores_whole_bonus(self):
        org = FastingDoubtBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.own_side_counts = [[[0, 10], [10, 0]],
                               [[10, 0], [0, 10]]]
        org.fasting_steps = FASTING_DOUBT_STEPS
        org.store.history = [0]  # direccion -1, clase 0
        self.assertAlmostEqual(org.kind_bit_bonus(-1), 0.0)
        # probar y comer donde lo heredado decia veneno:
        # reinicia la epoca, confirma y manda entero
        org.live_one_step((-1, 0, 0), -1, True, False, 1)
        self.assertEqual(org.own_side_counts[0][0], [1, 0])
        self.assertTrue(org.side_cell_confirmed[0][0])
        org.fasting_steps = FASTING_DOUBT_STEPS
        org.store.history = [0]
        self.assertAlmostEqual(
            org.kind_bit_bonus(-1), KIND_BIT_WEIGHT)

    def test_fresh_pays_nothing(self):
        org = FastingDoubtBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.fasting_steps = 10 * FASTING_DOUBT_STEPS
        org.hunger = 0.9
        org.store.history = [4]
        # celdas a cero: share 0, callar no cambia nada
        self.assertAlmostEqual(org.kind_bit_bonus(1), 0.0)
        org.live_one_step((1, 0, 0), 1, True, False, 1)
        org.store.history = [4]
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), KIND_BIT_WEIGHT)

    def test_danger_latch_near_bit_not_silenced(self):
        org = FastingDoubtBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.act((1, 0, 1))  # peligro sentido
        self.assertTrue(org.danger_sensed)
        org.fasting_steps = 10 * FASTING_DOUBT_STEPS
        org.store.history = [4]
        # tras el cerrojo manda el bit de "cerca" de la
        # 134-137: la duda por ayuno no lo calla
        off = FastingDoubtBitIdentityStoreOrganism(
            seed=0, epsilon=0.1, fasting_doubt_bit=False)
        off.act((1, 0, 1))
        off.store.history = [4]
        self.assertAlmostEqual(org.kind_bit_bonus(1),
                               off.kind_bit_bonus(1))

    def test_frozen_does_not_fast(self):
        org = FastingDoubtBitIdentityStoreOrganism(
            seed=0, epsilon=0.1, learn=False)
        for _ in range(FASTING_DOUBT_STEPS + 1):
            org.live_one_step((1, 0, 0), 0, False, False, 0)
        self.assertEqual(org.fasting_steps, 0)
        self.assertEqual(org.fasting_max, 0)

    def test_fresh_learns_composition(self):
        org = FastingDoubtBitIdentityStoreOrganism(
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
        org = FastingDoubtBitFitnessStoreOrganism(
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
        self.assertEqual(org.fasting_silenced, 0)


if __name__ == "__main__":
    unittest.main()

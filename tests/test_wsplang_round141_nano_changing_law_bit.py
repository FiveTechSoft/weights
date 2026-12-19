"""Ronda 141: la ley cambia en vida."""

import unittest

from engine.nano_changing_law_bit import (
    ChangingLawBitFitnessStoreOrganism,
    ChangingLawBitIdentityStoreOrganism,
    ChangingSideKindWorld)
from engine.nano_fasting_doubt_bit import (
    FASTING_DOUBT_STEPS, FastingDoubtBitIdentityStoreOrganism)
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


def trained(seed=0, cls=ChangingLawBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


class TestChangingLawBit(unittest.TestCase):
    def test_candidate_shape_is_round140(self):
        org = ChangingLawBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, FastingDoubtBitIdentityStoreOrganism)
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
        self.assertTrue(org.fasting_doubt_confirmed)
        self.assertEqual(org.fasting_steps, 0)
        self.assertEqual(org.fasting_confirmed_silenced, 0)

    def test_off_is_round140_byte_for_byte(self):
        a = trained(1, fasting_doubt_confirmed=False)
        b = trained(1, cls=FastingDoubtBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.own_kind_counts, b.own_kind_counts)
        self.assertEqual(a.own_near_counts, b.own_near_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.fasting_confirmed_silenced, 0)

    def test_no_new_bytes_and_heir_born_without_fast(self):
        org = trained(2)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = ChangingLawBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=2, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertEqual(heir.fasting_steps, 0)
        self.assertEqual(heir.fasting_confirmed_silenced, 0)
        self.assertEqual(heir.side_cell_confirmed,
                         [[False, False], [False, False]])

    def test_confirmed_silenced_after_sustained_fast(self):
        org = ChangingLawBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.own_side_counts = [[[0, 10], [10, 0]],
                               [[10, 0], [0, 10]]]
        org.side_cell_confirmed[1][0] = True
        org.hunger = 0.9
        org.store.history = [4]  # direccion +1, clase 0
        # antes del ayuno sostenido: la 140, entera
        org.fasting_steps = FASTING_DOUBT_STEPS - 1
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), KIND_BIT_WEIGHT)
        # ayuno sostenido: lo vivido puede haber caducado
        org.fasting_steps = FASTING_DOUBT_STEPS
        self.assertAlmostEqual(org.kind_bit_bonus(1), 0.0)
        self.assertAlmostEqual(org.kind_bit_bonus(-1), 0.0)
        self.assertGreater(org.fasting_confirmed_silenced, 0)

    def test_unconfirmed_still_silenced_as_round140(self):
        org = ChangingLawBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.own_side_counts = [[[0, 10], [10, 0]],
                               [[10, 0], [0, 10]]]
        org.hunger = 0.5
        org.store.history = [4]
        org.fasting_steps = FASTING_DOUBT_STEPS - 1
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), KIND_BIT_WEIGHT * 0.5)
        org.fasting_steps = FASTING_DOUBT_STEPS
        self.assertAlmostEqual(org.kind_bit_bonus(1), 0.0)
        self.assertGreater(org.fasting_silenced, 0)
        self.assertEqual(org.fasting_confirmed_silenced, 0)

    def test_eating_restores_confirmed_bonus(self):
        org = ChangingLawBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.own_side_counts = [[[0, 10], [10, 0]],
                               [[10, 0], [0, 10]]]
        org.side_cell_confirmed[1][0] = True
        org.fasting_steps = FASTING_DOUBT_STEPS
        org.store.history = [4]
        self.assertAlmostEqual(org.kind_bit_bonus(1), 0.0)
        # comer reinicia el ayuno: lo confirmado manda
        org.live_one_step((1, 0, 0), 1, True, False, 1)
        self.assertEqual(org.fasting_steps, 0)
        org.store.history = [4]
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), KIND_BIT_WEIGHT)

    def test_world_law_flips_mid_life_unannounced(self):
        world = ChangingSideKindWorld(seed=0, flip_step=10)
        org = ChangingLawBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        self.assertFalse(world.flip)
        live(org, world, 9, revive=True)
        self.assertFalse(world.flip)
        live(org, world, 1, revive=True)
        self.assertTrue(world.flip)
        # lo sentido no anuncia el cambio: peligro sigue 0
        self.assertEqual(world.sense()[2], 0)
        live(org, world, 100, revive=True)
        self.assertTrue(world.flip)

    def test_world_without_flip_is_side_kind_world(self):
        a = ChangingSideKindWorld(seed=3, flip_step=10 ** 9)
        b = SideKindWorld(seed=3)
        org_a = ChangingLawBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        org_b = ChangingLawBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        live(org_a, a, 300, revive=True)
        live(org_b, b, 300, revive=True)
        self.assertEqual(org_a.meals, org_b.meals)
        self.assertEqual(org_a.pains, org_b.pains)
        self.assertEqual(org_a.own_side_counts,
                         org_b.own_side_counts)

    def test_fresh_relearns_after_law_change(self):
        org = ChangingLawBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        live(org, ChangingSideKindWorld(seed=86000), 1000)
        self.assertTrue(org.alive)
        self.assertGreater(org.meals, 60)
        # al cerrar manda la ley invertida: [[+,-],[-,+]]
        shares = org.side_kind_shares()
        self.assertGreater(shares[0][0], 0.0)
        self.assertLess(shares[0][1], 0.0)
        self.assertLess(shares[1][0], 0.0)
        self.assertGreater(shares[1][1], 0.0)

    def test_danger_latch_near_bit_not_silenced(self):
        org = ChangingLawBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.act((1, 0, 1))  # peligro sentido
        self.assertTrue(org.danger_sensed)
        org.fasting_steps = 10 * FASTING_DOUBT_STEPS
        org.store.history = [4]
        off = ChangingLawBitIdentityStoreOrganism(
            seed=0, epsilon=0.1,
            fasting_doubt_confirmed=False)
        off.act((1, 0, 1))
        off.store.history = [4]
        self.assertAlmostEqual(org.kind_bit_bonus(1),
                               off.kind_bit_bonus(1))

    def test_frozen_does_not_fast(self):
        org = ChangingLawBitIdentityStoreOrganism(
            seed=0, epsilon=0.1, learn=False)
        for _ in range(FASTING_DOUBT_STEPS + 1):
            org.live_one_step((1, 0, 0), 0, False, False, 0)
        self.assertEqual(org.fasting_steps, 0)
        self.assertEqual(org.fasting_confirmed_silenced, 0)

    def test_without_kind_inert(self):
        org = ChangingLawBitFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.side_kind_shares(),
                         ((0.0, 0.0), (0.0, 0.0)))
        live(org, ChangingSideKindWorld(seed=0), 200,
             revive=True)
        self.assertEqual(org.own_side_counts,
                         [[[0, 0], [0, 0]], [[0, 0], [0, 0]]])
        self.assertEqual(org.side_cell_confirmed,
                         [[False, False], [False, False]])
        self.assertEqual(org.side_bit_applied, 0)
        self.assertEqual(org.fasting_confirmed_silenced, 0)


if __name__ == "__main__":
    unittest.main()

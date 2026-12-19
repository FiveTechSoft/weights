"""Ronda 143: la duda invierte lo no probado."""

import unittest

from engine.nano_changing_law_bit import ChangingSideKindWorld
from engine.nano_contradiction_doubt_bit import (
    ContradictionDoubtBitIdentityStoreOrganism)
from engine.nano_inverted_doubt_bit import (
    InvertedDoubtBitFitnessStoreOrganism,
    InvertedDoubtBitIdentityStoreOrganism)
from engine.nano_identity import IdentityWorld
from engine.nano_kind_bit import KIND_BIT_WEIGHT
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


def trained(seed=0,
            cls=InvertedDoubtBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


def confirmed_org(**kwargs):
    org = InvertedDoubtBitIdentityStoreOrganism(
        seed=0, epsilon=0.1, **kwargs)
    org.own_side_counts = [[[0, 10], [10, 0]],
                           [[10, 0], [0, 10]]]
    org.side_cell_confirmed = [[True, True], [True, True]]
    org.hunger = 0.5
    return org


class TestInvertedDoubtBit(unittest.TestCase):
    def test_candidate_shape_is_round142(self):
        org = InvertedDoubtBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, ContradictionDoubtBitIdentityStoreOrganism)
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
        self.assertTrue(org.contradiction_doubt_bit)
        self.assertTrue(org.inverted_doubt_bit)
        self.assertFalse(org.contradiction_doubt)
        self.assertEqual(org.doubt_inverted, 0)
        self.assertEqual(org.contradictions_felt, 0)
        self.assertEqual(org.contradiction_silenced, 0)

    def test_off_is_round142_byte_for_byte(self):
        a = trained(1, inverted_doubt_bit=False)
        b = trained(1, cls=ContradictionDoubtBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.own_kind_counts, b.own_kind_counts)
        self.assertEqual(a.own_near_counts, b.own_near_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.contradictions_felt, 0)

    def test_no_new_bytes_and_heir_born_without_doubt(self):
        org = trained(2)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = InvertedDoubtBitIdentityStoreOrganism \
            .from_bytes(org.to_bytes(), seed=2, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertFalse(heir.contradiction_doubt)
        self.assertEqual(heir.contradictions_felt, 0)
        self.assertEqual(heir.side_cell_confirmed,
                         [[False, False], [False, False]])

    def test_contradiction_unconfirms_all_cells(self):
        org = confirmed_org()
        # celda [1][0] cuota positiva y duele: contradiccion
        org.live_one_step((1, 0, 0), 1, False, True, 1)
        self.assertTrue(org.contradiction_doubt)
        self.assertEqual(org.contradictions_felt, 1)
        # la probada se confirma con su desenlace (139);
        # las demas quedan desconfirmadas
        self.assertEqual(org.side_cell_confirmed,
                         [[False, False], [True, False]])
        # su cuota se reinicio por epoca (131)
        self.assertEqual(org.own_side_counts[1][0], [0, 1])

    def test_eating_where_poison_expected_contradicts(self):
        org = confirmed_org()
        # celda [1][1] cuota negativa y alimenta
        org.live_one_step((1, 1, 0), 1, True, False, 1)
        self.assertTrue(org.contradiction_doubt)
        self.assertEqual(org.contradictions_felt, 1)

    def test_consistent_outcome_no_doubt(self):
        org = confirmed_org()
        org.live_one_step((1, 0, 0), 1, True, False, 1)
        org.live_one_step((1, 1, 0), 1, False, True, 1)
        self.assertFalse(org.contradiction_doubt)
        self.assertEqual(org.contradictions_felt, 0)
        self.assertEqual(org.side_cell_confirmed,
                         [[True, True], [True, True]])

    def test_unconfirmed_contradiction_no_doubt(self):
        org = confirmed_org()
        org.side_cell_confirmed = [[False, False],
                                   [False, False]]
        org.live_one_step((1, 0, 0), 1, False, True, 1)
        self.assertFalse(org.contradiction_doubt)
        self.assertEqual(org.contradictions_felt, 0)

    def test_doubt_inverts_unproved_cell(self):
        org = confirmed_org()
        org.live_one_step((1, 0, 0), 1, False, True, 1)
        # celda [0][1] sin probar tras la duda: cuota
        # positiva manda invertida entera hacia lo
        # sentido; direccion -1, clase 1, historia 1
        org.store.history = [1]
        self.assertAlmostEqual(
            org.kind_bit_bonus(-1), -KIND_BIT_WEIGHT)
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), KIND_BIT_WEIGHT)
        self.assertGreater(org.doubt_inverted, 0)
        self.assertEqual(org.contradiction_silenced, 0)
        # la probada tras la duda manda entera con su
        # cuota nueva: direccion +1, clase 0, historia 4
        org.store.history = [4]
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), -KIND_BIT_WEIGHT)

    def test_doubt_closes_when_all_reproved(self):
        org = confirmed_org()
        org.live_one_step((1, 0, 0), 1, False, True, 1)
        self.assertTrue(org.contradiction_doubt)
        org.live_one_step((-1, 0, 0), -1, False, True, 1)
        org.live_one_step((-1, 1, 0), -1, True, False, 1)
        self.assertTrue(org.contradiction_doubt)
        org.live_one_step((1, 1, 0), 1, True, False, 1)
        self.assertFalse(org.contradiction_doubt)
        self.assertEqual(org.side_cell_confirmed,
                         [[True, True], [True, True]])

    def test_fresh_relearns_after_law_change(self):
        org = InvertedDoubtBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        live(org, ChangingSideKindWorld(seed=86000), 1000)
        self.assertTrue(org.alive)
        self.assertGreater(org.meals, 60)
        self.assertGreaterEqual(org.contradictions_felt, 1)
        self.assertGreater(org.doubt_inverted, 0)
        # lo invertido guia sin probarse: alguna celda
        # puede quedar sin confirmar al cerrar y aun asi
        # mandar al reves, que es la ley nueva

    def test_frozen_does_not_doubt(self):
        org = confirmed_org(learn=False)
        org.live_one_step((1, 0, 0), 1, False, True, 1)
        self.assertFalse(org.contradiction_doubt)
        self.assertEqual(org.contradictions_felt, 0)

    def test_without_kind_inert(self):
        org = InvertedDoubtBitFitnessStoreOrganism(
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
        self.assertEqual(org.contradictions_felt, 0)
        self.assertFalse(org.contradiction_doubt)


if __name__ == "__main__":
    unittest.main()

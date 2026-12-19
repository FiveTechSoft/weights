"""Ronda 145: la ley cambia dos veces, lo invertido se escribe."""

import unittest

from engine.nano_changing_law_bit import ChangingSideKindWorld
from engine.nano_fasting_doubt_bit import FASTING_DOUBT_STEPS
from engine.nano_identity import IdentityWorld
from engine.nano_kind_bit import KIND_BIT_WEIGHT
from engine.nano_relation import RelationMixtureBudgetedNanoStore
from engine.nano_relation_organism import (
    RelationIdentityStoreOrganism)
from engine.nano_retired_fasting_silence_bit import (
    RetiredFastingSilenceIdentityStoreOrganism)
from engine.nano_written_inversion_bit import (
    TwiceChangingSideKindWorld,
    WrittenInversionBitFitnessStoreOrganism,
    WrittenInversionBitIdentityStoreOrganism)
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
            cls=WrittenInversionBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


def confirmed_org(**kwargs):
    org = WrittenInversionBitIdentityStoreOrganism(
        seed=0, epsilon=0.1, **kwargs)
    org.own_side_counts = [[[0, 10], [10, 0]],
                           [[10, 0], [0, 10]]]
    org.side_cell_confirmed = [[True, True], [True, True]]
    org.hunger = 0.5
    return org


class TestWrittenInversion(unittest.TestCase):
    def test_candidate_shape_is_round144_plus_writing(self):
        org = WrittenInversionBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, RetiredFastingSilenceIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.written_inversion_bit)
        self.assertTrue(org.retired_fasting_silence)
        self.assertFalse(org.fasting_doubt_confirmed)
        self.assertEqual(org.inversion_writes, 0)

    def test_off_is_round144_byte_for_byte(self):
        a = trained(1, written_inversion_bit=False)
        b = trained(
            1, cls=RetiredFastingSilenceIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.own_kind_counts, b.own_kind_counts)
        self.assertEqual(a.own_near_counts, b.own_near_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.inversion_writes, 0)

    def test_no_new_bytes_and_written_signs_travel(self):
        org = confirmed_org()
        org.live_one_step((1, 0, 0), 1, False, True, 1)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = WrittenInversionBitIdentityStoreOrganism \
            .from_bytes(org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.written_inversion_bit)
        self.assertFalse(heir.contradiction_doubt)
        # los signos escritos viajan en las cuentas
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)
        shares = heir.side_kind_shares()
        self.assertGreater(shares[0][0], 0)
        self.assertLess(shares[0][1], 0)
        self.assertLess(shares[1][0], 0)
        self.assertGreater(shares[1][1], 0)

    def test_contradiction_writes_all_four_cells(self):
        org = confirmed_org()
        org.live_one_step((1, 0, 0), 1, False, True, 1)
        self.assertTrue(org.contradiction_doubt)
        self.assertEqual(org.contradictions_felt, 1)
        self.assertEqual(org.inversion_writes, 1)
        # intercambiadas, y la probada suma su dolor
        self.assertEqual(org.own_side_counts,
                         [[[10, 0], [0, 10]],
                          [[0, 11], [10, 0]]])
        self.assertEqual(org.side_cell_confirmed,
                         [[False, False], [True, False]])

    def test_unproved_rules_whole_with_written_share(self):
        org = confirmed_org()
        org.live_one_step((1, 0, 0), 1, False, True, 1)
        # celda [0][1] sin probar, cuota escrita -1:
        # direccion -1, clase 1, historia 1; manda entera
        # tal cual, sin leerla otra vez al reves (143)
        org.store.history = [1]
        self.assertAlmostEqual(
            org.kind_bit_bonus(-1), -KIND_BIT_WEIGHT)
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), KIND_BIT_WEIGHT)
        self.assertGreater(org.written_guided, 0)
        self.assertEqual(org.doubt_inverted, 0)

    def test_written_still_silences_while_fasting(self):
        org = confirmed_org()
        org.live_one_step((1, 0, 0), 1, False, True, 1)
        org.fasting_steps = FASTING_DOUBT_STEPS
        org.store.history = [1]
        self.assertEqual(org.kind_bit_bonus(-1), 0.0)

    def test_second_contradiction_writes_back(self):
        org = confirmed_org()
        org.live_one_step((1, 0, 0), 1, False, True, 1)
        # la ley vuelve: la celda probada en la epoca
        # intermedia alimenta donde la cuota escrita
        # anuncia dolor
        org.live_one_step((1, 0, 0), 1, True, False, 1)
        self.assertEqual(org.contradictions_felt, 2)
        self.assertEqual(org.inversion_writes, 2)
        shares = org.side_kind_shares()
        self.assertLess(shares[0][0], 0)
        self.assertGreater(shares[0][1], 0)
        self.assertGreater(shares[1][0], 0)
        self.assertLess(shares[1][1], 0)

    def test_twice_world_flips_twice(self):
        world = TwiceChangingSideKindWorld(seed=0)
        self.assertFalse(world.flip)
        org = WrittenInversionBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        live(org, world, 332, revive=True)
        self.assertFalse(world.flip)
        live(org, world, 1, revive=True)
        self.assertTrue(world.flip)
        live(org, world, 332, revive=True)
        self.assertTrue(world.flip)
        live(org, world, 1, revive=True)
        self.assertFalse(world.flip)

    def test_fresh_survives_twice_changing_law(self):
        org = WrittenInversionBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        live(org, TwiceChangingSideKindWorld(seed=86000), 1000)
        self.assertTrue(org.alive)
        self.assertGreater(org.meals, 60)
        self.assertGreaterEqual(org.inversion_writes, 1)

    def test_fresh_relearns_after_one_law_change(self):
        org = WrittenInversionBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        live(org, ChangingSideKindWorld(seed=86000), 1000)
        self.assertTrue(org.alive)
        self.assertGreater(org.meals, 60)
        self.assertGreaterEqual(org.inversion_writes, 1)
        shares = org.side_kind_shares()
        self.assertGreater(shares[0][0], 0)
        self.assertLess(shares[1][0], 0)

    def test_frozen_does_not_write(self):
        org = confirmed_org(learn=False)
        org.live_one_step((1, 0, 0), 1, False, True, 1)
        self.assertFalse(org.contradiction_doubt)
        self.assertEqual(org.inversion_writes, 0)
        self.assertEqual(org.own_side_counts,
                         [[[0, 10], [10, 0]],
                          [[10, 0], [0, 10]]])

    def test_without_kind_inert(self):
        org = WrittenInversionBitFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.side_kind_shares(),
                         ((0.0, 0.0), (0.0, 0.0)))
        live(org, TwiceChangingSideKindWorld(seed=0), 200,
             revive=True)
        self.assertEqual(org.own_side_counts,
                         [[[0, 0], [0, 0]], [[0, 0], [0, 0]]])
        self.assertEqual(org.inversion_writes, 0)
        self.assertEqual(org.contradictions_felt, 0)
        self.assertFalse(org.contradiction_doubt)


if __name__ == "__main__":
    unittest.main()

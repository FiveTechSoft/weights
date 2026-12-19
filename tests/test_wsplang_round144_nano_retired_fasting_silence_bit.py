"""Ronda 144: retirar el silencio por ayuno de lo confirmado."""

import unittest

from engine.nano_changing_law_bit import ChangingSideKindWorld
from engine.nano_fasting_doubt_bit import FASTING_DOUBT_STEPS
from engine.nano_identity import IdentityWorld
from engine.nano_inverted_doubt_bit import (
    InvertedDoubtBitIdentityStoreOrganism)
from engine.nano_kind_bit import KIND_BIT_WEIGHT
from engine.nano_relation import RelationMixtureBudgetedNanoStore
from engine.nano_relation_organism import (
    RelationIdentityStoreOrganism)
from engine.nano_retired_fasting_silence_bit import (
    RetiredFastingSilenceFitnessStoreOrganism,
    RetiredFastingSilenceIdentityStoreOrganism)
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
            cls=RetiredFastingSilenceIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


def confirmed_org(**kwargs):
    org = RetiredFastingSilenceIdentityStoreOrganism(
        seed=0, epsilon=0.1, **kwargs)
    org.own_side_counts = [[[0, 10], [10, 0]],
                           [[10, 0], [0, 10]]]
    org.side_cell_confirmed = [[True, True], [True, True]]
    org.hunger = 0.5
    return org


class TestRetiredFastingSilence(unittest.TestCase):
    def test_candidate_shape_is_round143_without_silence(self):
        org = RetiredFastingSilenceIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, InvertedDoubtBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.retired_fasting_silence)
        self.assertFalse(org.fasting_doubt_confirmed)
        self.assertTrue(org.fasting_doubt_bit)
        self.assertTrue(org.contradiction_doubt_bit)
        self.assertTrue(org.inverted_doubt_bit)

    def test_off_is_round143_byte_for_byte(self):
        a = trained(1, retired_fasting_silence=False)
        b = trained(1, cls=InvertedDoubtBitIdentityStoreOrganism)
        self.assertTrue(a.fasting_doubt_confirmed)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.own_kind_counts, b.own_kind_counts)
        self.assertEqual(a.own_near_counts, b.own_near_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)

    def test_no_new_bytes_and_heir_keeps_piece(self):
        org = trained(2)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = RetiredFastingSilenceIdentityStoreOrganism \
            .from_bytes(org.to_bytes(), seed=2, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.retired_fasting_silence)
        self.assertFalse(heir.fasting_doubt_confirmed)
        self.assertFalse(heir.contradiction_doubt)

    def test_confirmed_rules_whole_while_fasting(self):
        org = confirmed_org()
        org.fasting_steps = FASTING_DOUBT_STEPS
        # celda [1][0] confirmada, cuota positiva:
        # direccion +1, clase 0, historia 4; hambriento
        # manda entera, ya no calla (141 retirado)
        org.store.history = [4]
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), KIND_BIT_WEIGHT)
        self.assertAlmostEqual(
            org.kind_bit_bonus(-1), -KIND_BIT_WEIGHT)
        self.assertEqual(org.fasting_confirmed_silenced, 0)

    def test_off_confirmed_silences_while_fasting(self):
        org = confirmed_org(retired_fasting_silence=False)
        org.fasting_steps = FASTING_DOUBT_STEPS
        org.store.history = [4]
        self.assertEqual(org.kind_bit_bonus(1), 0.0)
        self.assertGreater(org.fasting_confirmed_silenced, 0)

    def test_unconfirmed_still_silences_while_fasting(self):
        org = confirmed_org()
        org.side_cell_confirmed = [[False, False],
                                   [False, False]]
        org.fasting_steps = FASTING_DOUBT_STEPS
        org.store.history = [4]
        # el silencio de la 140 se conserva
        self.assertEqual(org.kind_bit_bonus(1), 0.0)
        self.assertGreater(org.fasting_silenced, 0)

    def test_inverted_still_silences_while_fasting(self):
        org = confirmed_org()
        org.live_one_step((1, 0, 0), 1, False, True, 1)
        self.assertTrue(org.contradiction_doubt)
        org.fasting_steps = FASTING_DOUBT_STEPS
        # celda [0][1] sin probar tras la duda, historia 1:
        # invertida en la 143, callada por ayuno aqui tambien
        org.store.history = [1]
        self.assertEqual(org.kind_bit_bonus(-1), 0.0)

    def test_contradiction_still_unconfirms_all(self):
        org = confirmed_org()
        org.live_one_step((1, 0, 0), 1, False, True, 1)
        self.assertTrue(org.contradiction_doubt)
        self.assertEqual(org.contradictions_felt, 1)
        self.assertEqual(org.side_cell_confirmed,
                         [[False, False], [True, False]])
        self.assertEqual(org.own_side_counts[1][0], [0, 1])

    def test_explicit_override_respected(self):
        org = RetiredFastingSilenceIdentityStoreOrganism(
            seed=0, epsilon=0.1, fasting_doubt_confirmed=True)
        self.assertTrue(org.fasting_doubt_confirmed)
        heir = RetiredFastingSilenceIdentityStoreOrganism \
            .from_bytes(org.to_bytes(), seed=0,
                        fasting_doubt_confirmed=True)
        self.assertTrue(heir.fasting_doubt_confirmed)

    def test_fresh_relearns_after_law_change(self):
        org = RetiredFastingSilenceIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        live(org, ChangingSideKindWorld(seed=86000), 1000)
        self.assertTrue(org.alive)
        self.assertGreater(org.meals, 60)
        self.assertGreaterEqual(org.contradictions_felt, 1)
        self.assertGreater(org.doubt_inverted, 0)
        self.assertEqual(org.fasting_confirmed_silenced, 0)

    def test_frozen_does_not_doubt(self):
        org = confirmed_org(learn=False)
        org.live_one_step((1, 0, 0), 1, False, True, 1)
        self.assertFalse(org.contradiction_doubt)
        self.assertEqual(org.contradictions_felt, 0)

    def test_without_kind_inert(self):
        org = RetiredFastingSilenceFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertFalse(org.fasting_doubt_confirmed)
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

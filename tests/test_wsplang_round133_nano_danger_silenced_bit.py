"""Ronda 133: el peligro sentido separa el significado."""

import unittest

from engine.nano_danger_silenced_bit import (
    DangerSilencedBitFitnessStoreOrganism,
    DangerSilencedBitIdentityStoreOrganism)
from engine.nano_identity import IdentityWorld
from engine.nano_kind_bit import KIND_BIT_WEIGHT
from engine.nano_relation import RelationMixtureBudgetedNanoStore
from engine.nano_relation_organism import (
    RelationIdentityStoreOrganism)
from engine.nano_traveling_epoch_bit import (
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
    org = DangerSilencedBitIdentityStoreOrganism(
        seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    return org


class TestDangerSilencedBit(unittest.TestCase):
    def test_candidate_shape_is_round132(self):
        org = DangerSilencedBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, TravelingEpochBitIdentityStoreOrganism)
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
        self.assertTrue(org.danger_silences_bit)
        # fresh sin bytes: nace a cero y sin cerrojo
        self.assertEqual(org.own_kind_counts, [[0, 0], [0, 0]])
        self.assertEqual(org.kind_shares(), (0.0, 0.0))
        self.assertFalse(org.danger_sensed)
        self.assertIsNone(org.first_danger_step)

    def test_off_is_round132_byte_for_byte(self):
        a = trained(1, danger_silences_bit=False)
        b = TravelingEpochBitIdentityStoreOrganism(
            seed=1, epsilon=0.1)
        live(b, IdentityWorld(seed=1), 1000, revive=True)
        live(b, World(level=4, seed=1), 1000, revive=True)
        self.assertEqual(a.own_kind_counts, b.own_kind_counts)
        self.assertEqual(a.kind_shares(), b.kind_shares())
        self.assertEqual(a.to_bytes(), b.to_bytes())
        heir = DangerSilencedBitIdentityStoreOrganism.from_bytes(
            a.to_bytes(), seed=1, epsilon=0.02,
            danger_silences_bit=False)
        self.assertEqual(
            heir.own_kind_counts,
            [[min(255, c) for c in pair]
             for pair in a.own_kind_counts])

    def test_no_new_bytes(self):
        org = trained(2)
        off = trained(2, danger_silences_bit=False)
        # el cerrojo es estado vivo: no viaja ni cuesta
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = DangerSilencedBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=2, epsilon=0.02)
        self.assertFalse(heir.danger_sensed)
        self.assertIsNone(heir.first_danger_step)
        self.assertEqual(heir.store.alphabet, 20)
        self.assertGreater(len(off.to_bytes()), 0)

    def test_danger_latches_and_silences_bonus(self):
        org = DangerSilencedBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.own_kind_counts = [[10, 0], [0, 10]]
        org.store.history = [4]  # direccion +1, clase 0
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), KIND_BIT_WEIGHT)
        org.act((1, 0, 1))  # peligro sentido a la derecha
        self.assertTrue(org.danger_sensed)
        self.assertIsNotNone(org.first_danger_step)
        org.store.history = [4]
        self.assertEqual(org.kind_bit_bonus(1), 0.0)
        org.store.history = [5]
        self.assertEqual(org.kind_bit_bonus(1), 0.0)
        # y ya no cuenta como aplicacion
        applied = org.kind_bit_applied
        org.act((1, 0, 0))
        self.assertEqual(org.kind_bit_applied, applied)

    def test_danger_stops_counting_and_resetting(self):
        org = DangerSilencedBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.own_kind_counts = [[10, 0], [0, 10]]
        # sin peligro, la contradiccion reinicia como la 131
        org.live_one_step((1, 1, 0), 1, True, False, 1)
        self.assertEqual(org.own_kind_counts[1], [1, 0])
        self.assertEqual(org.epoch_resets, [0, 1])
        org.own_kind_counts = [[10, 0], [0, 10]]
        org.act((-1, 0, -1))  # peligro sentido a la izquierda
        self.assertTrue(org.danger_sensed)
        # con cerrojo ni cuenta ni reinicia, aunque
        # el desenlace contradiga el signo
        org.live_one_step((1, 1, 0), 1, True, False, 1)
        org.live_one_step((1, 0, 0), 1, True, False, 1)
        self.assertEqual(org.own_kind_counts, [[10, 0], [0, 10]])
        self.assertEqual(org.epoch_resets, [0, 1])
        self.assertTrue(org.own_kind_bit)

    def test_berries_never_latch(self):
        org = DangerSilencedBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        self.assertFalse(org.danger_sensed)
        self.assertGreater(org.kind_bit_applied, 0)
        share0, share1 = org.kind_shares()
        self.assertGreater(share0, 0.0)
        self.assertLess(share1, 0.0)

    def test_training_freezes_clean_berry_bit(self):
        org = trained(0)
        # el peligro de la fase 4 cerro el cerrojo y el
        # conteo que viaja es el de bayas, signos limpios
        self.assertTrue(org.danger_sensed)
        share0, share1 = org.kind_shares()
        self.assertEqual((share0, share1), (1.0, -1.0))
        heir = DangerSilencedBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertFalse(heir.danger_sensed)
        self.assertEqual(heir.kind_shares(), (1.0, -1.0))
        heir.store.history = [4]
        self.assertGreater(heir.kind_bit_bonus(1), 0.0)

    def test_kind_bit_off_is_inert(self):
        org = trained(1, kind_bit=False)
        self.assertEqual(org.kind_bit_applied, 0)
        self.assertEqual(org.own_kind_counts, [[0, 0], [0, 0]])
        org.store.history = [4]
        self.assertEqual(org.kind_bit_bonus(1), 0.0)

    def test_frozen_heir_latch_silences_without_counting(self):
        org = DangerSilencedBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.own_kind_counts = [[5, 0], [0, 5]]
        heir = DangerSilencedBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02, learn=False)
        self.assertEqual(heir.kind_shares(), (1.0, -1.0))
        heir.act((1, 0, 1))
        self.assertTrue(heir.danger_sensed)
        heir.store.history = [4]
        self.assertEqual(heir.kind_bit_bonus(1), 0.0)
        heir.live_one_step((1, 1, 0), 1, True, False, 1)
        self.assertEqual(heir.own_kind_counts, [[5, 0], [0, 5]])
        self.assertEqual(heir.epoch_resets, [0, 0])

    def test_fitness_variant_no_kind_inert(self):
        org = DangerSilencedBitFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.kind_shares(), (0.0, 0.0))
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        self.assertEqual(org.own_kind_counts, [[0, 0], [0, 0]])
        self.assertEqual(org.kind_bit_applied, 0)
        data = org.to_bytes()
        self.assertEqual(list(data[-4:]), [0, 0, 0, 0])
        heir = DangerSilencedBitFitnessStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertFalse(heir.danger_sensed)
        live(heir, IdentityWorld(seed=86000), 200, revive=True)
        self.assertGreater(heir.meals + heir.pains, 0)

    def test_heir_lives_in_berries_and_levels(self):
        data = trained(2).to_bytes()
        heir = DangerSilencedBitIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        live(heir, IdentityWorld(seed=86002), 1000)
        self.assertGreater(heir.meals + heir.pains, 0)
        self.assertGreater(heir.kind_bit_applied, 0)
        self.assertFalse(heir.danger_sensed)
        heir5 = DangerSilencedBitIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        live(heir5, World(level=5, seed=55002), 1000)
        self.assertGreater(heir5.meals + heir5.pains, 0)
        self.assertTrue(heir5.danger_sensed)


if __name__ == "__main__":
    unittest.main()

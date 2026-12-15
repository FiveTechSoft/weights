"""Ronda 108: gastar el sitio que sobra bajo 4096."""

import unittest

from engine.nano_identity import IdentityWorld
from engine.nano_relation import RelationMixtureBudgetedNanoStore
from engine.nano_relation_organism import (
    RelationIdentityStoreOrganism)
from engine.nano_roomy_organism import (
    BYTE_GATE,
    ROOMY_BUDGET,
    RoomyFitnessStoreOrganism,
    RoomyIdentityStoreOrganism)
from engine.seed_organism import World


def live(org, world, steps, revive=False):
    for _ in range(steps):
        world.step(org)
        if not org.alive:
            if not revive:
                break
            org.alive = True
            org.hunger = 0.3


def trained(seed=0):
    org = RoomyIdentityStoreOrganism(seed=seed, epsilon=0.1)
    for spec in (2, "bayas", 3, "bayas", 4, 5):
        world = (IdentityWorld(seed=seed) if spec == "bayas"
                 else World(level=spec, seed=seed))
        live(org, world, 1000, revive=True)
    return org


class TestRoomyOrganism(unittest.TestCase):
    def test_candidate_shape_is_round107(self):
        org = RoomyIdentityStoreOrganism(seed=0, epsilon=0.0)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)

    def test_budget_is_gate_minus_wrapper(self):
        org = RoomyIdentityStoreOrganism(seed=0, epsilon=0.0)
        self.assertEqual(ROOMY_BUDGET, BYTE_GATE - 8)
        self.assertEqual(org.store_budget, 4088)
        self.assertEqual(org.store.byte_budget, 4088)
        # la clase de la 106 conserva su defecto 150 x alfabeto
        store = RelationMixtureBudgetedNanoStore(alphabet=20)
        self.assertEqual(store.byte_budget, 3000)

    def test_budget_outside_gate_rejected(self):
        for bad in (0, -1, 4089, 10000):
            with self.assertRaises(ValueError):
                RoomyIdentityStoreOrganism(
                    seed=0, store_budget=bad)
        org = RoomyIdentityStoreOrganism(seed=0)
        with self.assertRaises(ValueError):
            RoomyIdentityStoreOrganism.from_bytes(
                org.to_bytes(), store_budget=4089)

    def test_other_store_kind_rejected(self):
        with self.assertRaises(ValueError):
            RoomyIdentityStoreOrganism(seed=0, store_kind="skip")

    def test_trained_bytes_fit_gate_and_spend_room(self):
        org = trained()
        data = org.to_bytes()
        self.assertLessEqual(len(data), BYTE_GATE)
        # gasta mas sitio que la 107 desde el mismo almacen
        org.store.byte_budget = 3000
        base = org.to_bytes()
        self.assertLessEqual(len(base), 3008)
        self.assertGreater(len(data), len(base))

    def test_piece_off_is_round107_budget(self):
        org = RoomyIdentityStoreOrganism(
            seed=0, epsilon=0.0, store_budget=3000)
        self.assertEqual(org.store.byte_budget, 3000)
        heir = RoomyIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, store_budget=3000)
        self.assertEqual(heir.store.byte_budget, 3000)

    def test_heir_keeps_room_and_doubt(self):
        org = trained(seed=1)
        org.surprise = 0.5
        data = org.to_bytes()
        heir = RoomyIdentityStoreOrganism.from_bytes(
            data, seed=1, epsilon=0.02)
        self.assertEqual(heir.store.byte_budget, 4088)
        self.assertAlmostEqual(heir.surprise, 0.5, places=2)
        self.assertLessEqual(len(heir.to_bytes()), BYTE_GATE)

    def test_heir_lives_and_keeps_learning(self):
        org = trained(seed=2)
        heir = RoomyIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=2, epsilon=0.02)
        before = sum(sum(row) for rows in heir.store.counts
                     for row in rows.values())
        live(heir, IdentityWorld(seed=86002), 200, revive=True)
        after = sum(sum(row) for rows in heir.store.counts
                    for row in rows.values())
        self.assertGreater(after, before)

    def test_sin_clase_shape_same_room(self):
        org = RoomyFitnessStoreOrganism(seed=0, epsilon=0.0)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.alphabet, 17)
        self.assertEqual(org.store.byte_budget, 4088)
        heir = RoomyFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(heir.alphabet, 17)
        self.assertEqual(heir.store.byte_budget, 4088)

    def test_no_symbol_leaves_the_alphabet(self):
        org = trained(seed=3)
        self.assertTrue(all(0 <= s < 20
                            for s in org.store.history))


if __name__ == "__main__":
    unittest.main()

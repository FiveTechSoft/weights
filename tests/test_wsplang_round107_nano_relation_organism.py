"""Ronda 107: el organismo de bayas con el almacen 106."""

import unittest

from engine.nano_identity import IdentityWorld
from engine.nano_lookahead import LookaheadIdentityStoreOrganism
from engine.nano_mixture_budget import MixtureBudgetedNanoStore
from engine.nano_pruned import PrunedRelearnNanoStore
from engine.nano_relation import RelationMixtureBudgetedNanoStore
from engine.nano_relation_organism import (
    RelationFitnessStoreOrganism,
    RelationIdentityStoreOrganism)
from engine.nano_skip_decay import (
    DecayingSkipMixtureBudgetedNanoStore)
from engine.seed_organism import World


def live(org, world, steps, revive=False):
    for _ in range(steps):
        world.step(org)
        if not org.alive:
            if not revive:
                break
            org.alive = True
            org.hunger = 0.3


class TestRelationOrganism(unittest.TestCase):
    def test_candidate_shape_is_round91(self):
        org = RelationIdentityStoreOrganism(seed=0, epsilon=0.0)
        self.assertIsInstance(org, LookaheadIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertTrue(org.lookahead)
        self.assertEqual(org.alphabet, 20)
        self.assertEqual(org.action_base, 12)
        self.assertEqual(org.outcome_base, 15)
        self.assertEqual(org.store.alphabet, 20)

    def test_candidate_store_is_round106(self):
        org = RelationIdentityStoreOrganism(seed=0, epsilon=0.0)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store_kind, "relation")
        # presupuesto 150 x alfabeto, sin adaptacion
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertEqual(org.store.max_context, 3)

    def test_store_kind_attributions(self):
        kinds = {
            "skip": DecayingSkipMixtureBudgetedNanoStore,
            "mixture": MixtureBudgetedNanoStore,
            "base": PrunedRelearnNanoStore,
        }
        for kind, cls in kinds.items():
            org = RelationIdentityStoreOrganism(
                seed=0, epsilon=0.0, store_kind=kind)
            self.assertIs(type(org.store), cls)
            self.assertEqual(org.alphabet, 20)
        with self.assertRaises(ValueError):
            RelationIdentityStoreOrganism(
                seed=0, store_kind="otro")

    def test_bytes_fit_the_4096_gate_by_budget(self):
        org = RelationIdentityStoreOrganism(seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        live(org, World(level=4, seed=0), 1000, revive=True)
        data = org.to_bytes()
        # almacen <= 3000 y envoltura de 8: bajo la puerta
        self.assertLessEqual(len(data), 3008)
        self.assertLessEqual(len(data), 4096)

    def test_heir_roundtrip_keeps_store_and_doubt(self):
        org = RelationIdentityStoreOrganism(seed=1, epsilon=0.1)
        live(org, IdentityWorld(seed=1), 1000, revive=True)
        org.surprise = 0.5
        data = org.to_bytes()
        heir = RelationIdentityStoreOrganism.from_bytes(
            data, seed=1, epsilon=0.02)
        self.assertIsInstance(
            heir.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(heir.alphabet, 20)
        self.assertAlmostEqual(heir.surprise, 0.5, places=2)
        # la relacion anotada no pasa el umbral en el latido
        # y no se hereda, como declaro la 106
        self.assertIsNotNone(org.store.relation_found)
        self.assertFalse(org.store._relation_passes())
        self.assertIsNone(heir.store.relation_found)

    def test_relation_annotated_as_diary(self):
        org = RelationIdentityStoreOrganism(seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        org.to_bytes()
        found = org.store.relation_found
        self.assertIsNotNone(found)
        coeffs, gamma, support, hits = found
        self.assertEqual(len(coeffs), 3)
        self.assertTrue(all(-2 <= c <= 2 for c in coeffs))
        self.assertTrue(0 <= gamma < 20)
        self.assertGreater(support, 0)
        self.assertLessEqual(hits, support)

    def test_wrong_alphabet_store_rejected(self):
        store = RelationMixtureBudgetedNanoStore(alphabet=14)
        with self.assertRaises(ValueError):
            RelationIdentityStoreOrganism(seed=0, store=store)

    def test_no_symbol_leaves_the_alphabet(self):
        org = RelationIdentityStoreOrganism(seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        live(org, World(level=4, seed=0), 1000, revive=True)
        live(org, World(level=5, seed=0), 1000, revive=True)
        self.assertTrue(all(0 <= s < 20
                            for s in org.store.history))

    def test_sin_clase_shape(self):
        org = RelationFitnessStoreOrganism(seed=0, epsilon=0.0)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.alphabet, 17)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 150 * 17)
        heir = RelationFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(heir.alphabet, 17)

    def test_heir_lives_and_keeps_learning(self):
        org = RelationIdentityStoreOrganism(seed=2, epsilon=0.1)
        live(org, IdentityWorld(seed=2), 1000, revive=True)
        heir = RelationIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=2, epsilon=0.02)
        before = sum(sum(row) for rows in heir.store.counts
                     for row in rows.values())
        live(heir, IdentityWorld(seed=86002), 200, revive=True)
        after = sum(sum(row) for rows in heir.store.counts
                    for row in rows.values())
        self.assertGreater(after, before)
        self.assertGreater(heir.steps, 0)


if __name__ == "__main__":
    unittest.main()

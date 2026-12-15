"""Ronda 109: el heredero nace solo con las reglas."""

import unittest

from engine.nano_identity import IdentityWorld
from engine.nano_relation import RelationMixtureBudgetedNanoStore
from engine.nano_relation_organism import (
    RelationIdentityStoreOrganism)
from engine.nano_rules_heir import (
    RulesHeirFitnessStoreOrganism,
    RulesHeirIdentityStoreOrganism)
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
    org = RulesHeirIdentityStoreOrganism(seed=seed, epsilon=0.1)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    return org


class TestRulesHeir(unittest.TestCase):
    def test_candidate_shape_is_round107(self):
        org = RulesHeirIdentityStoreOrganism(seed=0, epsilon=0.0)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)

    def test_training_bytes_are_round107_bytes(self):
        # entrenar y guardar no cambia: mismos bytes que la 107
        a = trained(1)
        b = RelationIdentityStoreOrganism(seed=1, epsilon=0.1)
        live(b, IdentityWorld(seed=1), 1000, revive=True)
        live(b, World(level=4, seed=1), 1000, revive=True)
        self.assertEqual(a.to_bytes(), b.to_bytes())

    def test_heir_keeps_only_rules(self):
        org = trained(0)
        data = org.to_bytes()
        heir = RulesHeirIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertEqual(heir.inherit, "rules")
        full = RulesHeirIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, inherit="full")
        self.assertEqual(heir.store.rules, full.store.rules)
        self.assertEqual(heir.store.rule_confidence,
                         full.store.rule_confidence)
        self.assertEqual(heir.store.manual_rules,
                         full.store.manual_rules)
        self.assertTrue(all(not rows
                            for rows in heir.store.counts))
        self.assertTrue(all(not rows
                            for rows in heir.store.visits))
        self.assertTrue(all(not rows for rows in
                            heir.store.skip_counts.values()))
        self.assertEqual(heir.store.skip_confidence, {})
        self.assertIsNone(heir.store.relation_found)
        self.assertEqual(len(heir.store.relation_counts), 0)
        self.assertEqual(heir.store.length_trust,
                         [1.0] * (heir.store.max_context + 1))
        self.assertEqual(heir.store.history, [])

    def test_full_inherit_is_round107_heir(self):
        org = trained(0)
        data = org.to_bytes()
        heir = RulesHeirIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, inherit="full")
        ref = RelationIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertEqual(heir.store.rules, ref.store.rules)
        self.assertEqual(
            [dict(rows) for rows in heir.store.counts],
            [dict(rows) for rows in ref.store.counts])
        self.assertAlmostEqual(heir.surprise, ref.surprise)

    def test_unknown_inherit_rejected(self):
        org = trained(0)
        with self.assertRaises(ValueError):
            RulesHeirIdentityStoreOrganism.from_bytes(
                org.to_bytes(), inherit="mitad")

    def test_heir_learns_rows_again(self):
        org = trained(0)
        heir = RulesHeirIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        live(heir, IdentityWorld(seed=86000), 200, revive=True)
        self.assertTrue(any(heir.store.counts[length]
                            for length in range(4)))
        self.assertTrue(heir.store.history)

    def test_rules_still_announce_at_birth(self):
        org = trained(0)
        heir = RulesHeirIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.0)
        ctx, symbol = next(iter(heir.store.rules.items()))
        dist = heir.store.predict(ctx)
        self.assertEqual(max(range(20), key=lambda s: dist[s]),
                         symbol)

    def test_manual_rule_survives_and_mandates(self):
        # la serializacion de siempre no guarda la marca manual,
        # pero la regla editada si viaja y anuncia al nacer
        org = trained(0)
        org.store.edit_rule((1, 2), 7)
        heir = RulesHeirIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.0)
        self.assertEqual(heir.store.rules.get((1, 2)), 7)
        dist = heir.store.predict((1, 2))
        self.assertEqual(max(range(20), key=lambda s: dist[s]), 7)

    def test_resaved_heir_is_smaller(self):
        org = trained(0)
        data = org.to_bytes()
        heir = RulesHeirIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertLess(len(heir.to_bytes()), len(data))
        self.assertLessEqual(len(data), 4096)

    def test_sin_clase_shape_and_heir(self):
        org = RulesHeirFitnessStoreOrganism(seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.alphabet, 17)
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        heir = RulesHeirFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(heir.store.rules, org.store.rules)
        self.assertTrue(all(not rows
                            for rows in heir.store.counts))


if __name__ == "__main__":
    unittest.main()

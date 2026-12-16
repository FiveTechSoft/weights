"""Ronda 122: consolidar al comer o doler."""

import unittest

from engine.nano_event_rules import (
    EventRulesFitnessStoreOrganism,
    EventRulesIdentityStoreOrganism)
from engine.nano_identity import IdentityWorld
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


def trained(seed=0, **kwargs):
    org = EventRulesIdentityStoreOrganism(
        seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    return org


class TestEventRules(unittest.TestCase):
    def test_candidate_shape_is_round107(self):
        org = EventRulesIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.event_rules)
        self.assertEqual(org.event_rule_writes, 0)

    def test_event_writes_count_meals_and_pains(self):
        org = trained(0)
        self.assertGreater(org.event_rule_writes, 0)
        self.assertLessEqual(
            org.event_rule_writes, org.meals + org.pains)

    def test_piece_off_is_round107(self):
        a = trained(1, event_rules=False)
        b = RelationIdentityStoreOrganism(seed=1, epsilon=0.1)
        live(b, IdentityWorld(seed=1), 1000, revive=True)
        live(b, World(level=4, seed=1), 1000, revive=True)
        self.assertEqual(a.event_rule_writes, 0)
        self.assertEqual(a.to_bytes(), b.to_bytes())

    def test_no_event_no_write(self):
        org = EventRulesIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        org.live_one_step((1, 0, 0), 1, False, False, 1)
        self.assertEqual(org.event_rule_writes, 0)
        org.live_one_step((1, 0, 0), 1, True, False, 0)
        self.assertEqual(org.event_rule_writes, 1)
        org.live_one_step((-1, 1, 0), -1, False, True, 0)
        self.assertEqual(org.event_rule_writes, 2)

    def test_frozen_heir_does_not_write(self):
        data = trained(0).to_bytes()
        heir = EventRulesIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, learn=False)
        heir.live_one_step((1, 0, 0), 1, True, False, 0)
        self.assertEqual(heir.event_rule_writes, 0)

    def test_heir_keeps_piece_and_learns(self):
        data = trained(0).to_bytes()
        heir = EventRulesIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        self.assertTrue(heir.event_rules)
        before = len(heir.store.history)
        live(heir, IdentityWorld(seed=86000), 200, revive=True)
        self.assertGreater(len(heir.store.history), before)
        self.assertGreater(heir.event_rule_writes, 0)

    def test_piece_off_heir_does_not_write(self):
        data = trained(0).to_bytes()
        off = EventRulesIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, event_rules=False)
        self.assertFalse(off.event_rules)
        live(off, IdentityWorld(seed=86000), 200, revive=True)
        self.assertEqual(off.event_rule_writes, 0)

    def test_bytes_round_trip(self):
        data = trained(2).to_bytes()
        self.assertLessEqual(len(data), 4096)
        heir = EventRulesIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        self.assertEqual(heir.store.alphabet, 20)

    def test_fitness_variant_no_kind(self):
        org = EventRulesFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertTrue(org.event_rules)
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        self.assertGreater(org.event_rule_writes, 0)
        heir = EventRulesFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertTrue(heir.event_rules)

    def test_heir_lives_in_berries(self):
        data = trained(2).to_bytes()
        heir = EventRulesIdentityStoreOrganism.from_bytes(
            data, seed=2, epsilon=0.02)
        live(heir, IdentityWorld(seed=86002), 1000)
        self.assertGreater(heir.meals + heir.pains, 0)


if __name__ == "__main__":
    unittest.main()

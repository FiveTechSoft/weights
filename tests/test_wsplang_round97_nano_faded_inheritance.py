"""Ronda 97: lo heredado llega atenuado al nacer."""

import unittest

from engine.nano_faded_inheritance import (
    FadedInheritanceFitnessStoreOrganism,
    FadedInheritanceIdentityStoreOrganism)
from engine.nano_identity import IdentityWorld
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
    org = FadedInheritanceIdentityStoreOrganism(
        seed=seed, epsilon=0.1)
    for spec in (2, "bayas", 3, "bayas", 4, 5):
        world = IdentityWorld(seed=seed) if spec == "bayas" \
            else World(level=spec, seed=seed)
        live(org, world, 1000, revive=True)
    return org


def support(org):
    return sum(sum(row) for rows in org.store.counts
               for row in rows.values())


class TestFadedInheritance(unittest.TestCase):
    def test_candidate_shape(self):
        org = FadedInheritanceIdentityStoreOrganism(
            seed=0, epsilon=0.0)
        self.assertEqual(org.inherit_fade, 2)
        self.assertTrue(org.merge_outcome)
        self.assertTrue(org.merge_dir0)
        self.assertEqual(org.prune, "food_dir")
        self.assertEqual(org.alphabet, 14)
        self.assertEqual(org.action_base, 7)
        self.assertEqual(org.outcome_base, 10)
        self.assertEqual(org.store.alphabet, 14)
        self.assertTrue(org.lookahead)

    def test_fade_must_be_at_least_one(self):
        with self.assertRaises(ValueError):
            FadedInheritanceIdentityStoreOrganism(
                seed=0, inherit_fade=0)

    def test_heir_support_is_halved(self):
        data = trained().to_bytes()
        whole = FadedInheritanceIdentityStoreOrganism.from_bytes(
            data, seed=1, epsilon=0.02, inherit_fade=1)
        faded = FadedInheritanceIdentityStoreOrganism.from_bytes(
            data, seed=1, epsilon=0.02, inherit_fade=2)
        self.assertGreater(support(whole), 0)
        self.assertAlmostEqual(
            support(faded), support(whole) / 2,
            delta=len(whole.store.counts) * 20)
        # las reglas no se borran ni cambian de simbolo
        self.assertEqual(faded.store.rules, whole.store.rules)
        for ctx, conf in whole.store.rule_confidence.items():
            self.assertAlmostEqual(
                faded.store.rule_confidence[ctx], conf / 2)

    def test_fade_four_quarters(self):
        data = trained().to_bytes()
        whole = FadedInheritanceIdentityStoreOrganism.from_bytes(
            data, seed=1, epsilon=0.02, inherit_fade=1)
        faded = FadedInheritanceIdentityStoreOrganism.from_bytes(
            data, seed=1, epsilon=0.02, inherit_fade=4)
        self.assertLess(support(faded), support(whole) / 3)
        for ctx, conf in whole.store.rule_confidence.items():
            self.assertAlmostEqual(
                faded.store.rule_confidence[ctx], conf / 4)

    def test_row_distribution_kept(self):
        data = trained().to_bytes()
        whole = FadedInheritanceIdentityStoreOrganism.from_bytes(
            data, seed=1, epsilon=0.02, inherit_fade=1)
        faded = FadedInheritanceIdentityStoreOrganism.from_bytes(
            data, seed=1, epsilon=0.02, inherit_fade=2)
        for length in range(whole.store.max_context + 1):
            for ctx, row in whole.store.counts[length].items():
                total = sum(row)
                if total < 100:
                    continue
                faded_row = faded.store.counts[length][ctx]
                faded_total = sum(faded_row)
                for count, faded_count in zip(row, faded_row):
                    self.assertAlmostEqual(
                        faded_count / faded_total,
                        count / total, delta=0.05)

    def test_training_does_not_fade(self):
        # atenuar solo actua al nacer: entrenar es la 96
        org = trained()
        twin = trained()
        self.assertEqual(org.to_bytes(), twin.to_bytes())
        self.assertEqual(org.meals, twin.meals)
        self.assertEqual(org.pains, twin.pains)

    def test_no_kind_shape(self):
        org = FadedInheritanceFitnessStoreOrganism(
            seed=0, epsilon=0.0)
        self.assertEqual(org.inherit_fade, 2)
        self.assertEqual(org.alphabet, 12)
        self.assertEqual(org.action_base, 5)
        self.assertEqual(org.outcome_base, 8)
        self.assertEqual(org.store.alphabet, 12)

    def test_bytes_round_trip_and_form_must_match(self):
        org = trained()
        data = org.to_bytes()
        heir = FadedInheritanceIdentityStoreOrganism.from_bytes(
            data, seed=1, epsilon=0.02)
        self.assertEqual(heir.alphabet, 14)
        self.assertEqual(heir.store.alphabet, 14)
        with self.assertRaises(ValueError):
            FadedInheritanceIdentityStoreOrganism.from_bytes(
                data, seed=1, merge_outcome=False)
        with self.assertRaises(ValueError):
            FadedInheritanceIdentityStoreOrganism.from_bytes(
                data, seed=1, merge_dir0=False)
        with self.assertRaises(ValueError):
            FadedInheritanceIdentityStoreOrganism.from_bytes(
                data, seed=1, prune="none")

    def test_heir_lives_in_berries_and_levels(self):
        data = trained().to_bytes()
        heir = FadedInheritanceIdentityStoreOrganism.from_bytes(
            data, seed=1, epsilon=0.02)
        live(heir, IdentityWorld(seed=86000), 1000)
        self.assertGreater(heir.meals, 0)
        heir2 = FadedInheritanceIdentityStoreOrganism.from_bytes(
            data, seed=1, epsilon=0.02)
        live(heir2, World(level=4, seed=54000), 1000)
        self.assertTrue(heir2.alive)
        self.assertGreater(heir2.meals, 0)

    def test_no_symbol_leaves_the_alphabet(self):
        org = FadedInheritanceIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        live(org, World(level=4, seed=0), 1000, revive=True)
        self.assertTrue(all(0 <= s < 14
                            for s in org.store.history))


if __name__ == "__main__":
    unittest.main()

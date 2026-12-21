"""Ronda 158: el hambre rebaja como raiz."""

import math
import unittest

from engine.nano_frozen_write_bit import (
    FrozenWriteBitIdentityStoreOrganism)
from engine.nano_hunger_root_bit import (
    HUNGER_ROOT_FLOOR,
    HungerRootBitFitnessStoreOrganism,
    HungerRootBitIdentityStoreOrganism)
from engine.nano_halved_counts_bit import (
    LongDriftingSideKindWorld)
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


def trained(seed=0, cls=HungerRootBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


def bonus_org(**kwargs):
    """Clase 0 confirmada como comida a la derecha."""
    org = HungerRootBitIdentityStoreOrganism(
        seed=0, epsilon=0.1, **kwargs)
    org.own_side_counts = [[[0, 10], [10, 0]],
                           [[10, 0], [0, 10]]]
    org.side_cell_confirmed = [[True, True], [True, True]]
    org.store.history.append(4)
    return org


class TestHungerRoot(unittest.TestCase):
    def test_candidate_shape_is_round157_plus_root(self):
        org = HungerRootBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, FrozenWriteBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.hunger_root_bit)
        self.assertTrue(org.frozen_write_bit)
        self.assertTrue(org.calm_dice_bit)
        self.assertTrue(org.early_doubled_probe_bit)
        self.assertTrue(org.doubled_probe_bit)
        self.assertTrue(org.halved_counts_bit)
        self.assertTrue(org.sustained_probe_bit)
        self.assertEqual(org.hunger_root_steps, 0)
        self.assertEqual(org.no_exit_streak, 0)

    def test_off_is_round157_byte_for_byte(self):
        a = trained(1, hunger_root_bit=False)
        b = trained(1, cls=FrozenWriteBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.local_writes, b.local_writes)
        self.assertEqual(a.frozen_write_steps,
                         b.frozen_write_steps)
        self.assertEqual(a.hunger_root_steps, 0)

    def test_no_new_bytes_and_heir_born_with_root(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = HungerRootBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.hunger_root_bit)
        self.assertTrue(heir.frozen_write_bit)
        self.assertEqual(heir.hunger_root_steps, 0)
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)

    def test_bonus_divided_by_root_of_satiety(self):
        org = bonus_org()
        org.hunger = 0.0
        satiated = org.kind_bit_bonus(1)
        self.assertGreater(satiated, 0.0)
        self.assertEqual(org.hunger_root_steps, 0)
        org.hunger = 0.75
        hungry = org.kind_bit_bonus(1)
        # con hambre la regla habla mas alto: el bonus
        # se divide por raiz(1-hambre) = raiz(0,25)
        self.assertAlmostEqual(hungry, satiated * 2.0)
        self.assertEqual(org.hunger_root_steps, 1)
        org.hunger = 0.99
        floor = org.kind_bit_bonus(1)
        self.assertAlmostEqual(
            floor,
            satiated / math.sqrt(HUNGER_ROOT_FLOOR))

    def test_off_bonus_does_not_grow_with_hunger(self):
        org = bonus_org(hunger_root_bit=False)
        org.hunger = 0.0
        satiated = org.kind_bit_bonus(1)
        org.hunger = 0.75
        self.assertAlmostEqual(org.kind_bit_bonus(1),
                               satiated)
        self.assertEqual(org.hunger_root_steps, 0)

    def test_frozen_still_hears_the_rule(self):
        org = bonus_org(learn=False)
        org.hunger = 0.75
        self.assertGreater(org.kind_bit_bonus(1), 0.0)
        self.assertEqual(org.hunger_root_steps, 1)

    def test_without_kind_inert(self):
        org = HungerRootBitFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.side_kind_shares(),
                         ((0.0, 0.0), (0.0, 0.0)))
        live(org, LongDriftingSideKindWorld(seed=0), 200,
             revive=True)
        self.assertEqual(org.own_side_counts,
                         [[[0, 0], [0, 0]], [[0, 0], [0, 0]]])
        self.assertEqual(org.local_writes, 0)
        self.assertEqual(org.frozen_write_steps, 0)
        self.assertEqual(org.hunger_root_steps, 0)
        self.assertEqual(org.no_exit_streak, 0)


if __name__ == "__main__":
    unittest.main()

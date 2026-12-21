"""Ronda 159: tras doler, esperar tres encuentros."""

import unittest

from engine.nano_hunger_root_bit import (
    HungerRootBitIdentityStoreOrganism)
from engine.nano_pain_wait_bit import (
    PAIN_WAIT_ENCOUNTERS,
    PAIN_WAIT_HUNGER,
    PainWaitBitFitnessStoreOrganism,
    PainWaitBitIdentityStoreOrganism)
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


def trained(seed=0, cls=PainWaitBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


class TestPainWait(unittest.TestCase):
    def test_candidate_shape_is_round158_plus_wait(self):
        org = PainWaitBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, HungerRootBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.pain_wait_bit)
        self.assertTrue(org.hunger_root_bit)
        self.assertTrue(org.frozen_write_bit)
        self.assertTrue(org.calm_dice_bit)
        self.assertEqual(org.pain_wait_pending, 0)
        self.assertEqual(org.pain_wait_steps, 0)
        self.assertEqual(PAIN_WAIT_ENCOUNTERS, 3)
        self.assertEqual(PAIN_WAIT_HUNGER, 0.5)

    def test_off_is_round158_byte_for_byte(self):
        a = trained(1, pain_wait_bit=False)
        b = trained(1, cls=HungerRootBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.local_writes, b.local_writes)
        self.assertEqual(a.frozen_write_steps,
                         b.frozen_write_steps)
        self.assertEqual(a.pain_wait_pending, 0)
        self.assertEqual(a.pain_wait_steps, 0)

    def test_no_new_bytes_and_heir_born_without_wait(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = PainWaitBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.pain_wait_bit)
        self.assertTrue(heir.hunger_root_bit)
        self.assertEqual(heir.pain_wait_pending, 0)
        self.assertEqual(heir.pain_wait_steps, 0)
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)

    def test_hurt_arms_three_encounters_of_wait(self):
        org = PainWaitBitIdentityStoreOrganism(
            seed=0, epsilon=0.0)
        org.live_one_step((1, 0, 0), 1, False, True)
        self.assertEqual(org.pain_wait_pending, 3)
        org.hunger = 0.3
        for pending in (2, 1, 0):
            self.assertEqual(org.act((1, 0, 0)), 0)
            self.assertEqual(org.pain_wait_pending, pending)
        self.assertEqual(org.pain_wait_steps, 3)

    def test_hungry_does_not_wait_and_wait_stays(self):
        org = PainWaitBitIdentityStoreOrganism(
            seed=0, epsilon=0.0)
        org.live_one_step((1, 0, 0), 1, False, True)
        org.hunger = 0.9
        org.act((1, 0, 0))
        self.assertEqual(org.pain_wait_pending, 3)
        self.assertEqual(org.pain_wait_steps, 0)

    def test_non_decisive_sense_does_not_spend_wait(self):
        org = PainWaitBitIdentityStoreOrganism(
            seed=0, epsilon=0.0)
        org.live_one_step((1, 0, 0), 1, False, True)
        org.hunger = 0.3
        org.act((0, 0, 0))
        org.act((1, 0, 2))
        self.assertEqual(org.pain_wait_pending, 3)
        self.assertEqual(org.pain_wait_steps, 0)

    def test_frozen_does_not_wait(self):
        org = PainWaitBitIdentityStoreOrganism(
            seed=0, epsilon=0.0, learn=False)
        org.live_one_step((1, 0, 0), 1, False, True)
        self.assertEqual(org.pain_wait_pending, 0)
        org.hunger = 0.3
        org.act((1, 0, 0))
        self.assertEqual(org.pain_wait_steps, 0)

    def test_without_kind_inert(self):
        org = PainWaitBitFitnessStoreOrganism(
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
        self.assertEqual(org.pain_wait_pending, 0)
        self.assertEqual(org.pain_wait_steps, 0)


if __name__ == "__main__":
    unittest.main()

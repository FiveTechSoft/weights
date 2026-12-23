"""Ronda 171: el heredero prueba antes solo si le dolio hace poco."""

import unittest

from engine.nano_halved_counts_bit import (
    LongDriftingSideKindWorld)
from engine.nano_heir_hurt_probe_bit import (
    HEIR_HURT_PROBE_WINDOW,
    HeirHurtProbeBitFitnessStoreOrganism,
    HeirHurtProbeBitIdentityStoreOrganism)
from engine.nano_heir_sustained_probe_bit import (
    HeirSustainedProbeBitIdentityStoreOrganism)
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


def trained(seed=0, cls=HeirHurtProbeBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


class TestHeirHurtProbe(unittest.TestCase):
    def test_candidate_shape_is_round170_plus_hurt_probe(self):
        org = HeirHurtProbeBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, HeirSustainedProbeBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.heir_hurt_probe_bit)
        self.assertTrue(org.heir_sustained_probe_bit)
        self.assertTrue(org.heir_dice_bit)
        self.assertTrue(org.heir_danger_dice_bit)
        self.assertTrue(org.heir_side_wait_bit)
        self.assertFalse(org.born_from_bytes)
        self.assertEqual(org.heir_hurt_probe_steps, 0)
        self.assertEqual(HEIR_HURT_PROBE_WINDOW, 50)

    def test_off_is_round170_byte_for_byte(self):
        a = trained(1, heir_hurt_probe_bit=False)
        b = trained(
            1, cls=HeirSustainedProbeBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        heir = HeirHurtProbeBitIdentityStoreOrganism.from_bytes(
            a.to_bytes(), seed=1, epsilon=0.02,
            heir_hurt_probe_bit=False)
        base = HeirSustainedProbeBitIdentityStoreOrganism.from_bytes(
            b.to_bytes(), seed=1, epsilon=0.02)
        live(heir, World(level=5, seed=1), 200, revive=True)
        live(base, World(level=5, seed=1), 200, revive=True)
        self.assertEqual(heir.meals, base.meals)
        self.assertEqual(heir.pains, base.pains)
        self.assertEqual(heir.heir_hurt_probe_steps, 0)

    def test_training_is_round170_byte_for_byte(self):
        # Entrenando es fresh: prueba como la 170.
        a = trained(2)
        b = trained(
            2, cls=HeirSustainedProbeBitIdentityStoreOrganism)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.heir_hurt_probe_steps, 0)

    def test_no_new_bytes_and_heir_born_inherited(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = HeirHurtProbeBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.heir_hurt_probe_bit)
        self.assertTrue(heir.born_from_bytes)
        self.assertEqual(heir.heir_hurt_probe_steps, 0)
        # el dolor reciente no viaja: nace sin dolor
        self.assertGreater(heir.steps_since_hurt,
                           HEIR_HURT_PROBE_WINDOW)
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)

    def test_heir_probes_at_streak_5_only_with_recent_hurt(self):
        data = trained(0).to_bytes()
        hurt = HeirHurtProbeBitIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        calm = HeirHurtProbeBitIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02)
        off = HeirHurtProbeBitIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02,
            heir_hurt_probe_bit=False)
        for org in (hurt, calm, off):
            # sin salida en la clase 0: ambas celdas <= 0
            org.own_side_counts = [[[0, 4], [4, 0]],
                                   [[1, 3], [4, 0]]]
            org.hunger = 0.5
            org.danger_sensed = False
            org.store.history.append(4)
            org.no_exit_streak = 5
        hurt.steps_since_hurt = 0
        calm.steps_since_hurt = HEIR_HURT_PROBE_WINDOW + 1
        # con dolor reciente prueba como la 170
        self.assertEqual(hurt.kind_bit_bonus(1),
                         off.kind_bit_bonus(1))
        self.assertGreater(hurt.heir_hurt_probe_steps, 0)
        # sin dolor reciente calla: bonus distinto
        self.assertNotEqual(calm.kind_bit_bonus(1),
                            off.kind_bit_bonus(1))
        self.assertEqual(calm.heir_hurt_probe_steps, 0)
        self.assertEqual(off.heir_hurt_probe_steps, 0)
        # en el borde de la ventana todavia prueba
        hurt.steps_since_hurt = HEIR_HURT_PROBE_WINDOW
        self.assertEqual(hurt.kind_bit_bonus(1),
                         off.kind_bit_bonus(1))

    def test_hurt_clock_counts_steps(self):
        org = HeirHurtProbeBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        org.steps_since_hurt = 10
        org.live_one_step((0, 0, 1), 0, False, False)
        self.assertEqual(org.steps_since_hurt, 11)
        org.live_one_step((0, 0, 1), 0, False, True)
        self.assertEqual(org.steps_since_hurt, 0)

    def test_fresh_does_not_enter(self):
        org = HeirHurtProbeBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        live(org, World(level=5, seed=0), 200, revive=True)
        self.assertEqual(org.heir_hurt_probe_steps, 0)
        self.assertEqual(org.epsilon, 0.02)

    def test_frozen_does_not_enter(self):
        data = trained(0).to_bytes()
        frozen = HeirHurtProbeBitIdentityStoreOrganism.from_bytes(
            data, seed=0, epsilon=0.02, learn=False)
        live(frozen, World(level=5, seed=0), 200, revive=True)
        self.assertEqual(frozen.heir_hurt_probe_steps, 0)

    def test_without_kind_inert(self):
        org = HeirHurtProbeBitFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.side_kind_shares(),
                         ((0.0, 0.0), (0.0, 0.0)))
        live(org, World(level=5, seed=0), 200, revive=True)
        heir = HeirHurtProbeBitFitnessStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        live(heir, World(level=5, seed=0), 200, revive=True)
        self.assertEqual(heir.heir_hurt_probe_steps, 0)

    def test_heir_lives_and_dose_counts(self):
        heir = HeirHurtProbeBitIdentityStoreOrganism.from_bytes(
            trained(2).to_bytes(), seed=2, epsilon=0.02)
        live(heir, LongDriftingSideKindWorld(seed=86002),
             1000, revive=True)
        self.assertGreater(heir.heir_hurt_probe_steps, 0)


if __name__ == "__main__":
    unittest.main()

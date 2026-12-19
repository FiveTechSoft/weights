"""Ronda 147: la escritura exige mayoria sentida."""

import unittest

from engine.nano_identity import IdentityWorld
from engine.nano_kind_bit import KIND_BIT_WEIGHT
from engine.nano_majority_doubt_bit import (
    MajorityDoubtBitFitnessStoreOrganism,
    MajorityDoubtBitIdentityStoreOrganism)
from engine.nano_no_exit_bit import (
    DriftingSideKindWorld,
    NoExitBitIdentityStoreOrganism)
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


def trained(seed=0, cls=MajorityDoubtBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


def majority_org(**kwargs):
    """Clase 0 positiva y clase 1 negativa por ambos lados."""
    org = MajorityDoubtBitIdentityStoreOrganism(
        seed=0, epsilon=0.1, **kwargs)
    org.own_side_counts = [[[10, 0], [0, 10]],
                           [[10, 0], [0, 10]]]
    org.side_cell_confirmed = [[True, True], [True, True]]
    return org


def contradict_side1_kind0(org):
    # lo que alimentaba por la derecha duele
    org.live_one_step((1, 0, 0), 1, ate=False, hurt=True)


class TestMajorityDoubt(unittest.TestCase):
    def test_candidate_shape_is_round146_plus_majority(self):
        org = MajorityDoubtBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, NoExitBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.majority_doubt_bit)
        self.assertTrue(org.no_exit_bit)
        self.assertTrue(org.written_inversion_bit)
        self.assertEqual(org.majority_pending, set())
        self.assertEqual(org.majority_pending_felt, 0)
        self.assertEqual(org.majority_writes, 0)

    def test_off_is_round146_byte_for_byte(self):
        a = trained(1, majority_doubt_bit=False)
        b = trained(1, cls=NoExitBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.own_kind_counts, b.own_kind_counts)
        self.assertEqual(a.own_near_counts, b.own_near_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.majority_pending, set())
        self.assertEqual(a.majority_writes, 0)

    def test_no_new_bytes_and_heir_born_without_pending(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = MajorityDoubtBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.majority_doubt_bit)
        self.assertEqual(heir.majority_pending, set())
        self.assertEqual(heir.majority_writes, 0)
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)

    def test_first_contradiction_doubts_without_writing(self):
        org = majority_org()
        contradict_side1_kind0(org)
        self.assertTrue(org.contradiction_doubt)
        self.assertEqual(org.majority_pending, {(1, 0)})
        self.assertEqual(org.majority_pending_felt, 1)
        self.assertEqual(org.majority_writes, 0)
        self.assertEqual(org.inversion_writes, 0)
        # solo la celda contradicha reinicia su epoca;
        # las demas cuotas no se intercambian
        self.assertEqual(org.own_side_counts[0],
                         [[10, 0], [0, 10]])
        self.assertEqual(org.own_side_counts[1][1], [0, 10])

    def test_pending_unproved_rules_inverted(self):
        org = majority_org()
        contradict_side1_kind0(org)
        # direccion -1, clase 0 sin probar, cuota +1:
        # pendiente sin escribir manda invertida (143)
        org.store.history = [0]
        org.hunger = 0.0
        self.assertAlmostEqual(
            org.kind_bit_bonus(-1), -KIND_BIT_WEIGHT)
        self.assertTrue(org.written_inversion_bit)

    def test_second_distinct_cell_writes(self):
        org = majority_org()
        contradict_side1_kind0(org)
        # probar la celda izquierda clase 0 comiendo y
        # luego contradecirla: mayoria de dos celdas
        org.live_one_step((-1, 0, 0), -1, ate=True, hurt=False)
        self.assertEqual(org.majority_pending, {(1, 0)})
        org.live_one_step((-1, 0, 0), -1, ate=False, hurt=True)
        self.assertEqual(org.majority_pending, set())
        self.assertEqual(org.majority_writes, 1)
        self.assertEqual(org.inversion_writes, 1)
        # las cuotas quedaron intercambiadas: la clase 1
        # ahora anuncia alimentar por ambos lados
        shares = org.side_kind_shares()
        self.assertGreater(shares[0][1], 0)
        self.assertGreater(shares[1][1], 0)

    def test_same_cell_twice_is_not_majority(self):
        org = majority_org()
        contradict_side1_kind0(org)
        # la misma celda, ya con cuota negativa, alimenta
        org.live_one_step((1, 0, 0), 1, ate=True, hurt=False)
        self.assertEqual(org.majority_pending, {(1, 0)})
        self.assertEqual(org.majority_writes, 0)
        self.assertEqual(org.inversion_writes, 0)

    def test_pending_clears_when_doubt_closes(self):
        org = majority_org()
        contradict_side1_kind0(org)
        # probar las otras tres celdas sin contradecirlas
        org.live_one_step((-1, 0, 0), -1, ate=True, hurt=False)
        org.live_one_step((-1, 1, 0), -1, ate=False, hurt=True)
        org.live_one_step((1, 1, 0), 1, ate=False, hurt=True)
        self.assertFalse(org.contradiction_doubt)
        self.assertEqual(org.majority_pending, set())
        self.assertEqual(org.majority_writes, 0)

    def test_off_writes_on_first_contradiction(self):
        org = majority_org(majority_doubt_bit=False)
        contradict_side1_kind0(org)
        self.assertEqual(org.inversion_writes, 1)
        self.assertEqual(org.majority_pending, set())
        self.assertEqual(org.majority_writes, 0)

    def test_frozen_does_not_pend(self):
        org = majority_org(learn=False)
        contradict_side1_kind0(org)
        self.assertEqual(org.majority_pending, set())
        self.assertEqual(org.majority_writes, 0)
        self.assertEqual(org.inversion_writes, 0)

    def test_fresh_feels_majority_in_drifting_law(self):
        org = MajorityDoubtBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        live(org, DriftingSideKindWorld(seed=86000), 1000)
        self.assertGreater(org.majority_pending_felt, 0)

    def test_without_kind_inert(self):
        org = MajorityDoubtBitFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.side_kind_shares(),
                         ((0.0, 0.0), (0.0, 0.0)))
        live(org, DriftingSideKindWorld(seed=0), 200,
             revive=True)
        self.assertEqual(org.own_side_counts,
                         [[[0, 0], [0, 0]], [[0, 0], [0, 0]]])
        self.assertEqual(org.majority_pending, set())
        self.assertEqual(org.majority_writes, 0)


if __name__ == "__main__":
    unittest.main()

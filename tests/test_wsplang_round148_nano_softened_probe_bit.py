"""Ronda 148: escritura blanda y prueba por el menos malo."""

import unittest

from engine.nano_identity import IdentityWorld
from engine.nano_kind_bit import KIND_BIT_WEIGHT
from engine.nano_majority_doubt_bit import (
    MajorityDoubtBitIdentityStoreOrganism)
from engine.nano_no_exit_bit import DriftingSideKindWorld
from engine.nano_relation import RelationMixtureBudgetedNanoStore
from engine.nano_relation_organism import (
    RelationIdentityStoreOrganism)
from engine.nano_softened_probe_bit import (
    SoftenedProbeBitFitnessStoreOrganism,
    SoftenedProbeBitIdentityStoreOrganism)
from engine.seed_organism import World


def live(org, world, steps, revive=False):
    for _ in range(steps):
        world.step(org)
        if not org.alive:
            if not revive:
                break
            org.alive = True
            org.hunger = 0.3


def trained(seed=0, cls=SoftenedProbeBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


def softened_org(**kwargs):
    """Clase 0 positiva y clase 1 negativa por ambos lados."""
    org = SoftenedProbeBitIdentityStoreOrganism(
        seed=0, epsilon=0.1, **kwargs)
    org.own_side_counts = [[[10, 0], [0, 10]],
                           [[10, 0], [0, 10]]]
    org.side_cell_confirmed = [[True, True], [True, True]]
    return org


def contradict_side1_kind0(org):
    # lo que alimentaba por la derecha duele
    org.live_one_step((1, 0, 0), 1, ate=False, hurt=True)


class TestSoftenedProbe(unittest.TestCase):
    def test_candidate_shape_is_round147_plus_softened(self):
        org = SoftenedProbeBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, MajorityDoubtBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.softened_probe_bit)
        # la mayoria de la 147 queda retirada
        self.assertFalse(org.majority_doubt_bit)
        self.assertTrue(org.no_exit_bit)
        self.assertTrue(org.written_inversion_bit)
        self.assertEqual(org.softened_writes, 0)
        self.assertEqual(org.probe_steps, 0)

    def test_off_is_round147_byte_for_byte(self):
        a = trained(1, softened_probe_bit=False)
        b = trained(1, cls=MajorityDoubtBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.own_kind_counts, b.own_kind_counts)
        self.assertEqual(a.own_near_counts, b.own_near_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertTrue(a.majority_doubt_bit)
        self.assertEqual(a.softened_writes, 0)
        self.assertEqual(a.probe_steps, 0)

    def test_no_new_bytes_and_heir_born_without_dose(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = SoftenedProbeBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.softened_probe_bit)
        self.assertFalse(heir.majority_doubt_bit)
        self.assertEqual(heir.softened_writes, 0)
        self.assertEqual(heir.probe_steps, 0)
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)

    def test_contradiction_writes_softened(self):
        org = softened_org()
        contradict_side1_kind0(org)
        self.assertEqual(org.softened_writes, 1)
        self.assertEqual(org.inversion_writes, 0)
        # intercambiado y a la mitad en las cuatro
        # celdas; la celda contradicha suma el dolor
        # sentido tras la escritura
        self.assertEqual(org.own_side_counts[0],
                         [[0, 5], [5, 0]])
        self.assertEqual(org.own_side_counts[1][1], [5, 0])
        shares = org.side_kind_shares()
        self.assertLess(shares[0][0], 0)
        self.assertGreater(shares[0][1], 0)
        self.assertGreater(shares[1][1], 0)

    def test_softened_write_opens_no_doubt(self):
        org = softened_org()
        contradict_side1_kind0(org)
        # la cuota ya dice lo sentido: sin duda y las
        # celdas siguen confirmadas
        self.assertFalse(org.contradiction_doubt)
        self.assertEqual(org.side_cell_confirmed,
                         [[True, True], [True, True]])
        self.assertEqual(org.majority_pending, set())

    def test_second_contradiction_writes_softened_again(self):
        org = softened_org()
        contradict_side1_kind0(org)
        # ahora la clase 0 por la derecha anuncia doler;
        # si alimenta, contradice y vuelve a escribir
        org.live_one_step((1, 0, 0), 1, ate=True, hurt=False)
        self.assertEqual(org.softened_writes, 2)
        shares = org.side_kind_shares()
        self.assertGreater(shares[1][0], 0)

    def test_no_exit_probes_less_bad_side(self):
        org = softened_org()
        # clase 0 negativa por ambos lados, menos a la
        # derecha: cuota -1 a la izquierda, -1/3 derecha
        org.own_side_counts = [[[0, 10], [10, 0]],
                               [[2, 4], [10, 0]]]
        # sentido: direccion +1, clase 0
        org.store.history = [4]
        org.hunger = 0.9
        bonus = org.kind_bit_bonus(1)
        self.assertAlmostEqual(
            bonus, KIND_BIT_WEIGHT * (-1 / 3 - -1.0) / 2)
        self.assertGreater(bonus, 0)
        self.assertEqual(org.probe_steps, 1)
        self.assertAlmostEqual(org.kind_bit_bonus(-1), -bonus)

    def test_probe_needs_hunger_and_no_exit(self):
        org = softened_org()
        org.own_side_counts = [[[0, 10], [10, 0]],
                               [[2, 4], [10, 0]]]
        org.store.history = [4]
        org.hunger = 0.4
        org.kind_bit_bonus(1)
        self.assertEqual(org.probe_steps, 0)
        # con una celda positiva hay salida: no prueba
        org.hunger = 0.9
        org.own_side_counts[1][0] = [10, 0]
        org.kind_bit_bonus(1)
        self.assertEqual(org.probe_steps, 0)

    def test_off_keeps_majority_and_silence(self):
        org = softened_org(softened_probe_bit=False)
        contradict_side1_kind0(org)
        # la 147: primera contradiccion pendiente, sin
        # escribir blando
        self.assertEqual(org.softened_writes, 0)
        self.assertEqual(org.majority_pending, {(1, 0)})
        org.own_side_counts = [[[0, 10], [10, 0]],
                               [[2, 4], [10, 0]]]
        org.store.history = [4]
        org.hunger = 0.9
        self.assertEqual(org.kind_bit_bonus(1), 0.0)
        self.assertEqual(org.probe_steps, 0)

    def test_frozen_does_not_write_or_probe(self):
        org = softened_org(learn=False)
        contradict_side1_kind0(org)
        self.assertEqual(org.softened_writes, 0)
        org.own_side_counts = [[[0, 10], [10, 0]],
                               [[2, 4], [10, 0]]]
        org.store.history = [4]
        org.hunger = 0.9
        org.kind_bit_bonus(1)
        self.assertEqual(org.probe_steps, 0)

    def test_fresh_writes_softened_in_drifting_law(self):
        org = SoftenedProbeBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        live(org, DriftingSideKindWorld(seed=86000), 1000)
        self.assertGreater(org.softened_writes, 0)

    def test_without_kind_inert(self):
        org = SoftenedProbeBitFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.side_kind_shares(),
                         ((0.0, 0.0), (0.0, 0.0)))
        live(org, DriftingSideKindWorld(seed=0), 200,
             revive=True)
        self.assertEqual(org.own_side_counts,
                         [[[0, 0], [0, 0]], [[0, 0], [0, 0]]])
        self.assertEqual(org.softened_writes, 0)
        self.assertEqual(org.probe_steps, 0)


if __name__ == "__main__":
    unittest.main()

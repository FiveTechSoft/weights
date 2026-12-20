"""Ronda 150: la contradiccion reescribe solo su clase."""

import unittest

from engine.nano_both_kinds_bit import (
    BothKindsBitIdentityStoreOrganism)
from engine.nano_identity import IdentityWorld
from engine.nano_local_kind_bit import (
    LocalKindBitFitnessStoreOrganism,
    LocalKindBitIdentityStoreOrganism)
from engine.nano_no_exit_bit import DriftingSideKindWorld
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


def trained(seed=0, cls=LocalKindBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


def local_org(**kwargs):
    """Clase 0 positiva y clase 1 negativa por ambos lados."""
    org = LocalKindBitIdentityStoreOrganism(
        seed=0, epsilon=0.1, **kwargs)
    org.own_side_counts = [[[10, 0], [0, 10]],
                           [[10, 0], [0, 10]]]
    org.side_cell_confirmed = [[True, True], [True, True]]
    return org


class TestLocalKind(unittest.TestCase):
    def test_candidate_shape_is_round149_plus_local(self):
        org = LocalKindBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, BothKindsBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.local_kind_bit)
        self.assertTrue(org.both_kinds_bit)
        self.assertTrue(org.softened_probe_bit)
        self.assertFalse(org.majority_doubt_bit)
        self.assertEqual(org.local_writes, 0)
        self.assertEqual(org.softened_writes, 0)
        self.assertEqual(org.whole_writes, 0)

    def test_off_is_round149_byte_for_byte(self):
        a = trained(1, local_kind_bit=False)
        b = trained(1, cls=BothKindsBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.local_writes, 0)

    def test_no_new_bytes_and_heir_born_without_dose(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = LocalKindBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.local_kind_bit)
        self.assertEqual(heir.local_writes, 0)
        self.assertEqual(heir.softened_writes, 0)
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)

    def test_contradiction_rewrites_only_its_kind(self):
        org = local_org()
        # lo que alimentaba por la derecha duele, clase 0
        org.live_one_step((1, 0, 0), 1, ate=False, hurt=True)
        self.assertEqual(org.local_writes, 1)
        self.assertEqual(org.softened_writes, 0)
        self.assertEqual(org.whole_writes, 0)
        # clase 0 intercambiada entera en ambos lados,
        # la celda contradicha suma el dolor sentido;
        # clase 1 intacta
        self.assertEqual(org.own_side_counts[0],
                         [[0, 10], [0, 10]])
        self.assertEqual(org.own_side_counts[1],
                         [[0, 11], [0, 10]])
        # la cuota ya dice lo sentido: la duda no se abre
        self.assertFalse(org.contradiction_doubt)
        self.assertEqual(org.side_cell_confirmed,
                         [[True, True], [True, True]])

    def test_other_kind_contradiction_rewrites_that_kind(self):
        org = local_org()
        org.live_one_step((1, 0, 0), 1, ate=False, hurt=True)
        # la clase 1 por la derecha anuncia doler;
        # si alimenta, solo la clase 1 se reescribe
        org.live_one_step((1, 1, 0), 1, ate=True, hurt=False)
        self.assertEqual(org.local_writes, 2)
        self.assertEqual(org.softened_writes, 0)
        self.assertEqual(org.own_side_counts[0][1], [10, 0])
        self.assertEqual(org.own_side_counts[1][1], [11, 0])
        # la clase 0 queda como la dejo su contradiccion
        self.assertEqual(org.own_side_counts[0][0], [0, 10])
        self.assertEqual(org.own_side_counts[1][0], [0, 11])

    def test_same_kind_again_rewrites_back(self):
        org = local_org()
        org.live_one_step((1, 0, 0), 1, ate=False, hurt=True)
        # ahora la clase 0 anuncia doler por ambos lados;
        # si alimenta por la derecha, se reescribe de vuelta
        org.live_one_step((1, 0, 0), 1, ate=True, hurt=False)
        self.assertEqual(org.local_writes, 2)
        self.assertEqual(org.own_side_counts[0][0], [10, 0])
        self.assertEqual(org.own_side_counts[1][0], [12, 0])

    def test_agreeing_outcome_does_not_write(self):
        org = local_org()
        org.live_one_step((1, 0, 0), 1, ate=True, hurt=False)
        self.assertEqual(org.local_writes, 0)
        self.assertEqual(org.own_side_counts[1][0], [11, 0])

    def test_no_exit_silences_instead_of_probing(self):
        org = local_org()
        org.own_side_counts = [[[0, 10], [10, 0]],
                               [[2, 4], [10, 0]]]
        org.store.history = [4]  # direccion +1, clase 0
        org.hunger = 0.9
        self.assertEqual(org.kind_bit_bonus(1), 0.0)
        self.assertEqual(org.kind_bit_bonus(-1), 0.0)
        self.assertEqual(org.no_exit_silenced, 1)
        self.assertEqual(org.probe_steps, 0)

    def test_silence_needs_hunger_and_no_exit(self):
        org = local_org()
        org.own_side_counts = [[[0, 10], [10, 0]],
                               [[2, 4], [10, 0]]]
        org.store.history = [4]
        org.hunger = 0.4
        org.kind_bit_bonus(1)
        self.assertEqual(org.no_exit_silenced, 0)
        org.hunger = 0.9
        org.own_side_counts[1][0] = [10, 0]  # hay salida
        self.assertNotEqual(org.kind_bit_bonus(1), 0.0)
        self.assertEqual(org.no_exit_silenced, 0)

    def test_off_keeps_both_kinds_write(self):
        org = local_org(local_kind_bit=False)
        org.live_one_step((1, 0, 0), 1, ate=False, hurt=True)
        # la 149: primera clase, escritura entera de las
        # cuatro celdas, sin escritura local
        self.assertEqual(org.local_writes, 0)
        self.assertEqual(org.whole_writes, 1)
        self.assertEqual(org.own_side_counts[0],
                         [[0, 10], [10, 0]])

    def test_frozen_does_not_write_or_silence(self):
        org = local_org(learn=False)
        org.live_one_step((1, 0, 0), 1, ate=False, hurt=True)
        self.assertEqual(org.local_writes, 0)
        self.assertEqual(org.own_side_counts[1][0], [10, 0])
        org.own_side_counts = [[[0, 10], [10, 0]],
                               [[2, 4], [10, 0]]]
        org.store.history = [4]
        org.hunger = 0.9
        org.kind_bit_bonus(1)
        self.assertEqual(org.no_exit_silenced, 0)

    def test_without_kind_inert(self):
        org = LocalKindBitFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.side_kind_shares(),
                         ((0.0, 0.0), (0.0, 0.0)))
        live(org, DriftingSideKindWorld(seed=0), 200,
             revive=True)
        self.assertEqual(org.own_side_counts,
                         [[[0, 0], [0, 0]], [[0, 0], [0, 0]]])
        self.assertEqual(org.local_writes, 0)
        self.assertEqual(org.softened_writes, 0)


if __name__ == "__main__":
    unittest.main()

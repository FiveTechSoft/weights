"""Ronda 149: mezcla sentida en las dos clases."""

import unittest

from engine.nano_both_kinds_bit import (
    BothKindsBitFitnessStoreOrganism,
    BothKindsBitIdentityStoreOrganism)
from engine.nano_identity import IdentityWorld
from engine.nano_no_exit_bit import DriftingSideKindWorld
from engine.nano_relation import RelationMixtureBudgetedNanoStore
from engine.nano_relation_organism import (
    RelationIdentityStoreOrganism)
from engine.nano_softened_probe_bit import (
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


def trained(seed=0, cls=BothKindsBitIdentityStoreOrganism,
            **kwargs):
    org = cls(seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


def both_org(**kwargs):
    """Clase 0 positiva y clase 1 negativa por ambos lados."""
    org = BothKindsBitIdentityStoreOrganism(
        seed=0, epsilon=0.1, **kwargs)
    org.own_side_counts = [[[10, 0], [0, 10]],
                           [[10, 0], [0, 10]]]
    org.side_cell_confirmed = [[True, True], [True, True]]
    return org


class TestBothKinds(unittest.TestCase):
    def test_candidate_shape_is_round148_plus_both(self):
        org = BothKindsBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, SoftenedProbeBitIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.both_kinds_bit)
        self.assertTrue(org.softened_probe_bit)
        self.assertFalse(org.majority_doubt_bit)
        self.assertIsNone(org.last_contradicted_kind)
        self.assertFalse(org.both_kinds_felt)
        self.assertEqual(org.whole_writes, 0)
        self.assertEqual(org.softened_writes, 0)

    def test_off_is_round148_byte_for_byte(self):
        a = trained(1, both_kinds_bit=False)
        b = trained(1, cls=SoftenedProbeBitIdentityStoreOrganism)
        self.assertEqual(a.own_side_counts, b.own_side_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.whole_writes, 0)
        self.assertFalse(a.both_kinds_felt)

    def test_no_new_bytes_and_heir_born_without_latch(self):
        org = trained(0)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = BothKindsBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=0, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertTrue(heir.both_kinds_bit)
        self.assertIsNone(heir.last_contradicted_kind)
        self.assertFalse(heir.both_kinds_felt)
        self.assertEqual(heir.whole_writes, 0)
        self.assertEqual(heir.softened_writes, 0)
        self.assertEqual(heir.own_side_counts,
                         org.own_side_counts)

    def test_first_contradiction_writes_whole(self):
        org = both_org()
        # lo que alimentaba por la derecha duele, clase 0
        org.live_one_step((1, 0, 0), 1, ate=False, hurt=True)
        self.assertEqual(org.whole_writes, 1)
        self.assertEqual(org.softened_writes, 0)
        self.assertEqual(org.last_contradicted_kind, 0)
        self.assertFalse(org.both_kinds_felt)
        # intercambiado entero, sin partir por la mitad;
        # la celda contradicha suma el dolor sentido
        self.assertEqual(org.own_side_counts[0],
                         [[0, 10], [10, 0]])
        self.assertEqual(org.own_side_counts[1][0], [0, 11])
        self.assertEqual(org.own_side_counts[1][1], [10, 0])
        # la duda se abre y las celdas se desconfirman;
        # la contradicha se reconfirma con su desenlace
        self.assertTrue(org.contradiction_doubt)
        self.assertEqual(org.side_cell_confirmed,
                         [[False, False], [True, False]])

    def test_same_kind_again_still_writes_whole(self):
        org = both_org()
        org.live_one_step((1, 0, 0), 1, ate=False, hurt=True)
        org.side_cell_confirmed = [[True, True], [True, True]]
        # ahora la clase 0 por la derecha anuncia doler;
        # si alimenta, contradice la misma clase otra vez
        org.live_one_step((1, 0, 0), 1, ate=True, hurt=False)
        self.assertEqual(org.whole_writes, 2)
        self.assertEqual(org.softened_writes, 0)
        self.assertFalse(org.both_kinds_felt)

    def test_other_kind_arms_latch_and_writes_softened(self):
        org = both_org()
        org.live_one_step((1, 0, 0), 1, ate=False, hurt=True)
        org.side_cell_confirmed = [[True, True], [True, True]]
        # tras el intercambio entero la clase 1 por la
        # derecha anuncia alimentar; si duele, la mezcla
        # se ha sentido en las dos clases
        org.live_one_step((1, 1, 0), 1, ate=False, hurt=True)
        self.assertTrue(org.both_kinds_felt)
        self.assertEqual(org.softened_writes, 1)
        self.assertEqual(org.whole_writes, 1)
        # blando: intercambiado y a la mitad
        self.assertEqual(org.own_side_counts[0],
                         [[5, 0], [0, 5]])

    def test_latch_stays_armed(self):
        org = both_org()
        org.live_one_step((1, 0, 0), 1, ate=False, hurt=True)
        org.side_cell_confirmed = [[True, True], [True, True]]
        org.live_one_step((1, 1, 0), 1, ate=False, hurt=True)
        org.side_cell_confirmed = [[True, True], [True, True]]
        # tercera contradiccion, de la clase que sea:
        # ya es mezcla y escribe blando
        shares = org.side_kind_shares()
        kind = 0 if shares[1][0] > 0 else 1
        org.live_one_step((1, kind, 0), 1,
                          ate=shares[1][kind] < 0,
                          hurt=shares[1][kind] > 0)
        self.assertEqual(org.softened_writes, 2)
        self.assertEqual(org.whole_writes, 1)

    def test_no_exit_silences_instead_of_probing(self):
        org = both_org()
        org.own_side_counts = [[[0, 10], [10, 0]],
                               [[2, 4], [10, 0]]]
        org.store.history = [4]  # direccion +1, clase 0
        org.hunger = 0.9
        self.assertEqual(org.kind_bit_bonus(1), 0.0)
        self.assertEqual(org.kind_bit_bonus(-1), 0.0)
        self.assertEqual(org.no_exit_silenced, 1)
        self.assertEqual(org.probe_steps, 0)

    def test_silence_needs_hunger_and_no_exit(self):
        org = both_org()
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

    def test_off_keeps_softened_and_probe(self):
        org = both_org(both_kinds_bit=False)
        org.live_one_step((1, 0, 0), 1, ate=False, hurt=True)
        # la 148: blando a la primera contradiccion
        self.assertEqual(org.softened_writes, 1)
        self.assertEqual(org.whole_writes, 0)
        org.own_side_counts = [[[0, 10], [10, 0]],
                               [[2, 4], [10, 0]]]
        org.store.history = [4]
        org.hunger = 0.9
        self.assertGreater(org.kind_bit_bonus(1), 0)
        self.assertEqual(org.probe_steps, 1)

    def test_frozen_does_not_write_or_silence(self):
        org = both_org(learn=False)
        org.live_one_step((1, 0, 0), 1, ate=False, hurt=True)
        self.assertEqual(org.whole_writes, 0)
        self.assertIsNone(org.last_contradicted_kind)
        org.own_side_counts = [[[0, 10], [10, 0]],
                               [[2, 4], [10, 0]]]
        org.store.history = [4]
        org.hunger = 0.9
        org.kind_bit_bonus(1)
        self.assertEqual(org.no_exit_silenced, 0)

    def test_without_kind_inert(self):
        org = BothKindsBitFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.side_kind_shares(),
                         ((0.0, 0.0), (0.0, 0.0)))
        live(org, DriftingSideKindWorld(seed=0), 200,
             revive=True)
        self.assertEqual(org.own_side_counts,
                         [[[0, 0], [0, 0]], [[0, 0], [0, 0]]])
        self.assertEqual(org.whole_writes, 0)
        self.assertEqual(org.softened_writes, 0)
        self.assertFalse(org.both_kinds_felt)


if __name__ == "__main__":
    unittest.main()

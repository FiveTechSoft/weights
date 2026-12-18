"""Ronda 138: subir el mundo, componer clase x lado."""

import unittest

from engine.nano_identity import IdentityWorld
from engine.nano_kind_bit import KIND_BIT_WEIGHT
from engine.nano_relation import RelationMixtureBudgetedNanoStore
from engine.nano_relation_organism import (
    RelationIdentityStoreOrganism)
from engine.nano_reopening_doubt_latch import (
    ReopeningDoubtLatchIdentityStoreOrganism)
from engine.nano_side_kind_bit import (
    SideKindBitFitnessStoreOrganism,
    SideKindBitIdentityStoreOrganism, SideKindWorld)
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
    org = SideKindBitIdentityStoreOrganism(
        seed=seed, epsilon=0.1, **kwargs)
    live(org, IdentityWorld(seed=seed), 1000, revive=True)
    live(org, World(level=4, seed=seed), 1000, revive=True)
    live(org, World(level=5, seed=seed), 1000, revive=True)
    return org


class TestSideKindWorld(unittest.TestCase):
    def test_law_is_kind_by_side(self):
        # clase 0 alimenta hacia el este, envenena al oeste;
        # clase 1 al reves; ni clase ni lado solos predicen
        for kind, action, ate in ((0, 1, True), (0, -1, False),
                                  (1, 1, False), (1, -1, True)):
            world = SideKindWorld(seed=0)
            world.kind = kind
            world.spot = (world.pos + action) % world.size
            org = SideKindBitIdentityStoreOrganism(
                seed=0, epsilon=0.0)
            org.act = lambda sense, a=action: a
            world.step(org)
            self.assertEqual(org.meals, 1 if ate else 0)
            self.assertEqual(org.pains, 0 if ate else 1)

    def test_flip_inverts_law(self):
        world = SideKindWorld(seed=0, flip=True)
        world.kind = 1
        world.spot = (world.pos + 1) % world.size
        org = SideKindBitIdentityStoreOrganism(
            seed=0, epsilon=0.0)
        org.act = lambda sense: 1
        world.step(org)
        self.assertEqual(org.meals, 1)
        self.assertEqual(org.pains, 0)

    def test_sense_shape_and_respawn(self):
        world = SideKindWorld(seed=3)
        for _ in range(50):
            direction, kind, harm = world.sense()
            self.assertIn(direction, (-1, 0, 1))
            self.assertIn(kind, (0, 1))
            self.assertEqual(harm, 0)
            org = SideKindBitIdentityStoreOrganism(
                seed=3, epsilon=0.1)
            world.step(org)
            self.assertNotEqual(world.spot, world.pos)


class TestSideKindBit(unittest.TestCase):
    def test_candidate_shape_is_round137(self):
        org = SideKindBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertIsInstance(
            org, ReopeningDoubtLatchIdentityStoreOrganism)
        self.assertIsInstance(org, RelationIdentityStoreOrganism)
        self.assertTrue(org.keep_kind)
        self.assertEqual(org.alphabet, 20)
        self.assertIsInstance(
            org.store, RelationMixtureBudgetedNanoStore)
        self.assertEqual(org.store.byte_budget, 3000)
        self.assertTrue(org.kind_bit)
        self.assertTrue(org.own_kind_bit)
        self.assertTrue(org.epoch_kind_bit)
        self.assertTrue(org.epoch_bit_travels)
        self.assertTrue(org.danger_silences_bit)
        self.assertTrue(org.two_world_bits)
        self.assertTrue(org.doubt_latched_near_bit)
        self.assertTrue(org.reopening_doubt_latch)
        self.assertTrue(org.side_kind_bit)
        self.assertFalse(org.doubted_near_bit)
        self.assertEqual(org.own_side_counts,
                         [[[0, 0], [0, 0]], [[0, 0], [0, 0]]])
        self.assertEqual(org.side_epoch_resets, [[0, 0], [0, 0]])
        self.assertEqual(org.side_bit_applied, 0)
        self.assertEqual(org.side_kind_shares(),
                         ((0.0, 0.0), (0.0, 0.0)))

    def test_off_is_round137_byte_for_byte(self):
        a = trained(1, side_kind_bit=False)
        b = ReopeningDoubtLatchIdentityStoreOrganism(
            seed=1, epsilon=0.1)
        live(b, IdentityWorld(seed=1), 1000, revive=True)
        live(b, World(level=4, seed=1), 1000, revive=True)
        live(b, World(level=5, seed=1), 1000, revive=True)
        self.assertEqual(a.own_kind_counts, b.own_kind_counts)
        self.assertEqual(a.own_near_counts, b.own_near_counts)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.meals, b.meals)
        self.assertEqual(a.pains, b.pains)
        self.assertEqual(a.side_bit_applied, 0)

    def test_eight_counted_bytes_travel(self):
        org = trained(2)
        self.assertLessEqual(len(org.to_bytes()), 4096)
        heir = SideKindBitIdentityStoreOrganism.from_bytes(
            org.to_bytes(), seed=2, epsilon=0.02)
        self.assertEqual(len(heir.to_bytes()),
                         len(org.to_bytes()))
        self.assertEqual(
            heir.own_side_counts,
            [[[min(255, c) for c in pair] for pair in side]
             for side in org.own_side_counts])
        self.assertFalse(heir.danger_sensed)
        # sin la pieza, 8 bytes menos: los de la 137
        org.side_kind_bit = False
        self.assertEqual(len(org.to_bytes()) + 8,
                         len(heir.to_bytes()))

    def test_bonus_is_cell_share_rebated_by_hunger(self):
        org = SideKindBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        # oeste: clase 0 envenena, clase 1 alimenta;
        # este: al reves, como la ley del mundo nuevo
        org.own_side_counts = [[[0, 10], [10, 0]],
                               [[10, 0], [0, 10]]]
        org.hunger = 0.0
        org.store.history = [4]  # direccion +1, clase 0
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), KIND_BIT_WEIGHT)
        self.assertAlmostEqual(
            org.kind_bit_bonus(-1), -KIND_BIT_WEIGHT)
        org.store.history = [5]  # direccion +1, clase 1
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), -KIND_BIT_WEIGHT)
        org.store.history = [1]  # direccion -1, clase 1
        self.assertAlmostEqual(
            org.kind_bit_bonus(-1), KIND_BIT_WEIGHT)
        org.store.history = [0]  # direccion -1, clase 0
        self.assertAlmostEqual(
            org.kind_bit_bonus(-1), -KIND_BIT_WEIGHT)
        # el hambre rebaja la regla: x(1-hambre)
        org.hunger = 0.5
        org.store.history = [4]
        self.assertAlmostEqual(
            org.kind_bit_bonus(1), KIND_BIT_WEIGHT * 0.5)
        org.hunger = 1.0
        self.assertAlmostEqual(org.kind_bit_bonus(1), 0.0)

    def test_counting_per_cell_and_epoch_reset(self):
        org = SideKindBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.own_side_counts = [[[0, 10], [10, 0]],
                               [[10, 0], [0, 10]]]
        # comer hacia el oeste clase 0 contradice la celda:
        # su epoca se reinicia, las demas no se tocan
        org.live_one_step((-1, 0, 0), -1, True, False, 1)
        self.assertEqual(org.own_side_counts[0][0], [1, 0])
        self.assertEqual(org.side_epoch_resets,
                         [[1, 0], [0, 0]])
        self.assertEqual(org.own_side_counts[1][0], [10, 0])
        # confirmar suma sin reiniciar
        org.live_one_step((1, 0, 0), 1, True, False, 1)
        self.assertEqual(org.own_side_counts[1][0], [11, 0])
        self.assertEqual(org.side_epoch_resets,
                         [[1, 0], [0, 0]])
        # alejarse o quedarse no cuenta; sin desenlace tampoco
        org.live_one_step((1, 0, 0), -1, True, False, -1)
        org.live_one_step((1, 0, 0), 1, False, False, 1)
        self.assertEqual(org.own_side_counts[1][0], [11, 0])

    def test_danger_latch_stops_side_counting(self):
        org = SideKindBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        org.act((1, 0, 1))  # peligro sentido
        self.assertTrue(org.danger_sensed)
        org.live_one_step((1, 0, 0), 1, True, False, 1)
        self.assertEqual(org.own_side_counts,
                         [[[0, 0], [0, 0]], [[0, 0], [0, 0]]])

    def test_fresh_learns_composition(self):
        org = SideKindBitIdentityStoreOrganism(
            seed=0, epsilon=0.02)
        live(org, SideKindWorld(seed=86000), 1000)
        self.assertTrue(org.alive)
        self.assertGreater(org.meals, 60)
        shares = org.side_kind_shares()
        self.assertLess(shares[0][0], 0.0)
        self.assertGreater(shares[0][1], 0.0)
        self.assertGreater(shares[1][0], 0.0)
        self.assertLess(shares[1][1], 0.0)

    def test_berries_learn_old_signs_per_cell(self):
        org = SideKindBitIdentityStoreOrganism(
            seed=0, epsilon=0.1)
        live(org, IdentityWorld(seed=0), 1000, revive=True)
        self.assertFalse(org.danger_sensed)
        self.assertGreater(org.side_bit_applied, 0)
        shares = org.side_kind_shares()
        for side in (0, 1):
            self.assertGreater(shares[side][0], 0.0)
            self.assertLess(shares[side][1], 0.0)
        self.assertEqual(org.own_near_counts, [[0, 0], [0, 0]])

    def test_without_kind_inert(self):
        org = SideKindBitFitnessStoreOrganism(
            seed=0, epsilon=0.1)
        self.assertFalse(org.keep_kind)
        self.assertEqual(org.side_kind_shares(),
                         ((0.0, 0.0), (0.0, 0.0)))
        live(org, SideKindWorld(seed=0), 200, revive=True)
        self.assertEqual(org.own_side_counts,
                         [[[0, 0], [0, 0]], [[0, 0], [0, 0]]])
        self.assertEqual(org.side_bit_applied, 0)


if __name__ == "__main__":
    unittest.main()

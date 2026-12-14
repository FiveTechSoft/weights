"""Ronda 79: no creer al sentido cuando miente."""

import unittest

from engine.nano_trust import TrustStoreOrganism
from engine.seed_organism import World


def live(org, level, steps, seed, revive=False):
    world = World(level=level, seed=seed)
    for _ in range(steps):
        world.step(org)
        if not org.alive:
            if not revive:
                break
            org.alive = True
            org.hunger = 0.3


class TestNanoTrust(unittest.TestCase):
    def test_coarse_alphabet_is_smaller(self):
        org = TrustStoreOrganism(seed=0)
        senses = {org._sense_symbol((f, n, h))
                  for f in (-1, 0, 1) for n in (0, 1)
                  for h in (-1, 0, 1)}
        self.assertEqual(senses, set(range(9)))
        self.assertEqual(org.alphabet, 17)
        fine = TrustStoreOrganism(seed=0, coarse=False)
        self.assertEqual(fine.alphabet, 26)

    def test_lied_smell_stops_crossing_the_membrane(self):
        org = TrustStoreOrganism(seed=0, epsilon=0.0)
        # el olor dice este, moverse al este aleja: miente
        org.live_one_step((1, 0, 0), 1, False, False, approach=-1)
        self.assertEqual(org.smell_trust, 0.5)
        self.assertEqual(org._believed_dir(1), 0)
        self.assertEqual(org._sense_symbol((1, 0, 0)),
                         org._sense_symbol((0, 0, 0)))

    def test_truthful_smell_is_believed_again(self):
        org = TrustStoreOrganism(seed=0, epsilon=0.0)
        org.live_one_step((1, 0, 0), 1, False, False, approach=-1)
        # moverse contra el olor aleja: el olor decia la verdad
        org.live_one_step((1, 0, 0), -1, False, False, approach=-1)
        self.assertEqual(org.smell_trust, 1.0)
        self.assertEqual(org._believed_dir(1), 1)

    def test_trust_has_a_floor(self):
        org = TrustStoreOrganism(seed=0, epsilon=0.0)
        for _ in range(10):
            org.live_one_step((1, 0, 0), 1, False, False, approach=-1)
        self.assertEqual(org.smell_trust, 1 / 16)

    def test_no_trust_arm_always_believes(self):
        org = TrustStoreOrganism(seed=0, epsilon=0.0,
                                 trust_sense=False)
        org.live_one_step((1, 0, 0), 1, False, False, approach=-1)
        self.assertEqual(org.smell_trust, 1.0)
        self.assertEqual(org._believed_dir(1), 1)

    def test_bytes_carry_store_and_trust(self):
        org = TrustStoreOrganism(seed=3, epsilon=0.1)
        live(org, 5, 500, seed=3, revive=True)
        data = org.to_bytes()
        newborn = TrustStoreOrganism.from_bytes(data, seed=4)
        self.assertEqual(newborn.coarse, org.coarse)
        self.assertEqual(newborn.trust_sense, org.trust_sense)
        self.assertAlmostEqual(newborn.smell_trust, org.smell_trust,
                               places=2)
        self.assertEqual(newborn.store.alphabet, 17)
        self.assertGreater(
            sum(sum(row) for length in newborn.store.counts
                for row in length.values()), 0)

    def test_store_is_the_only_memory(self):
        org = TrustStoreOrganism(seed=0, epsilon=0.1)
        live(org, 4, 300, seed=0, revive=True)
        self.assertEqual(org.trace, {})
        self.assertEqual(org._recent, [])
        self.assertEqual(org._tried, set())

    def test_candidate_lives_in_lying_world(self):
        org = TrustStoreOrganism(seed=1, epsilon=0.1)
        for level in (2, 3, 4, 5):
            live(org, level, 1000, seed=1, revive=True)
        newborn = TrustStoreOrganism.from_bytes(
            org.to_bytes(), seed=1, epsilon=0.02)
        live(newborn, 5, 1000, seed=55001)
        self.assertTrue(newborn.alive)
        self.assertGreater(newborn.meals, 20)


if __name__ == "__main__":
    unittest.main()

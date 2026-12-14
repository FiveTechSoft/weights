"""Ronda 78: el almacen aprende a vivir, jugar guardar heredar."""

import unittest

from engine.nano_organism import (
    ALPHABET,
    StoreOrganism,
    action_symbol,
    outcome_symbol,
    sense_symbol,
)
from engine.seed_organism import World


def live(org, level, steps, seed, revive=False):
    world = World(level=level, seed=seed)
    deaths = 0
    for _ in range(steps):
        world.step(org)
        if not org.alive:
            deaths += 1
            if not revive:
                break
            org.alive = True
            org.hunger = 0.3
    return deaths


class TestNanoOrganism(unittest.TestCase):
    def test_symbols_cover_the_membrane(self):
        senses = {sense_symbol((f, n, h))
                  for f in (-1, 0, 1) for n in (0, 1) for h in (-1, 0, 1)}
        self.assertEqual(senses, set(range(18)))
        self.assertEqual({action_symbol(a) for a in (-1, 0, 1)},
                         {18, 19, 20})
        self.assertEqual(outcome_symbol(True, False, 1), 21)
        self.assertEqual(outcome_symbol(False, True, -1), 22)
        self.assertEqual(outcome_symbol(False, False, 1), 23)
        self.assertEqual(outcome_symbol(False, False, -1), 24)
        self.assertEqual(outcome_symbol(False, False, 0), 25)
        self.assertEqual(ALPHABET, 26)

    def test_store_is_the_only_memory(self):
        org = StoreOrganism(seed=0, epsilon=0.0)
        live(org, 2, 200, seed=0, revive=True)
        self.assertEqual(org.trace, {})
        self.assertEqual(org._recent, [])
        self.assertEqual(org._tried, set())
        self.assertGreater(sum(sum(row) for length in org.store.counts
                               for row in length.values()), 0)

    def test_act_chooses_announced_best_outcome(self):
        org = StoreOrganism(seed=0, epsilon=0.0)
        # tras sentir comida al este y moverse al este, siempre comio
        sense = (1, 1, 0)
        for _ in range(60):
            org._see(sense_symbol(sense))
            org._see(action_symbol(1))
            org._see(outcome_symbol(True, False, 1))
            org._see(sense_symbol(sense))
            org._see(action_symbol(-1))
            org._see(outcome_symbol(False, False, -1))
        self.assertEqual(org.act(sense), 1)

    def test_frozen_uses_bytes_without_learning(self):
        org = StoreOrganism(seed=0, epsilon=0.1)
        live(org, 2, 500, seed=0, revive=True)
        data = org.to_bytes()
        frozen = StoreOrganism.from_bytes(data, seed=1, learn=False)
        before = [dict((ctx, list(row)) for ctx, row in length.items())
                  for length in frozen.store.counts]
        live(frozen, 2, 200, seed=1, revive=True)
        after = [dict((ctx, list(row)) for ctx, row in length.items())
                 for length in frozen.store.counts]
        self.assertEqual(before, after)

    def test_newborn_inherits_and_lives(self):
        org = StoreOrganism(seed=0, epsilon=0.1)
        for level in (2, 3, 4, 5):
            live(org, level, 1000, seed=0, revive=True)
        data = org.to_bytes()
        self.assertLessEqual(len(data), 8192)
        newborn = StoreOrganism.from_bytes(data, seed=0, epsilon=0.02)
        live(newborn, 4, 1000, seed=54000)
        fresh = StoreOrganism(seed=0, epsilon=0.02)
        live(fresh, 4, 1000, seed=54000)
        # limite medido en la demo, fijado sin maquillar
        self.assertTrue(newborn.alive)
        self.assertGreater(newborn.meals, fresh.meals)


if __name__ == "__main__":
    unittest.main()

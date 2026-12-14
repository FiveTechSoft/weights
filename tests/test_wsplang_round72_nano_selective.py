"""Ronda 72: olvido selectivo (solo decae lo desmentido)."""

import math
import random
import unittest

from engine.nano_selective import SelectiveNanoStore
from engine.nano_store import NanoStore


def paso(step, start, n):
    out, x = [], start
    for _ in range(n):
        out.append(x)
        x = (x + step) % 10
    return out


def rec2(a, b, n):
    out = []
    for _ in range(n):
        out.append(a)
        a, b = b, (a + b) % 10
    return out


class TestNanoSelective(unittest.TestCase):
    def test_nothing_decays_without_contradiction(self):
        store = SelectiveNanoStore().learn(paso(1, 0, 1500))
        self.assertEqual(store.decays, 0)
        nano = NanoStore().learn(paso(1, 0, 1500))
        self.assertEqual(store.predict([3]), nano.predict([3]))

    def test_nothing_decays_in_random(self):
        rng = random.Random(7)
        store = SelectiveNanoStore().learn(
            [rng.randrange(10) for _ in range(1500)])
        self.assertEqual(store.decays, 0)

    def test_contradicted_row_halves_uncontradicted_kept(self):
        store = SelectiveNanoStore().learn(paso(1, 0, 1500))
        before = {ctx: sum(row) for ctx, row in store.counts[1].items()}
        store.history = [5]
        store.observe(9)  # tras 5 la ley decia 6; llega 9
        self.assertLess(sum(store.counts[1][(5,)]), before[(5,)])
        self.assertEqual(sum(store.counts[1][(3,)]), before[(3,)])

    def test_rule_confidence_decays_without_deleting(self):
        store = SelectiveNanoStore().learn(paso(1, 0, 1500))
        self.assertIn((5,), store.rules)
        conf = store.rule_confidence[(5,)]
        store.history = [5]
        store.observe(9)
        self.assertIn((5,), store.rules)
        self.assertAlmostEqual(store.rule_confidence[(5,)], conf / 2)

    def test_manual_edit_does_not_decay(self):
        store = SelectiveNanoStore().learn(paso(1, 0, 1500))
        store.edit_rule((5,), 6)
        store.history = [5]
        store.observe(9)
        self.assertEqual(store.rule_confidence[(5,)], 0.95)
        dist = store.predict([5])
        self.assertEqual(max(range(10), key=lambda s: dist[s]), 6)

    def test_serialization_roundtrip(self):
        store = SelectiveNanoStore().learn(rec2(3, 4, 1500))
        back = SelectiveNanoStore.from_bytes(store.to_bytes())
        # int8: la prediccion reconstruida es aproximada, no identica
        for got, want in zip(back.predict([3, 4]), store.predict([3, 4])):
            self.assertAlmostEqual(got, want, places=2)
        self.assertLess(store.size_bytes(), 3000)

    def test_live_return_better_than_nano69(self):
        # A paso, B rec2, vuelta con otra ley: lo selectivo adapta mas
        rng = random.Random(9000)
        a = paso(rng.choice([1, 2, 3, 7]), rng.randrange(10), 1500)
        b = rec2(rng.randrange(10), rng.randrange(10), 1500)
        a2 = paso(rng.choice([1, 2, 3, 7]), rng.randrange(10), 500)
        nano = NanoStore().learn(a)
        nano.learn(b)
        total = 0.0
        for symbol in a2:
            dist = nano.predict(nano.history[-3:])
            total += -math.log2(max(dist[symbol], 1e-12))
            nano.observe(symbol)
        live_nano = total / len(a2)
        sel = SelectiveNanoStore().learn(a)
        sel.learn(b)
        live_sel = sel.live_surprise_bits(a2)
        self.assertGreater(sel.decays, 0)
        self.assertLess(live_sel, live_nano)


if __name__ == "__main__":
    unittest.main()

"""Ronda 71: olvido que cura (decaimiento por fila y reinicio por sorpresa)."""

import random
import unittest

from engine.nano_forgetting import ForgettingNanoStore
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


class TestNanoForgetting(unittest.TestCase):
    def test_decay_caps_row_support(self):
        store = ForgettingNanoStore(reset_window=0).learn(paso(1, 0, 1500))
        for length in range(store.max_context + 1):
            for row in store.counts[length].values():
                self.assertLessEqual(sum(row), store.decay_cap + 1)

    def test_no_reset_while_learning_from_zero(self):
        # sorpresa alta sin haber aprendido es ignorancia, no cambio
        store = ForgettingNanoStore(decay_cap=0).learn(rec2(6, 1, 1500))
        self.assertEqual(store.resets, 0)

    def test_reset_fires_when_world_changes(self):
        store = ForgettingNanoStore().learn(paso(1, 0, 1500))
        store.learn(rec2(3, 4, 1500))
        self.assertGreaterEqual(store.resets, 1)

    def test_manual_rule_survives_reset(self):
        store = ForgettingNanoStore().learn(paso(1, 0, 1500))
        store.edit_rule((1, 2), 9)
        store.learn(rec2(3, 4, 1500))
        self.assertGreaterEqual(store.resets, 1)
        self.assertEqual(store.rules[(1, 2)], 9)
        dist = store.predict((1, 2))
        self.assertEqual(max(range(10), key=lambda s: dist[s]), 9)

    def test_serialization_roundtrip(self):
        store = ForgettingNanoStore().learn(rec2(2, 5, 1500))
        frozen = ForgettingNanoStore.from_bytes(store.to_bytes())
        stream = rec2(2, 5, 2000)[1500:]
        self.assertAlmostEqual(
            frozen.surprise_bits(stream, (1, 2, 3)),
            store.surprise_bits(stream, (1, 2, 3)), places=1)
        self.assertLess(store.size_bytes(), 3000)

    def test_live_return_adapts_better_than_no_forgetting(self):
        rng = random.Random(9000)
        a = paso(rng.choice([1, 2, 3, 7]), rng.randrange(10), 1500)
        b = rec2(rng.randrange(10), rng.randrange(10), 1500)
        a2 = paso(rng.choice([1, 2, 3, 7]), rng.randrange(10), 500)
        plain = NanoStore().learn(a)
        plain.learn(b)
        live_plain = 0.0
        import math
        for symbol in a2:
            dist = plain.predict(plain.history[-3:])
            live_plain += -math.log2(max(dist[symbol], 1e-12))
            plain.observe(symbol)
        live_plain /= len(a2)
        forgetting = ForgettingNanoStore().learn(a)
        forgetting.learn(b)
        self.assertLess(forgetting.live_surprise_bits(a2), live_plain)

    def test_random_world_does_not_invent_order(self):
        rng = random.Random(1234)
        stream = [rng.randrange(10) for _ in range(2000)]
        store = ForgettingNanoStore().learn(stream[:1500])
        frozen = ForgettingNanoStore.from_bytes(store.to_bytes())
        self.assertGreater(frozen.surprise_bits(stream[1500:], (1, 2, 3)),
                           3.0)


if __name__ == "__main__":
    unittest.main()

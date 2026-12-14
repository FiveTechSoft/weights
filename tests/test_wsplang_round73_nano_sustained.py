"""Ronda 73: decaer lo mezclado cuando la sorpresa se sostiene."""

import random
import unittest

from engine.nano_selective import SelectiveNanoStore
from engine.nano_sustained import SustainedNanoStore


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


def mixed_store():
    """Fila (5,) mezclada: anuncia 6 con precision 0,6 y soporte 100."""
    store = SustainedNanoStore()
    store.counts[1][(5,)] = [0, 0, 0, 0, 0, 0, 60, 40, 0, 0]
    return store


class TestNanoSustained(unittest.TestCase):
    def test_mixed_row_decays_only_when_sustained(self):
        store = mixed_store()
        store.history = [5]
        store.observe(7)  # primera contradiccion: sorpresa aislada
        self.assertEqual(store.mixed_decays, 0)
        self.assertEqual(store.counts[1][(5,)][6], 60)
        store.history = [5]
        store.observe(7)  # segunda seguida: se sostiene, decae el 6
        self.assertEqual(store.mixed_decays, 1)
        self.assertLess(store.counts[1][(5,)][6], 60)
        # la otra epoca se conserva: el conteo del 7 no decae
        self.assertGreaterEqual(store.counts[1][(5,)][7], 40)

    def test_confirmation_resets_streak(self):
        store = mixed_store()
        for symbol in (7, 6, 7):  # contradice, confirma, contradice
            store.history = [5]
            store.observe(symbol)
        self.assertEqual(store.mixed_decays, 0)

    def test_no_decay_below_mixed_floor(self):
        store = SustainedNanoStore()
        store.counts[1][(5,)] = [10] * 10  # precision 0,1: nadie manda
        for _ in range(5):
            store.history = [5]
            store.observe(7)
        self.assertEqual(store.mixed_decays, 0)

    def test_nothing_decays_in_random(self):
        rng = random.Random(7)
        store = SustainedNanoStore().learn(
            [rng.randrange(10) for _ in range(1500)])
        self.assertEqual(store.decays, 0)
        self.assertEqual(store.mixed_decays, 0)

    def test_nothing_decays_without_contradiction(self):
        store = SustainedNanoStore().learn(paso(1, 0, 1500))
        self.assertEqual(store.decays, 0)
        sel = SelectiveNanoStore().learn(paso(1, 0, 1500))
        self.assertEqual(store.predict([3]), sel.predict([3]))

    def test_manual_edit_does_not_decay(self):
        store = SustainedNanoStore().learn(paso(1, 0, 1500))
        store.edit_rule((5,), 6)
        store.history = [5]
        store.observe(9)
        self.assertEqual(store.rule_confidence[(5,)], 0.95)
        dist = store.predict([5])
        self.assertEqual(max(range(10), key=lambda s: dist[s]), 6)

    def test_serialization_roundtrip(self):
        store = SustainedNanoStore().learn(rec2(3, 4, 1500))
        back = SustainedNanoStore.from_bytes(store.to_bytes())
        for got, want in zip(back.predict([3, 4]), store.predict([3, 4])):
            self.assertAlmostEqual(got, want, places=2)
        self.assertLess(store.size_bytes(), 3000)

    def test_live_return_better_than_selective72(self):
        # A paso, B rec2, vuelta con otra ley: lo mezclado decae y adapta
        rng = random.Random(9000)
        a = paso(rng.choice([1, 2, 3, 7]), rng.randrange(10), 1500)
        b = rec2(rng.randrange(10), rng.randrange(10), 1500)
        a2 = paso(rng.choice([1, 2, 3, 7]), rng.randrange(10), 500)
        sel = SelectiveNanoStore().learn(a)
        sel.learn(b)
        live_sel = sel.live_surprise_bits(a2)
        sus = SustainedNanoStore().learn(a)
        sus.learn(b)
        live_sus = sus.live_surprise_bits(a2)
        self.assertGreater(sus.mixed_decays, 0)
        self.assertLess(live_sus, live_sel)


if __name__ == "__main__":
    unittest.main()

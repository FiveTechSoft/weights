"""Ronda 75: confianza por longitud, ancla corta, reinicio selectivo."""

import random
import unittest

from engine.nano_length import LengthTrustNanoStore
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


def long_row_store(**kwargs):
    """Filas largas seguras: (4,5) y (3,4,5) anuncian 6."""
    store = LengthTrustNanoStore(**kwargs)
    store.counts[2][(4, 5)] = [0, 0, 0, 0, 0, 0, 90, 10, 0, 0]
    store.counts[3][(3, 4, 5)] = [0, 0, 0, 0, 0, 0, 90, 10, 0, 0]
    store.counts[1][(5,)] = [0, 0, 0, 0, 0, 0, 90, 10, 0, 0]
    return store


def contradict(store, times, symbol=7):
    for _ in range(times):
        store.history = [3, 4, 5]
        store.observe(symbol)


class TestNanoLength(unittest.TestCase):
    def test_long_trust_halves_on_contradiction_anchor_holds(self):
        store = long_row_store()
        contradict(store, 2)
        self.assertEqual(store.length_trust[2], 0.25)
        self.assertEqual(store.length_trust[3], 0.25)
        self.assertEqual(store.length_trust[1], 1.0)  # el ancla
        self.assertEqual(store.length_trust[0], 1.0)

    def test_confirmation_recovers_trust(self):
        store = long_row_store()
        contradict(store, 2)
        store.history = [3, 4, 5]
        store.observe(6)  # el mundo confirma la mirada larga
        self.assertEqual(store.length_trust[3], 0.5)
        store.history = [3, 4, 5]
        store.observe(6)
        self.assertEqual(store.length_trust[3], 1.0)

    def test_trust_floor(self):
        store = long_row_store()
        contradict(store, 10)
        self.assertEqual(store.length_trust[3], 1 / 16)

    def test_no_anchor_punishes_length_one(self):
        store = long_row_store(anchor=False)
        contradict(store, 2)
        self.assertEqual(store.length_trust[1], 0.25)

    def test_trust_downweights_long_prediction(self):
        store = long_row_store()
        before = store.predict([3, 4, 5])[6]
        contradict(store, 4)
        after = store.predict([3, 4, 5])[6]
        self.assertLess(after, before)

    def test_context_reset_clears_mixed_row(self):
        store = LengthTrustNanoStore(context_reset=True)
        store.counts[1][(5,)] = [0, 0, 0, 0, 0, 0, 60, 40, 0, 0]
        store.rules[(5,)] = 6
        store.rule_confidence[(5,)] = 0.6
        for _ in range(2):
            store.history = [5]
            store.observe(7)
        self.assertEqual(store.resets, 1)
        self.assertNotIn((5,), store.rules)
        # solo queda lo observado tras el reinicio
        self.assertLessEqual(sum(store.counts[1][(5,)]), 1)

    def test_nothing_drops_in_random(self):
        rng = random.Random(7)
        store = LengthTrustNanoStore().learn(
            [rng.randrange(10) for _ in range(1500)])
        self.assertEqual(store.trust_drops, 0)
        self.assertEqual(store.length_trust, [1.0, 1.0, 1.0, 1.0])

    def test_manual_edit_rules_absolute(self):
        store = LengthTrustNanoStore().learn(paso(1, 0, 1500))
        store.edit_rule((5,), 6)
        contradict(store, 4, symbol=9)
        dist = store.predict([5])
        self.assertEqual(max(range(10), key=lambda s: dist[s]), 6)
        self.assertEqual(store.rule_confidence[(5,)], 0.95)

    def test_serialization_roundtrip_trust_counted(self):
        store = LengthTrustNanoStore().learn(rec2(3, 4, 1500))
        contradict(store, 2)
        data = store.to_bytes()
        back = LengthTrustNanoStore.from_bytes(data)
        self.assertEqual(back.length_trust[3], store.length_trust[3])
        for got, want in zip(back.predict([3, 4]), store.predict([3, 4])):
            self.assertAlmostEqual(got, want, places=2)

    def test_anchor_hurts_live_return_no_anchor_helps(self):
        # limite medido en la demo: el ancla corta tambien es de la
        # epoca vieja; sin ancla, todas las longitudes pierden voto y
        # la mezcla se reequilibra. Se fija el resultado, no se maquilla.
        rng = random.Random(9000)
        a = paso(rng.choice([1, 2, 3, 7]), rng.randrange(10), 1500)
        b = rec2(rng.randrange(10), rng.randrange(10), 1500)
        a2 = paso(rng.choice([1, 2, 3, 7]), rng.randrange(10), 500)
        sus = SustainedNanoStore().learn(a)
        sus.learn(b)
        live_sus = sus.live_surprise_bits(a2)
        cand = LengthTrustNanoStore().learn(a)
        cand.learn(b)
        live_cand = cand.live_surprise_bits(a2)
        self.assertGreater(cand.trust_drops, 0)
        self.assertGreater(live_cand, live_sus)
        all_lengths = LengthTrustNanoStore(anchor=False).learn(a)
        all_lengths.learn(b)
        self.assertLess(all_lengths.live_surprise_bits(a2), live_sus)


if __name__ == "__main__":
    unittest.main()

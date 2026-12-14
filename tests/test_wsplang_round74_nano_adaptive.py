"""Ronda 74: decaer mas fuerte con la racha, o que decaiga el voto."""

import random
import unittest

from engine.nano_adaptive import AdaptiveNanoStore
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


def mixed_store(**kwargs):
    """Fila (5,) mezclada: anuncia 6 con precision 0,6 y soporte 100."""
    store = AdaptiveNanoStore(**kwargs)
    store.counts[1][(5,)] = [0, 0, 0, 0, 0, 0, 60, 40, 0, 0]
    return store


def contradict(store, times):
    for _ in range(times):
        store.history = [5]
        store.observe(7)


class TestNanoAdaptive(unittest.TestCase):
    def test_strong_decays_more_as_streak_grows(self):
        # anuncia 6 con precision 0,79: tras decaer sigue mezclada
        plain = mixed_store()
        plain.counts[1][(5,)] = [0, 0, 0, 0, 0, 0, 79, 21, 0, 0]
        contradict(plain, 3)  # racha 2 y 3: /2 y /2 como la 73
        strong = mixed_store(strong=True)
        strong.counts[1][(5,)] = [0, 0, 0, 0, 0, 0, 79, 21, 0, 0]
        contradict(strong, 3)  # racha 2: /2; racha 3: /4
        self.assertLess(strong.counts[1][(5,)][6],
                        plain.counts[1][(5,)][6])
        # la otra epoca se conserva en ambos
        self.assertGreaterEqual(strong.counts[1][(5,)][7], 21)

    def test_row_confidence_decays_without_touching_counts(self):
        store = mixed_store(row_confidence=True)
        contradict(store, 3)
        self.assertEqual(store.conf_decays, 2)
        self.assertEqual(store.row_conf((5,)), 0.25)
        # conteos intactos salvo el 7 observado tres veces
        self.assertEqual(store.counts[1][(5,)][6], 60)
        self.assertEqual(store.counts[1][(5,)][7], 43)

    def test_confirmation_recovers_row_confidence(self):
        store = mixed_store(row_confidence=True)
        contradict(store, 3)
        self.assertEqual(store.row_conf((5,)), 0.25)
        store.history = [5]
        store.observe(6)  # el mundo confirma: recupera voto
        self.assertEqual(store.row_conf((5,)), 0.5)
        store.history = [5]
        store.observe(6)
        self.assertEqual(store.row_conf((5,)), 1.0)

    def test_row_confidence_downweights_prediction(self):
        store = mixed_store(row_confidence=True)
        before = store.predict([5])[6]
        contradict(store, 4)
        after = store.predict([5])[6]
        self.assertLess(after, before)

    def test_nothing_decays_in_random(self):
        rng = random.Random(7)
        store = AdaptiveNanoStore(strong=True, row_confidence=True).learn(
            [rng.randrange(10) for _ in range(1500)])
        self.assertEqual(store.decays, 0)
        self.assertEqual(store.conf_decays, 0)

    def test_manual_edit_does_not_decay(self):
        store = AdaptiveNanoStore(row_confidence=True).learn(
            paso(1, 0, 1500))
        store.edit_rule((5,), 6)
        store.history = [5]
        store.observe(9)
        self.assertEqual(store.rule_confidence[(5,)], 0.95)
        dist = store.predict([5])
        self.assertEqual(max(range(10), key=lambda s: dist[s]), 6)

    def test_serialization_roundtrip_counts_confidence_bytes(self):
        store = AdaptiveNanoStore(row_confidence=True).learn(
            rec2(3, 4, 1500))
        data = store.to_bytes()
        back = AdaptiveNanoStore.from_bytes(data)
        self.assertTrue(back.row_confidence)
        for got, want in zip(back.predict([3, 4]), store.predict([3, 4])):
            self.assertAlmostEqual(got, want, places=2)
        plain = AdaptiveNanoStore().learn(rec2(3, 4, 1500))
        # la confianza de fila se paga en bytes, declarado
        self.assertGreater(store.size_bytes(), plain.size_bytes())

    def test_live_return_not_worse_than_sustained73(self):
        rng = random.Random(9000)
        a = paso(rng.choice([1, 2, 3, 7]), rng.randrange(10), 1500)
        b = rec2(rng.randrange(10), rng.randrange(10), 1500)
        a2 = paso(rng.choice([1, 2, 3, 7]), rng.randrange(10), 500)
        sus = SustainedNanoStore().learn(a)
        sus.learn(b)
        live_sus = sus.live_surprise_bits(a2)
        cand = AdaptiveNanoStore(row_confidence=True).learn(a)
        cand.learn(b)
        live_cand = cand.live_surprise_bits(a2)
        self.assertGreater(cand.conf_decays, 0)
        self.assertLessEqual(live_cand, live_sus + 0.05)


if __name__ == "__main__":
    unittest.main()

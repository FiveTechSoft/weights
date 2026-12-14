"""Ronda 76: reeducar la mirada corta desmentida, peso extra acotado."""

import random
import unittest

from engine.nano_length import LengthTrustNanoStore
from engine.nano_relearn import RelearnNanoStore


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


def short_row_store(**kwargs):
    """Fila corta segura: tras 5 viene 6 (90 de 100)."""
    store = RelearnNanoStore(**kwargs)
    store.counts[1][(5,)] = [0, 0, 0, 0, 0, 0, 90, 10, 0, 0]
    return store


class TestNanoRelearn(unittest.TestCase):
    def test_no_anchor_by_default(self):
        store = short_row_store()
        store.history = [5]
        store.observe(7)  # desmiente la mirada corta
        self.assertEqual(store.length_trust[1], 0.5)

    def test_new_symbol_weighs_more_when_trust_fell(self):
        store = short_row_store()
        store.history = [5]
        store.observe(7)
        # fila segura partida por la mitad (10 -> 5) y el simbolo
        # nuevo pesa 2 con confianza 1/2: 5 + 2
        self.assertEqual(store.counts[1][(5,)][7], 7)
        self.assertEqual(store.fast_extra, 1)

    def test_weight_capped_at_four(self):
        store = short_row_store()
        for _ in range(6):
            store.history = [5]
            store.observe(7)
        self.assertEqual(store._increment(1), 4)
        self.assertEqual(store._increment(2), 1)  # solo la corta

    def test_strong_cap_sixteen(self):
        store = short_row_store(fast_cap=16)
        store.length_trust[1] = 1 / 16  # suelo de confianza
        self.assertEqual(store._increment(1), 16)
        store.length_trust[1] = 0.5
        self.assertEqual(store._increment(1), 2)

    def test_fast_all_weights_long_rows_too(self):
        store = RelearnNanoStore(fast_lengths=(1, 2, 3))
        store.counts[2][(4, 5)] = [0, 0, 0, 0, 0, 0, 90, 10, 0, 0]
        store.history = [4, 5]
        store.observe(7)
        self.assertEqual(store.counts[2][(4, 5)][7], 7)  # 5 + 2

    def test_nothing_extra_in_random(self):
        rng = random.Random(7)
        store = RelearnNanoStore().learn(
            [rng.randrange(10) for _ in range(1500)])
        self.assertEqual(store.fast_extra, 0)
        self.assertEqual(store.length_trust, [1.0, 1.0, 1.0, 1.0])

    def test_manual_edit_rules_absolute(self):
        store = RelearnNanoStore().learn(paso(1, 0, 1500))
        store.edit_rule((5,), 6)
        for _ in range(4):
            store.history = [5]
            store.observe(9)
        dist = store.predict([5])
        self.assertEqual(max(range(10), key=lambda s: dist[s]), 6)
        self.assertEqual(store.rule_confidence[(5,)], 0.95)

    def test_serialization_roundtrip_trust_counted(self):
        store = RelearnNanoStore().learn(rec2(3, 4, 1500))
        data = store.to_bytes()
        back = RelearnNanoStore.from_bytes(data)
        self.assertEqual(back.length_trust, store.length_trust)
        self.assertFalse(back.anchor)
        for got, want in zip(back.predict([3, 4]), store.predict([3, 4])):
            self.assertAlmostEqual(got, want, places=2)

    def test_short_only_barely_helps_fast_all_helps_return(self):
        # limite medido en la demo: reeducar solo la corta apenas
        # mueve la vuelta; en todas las longitudes si acelera, a
        # precio de bytes. Se fija el resultado, no se maquilla.
        rng = random.Random(9000)
        a = paso(rng.choice([1, 2, 3, 7]), rng.randrange(10), 1500)
        b = rec2(rng.randrange(10), rng.randrange(10), 1500)
        a2 = paso(rng.choice([1, 2, 3, 7]), rng.randrange(10), 500)
        base = LengthTrustNanoStore(anchor=False).learn(a)
        base.learn(b)
        live_base = base.live_surprise_bits(a2)
        cand = RelearnNanoStore().learn(a)
        cand.learn(b)
        live_cand = cand.live_surprise_bits(a2)
        self.assertGreater(cand.fast_extra, 0)
        self.assertLess(abs(live_cand - live_base), 0.05)
        fast_all = RelearnNanoStore(fast_lengths=(1, 2, 3)).learn(a)
        fast_all.learn(b)
        self.assertLess(fast_all.live_surprise_bits(a2), live_cand)


if __name__ == "__main__":
    unittest.main()

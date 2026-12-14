"""Ronda 77: podar por visitas, el peso no compra sitio."""

import random
import unittest

from engine.nano_pruned import PrunedRelearnNanoStore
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


class TestNanoPruned(unittest.TestCase):
    def test_fast_all_by_default(self):
        store = PrunedRelearnNanoStore()
        self.assertEqual(store.fast_lengths, (1, 2, 3))
        self.assertFalse(store.anchor)

    def test_visit_counts_once_whatever_the_weight(self):
        store = PrunedRelearnNanoStore()
        store.counts[1][(5,)] = [0, 0, 0, 0, 0, 0, 90, 10, 0, 0]
        store.history = [5]
        store.observe(7)  # desmiente: lo nuevo pesa 2
        self.assertEqual(store.counts[1][(5,)][7], 7)  # 5 + 2
        self.assertEqual(store.visits[1][(5,)], 1)  # una visita

    def test_inflated_support_does_not_buy_a_row(self):
        store = PrunedRelearnNanoStore()
        # soporte pesado 40 pero solo 5 visitas: se poda
        store.counts[3][(1, 2, 3)] = [40] + [0] * 9
        store.visits[3][(1, 2, 3)] = 5
        kept = {(length, ctx) for length, ctx, _ in store._kept_rows()}
        self.assertNotIn((3, (1, 2, 3)), kept)
        # el mismo soporte en fast_all si se guardaba
        fast = RelearnNanoStore(fast_lengths=(1, 2, 3))
        fast.counts[3][(1, 2, 3)] = [40] + [0] * 9
        kept_fast = {(length, ctx) for length, ctx, _ in fast._kept_rows()}
        self.assertIn((3, (1, 2, 3)), kept_fast)

    def test_visits_and_precision_clause_keep_rows(self):
        store = PrunedRelearnNanoStore()
        store.counts[3][(1, 2, 3)] = [8] + [0] * 9  # precision 1
        store.visits[3][(1, 2, 3)] = 8
        store.counts[3][(4, 5, 6)] = [8, 8] + [0] * 8  # precision 0,5
        store.visits[3][(4, 5, 6)] = 16
        kept = {(length, ctx) for length, ctx, _ in store._kept_rows()}
        self.assertIn((3, (1, 2, 3)), kept)
        self.assertIn((3, (4, 5, 6)), kept)

    def test_strict_prunes_precision_clause(self):
        store = PrunedRelearnNanoStore(prune_strict=True)
        store.counts[3][(1, 2, 3)] = [8] + [0] * 9
        store.visits[3][(1, 2, 3)] = 8
        kept = {(length, ctx) for length, ctx, _ in store._kept_rows()}
        self.assertNotIn((3, (1, 2, 3)), kept)

    def test_nothing_extra_in_random(self):
        rng = random.Random(7)
        store = PrunedRelearnNanoStore().learn(
            [rng.randrange(10) for _ in range(1500)])
        self.assertEqual(store.fast_extra, 0)
        self.assertEqual(store.length_trust, [1.0, 1.0, 1.0, 1.0])

    def test_manual_edit_rules_absolute(self):
        store = PrunedRelearnNanoStore().learn(paso(1, 0, 1500))
        store.edit_rule((5,), 6)
        for _ in range(4):
            store.history = [5]
            store.observe(9)
        dist = store.predict([5])
        self.assertEqual(max(range(10), key=lambda s: dist[s]), 6)
        self.assertEqual(store.rule_confidence[(5,)], 0.95)

    def test_serialization_roundtrip_and_reserialize(self):
        store = PrunedRelearnNanoStore().learn(rec2(3, 4, 1500))
        data = store.to_bytes()
        back = PrunedRelearnNanoStore.from_bytes(data)
        self.assertEqual(back.length_trust, store.length_trust)
        self.assertFalse(back.anchor)
        for got, want in zip(back.predict([3, 4]), store.predict([3, 4])):
            self.assertAlmostEqual(got, want, places=2)
        # re-serializar conserva las filas guardadas
        self.assertEqual(len(back.to_bytes()), len(data))

    def test_pruning_by_visits_saves_bytes_keeps_return(self):
        # limite medido en la demo: misma vuelta viva que fast_all
        # (la poda solo actua al serializar) y menos bytes en
        # familias ruidosas. Se fija el resultado, no se maquilla.
        rng = random.Random(9000)
        a = paso(rng.choice([1, 2, 3, 7]), rng.randrange(10), 1500)
        b = rec2(rng.randrange(10), rng.randrange(10), 1500)
        a2 = paso(rng.choice([1, 2, 3, 7]), rng.randrange(10), 500)
        cand = PrunedRelearnNanoStore().learn(a)
        cand.learn(b)
        fast = RelearnNanoStore(fast_lengths=(1, 2, 3)).learn(a)
        fast.learn(b)
        self.assertAlmostEqual(cand.live_surprise_bits(a2),
                               fast.live_surprise_bits(a2), places=9)
        # familia ruidosa: el peso guardaba filas, las visitas no
        rng = random.Random(2000)
        trans = {i: rng.randrange(10) for i in range(10)}
        x, stream = rng.randrange(10), []
        for _ in range(1500):
            stream.append(x)
            x = trans[x] if rng.random() < 0.85 else rng.randrange(10)
        cand2 = PrunedRelearnNanoStore().learn(stream)
        fast2 = RelearnNanoStore(fast_lengths=(1, 2, 3)).learn(stream)
        self.assertLess(cand2.size_bytes(), fast2.size_bytes())


if __name__ == "__main__":
    unittest.main()

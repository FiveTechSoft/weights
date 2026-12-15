"""Ronda 100: el umbral de poda escala con la longitud."""

import random
import unittest

from engine.nano_scaled_prune import ScaledPruneSparseNanoStore
from engine.nano_sparse import SparsePrunedNanoStore

A = 32
FAST = (1, 2, 3, 4, 5, 6)


def markov2_stream(seed, n):
    rng = random.Random(seed)
    trans = {(i, j): rng.randrange(A) for i in range(A) for j in range(A)}
    x = [rng.randrange(A), rng.randrange(A)]
    out = []
    for _ in range(n):
        out.append(x[-1])
        nxt = trans[(x[-2], x[-1])]
        x.append(rng.randrange(A) if rng.random() < 0.10 else nxt)
    return out


def candidate(**kw):
    return ScaledPruneSparseNanoStore(
        alphabet=A, max_context=6, fast_lengths=FAST, **kw)


class TestScaledPrune100(unittest.TestCase):
    def test_thresholds_halve_beyond_three_with_floor_two(self):
        store = candidate()
        self.assertEqual(store._thresholds(0), (16, 8))
        self.assertEqual(store._thresholds(3), (16, 8))
        self.assertEqual(store._thresholds(4), (8, 4))
        self.assertEqual(store._thresholds(5), (4, 2))
        self.assertEqual(store._thresholds(6), (2, 2))

    def test_strong_and_alphabet_thresholds(self):
        strong = candidate(prune_scale="strong")
        self.assertEqual(strong._thresholds(4), (4, 2))
        self.assertEqual(strong._thresholds(6), (1, 1))
        alpha = candidate(prune_scale="alphabet")
        self.assertEqual(alpha._thresholds(1), (5, 3))
        self.assertEqual(alpha._thresholds(6), (5, 3))
        self.assertEqual(
            ScaledPruneSparseNanoStore(
                prune_scale="alphabet")._thresholds(3), (16, 8))

    def test_unknown_scale_rejected(self):
        with self.assertRaises(ValueError):
            candidate(prune_scale="nope")

    def test_alphabet10_context3_identical_to_round99(self):
        rng = random.Random(7)
        stream = [rng.randrange(10) for _ in range(1500)]
        base = SparsePrunedNanoStore().learn(stream)
        cand = ScaledPruneSparseNanoStore().learn(stream)
        self.assertEqual(cand.to_bytes(), base.to_bytes())

    def test_long_rows_rescued(self):
        stream = markov2_stream(3, 4000)
        base = SparsePrunedNanoStore(
            alphabet=A, max_context=6, fast_lengths=FAST).learn(stream)
        cand = candidate().learn(stream)
        base_long = sum(1 for length, _, _ in base._kept_rows()
                        if length > 3)
        cand_long = sum(1 for length, _, _ in cand._kept_rows()
                        if length > 3)
        self.assertGreater(cand_long, base_long)

    def test_single_visit_row_never_kept(self):
        store = candidate()
        store.learn(markov2_stream(4, 4000))
        for length, ctx, _row in store._kept_rows():
            if length:
                self.assertGreaterEqual(store.visits[length][ctx], 2)

    def test_roundtrip_keeps_scale_and_predicts(self):
        stream = markov2_stream(5, 4000)
        store = candidate().learn(stream)
        heir = ScaledPruneSparseNanoStore.from_bytes(
            store.to_bytes(), fast_lengths=FAST)
        self.assertEqual(heir.prune_scale, "halve")
        self.assertAlmostEqual(sum(heir.predict(stream[-6:])), 1.0)
        # re-serializar al heredero no pierde las filas rescatadas
        self.assertEqual(len(heir._kept_rows()), len(store._kept_rows()))

    def test_heir_not_worse_than_base99_heir(self):
        stream = markov2_stream(6, 4500)
        train, test = stream[:4000], stream[4000:]
        base = SparsePrunedNanoStore(
            alphabet=A, max_context=6, fast_lengths=FAST).learn(train)
        cand = candidate().learn(train)
        base_heir = SparsePrunedNanoStore.from_bytes(
            base.to_bytes(), fast_lengths=FAST)
        cand_heir = ScaledPruneSparseNanoStore.from_bytes(
            cand.to_bytes(), fast_lengths=FAST)
        self.assertLessEqual(
            cand_heir.surprise_bits(test, train[-6:]),
            base_heir.surprise_bits(test, train[-6:]) + 0.05)


if __name__ == "__main__":
    unittest.main()

"""Ronda 101: escalar por alfabeto con presupuesto de bytes."""

import random
import unittest

from engine.nano_budget import BudgetedScaledPruneNanoStore
from engine.nano_scaled_prune import ScaledPruneSparseNanoStore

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
    return BudgetedScaledPruneNanoStore(
        alphabet=A, max_context=6, fast_lengths=FAST, **kw)


class TestBudget101(unittest.TestCase):
    def test_default_budget_scales_with_alphabet(self):
        self.assertEqual(candidate().byte_budget, 4800)
        self.assertEqual(BudgetedScaledPruneNanoStore().byte_budget, 1500)
        self.assertEqual(candidate().prune_scale, "alphabet")
        self.assertEqual(candidate()._thresholds(6), (5, 3))

    def test_unknown_select_and_bad_budget_rejected(self):
        with self.assertRaises(ValueError):
            candidate(select="nope")
        with self.assertRaises(ValueError):
            candidate(byte_budget=0)

    def test_budget_respected_whole_store(self):
        store = candidate().learn(markov2_stream(3, 4000))
        self.assertLessEqual(store.size_bytes(), 4800)
        tight = candidate(byte_budget=2000).learn(markov2_stream(3, 4000))
        self.assertLessEqual(tight.size_bytes(), 2000)
        self.assertTrue(any(length == 0
                            for length, _, _ in tight._kept_rows()))

    def test_when_everything_fits_identical_to_alphabet100(self):
        stream = markov2_stream(4, 500)
        base = ScaledPruneSparseNanoStore(
            alphabet=A, max_context=6, fast_lengths=FAST,
            prune_scale="alphabet").learn(stream)
        cand = candidate(byte_budget=10 ** 9).learn(stream)
        self.assertEqual(cand.to_bytes(), base.to_bytes())

    def test_gain_prefers_precise_cheap_row(self):
        store = candidate(byte_budget=80)
        # fila base uniforme y dos filas de longitud 1 elegibles:
        # una precisa y barata, otra densa que anuncia lo mismo
        # que la base (ganancia ~0)
        store.counts[0][()] = [100] * A
        store.visits[0][()] = 100 * A
        precise = [0] * A
        precise[7] = 50
        store.counts[1][(1,)] = precise
        store.visits[1][(1,)] = 50
        dense = [10] * A
        store.counts[1][(2,)] = dense
        store.visits[1][(2,)] = 320
        kept = {(length, ctx) for length, ctx, _ in store._kept_rows()}
        self.assertIn((1, (1,)), kept)
        self.assertNotIn((1, (2,)), kept)

    def test_visits_rank_is_a_different_order(self):
        store = candidate(byte_budget=100, select="visits")
        store.counts[0][()] = [100] * A
        store.visits[0][()] = 100 * A
        precise = [0] * A
        precise[7] = 50
        store.counts[1][(1,)] = precise
        store.visits[1][(1,)] = 50
        dense = [10] * A
        store.counts[1][(2,)] = dense
        store.visits[1][(2,)] = 320
        kept = {(length, ctx) for length, ctx, _ in store._kept_rows()}
        # visitas/byte: la densa (320 visitas) gana a la precisa
        self.assertIn((1, (2,)), kept)

    def test_dense_skip_drops_only_long_dense_rows(self):
        store = candidate(select="dense_skip")
        store.counts[0][()] = [100] * A
        store.visits[0][()] = 100 * A
        store.counts[2][(1, 2)] = [10] * A
        store.visits[2][(1, 2)] = 320
        store.counts[5][(1, 2, 3, 4, 5)] = [10] * A
        store.visits[5][(1, 2, 3, 4, 5)] = 320
        sparse = [0] * A
        sparse[3] = 40
        store.counts[5][(5, 4, 3, 2, 1)] = sparse
        store.visits[5][(5, 4, 3, 2, 1)] = 40
        kept = {(length, ctx) for length, ctx, _ in store._kept_rows()}
        self.assertIn((2, (1, 2)), kept)
        self.assertNotIn((5, (1, 2, 3, 4, 5)), kept)
        self.assertIn((5, (5, 4, 3, 2, 1)), kept)

    def test_roundtrip_keeps_budget_and_predicts(self):
        stream = markov2_stream(5, 4000)
        store = candidate().learn(stream)
        heir = BudgetedScaledPruneNanoStore.from_bytes(
            store.to_bytes(), fast_lengths=FAST)
        self.assertEqual(heir.select, "gain")
        self.assertEqual(heir.byte_budget, 4800)
        self.assertLessEqual(heir.size_bytes(), 4800)
        self.assertAlmostEqual(sum(heir.predict(stream[-6:])), 1.0)

    def test_heir_not_worse_than_base99_by_much(self):
        from engine.nano_sparse import SparsePrunedNanoStore
        stream = markov2_stream(6, 4500)
        train, test = stream[:4000], stream[4000:]
        base = SparsePrunedNanoStore(
            alphabet=A, max_context=6, fast_lengths=FAST).learn(train)
        cand = candidate().learn(train)
        base_heir = SparsePrunedNanoStore.from_bytes(
            base.to_bytes(), fast_lengths=FAST)
        cand_heir = BudgetedScaledPruneNanoStore.from_bytes(
            cand.to_bytes(), fast_lengths=FAST)
        self.assertLessEqual(cand.size_bytes(), 4800)
        self.assertLessEqual(
            cand_heir.surprise_bits(test, train[-6:]),
            base_heir.surprise_bits(test, train[-6:]) + 0.05)


if __name__ == "__main__":
    unittest.main()

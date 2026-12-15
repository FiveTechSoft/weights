"""Ronda 102: valorar la fila contra la mezcla sin ella."""

import random
import unittest

from engine.nano_budget import BudgetedScaledPruneNanoStore
from engine.nano_mixture_budget import MixtureBudgetedNanoStore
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
    return MixtureBudgetedNanoStore(
        alphabet=A, max_context=6, fast_lengths=FAST, **kw)


def precise(symbol, count):
    row = [0] * A
    row[symbol] = count
    return row


class TestMixtureBudget102(unittest.TestCase):
    def test_default_is_mixture_with_budget_101(self):
        self.assertEqual(candidate().select, "mixture")
        self.assertEqual(candidate().byte_budget, 4800)
        self.assertEqual(MixtureBudgetedNanoStore().byte_budget, 1500)
        with self.assertRaises(ValueError):
            candidate(select="nope")

    def test_mixture_gain_discounts_what_others_already_announce(self):
        # la fila larga anuncia 7; su sufijo corto es uniforme,
        # pero la base ya anuncia 7: contra el sufijo vale mucho,
        # contra la mezcla sin ella vale poco
        gains = {}
        for select in ("mixture", "suffix"):
            store = candidate(select=select)
            store.counts[0][()] = precise(7, 3200)
            store.visits[0][()] = 3200
            store.counts[1][(1,)] = [10] * A
            store.visits[1][(1,)] = 320
            row = precise(7, 50)
            store.counts[2][(2, 1)] = row
            store.visits[2][(2, 1)] = 50
            gains[select] = store._gain(2, (2, 1), row)
        self.assertGreater(gains["suffix"], 0)
        self.assertLess(gains["mixture"], gains["suffix"] / 4)

    def test_manual_rule_makes_row_worthless(self):
        store = candidate()
        store.counts[0][()] = [100] * A
        store.visits[0][()] = 100 * A
        row = precise(7, 50)
        store.counts[2][(2, 1)] = row
        store.visits[2][(2, 1)] = 50
        store.rules[(1,)] = 7
        store.manual_rules.add((1,))
        self.assertEqual(store._gain(2, (2, 1), row), 0.0)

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

    def test_reserve_buys_long_row_suffix_would_skip(self):
        kept = {}
        for select in ("suffix", "reserve"):
            store = candidate(byte_budget=100, select=select)
            store.counts[0][()] = [100] * A
            store.visits[0][()] = 100 * A
            for i in range(6):
                store.counts[2][(i, i + 1)] = precise(i, 50)
                store.visits[2][(i, i + 1)] = 50
            store.counts[5][(1, 2, 3, 4, 5)] = precise(9, 5)
            store.visits[5][(1, 2, 3, 4, 5)] = 5
            kept[select] = {(length, ctx)
                            for length, ctx, _ in store._kept_rows()}
        self.assertNotIn((5, (1, 2, 3, 4, 5)), kept["suffix"])
        self.assertIn((5, (1, 2, 3, 4, 5)), kept["reserve"])

    def test_reserve_in_context3_is_base101(self):
        rng = random.Random(7)
        stream = [rng.randrange(10) for _ in range(1500)]
        stream = [(stream[i - 1] + stream[i - 2]) % 10 if i >= 2
                  else stream[i] for i in range(1500)]
        base = BudgetedScaledPruneNanoStore().learn(stream)
        reserve = MixtureBudgetedNanoStore(select="reserve").learn(stream)
        self.assertEqual(reserve.to_bytes(), base.to_bytes())

    def test_roundtrip_keeps_select_and_predicts(self):
        stream = markov2_stream(5, 4000)
        store = candidate().learn(stream)
        heir = MixtureBudgetedNanoStore.from_bytes(
            store.to_bytes(), fast_lengths=FAST)
        self.assertEqual(heir.select, "mixture")
        self.assertLessEqual(heir.size_bytes(), 4800)
        self.assertAlmostEqual(sum(heir.predict(stream[-6:])), 1.0)

    def test_heir_not_worse_than_base101_by_much(self):
        stream = markov2_stream(6, 4500)
        train, test = stream[:4000], stream[4000:]
        base = BudgetedScaledPruneNanoStore(
            alphabet=A, max_context=6, fast_lengths=FAST).learn(train)
        cand = candidate().learn(train)
        base_heir = BudgetedScaledPruneNanoStore.from_bytes(
            base.to_bytes(), fast_lengths=FAST)
        cand_heir = MixtureBudgetedNanoStore.from_bytes(
            cand.to_bytes(), fast_lengths=FAST)
        self.assertLessEqual(cand.size_bytes(), 4800)
        self.assertLessEqual(
            cand_heir.surprise_bits(test, train[-6:]),
            base_heir.surprise_bits(test, train[-6:]) + 0.05)


if __name__ == "__main__":
    unittest.main()

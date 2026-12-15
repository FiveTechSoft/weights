"""Ronda 103: la mirada con hueco, un simbolo lejano."""

import random
import unittest

from engine.nano_mixture_budget import MixtureBudgetedNanoStore
from engine.nano_skip import SkipMixtureBudgetedNanoStore

A = 32
FAST = (1, 2, 3, 4, 5, 6)


def eco_stream(seed, n, lag=5):
    rng = random.Random(seed)
    perm = list(range(A))
    rng.shuffle(perm)
    x = [rng.randrange(A) for _ in range(lag)]
    out = []
    for _ in range(n):
        out.append(x[-1])
        nxt = perm[x[-lag]]
        x.append(rng.randrange(A) if rng.random() < 0.10 else nxt)
    return out


def candidate(**kw):
    return SkipMixtureBudgetedNanoStore(
        alphabet=A, max_context=6, fast_lengths=FAST, **kw)


class TestSkip103(unittest.TestCase):
    def test_default_rule_vote_and_budget(self):
        self.assertEqual(candidate().skip, "rule")
        self.assertEqual(candidate().byte_budget, 4800)
        self.assertEqual(SkipMixtureBudgetedNanoStore().byte_budget, 1500)
        with self.assertRaises(ValueError):
            candidate(skip="nope")

    def test_skip_row_learns_the_distant_symbol(self):
        store = candidate().learn(eco_stream(1, 4000))
        lags = {lag for lag, _sym, _row in store._skip_rows()}
        self.assertEqual(lags, {5})
        self.assertEqual(len(store._skip_rows()), A)

    def test_eco_learned_and_inherited(self):
        stream = eco_stream(2, 4500)
        train, test = stream[:4000], stream[4000:]
        base = MixtureBudgetedNanoStore(
            alphabet=A, max_context=6, fast_lengths=FAST).learn(train)
        cand = candidate().learn(train)
        base_heir = MixtureBudgetedNanoStore.from_bytes(
            base.to_bytes(), fast_lengths=FAST)
        cand_heir = SkipMixtureBudgetedNanoStore.from_bytes(
            cand.to_bytes(), fast_lengths=FAST)
        self.assertGreater(base_heir.surprise_bits(test, train[-6:]), 4.5)
        self.assertLess(cand_heir.surprise_bits(test, train[-6:]), 2.0)
        self.assertLessEqual(cand.size_bytes(), 4800)

    def test_row_vote_learns_less_than_rule_vote(self):
        stream = eco_stream(3, 4500)
        train, test = stream[:4000], stream[4000:]
        surprises = {}
        for skip in ("rule", "row"):
            store = candidate(skip=skip).learn(train)
            heir = SkipMixtureBudgetedNanoStore.from_bytes(
                store.to_bytes(), fast_lengths=FAST, skip=skip)
            surprises[skip] = heir.surprise_bits(test, train[-6:])
        self.assertLess(surprises["rule"], surprises["row"])

    def test_without_serializing_skip_heir_is_base102(self):
        stream = eco_stream(4, 4500)
        train, test = stream[:4000], stream[4000:]
        store = candidate(serialize_skip=False).learn(train)
        self.assertLess(store.surprise_bits(test, train[-6:]), 2.0)
        heir = MixtureBudgetedNanoStore.from_bytes(
            store.to_bytes(), fast_lengths=FAST)
        self.assertGreater(heir.surprise_bits(test, train[-6:]), 4.5)

    def test_manual_rule_silences_skip(self):
        store = candidate().learn(eco_stream(5, 4000))
        ctx = tuple(eco_stream(5, 4000)[-6:])
        store.edit_rule(ctx, 3)
        dist = store.predict(ctx)
        self.assertEqual(max(range(A), key=lambda s: dist[s]), 3)
        self.assertGreater(dist[3], 0.9)

    def test_no_skip_rows_no_vote_in_random(self):
        rng = random.Random(6)
        stream = [rng.randrange(A) for _ in range(4000)]
        store = candidate().learn(stream)
        self.assertEqual(store._skip_rows(), [])
        self.assertLessEqual(store.size_bytes(), 4800)
        heir = SkipMixtureBudgetedNanoStore.from_bytes(
            store.to_bytes(), fast_lengths=FAST)
        self.assertAlmostEqual(sum(heir.predict(stream[-6:])), 1.0)

    def test_roundtrip_keeps_skip_rows_and_budget(self):
        store = candidate().learn(eco_stream(7, 4000))
        heir = SkipMixtureBudgetedNanoStore.from_bytes(
            store.to_bytes(), fast_lengths=FAST)
        # la cuantizacion puede dejar una fila justo bajo el umbral
        self.assertLessEqual(
            {(lag, sym) for lag, sym, _ in heir._skip_rows()},
            {(lag, sym) for lag, sym, _ in store._skip_rows()})
        self.assertGreaterEqual(len(heir._skip_rows()), A - 1)
        self.assertLessEqual(heir.size_bytes(), 4800)
        self.assertEqual(heir.skip, "rule")

    def test_alphabet10_budget_respected(self):
        rng = random.Random(8)
        stream = [rng.randrange(10) for _ in range(1500)]
        stream = [(stream[i - 1] + stream[i - 2]) % 10 if i >= 2
                  else stream[i] for i in range(1500)]
        store = SkipMixtureBudgetedNanoStore().learn(stream)
        self.assertLessEqual(store.size_bytes(), 1500)
        heir = SkipMixtureBudgetedNanoStore.from_bytes(store.to_bytes())
        self.assertAlmostEqual(sum(heir.predict(stream[-3:])), 1.0)


if __name__ == "__main__":
    unittest.main()

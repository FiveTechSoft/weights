"""Ronda 104: la fila con hueco pierde voto al ser desmentida."""

import random
import unittest

from engine.nano_skip import SkipMixtureBudgetedNanoStore
from engine.nano_skip_decay import DecayingSkipMixtureBudgetedNanoStore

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
    return DecayingSkipMixtureBudgetedNanoStore(
        alphabet=A, max_context=6, fast_lengths=FAST, **kw)


class TestSkipDecay104(unittest.TestCase):
    def test_defaults_and_validation(self):
        self.assertEqual(candidate().skip_decay, "confidence")
        self.assertTrue(candidate().restore)
        self.assertEqual(candidate().byte_budget, 4800)
        with self.assertRaises(ValueError):
            candidate(skip_decay="nope")
        with self.assertRaises(ValueError):
            candidate(skip="row")

    def test_eco_kept_and_inherited_as_103(self):
        stream = eco_stream(2, 4500)
        train, test = stream[:4000], stream[4000:]
        base = SkipMixtureBudgetedNanoStore(
            alphabet=A, max_context=6, fast_lengths=FAST).learn(train)
        cand = candidate().learn(train)
        self.assertGreater(cand.skip_decays, 0)
        base_heir = SkipMixtureBudgetedNanoStore.from_bytes(
            base.to_bytes(), fast_lengths=FAST)
        cand_heir = DecayingSkipMixtureBudgetedNanoStore.from_bytes(
            cand.to_bytes(), fast_lengths=FAST)
        self.assertAlmostEqual(
            cand_heir.surprise_bits(test, train[-6:]),
            base_heir.surprise_bits(test, train[-6:]), places=9)
        self.assertLess(cand_heir.surprise_bits(test, train[-6:]), 2.0)
        self.assertLessEqual(cand.size_bytes(), 4800)
        self.assertEqual(cand.to_bytes(), base.to_bytes())

    def test_contradiction_halves_confidence_and_vote(self):
        store = candidate().learn(eco_stream(5, 4000))
        ctx = tuple(eco_stream(5, 4000)[-6:])
        lag, seen = 5, ctx[-5]
        row = store.skip_counts[lag][seen]
        best, conf = store._skip_rule(row)
        self.assertAlmostEqual(store.skip_confidence[(lag, seen)], conf)
        before = store.predict(ctx)[best]
        store.history = list(ctx)
        wrong = (best + 1) % A
        store.observe(wrong)
        self.assertAlmostEqual(
            store.skip_confidence[(lag, seen)], conf / 2)
        self.assertLess(store.predict(ctx)[best], before)

    def test_restore_at_write_rules(self):
        store = candidate().learn(eco_stream(5, 4000))
        ctx = tuple(eco_stream(5, 4000)[-6:])
        lag, seen = 5, ctx[-5]
        best, _conf = store._skip_rule(store.skip_counts[lag][seen])
        store.history = list(ctx)
        store.observe((best + 1) % A)
        decayed = store.skip_confidence[(lag, seen)]
        store._write_rules()
        row = store.skip_counts[lag][seen]
        _best, conf = store._skip_rule(row)
        self.assertGreater(store.skip_confidence[(lag, seen)], decayed)
        self.assertAlmostEqual(store.skip_confidence[(lag, seen)], conf)

    def test_without_restore_confidence_only_falls(self):
        store = candidate(restore=False).learn(eco_stream(5, 4000))
        ctx = tuple(eco_stream(5, 4000)[-6:])
        lag, seen = 5, ctx[-5]
        best, _conf = store._skip_rule(store.skip_counts[lag][seen])
        before = store.skip_confidence[(lag, seen)]
        store.history = list(ctx)
        store.observe((best + 1) % A)
        store._write_rules()
        self.assertAlmostEqual(
            store.skip_confidence[(lag, seen)], before / 2)

    def test_counts_decay_hurts_eco_inheritance(self):
        stream = eco_stream(2, 4500)
        train, test = stream[:4000], stream[4000:]
        surprises = {}
        for kw in ({}, {"skip_decay": "counts"}):
            store = candidate(**kw).learn(train)
            heir = DecayingSkipMixtureBudgetedNanoStore.from_bytes(
                store.to_bytes(), fast_lengths=FAST, **kw)
            surprises[kw.get("skip_decay", "confidence")] = (
                heir.surprise_bits(test, train[-6:]))
        self.assertLess(surprises["confidence"], surprises["counts"])

    def test_manual_rule_silences_decayed_skip(self):
        store = candidate().learn(eco_stream(5, 4000))
        ctx = tuple(eco_stream(5, 4000)[-6:])
        store.edit_rule(ctx, 3)
        dist = store.predict(ctx)
        self.assertEqual(max(range(A), key=lambda s: dist[s]), 3)
        self.assertGreater(dist[3], 0.9)

    def test_no_skip_rows_no_decay_in_random(self):
        rng = random.Random(6)
        stream = [rng.randrange(A) for _ in range(4000)]
        store = candidate().learn(stream)
        self.assertEqual(store._skip_rows(), [])
        self.assertEqual(store.skip_decays, 0)
        self.assertLessEqual(store.size_bytes(), 4800)

    def test_roundtrip_heir_born_with_precision_confidence(self):
        store = candidate().learn(eco_stream(7, 4000))
        heir = DecayingSkipMixtureBudgetedNanoStore.from_bytes(
            store.to_bytes(), fast_lengths=FAST)
        self.assertEqual(heir.skip_confidence, {})
        self.assertGreaterEqual(len(heir._skip_rows()), A - 1)
        self.assertLessEqual(heir.size_bytes(), 4800)
        self.assertAlmostEqual(
            sum(heir.predict(eco_stream(7, 4000)[-6:])), 1.0)

    def test_alphabet10_budget_and_return_shape(self):
        # paso -> rec2 -> paso: la vuelta que la 103 cobraba
        def paso(seed, n):
            rng = random.Random(seed)
            step = rng.choice([1, 2, 3, 7])
            x = rng.randrange(10)
            out = []
            for _ in range(n):
                out.append(x)
                x = (x + step) % 10
            return out

        def rec2(seed, n):
            rng = random.Random(seed)
            a, b = rng.randrange(10), rng.randrange(10)
            out = []
            for _ in range(n):
                out.append(a)
                a, b = b, (a + b) % 10
            return out

        import math

        def live(store, stream):
            total = 0.0
            for symbol in stream:
                dist = store.predict(store.history[-store.max_context:])
                total += -math.log2(max(dist[symbol], 1e-12))
                store.observe(symbol)
            store._write_rules()
            return total / len(stream)

        surprises = {}
        for name, cls, kw in (
                ("base103", SkipMixtureBudgetedNanoStore, {}),
                ("candidato", DecayingSkipMixtureBudgetedNanoStore, {})):
            total = 0.0
            for seed in range(10):
                rng = random.Random(9000 + seed)
                # misma construccion que la demo de la 103
                step = rng.choice([1, 2, 3, 7])
                x = rng.randrange(10)
                a_stream = []
                for _ in range(1500):
                    a_stream.append(x)
                    x = (x + step) % 10
                a, b = rng.randrange(10), rng.randrange(10)
                b_stream = []
                for _ in range(1500):
                    b_stream.append(a)
                    a, b = b, (a + b) % 10
                step2 = rng.choice([1, 2, 3, 7])
                x = rng.randrange(10)
                a2 = []
                for _ in range(500):
                    a2.append(x)
                    x = (x + step2) % 10
                store = cls(**kw).learn(a_stream)
                store.learn(b_stream)
                total += live(store, a2)
            surprises[name] = total / 10
        self.assertLess(surprises["candidato"], surprises["base103"])


if __name__ == "__main__":
    unittest.main()

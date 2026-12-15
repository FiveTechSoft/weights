"""Ronda 105: la mirada con hueco de dos simbolos."""

import random
import unittest

from engine.nano_pair_skip import PairSkipMixtureBudgetedNanoStore
from engine.nano_skip_decay import DecayingSkipMixtureBudgetedNanoStore

A = 32
FAST = (1, 2, 3, 4, 5, 6)


def motivo_stream(seed, n):
    rng = random.Random(seed)
    motif = [rng.randrange(A) for _ in range(12)]
    return [motif[i % 12] if rng.random() >= 0.05 else rng.randrange(A)
            for i in range(n)]


def suma3_stream(seed, n):
    rng = random.Random(seed)
    x = [rng.randrange(A) for _ in range(3)]
    out = []
    for _ in range(n):
        out.append(x[-1])
        nxt = (x[-1] + 2 * x[-2] + x[-3]) % A
        x.append(rng.randrange(A) if rng.random() < 0.10 else nxt)
    return out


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
    return PairSkipMixtureBudgetedNanoStore(
        alphabet=A, max_context=6, fast_lengths=FAST, **kw)


class TestPairSkip105(unittest.TestCase):
    def test_defaults_and_validation(self):
        self.assertEqual(candidate().pair, "rule")
        self.assertTrue(candidate().serialize_pair)
        self.assertEqual(candidate().byte_budget, 4800)
        self.assertEqual(
            candidate().pair_lags,
            [(d1, d2) for d1 in range(2, 7) for d2 in range(d1 + 1, 7)])
        self.assertEqual(PairSkipMixtureBudgetedNanoStore().pair_lags,
                         [(2, 3)])
        with self.assertRaises(ValueError):
            candidate(pair="nope")

    def test_motivo_pair_rows_pass_and_are_inherited(self):
        stream = motivo_stream(1, 4500)
        train, test = stream[:4000], stream[4000:]
        base = DecayingSkipMixtureBudgetedNanoStore(
            alphabet=A, max_context=6, fast_lengths=FAST).learn(train)
        cand = candidate().learn(train)
        self.assertGreater(len(cand._pair_rows()), 0)
        self.assertLessEqual(cand.size_bytes(), 4800)
        self.assertEqual(cand.to_bytes()[:6], b"NANO12")
        base_heir = DecayingSkipMixtureBudgetedNanoStore.from_bytes(
            base.to_bytes(), fast_lengths=FAST)
        cand_heir = PairSkipMixtureBudgetedNanoStore.from_bytes(
            cand.to_bytes(), fast_lengths=FAST)
        self.assertEqual(len(cand_heir._pair_rows()),
                         len(cand._pair_rows()))
        self.assertLess(
            cand_heir.surprise_bits(test, train[-6:]),
            base_heir.surprise_bits(test, train[-6:]))

    def test_suma3_pair_support_below_rule_threshold(self):
        # el riesgo declarado: 1024 pares, 4000 datos, soporte ~4
        store = candidate().learn(suma3_stream(2, 4000))
        supports = [v for lags in store.pair_lags
                    for v in store.pair_support[lags].values()]
        self.assertGreater(len(supports), 9000)
        self.assertLess(sum(supports) / len(supports), 5.0)
        self.assertLess(max(supports), store.rule_support)
        self.assertEqual(store._pair_rows(), [])
        self.assertEqual(store.pair_decays, 0)
        self.assertLessEqual(store.size_bytes(), 4800)

    def test_eco_kept_as_104(self):
        stream = eco_stream(2, 4500)
        train, test = stream[:4000], stream[4000:]
        cand = candidate().learn(train)
        heir = PairSkipMixtureBudgetedNanoStore.from_bytes(
            cand.to_bytes(), fast_lengths=FAST)
        self.assertLess(heir.surprise_bits(test, train[-6:]), 2.0)
        self.assertLessEqual(cand.size_bytes(), 4800)

    def test_contradiction_halves_pair_confidence(self):
        stream = motivo_stream(3, 4000)
        store = candidate().learn(stream)
        lags, seen, row, support = store._pair_rows()[0]
        best, conf = store._pair_rule(row, support)
        self.assertAlmostEqual(store.pair_confidence[(lags, seen)], conf)
        # historia cuyo par (d1, d2) es seen, resto arbitrario
        history = [0] * 6
        history[-lags[0]] = seen[0]
        history[-lags[1]] = seen[1]
        store.history = list(history)
        before = store.predict(tuple(history))[best]
        store.observe((best + 1) % A)
        self.assertAlmostEqual(
            store.pair_confidence[(lags, seen)], conf / 2)
        self.assertLess(store.predict(tuple(history))[best], before)

    def test_restore_at_write_rules(self):
        stream = motivo_stream(3, 4000)
        store = candidate().learn(stream)
        lags, seen, row, support = store._pair_rows()[0]
        best, _conf = store._pair_rule(row, support)
        history = [0] * 6
        history[-lags[0]] = seen[0]
        history[-lags[1]] = seen[1]
        store.history = list(history)
        store.observe((best + 1) % A)
        decayed = store.pair_confidence[(lags, seen)]
        store._write_rules()
        self.assertGreater(store.pair_confidence[(lags, seen)], decayed)

    def test_without_serialize_heir_born_without_pairs(self):
        stream = motivo_stream(1, 4500)
        train = stream[:4000]
        cand = candidate(serialize_pair=False).learn(train)
        self.assertGreater(len(cand._pair_rows()), 0)
        self.assertEqual(cand.to_bytes()[:6], b"NANO11")
        heir = PairSkipMixtureBudgetedNanoStore.from_bytes(
            cand.to_bytes(), fast_lengths=FAST, serialize_pair=False)
        self.assertEqual(heir._pair_rows(), [])
        self.assertLessEqual(cand.size_bytes(), 4800)

    def test_row_arm_votes_without_threshold(self):
        stream = suma3_stream(2, 4000)
        cand = candidate().learn(stream)
        row_arm = candidate(pair="row").learn(stream)
        ctx = tuple(stream[-6:])
        # sin filas que pasen el umbral, el candidato es la 104;
        # el brazo sin umbral si mueve la prediccion
        self.assertNotEqual(row_arm.predict(ctx), cand.predict(ctx))
        self.assertAlmostEqual(sum(row_arm.predict(ctx)), 1.0)
        self.assertLessEqual(row_arm.size_bytes(), 4800)

    def test_manual_rule_silences_pair(self):
        stream = motivo_stream(3, 4000)
        store = candidate().learn(stream)
        ctx = tuple(stream[-6:])
        store.edit_rule(ctx, 3)
        dist = store.predict(ctx)
        self.assertEqual(max(range(A), key=lambda s: dist[s]), 3)
        self.assertGreater(dist[3], 0.9)

    def test_pair_section_never_breaks_budget(self):
        # muchas filas de par que pasan el umbral: reservar no
        # es caber, la seccion se recorta por soporte
        store = candidate().learn(motivo_stream(1, 4000))
        for lags in store.pair_lags:
            for s1 in range(A):
                for s2 in range(A):
                    row = [0] * A
                    row[(s1 + s2) % A] = 100
                    store.pair_counts[lags][(s1, s2)] = row
                    store.pair_support[lags][(s1, s2)] = 100
        self.assertGreater(len(store._pair_rows()),
                           len(store._selected_pair_rows()))
        self.assertLessEqual(store.size_bytes(), 4800)
        heir = PairSkipMixtureBudgetedNanoStore.from_bytes(
            store.to_bytes(), fast_lengths=FAST)
        self.assertEqual(len(heir._pair_rows()),
                         len(store._selected_pair_rows()))

    def test_no_pair_rows_in_random_and_alphabet10_budget(self):
        rng = random.Random(6)
        store = candidate().learn([rng.randrange(A) for _ in range(4000)])
        self.assertEqual(store._pair_rows(), [])
        self.assertLessEqual(store.size_bytes(), 4800)
        small = PairSkipMixtureBudgetedNanoStore().learn(
            [(i * 7) % 10 for i in range(1500)])
        self.assertGreater(len(small._pair_rows()), 0)
        self.assertLessEqual(small.size_bytes(), 1500)
        heir = PairSkipMixtureBudgetedNanoStore.from_bytes(
            small.to_bytes())
        self.assertEqual(len(heir._pair_rows()),
                         len(small._pair_rows()))
        self.assertAlmostEqual(sum(heir.predict((1, 2, 3))), 1.0)


if __name__ == "__main__":
    unittest.main()

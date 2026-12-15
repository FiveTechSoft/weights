"""Ronda 106: compartir estadistica con una relacion entre simbolos."""

import random
import unittest

from engine.nano_relation import RelationMixtureBudgetedNanoStore
from engine.nano_skip_decay import DecayingSkipMixtureBudgetedNanoStore

A = 32
FAST = (1, 2, 3, 4, 5, 6)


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
    return RelationMixtureBudgetedNanoStore(
        alphabet=A, max_context=6, fast_lengths=FAST, **kw)


class TestRelation106(unittest.TestCase):
    def test_defaults_and_validation(self):
        self.assertEqual(candidate().relation, "rule")
        self.assertEqual(candidate().relation_lags, 3)
        self.assertTrue(candidate().serialize_relation)
        self.assertEqual(candidate().byte_budget, 4800)
        self.assertIsNone(candidate().relation_found)
        with self.assertRaises(ValueError):
            candidate(relation="nope")
        with self.assertRaises(ValueError):
            candidate(relation_lags=4)

    def test_relation_discovered_and_inherited(self):
        stream = suma3_stream(1, 4500)
        train, test = stream[:4000], stream[4000:]
        base = DecayingSkipMixtureBudgetedNanoStore(
            alphabet=A, max_context=6, fast_lengths=FAST).learn(train)
        cand = candidate().learn(train)
        coeffs, gamma, support, hits = cand.relation_found
        self.assertEqual(coeffs, (1, 2, 1))
        self.assertEqual(gamma, 0)
        self.assertGreaterEqual(support, 3900)
        self.assertGreaterEqual(hits / support, 0.8)
        self.assertTrue(cand._relation_passes())
        self.assertLessEqual(cand.size_bytes(), 4800)
        self.assertEqual(cand.to_bytes()[:6], b"NANO13")
        base_heir = DecayingSkipMixtureBudgetedNanoStore.from_bytes(
            base.to_bytes(), fast_lengths=FAST)
        cand_heir = RelationMixtureBudgetedNanoStore.from_bytes(
            cand.to_bytes(), fast_lengths=FAST)
        self.assertEqual(cand_heir.relation_found, cand.relation_found)
        self.assertLess(cand_heir.surprise_bits(test, train[-6:]), 2.0)
        self.assertGreater(base_heir.surprise_bits(test, train[-6:]), 4.0)

    def test_pair_relation_cannot_see_third_symbol(self):
        stream = suma3_stream(2, 4000)
        cand = candidate().learn(stream)
        pair = candidate(relation_lags=2).learn(stream)
        self.assertTrue(cand._relation_passes())
        self.assertFalse(pair._relation_passes())
        self.assertLess(pair._relation_precision(), 0.2)

    def test_eco_kept_as_104(self):
        stream = eco_stream(2, 4500)
        train, test = stream[:4000], stream[4000:]
        cand = candidate().learn(train)
        self.assertFalse(cand._relation_passes())
        heir = RelationMixtureBudgetedNanoStore.from_bytes(
            cand.to_bytes(), fast_lengths=FAST)
        self.assertIsNone(heir.relation_found)
        self.assertLess(heir.surprise_bits(test, train[-6:]), 2.0)
        self.assertLessEqual(cand.size_bytes(), 4800)

    def test_contradiction_halves_confidence(self):
        stream = suma3_stream(3, 4000)
        store = candidate().learn(stream)
        conf = store.relation_confidence
        ctx = tuple(stream[-6:])
        announced = store._relation_announced(ctx)
        before = store.predict(ctx)[announced]
        store.history = list(ctx)
        store.observe((announced + 1) % A)
        self.assertEqual(store.relation_decays, 1)
        self.assertAlmostEqual(store.relation_confidence, conf / 2)
        self.assertLess(store.predict(ctx)[announced], before)

    def test_restore_at_write_rules(self):
        stream = suma3_stream(3, 4000)
        store = candidate().learn(stream)
        ctx = tuple(stream[-6:])
        announced = store._relation_announced(ctx)
        store.history = list(ctx)
        store.observe((announced + 1) % A)
        decayed = store.relation_confidence
        store._write_rules()
        self.assertGreater(store.relation_confidence, decayed)
        self.assertEqual(store.relation_found[0], (1, 2, 1))

    def test_without_serialize_heir_born_without_relation(self):
        stream = suma3_stream(1, 4000)
        cand = candidate(serialize_relation=False).learn(stream)
        self.assertTrue(cand._relation_passes())
        self.assertEqual(cand.to_bytes()[:6], b"NANO11")
        heir = RelationMixtureBudgetedNanoStore.from_bytes(
            cand.to_bytes(), fast_lengths=FAST,
            serialize_relation=False)
        self.assertIsNone(heir.relation_found)
        self.assertLessEqual(cand.size_bytes(), 4800)

    def test_row_arm_votes_without_threshold(self):
        rng = random.Random(6)
        stream = [rng.randrange(A) for _ in range(4000)]
        cand = candidate().learn(stream)
        row_arm = candidate(relation="row").learn(stream)
        self.assertFalse(cand._relation_passes())
        ctx = tuple(stream[-6:])
        self.assertNotEqual(row_arm.predict(ctx), cand.predict(ctx))
        self.assertAlmostEqual(sum(row_arm.predict(ctx)), 1.0)
        self.assertLessEqual(row_arm.size_bytes(), 4800)

    def test_manual_rule_silences_relation(self):
        stream = suma3_stream(3, 4000)
        store = candidate().learn(stream)
        ctx = tuple(stream[-6:])
        store.edit_rule(ctx, 3)
        dist = store.predict(ctx)
        self.assertEqual(max(range(A), key=lambda s: dist[s]), 3)
        self.assertGreater(dist[3], 0.9)

    def test_no_relation_in_random_and_alphabet10_budget(self):
        rng = random.Random(6)
        store = candidate().learn([rng.randrange(A) for _ in range(4000)])
        self.assertFalse(store._relation_passes())
        self.assertLess(store._relation_precision(), 0.2)
        self.assertLessEqual(store.size_bytes(), 4800)
        # alfabeto 10: paso constante; el empate se resuelve por
        # menor suma y orden lexicografico: (0, 0, 1) gamma 1
        small = RelationMixtureBudgetedNanoStore().learn(
            [(i * 7) % 10 for i in range(1500)])
        self.assertTrue(small._relation_passes())
        self.assertEqual(small.relation_found[0], (0, 0, 1))
        self.assertEqual(small.relation_found[1], 1)
        self.assertLessEqual(small.size_bytes(), 1500)
        heir = RelationMixtureBudgetedNanoStore.from_bytes(
            small.to_bytes())
        self.assertEqual(heir.relation_found, small.relation_found)
        self.assertAlmostEqual(sum(heir.predict((1, 2, 3))), 1.0)


if __name__ == "__main__":
    unittest.main()

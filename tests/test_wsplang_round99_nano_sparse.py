"""Ronda 99: la fila se guarda dispersa, solo simbolos que sobrevivieron."""

import random
import unittest

from engine.nano_pruned import PrunedRelearnNanoStore
from engine.nano_sparse import MAGIC, SparsePrunedNanoStore

A = 32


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
    return SparsePrunedNanoStore(
        alphabet=A, max_context=6, fast_lengths=(1, 2, 3, 4, 5, 6), **kw)


class TestSparse99(unittest.TestCase):
    def test_magic_and_roundtrip(self):
        stream = markov2_stream(1, 2000)
        store = candidate().learn(stream)
        data = store.to_bytes()
        self.assertTrue(data.startswith(MAGIC))
        heir = SparsePrunedNanoStore.from_bytes(
            data, fast_lengths=(1, 2, 3, 4, 5, 6))
        self.assertEqual(heir.alphabet, A)
        self.assertEqual(heir.max_context, 6)
        self.assertAlmostEqual(sum(heir.predict(stream[-6:])), 1.0)

    def test_reconstruction_identical_to_dense(self):
        stream = markov2_stream(2, 4500)
        train, test = stream[:4000], stream[4000:]
        dense = PrunedRelearnNanoStore(
            alphabet=A, max_context=6,
            fast_lengths=(1, 2, 3, 4, 5, 6)).learn(train)
        sparse = candidate().learn(train)
        dense_heir = PrunedRelearnNanoStore.from_bytes(
            dense.to_bytes(), fast_lengths=(1, 2, 3, 4, 5, 6))
        sparse_heir = SparsePrunedNanoStore.from_bytes(
            sparse.to_bytes(), fast_lengths=(1, 2, 3, 4, 5, 6))
        self.assertEqual(sparse_heir.counts, dense_heir.counts)
        self.assertEqual(sparse_heir.rules, dense_heir.rules)
        self.assertAlmostEqual(
            sparse_heir.surprise_bits(test, train[-6:]),
            dense_heir.surprise_bits(test, train[-6:]))

    def test_sparse_saves_room_on_sparse_rows(self):
        stream = markov2_stream(3, 4000)
        dense = PrunedRelearnNanoStore(
            alphabet=A, max_context=6,
            fast_lengths=(1, 2, 3, 4, 5, 6)).learn(stream)
        sparse = candidate().learn(stream)
        self.assertLess(sparse.size_bytes(), dense.size_bytes() // 2)

    def test_escape_never_much_worse_than_dense(self):
        rng = random.Random(4)
        stream = [rng.randrange(10) for _ in range(1500)]
        dense = PrunedRelearnNanoStore().learn(stream)
        sparse = SparsePrunedNanoStore().learn(stream)
        pure = SparsePrunedNanoStore(sparse_escape=False).learn(stream)
        # el escape acota el coste: denso + 1 byte nnz por fila
        self.assertLessEqual(sparse.size_bytes(),
                             dense.size_bytes() + 200)
        self.assertLessEqual(sparse.size_bytes(), pure.size_bytes())

    def test_pure_attribution_roundtrip(self):
        stream = markov2_stream(5, 2000)
        store = candidate(sparse_escape=False).learn(stream)
        heir = SparsePrunedNanoStore.from_bytes(
            store.to_bytes(), fast_lengths=(1, 2, 3, 4, 5, 6),
            sparse_escape=False)
        self.assertEqual(heir.counts, store.from_bytes(
            store.to_bytes(), fast_lengths=(1, 2, 3, 4, 5, 6)).counts)

    def test_edit_rule_still_local(self):
        stream = markov2_stream(6, 2000)
        store = candidate().learn(stream)
        heir = SparsePrunedNanoStore.from_bytes(
            store.to_bytes(), fast_lengths=(1, 2, 3, 4, 5, 6))
        ctx = tuple(stream[-6:])
        target = (stream[-1] + 1) % A
        heir.edit_rule(ctx, target)
        best = max(range(A), key=lambda s: heir.predict(ctx)[s])
        self.assertEqual(best, target)

    def test_alphabet10_gate_shape(self):
        rng = random.Random(7)
        motif = [rng.randrange(10) for _ in range(5)]
        stream = [motif[i % 5] if rng.random() < 0.9 else rng.randrange(10)
                  for i in range(2000)]
        store = SparsePrunedNanoStore().learn(stream[:1500])
        heir = SparsePrunedNanoStore.from_bytes(store.to_bytes())
        self.assertLess(heir.surprise_bits(stream[1500:], stream[1497:1500]),
                        1.5)
        self.assertLess(store.size_bytes(), 1500)

    def test_reserialize_keeps_rows(self):
        stream = markov2_stream(8, 2000)
        store = candidate().learn(stream)
        heir = SparsePrunedNanoStore.from_bytes(
            store.to_bytes(), fast_lengths=(1, 2, 3, 4, 5, 6))
        self.assertEqual(heir.to_bytes(), store.to_bytes())


if __name__ == "__main__":
    unittest.main()

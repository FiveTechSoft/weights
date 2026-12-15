"""Ronda 98: prueba de escala, alfabeto 32 y contexto 6, sin pieza nueva."""

import random
import unittest

from engine.nano_pruned import PrunedRelearnNanoStore

A = 32


def motif_stream(seed, n):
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


class TestScale98(unittest.TestCase):
    def candidate(self):
        return PrunedRelearnNanoStore(
            alphabet=A, max_context=6, fast_lengths=(1, 2, 3, 4, 5, 6))

    def test_alphabet32_context6_roundtrip(self):
        stream = motif_stream(1, 2000)
        store = self.candidate().learn(stream)
        data = store.to_bytes()
        heir = PrunedRelearnNanoStore.from_bytes(
            data, fast_lengths=(1, 2, 3, 4, 5, 6))
        self.assertEqual(heir.alphabet, A)
        self.assertEqual(heir.max_context, 6)
        self.assertEqual(len(heir.predict(stream[-6:])), A)
        self.assertAlmostEqual(sum(heir.predict(stream[-6:])), 1.0)

    def test_motif_learned_at_scale(self):
        stream = motif_stream(2, 4500)
        train, test = stream[:4000], stream[4000:]
        short = PrunedRelearnNanoStore(
            alphabet=A, max_context=3, fast_lengths=(1, 2, 3)).learn(train)
        long = self.candidate().learn(train)
        short_heir = PrunedRelearnNanoStore.from_bytes(
            short.to_bytes(), fast_lengths=(1, 2, 3))
        long_heir = PrunedRelearnNanoStore.from_bytes(
            long.to_bytes(), fast_lengths=(1, 2, 3, 4, 5, 6))
        self.assertLess(long_heir.surprise_bits(test, train[-6:]), 1.5)
        self.assertLess(short_heir.surprise_bits(test, train[-3:]), 1.5)

    def test_random_invents_no_order_at_alphabet32(self):
        rng = random.Random(3)
        stream = [rng.randrange(A) for _ in range(4500)]
        store = self.candidate().learn(stream[:4000])
        heir = PrunedRelearnNanoStore.from_bytes(
            store.to_bytes(), fast_lengths=(1, 2, 3, 4, 5, 6))
        surprise = heir.surprise_bits(stream[4000:], stream[3994:4000])
        self.assertGreater(surprise, 4.8)
        self.assertLess(surprise, 5.3)

    def test_edit_rule_is_local_at_scale(self):
        stream = motif_stream(4, 2000)
        store = self.candidate().learn(stream)
        heir = PrunedRelearnNanoStore.from_bytes(
            store.to_bytes(), fast_lengths=(1, 2, 3, 4, 5, 6))
        ctx = tuple(stream[-6:])
        target = (stream[-1] + 1) % A
        heir.edit_rule(ctx, target)
        best = max(range(A), key=lambda s: heir.predict(ctx)[s])
        self.assertEqual(best, target)
        other = tuple((s + 5) % A for s in ctx)
        self.assertNotEqual(heir.predict(other), heir.predict(ctx))

    def test_suma3_surprise_is_finite_at_scale(self):
        stream = suma3_stream(5, 4500)
        store = self.candidate().learn(stream[:4000])
        heir = PrunedRelearnNanoStore.from_bytes(
            store.to_bytes(), fast_lengths=(1, 2, 3, 4, 5, 6))
        surprise = heir.surprise_bits(stream[4000:], stream[3994:4000])
        self.assertGreater(surprise, 0.0)
        self.assertLess(surprise, 6.0)

    def test_bytes_are_counted_and_bounded(self):
        stream = motif_stream(6, 4000)
        store = self.candidate().learn(stream)
        self.assertGreater(store.size_bytes(), 0)
        self.assertLess(store.size_bytes(), 20000)


if __name__ == "__main__":
    unittest.main()

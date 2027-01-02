"""Alternative hypotheses with confidence, support and abstention.

Every learned cell keeps its full vote distribution: the leading
hypothesis, its alternatives, how much evidence supports it and how
much contradicts it. Below the confidence floor the organism
abstains instead of inventing an answer.
"""
from collections import Counter
from dataclasses import dataclass


@dataclass
class Hypothesis:
    value: int = -1
    confidence: float = 0.0
    support: int = 0
    contradictions: int = 0
    alternatives: tuple = ()

    @property
    def abstains(self):
        return self.value < 0


class HypothesisEngine:
    def __init__(self, min_confidence=0.5, min_support=2):
        self.min_confidence = min_confidence
        self.min_support = min_support
        self.votes = {}
        self._leaders = {}
        self.revisions = {}     # stage 4: leader flips per key prefix

    def observe(self, key, value, positive=True):
        counter = self.votes.setdefault(key, Counter())
        counter[value] += 1 if positive else -1
        ranked = [(v, c) for v, c in counter.most_common() if c > 0]
        leader = ranked[0][0] if ranked else None
        previous = self._leaders.get(key)
        if previous is not None and leader is not None \
                and leader != previous:
            prefix = key[0] if isinstance(key, tuple) and key else key
            self.revisions[prefix] = self.revisions.get(prefix, 0) + 1
        self._leaders[key] = leader

    def hypothesize(self, key):
        counter = self.votes.get(key)
        if not counter:
            return Hypothesis()
        ranked = [(v, c) for v, c in counter.most_common() if c > 0]
        if not ranked:
            return Hypothesis()
        total = sum(c for _, c in ranked)
        value, support = ranked[0]
        confidence = support / total
        contradictions = total - support
        if confidence < self.min_confidence or support < self.min_support:
            return Hypothesis(-1, confidence, support, contradictions,
                              tuple(ranked[1:4]))
        return Hypothesis(value, confidence, support, contradictions,
                          tuple(ranked[1:4]))

    def false_conclusions(self, truth):
        """Cells whose leading hypothesis disagrees with a truth map."""
        wrong = total = 0
        for key, expected in truth.items():
            h = self.hypothesize(key)
            if h.abstains:
                continue
            total += 1
            wrong += h.value != expected
        return wrong, total

    def decay(self, factor, key_prefix=None):
        """Stage 3: stale votes fade when the world changes.

        Multiplies vote counts by factor, optionally only for keys
        starting with key_prefix (one context), so adaptation to a
        changed context never erases an unchanged one.
        """
        for key, counter in self.votes.items():
            if key_prefix is not None and key[:len(key_prefix)] != key_prefix:
                continue
            for value in list(counter):
                counter[value] *= factor
            ranked = [(v, c) for v, c in counter.most_common() if c > 0]
            self._leaders[key] = ranked[0][0] if ranked else None

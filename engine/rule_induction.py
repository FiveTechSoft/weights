"""Formulate and infer rules from experiences in discovered codes.

A rule here is a context table over discovered codes, induced by
voting: positive experiences support a result code, negative
experiences vote against it, contradictory noise is outvoted. The
operation itself is never given and never named.
"""
try:
    from .hypothesis_engine import HypothesisEngine
except ImportError:  # direct script use
    from hypothesis_engine import HypothesisEngine


class RuleInducer:
    def __init__(self, code):
        self.code = code
        self.engine = HypothesisEngine()

    def learn(self, episodes):
        for ctx, x, y, r, positive in episodes:
            key = (ctx, self.code[x], self.code[y])
            self.engine.observe(key, self.code[r], positive)
        return self

    def predict_code(self, ctx, code_x, code_y):
        """Hypothesis for a pair of codes in a context (may abstain)."""
        return self.engine.hypothesize((ctx, code_x, code_y))

    def predict(self, ctx, x, y):
        return self.predict_code(ctx, self.code[x], self.code[y])

    def tables(self, n_ctx=2, n_codes=16):
        """Materialised rule tables; -1 where the organism abstains."""
        return [[[self.predict_code(ctx, a, b).value
                  for b in range(n_codes)] for a in range(n_codes)]
                for ctx in range(n_ctx)]

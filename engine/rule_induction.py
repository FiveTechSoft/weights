"""Formulate and infer rules from experiences in discovered codes.

A rule here is a context table over discovered codes, induced by
voting: positive experiences support a result code, negative
experiences vote against it, contradictory noise is outvoted. The
operation itself is never given and never named.
"""
try:
    from .hypothesis_engine import Hypothesis, HypothesisEngine
except ImportError:  # direct script use
    from hypothesis_engine import Hypothesis, HypothesisEngine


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


class ContextRuleInducer:
    """Stage 3 inducer: per-context codes, reliability, drift decay.

    Codes may differ per context (polysemy). Per-symbol reliability
    is measured against the organism's own tables: a symbol whose
    lived results disagree with its code's rule too often (a homonym)
    is marked unreliable and predictions involving it abstain.
    Drift: new episodes are first predicted; if the error rate in a
    context crosses the declared threshold, that context's stale
    votes decay before learning, so a silent law change is adapted
    to without erasing the other context.
    """

    def __init__(self, code_by_ctx, reliability_floor=0.75,
                 drift_error=0.35, decay_factor=0.05):
        self.code_by_ctx = code_by_ctx
        self.engine = HypothesisEngine()
        self.reliability_floor = reliability_floor
        self.drift_error = drift_error
        self.decay_factor = decay_factor
        self.unreliable = set()   # (ctx, symbol)
        self.drift_events = []
        self.merged_codes = {}

    def code(self, ctx, symbol):
        return self.code_by_ctx[(ctx, symbol)]

    def learn(self, episodes):
        if not self.engine.votes:
            self._merge_result_codes(episodes)
        for ctx, x, y, r, positive in episodes:
            key = (ctx, self.code(ctx, x), self.code(ctx, y))
            self.engine.observe(key, self.code(ctx, r), positive)
        self._measure_reliability(episodes)
        return self

    def _merge_result_codes(self, episodes):
        """Stage 4: merge codes split across one concept.

        A role-restricted alias can keep its own code, splitting one
        concept across two codes; result votes then split and clean
        symbols look unreliable. Two codes that co-occur as results
        in the same table cells across many cells are equivalent -
        generic evidence from experiences alone. Homonyms never
        appear as results, so they cannot merge this way.
        """
        from collections import Counter, defaultdict
        cells = defaultdict(Counter)
        for ctx, x, y, r, positive in episodes:
            if positive:
                key = (ctx, self.code(ctx, x), self.code(ctx, y))
                cells[key][self.code(ctx, r)] += 1
        present = defaultdict(set)
        for cell, counter in cells.items():
            for code, count in counter.items():
                if count >= 2:
                    present[code].add(cell)
        parent = {}

        def find(a):
            parent.setdefault(a, a)
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        codes = sorted(present)
        for i, u in enumerate(codes):
            for v in codes[i + 1:]:
                shared = len(present[u] & present[v])
                if shared >= 8 and shared >= 0.5 * min(
                        len(present[u]), len(present[v])):
                    ru, rv = find(u), find(v)
                    if ru != rv:
                        parent[max(ru, rv)] = min(ru, rv)
        if parent:
            self.code_by_ctx = {
                key: find(code) if code in parent else code
                for key, code in self.code_by_ctx.items()}
            self.merged_codes = {c: find(c) for c in parent
                                 if find(c) != c}

    def _measure_reliability(self, episodes):
        agree, total = {}, {}
        for ctx, x, y, r, positive in episodes:
            if not positive:
                continue
            h = self.predict_code(ctx, self.code(ctx, x), self.code(ctx, y))
            if h.abstains:
                continue
            ok = h.value == self.code(ctx, r)
            for sym in (x, y):
                total[(ctx, sym)] = total.get((ctx, sym), 0) + 1
                agree[(ctx, sym)] = agree.get((ctx, sym), 0) + ok
        contexts = {ctx for ctx, _ in total}
        self.unreliable = {k for k in self.unreliable
                           if k[0] not in contexts} | {
            key for key, n in total.items()
            if n >= 20 and agree[key] / n < self.reliability_floor}

    def predict_code(self, ctx, code_x, code_y):
        return self.engine.hypothesize((ctx, code_x, code_y))

    def predict(self, ctx, x, y):
        if (ctx, x) in self.unreliable or (ctx, y) in self.unreliable:
            return Hypothesis(-1, 0.0, 0, 0, ())
        return self.predict_code(ctx, self.code(ctx, x), self.code(ctx, y))

    def solve_composition(self, ctx1, x, y, ctx2, z):
        mid = self.predict(ctx1, x, y)
        if mid.abstains:
            return mid
        if (ctx2, z) in self.unreliable:
            return Hypothesis(-1, 0.0, 0, 0, ())
        return self.predict_code(ctx2, mid.value, self.code(ctx2, z))

    def adapt(self, episodes):
        """Learn new episodes, decaying a context whose law changed."""
        by_ctx = {}
        for ep in episodes:
            by_ctx.setdefault(ep[0], []).append(ep)
        for ctx, eps in sorted(by_ctx.items()):
            judged = errors = 0
            for _, x, y, r, positive in eps:
                if not positive:
                    continue
                h = self.predict_code(ctx, self.code(ctx, x),
                                      self.code(ctx, y))
                if h.abstains:
                    continue
                judged += 1
                errors += h.value != self.code(ctx, r)
            rate = errors / judged if judged else 0.0
            if judged and rate > self.drift_error:
                self.engine.decay(self.decay_factor, key_prefix=(ctx,))
                self.drift_events.append((ctx, round(rate, 4)))
        return self.learn(episodes)

    def tables(self, n_ctx=2, n_codes=16):
        return [[[self.predict_code(ctx, a, b).value
                  for b in range(n_codes)] for a in range(n_codes)]
                for ctx in range(n_ctx)]


class TableInducer:
    """Stage 4: an inducer rebuilt from a consolidated artifact alone.

    Recall must work from what memory stored (per-context codes,
    tables, unreliable symbols), not from a live object kept in RAM:
    retention across successive worlds is measured on this rebuild.
    """

    def __init__(self, artifact):
        codes = artifact["codes"]
        self.code_by_ctx = {(ctx, s): codes[ctx * 64 + s]
                            for ctx in range(2) for s in range(64)}
        self._tables = artifact["tables"]
        self.unreliable = {tuple(k)
                           for k in artifact.get("unreliable", [])}

    def code(self, ctx, symbol):
        return self.code_by_ctx[(ctx, symbol)]

    def predict_code(self, ctx, code_x, code_y):
        try:
            value = self._tables[ctx][code_x][code_y]
        except (IndexError, TypeError):
            value = -1
        if value is None or value < 0:
            return Hypothesis(-1, 0.0, 0, 0, ())
        return Hypothesis(value, 1.0, 1, 0, ())

    def predict(self, ctx, x, y):
        if (ctx, x) in self.unreliable or (ctx, y) in self.unreliable:
            return Hypothesis(-1, 0.0, 0, 0, ())
        return self.predict_code(ctx, self.code(ctx, x), self.code(ctx, y))

    def solve_composition(self, ctx1, x, y, ctx2, z):
        mid = self.predict(ctx1, x, y)
        if mid.abstains:
            return mid
        if (ctx2, z) in self.unreliable:
            return Hypothesis(-1, 0.0, 0, 0, ())
        return self.predict_code(ctx2, mid.value, self.code(ctx2, z))

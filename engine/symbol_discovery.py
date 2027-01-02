"""Discover symbols, aliases and equivalences from experiences alone.

Generic mechanism given, declared: symbols interchangeable in context
are the same code. Two symbols are compared by the distribution of
result symbols they produce as first and as second input, over shared
contexts and partners. Aliases share that distribution; different
concepts produce disjoint alias sets. No dictionary is received.
"""
import itertools
from collections import Counter, defaultdict


def _profiles(episodes):
    rows, cols = defaultdict(dict), defaultdict(dict)
    for ctx, x, y, r, positive in episodes:
        if not positive:
            continue
        rows[x].setdefault((ctx, y), Counter())[r] += 1
        cols[y].setdefault((ctx, x), Counter())[r] += 1
    return rows, cols


def _overlap(c1, c2):
    t1, t2 = sum(c1.values()), sum(c2.values())
    return sum(min(c1[k] / t1, c2[k] / t2) for k in set(c1) & set(c2))


def _similarity(d1, d2):
    common = set(d1) & set(d2)
    if len(common) < 12:
        return 0.0
    return sum(_overlap(d1[k], d2[k]) for k in common) / len(common)


def discover_codes(episodes, n_sym=64, threshold=0.28):
    """Return (code per symbol, number of codes discovered)."""
    rows, cols = _profiles(episodes)
    parent = list(range(n_sym))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in itertools.combinations(range(n_sym), 2):
        if (_similarity(rows[a], rows[b]) >= threshold
                and _similarity(cols[a], cols[b]) >= threshold):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra
    groups = defaultdict(list)
    for s in range(n_sym):
        groups[find(s)].append(s)
    code = {}
    for i, members in enumerate(sorted(groups.values(), key=min)):
        for s in members:
            code[s] = i
    return code, len(groups)


def _context_profiles(episodes):
    rows, cols, results = {}, {}, {}
    for ctx, x, y, r, positive in episodes:
        if not positive:
            continue
        rows.setdefault((ctx, x), {}).setdefault(y, Counter())[r] += 1
        cols.setdefault((ctx, y), {}).setdefault(x, Counter())[r] += 1
        results.setdefault((ctx, r), set()).add((x, y))
    return rows, cols, results


def _result_similarity(s1, s2):
    """Jaccard overlap of lived pairs producing each symbol."""
    if len(s1) < 8 or len(s2) < 8:
        return None
    return len(s1 & s2) / len(s1 | s2)


def _side_similarity(d1, d2):
    """Overlap on shared partners; None when a side is unobserved."""
    if not d1 or not d2:
        return None
    common = set(d1) & set(d2)
    if len(common) < 8:
        return None
    return sum(_overlap(d1[k], d2[k]) for k in common) / len(common)


def discover_codes_by_context(episodes, n_sym=64, n_ctx=2, threshold=0.28):
    """Stage 3: codes per context, aligned into one canonical space.

    A symbol may mean one thing in context 0 and another in context 1
    (polysemy), and may only ever be seen in one input role (partial
    alias): symbols merge when every observed side agrees and at
    least one side is observed. Context code spaces are then aligned
    by symbol overlap (majority of a group's symbols), a generic
    mechanism that uses no dictionary: most aliases are stable, so
    the group representing a concept in context 1 overlaps the group
    representing it in context 0. Returns (code_by_ctx, n_codes)
    with code_by_ctx[(ctx, symbol)] in canonical codes.
    """
    rows, cols, results = _context_profiles(episodes)
    groups_by_ctx = []
    for ctx in range(n_ctx):
        parent = list(range(n_sym))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        # Result-role Jaccard lives on a lower scale than the
        # input-role overlaps, so it carries its own threshold.
        limits = [threshold, threshold, 0.08]

        def sides_of(a, b):
            return [_side_similarity(rows.get((ctx, a), {}),
                                     rows.get((ctx, b), {})),
                    _side_similarity(cols.get((ctx, a), {}),
                                     cols.get((ctx, b), {})),
                    _result_similarity(results.get((ctx, a), set()),
                                       results.get((ctx, b), set()))]

        def compatible(a, b):
            observed = [(s, lim) for s, lim in zip(sides_of(a, b), limits)
                        if s is not None]
            return bool(observed) and all(s >= lim for s, lim in observed)

        def contradicts(a, b):
            return any(s is not None and s < lim / 2
                       for s, lim in zip(sides_of(a, b), limits))

        candidates = []
        for a, b in itertools.combinations(range(n_sym), 2):
            if compatible(a, b):
                strength = min(s / lim for s, lim
                               in zip(sides_of(a, b), limits)
                               if s is not None)
                candidates.append((strength, a, b))
        members = {s: [s] for s in range(n_sym)}
        for _, a, b in sorted(candidates, reverse=True):
            ra, rb = find(a), find(b)
            if ra == rb:
                continue
            # A homonym is similar to both of its concepts; merging
            # through it must not merge groups that contradict.
            if any(contradicts(u, v) for u in members[ra]
                   for v in members[rb]):
                continue
            parent[rb] = ra
            members[ra] += members.pop(rb)
        groups = defaultdict(list)
        for s in range(n_sym):
            groups[find(s)].append(s)
        groups_by_ctx.append(sorted(groups.values(), key=min))
    # Canonical codes from context 0; align later contexts by overlap.
    code_by_ctx = {}
    canonical = {}
    for i, members in enumerate(groups_by_ctx[0]):
        for s in members:
            canonical[s] = i
            code_by_ctx[(0, s)] = i
    n_codes = len(groups_by_ctx[0])
    for ctx in range(1, n_ctx):
        # Greedy best-overlap matching, largest overlap first.
        candidates = []
        for gi, members in enumerate(groups_by_ctx[ctx]):
            overlap = Counter(canonical[s] for s in members)
            for code, count in overlap.items():
                candidates.append((count, gi, code))
        assigned, used = {}, set()
        for count, gi, code in sorted(candidates, reverse=True):
            if gi not in assigned and code not in used:
                assigned[gi] = code
                used.add(code)
        for gi, members in enumerate(groups_by_ctx[ctx]):
            code = assigned.get(gi)
            if code is None:      # genuinely new code, keep it distinct
                code = n_codes
                n_codes += 1
            for s in members:
                code_by_ctx[(ctx, s)] = code
    return code_by_ctx, n_codes

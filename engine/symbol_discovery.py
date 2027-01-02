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

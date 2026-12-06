"""Read-only native PLE row preflight for fixed unpadded, uncached cohorts.

An allowed row is not a globally safe row. Only direct row aliases in the
supplied cohort are excluded; downstream behavioral preservation is separate.
"""
from collections import defaultdict

from engine.ple_address import ngram_rows


def audit_aliases(cases, *, vocab_size, eos, multipliers, head_sizes, head_offsets):
    """Recompute addresses; distinguish repeated contexts from hash collisions."""
    if len(multipliers)!=3 or len(head_sizes)!=16:
        raise ValueError("unsupported PLE layout")
    rows = defaultdict(list)
    names = set()
    for case in cases:
        name = case["id"]
        tokens = case["tokens"]
        if not isinstance(name,str) or not name or name in names:
            raise ValueError("invalid or duplicate case ID")
        names.add(name)
        addresses = ngram_rows(tokens,vocab_size=vocab_size,eos=eos,
                               multipliers=multipliers,head_sizes=head_sizes,
                               head_offsets=head_offsets)
        if "rows" in case and case["rows"]!=addresses:
            raise ValueError("archived native addresses disagree with calculation")
        history = []
        for pos,(token,ids) in enumerate(zip(tokens,addresses)):
            context = [token]+list(reversed(history[-2:]))
            context += [eos]*(3-len(context))
            for head,row in enumerate(ids):
                order = 2+head//8
                rows[row].append((name,pos,head,tuple(context[:order])))
            if token==eos:
                history.clear()
            else:
                history.append(token)
    if not rows:
        raise ValueError("empty cohort")
    if any(len({v[2] for v in visits})!=1 for visits in rows.values()):
        raise ValueError("row shared across disjoint heads")
    return dict(rows)


def protection_partition(rows, target_cases, protected_cases):
    """Require a complete, disjoint assignment of observed cases.

    Veto target rows touched by a protected case or by distinct n-grams.
    Return sorted row IDs for transparent preflight, never edit a tensor.
    """
    target = set(target_cases)
    protected = set(protected_cases)
    observed = {v[0] for visits in rows.values() for v in visits}
    if not target or not protected or target & protected or target | protected != observed:
        raise ValueError("target/protection cases must partition the cohort")
    result = dict(eligible=[],shared=[],collision_only=[],protected_only=[],collisions=[])
    for row,visits in sorted(rows.items()):
        names = {v[0] for v in visits}
        collision = len({v[3] for v in visits})>1
        if collision:
            result["collisions"].append(row)
        if not names & target:
            bucket = "protected_only"
        elif names & protected:
            bucket = "shared"
        elif collision:
            bucket = "collision_only"
        else:
            bucket = "eligible"
        result[bucket].append(row)
    return result


def require_eligible(rows, target_cases, protected_cases, requested_rows):
    """Fail closed for unknown, shared, colliding or duplicate candidate rows."""
    requested = list(requested_rows)
    if not requested or any(type(r) is not int for r in requested) or len(set(requested))!=len(requested):
        raise ValueError("invalid candidate row list")
    partition = protection_partition(rows,target_cases,protected_cases)
    if set(requested)-set(partition["eligible"]):
        raise ValueError("candidate contains unobserved, shared or colliding PLE row")
    return sorted(requested)

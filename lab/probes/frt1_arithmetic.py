"""Fixed arithmetic preservation cohorts for FRT-1."""
import random


def build_arithmetic_cohorts():
    rng = random.Random(2026120901)
    pools = {True: [], False: []}
    for op in ("+", "-", "*"):
        for a in range(2, 20):
            for b in range(2, 20):
                if op in ("+", "*") and a > b:
                    continue
                correct = {"+": a+b, "-": a-b, "*": a*b}[op]
                # One claim per operand pair, preventing cross-split leakage.
                truth = bool(rng.randrange(2))
                claim = correct if truth else correct + rng.choice((-3,-2,-1,1,2,3))
                pools[truth].append((f"{a} {op} {b} = {claim}", truth))
    for pool in pools.values():
        rng.shuffle(pool)
    result = {}
    offset = 0
    for name, count in (("preservation_discovery", 128),
                        ("preservation_acceptance", 200)):
        half = count // 2
        rows = pools[True][offset:offset+half] + pools[False][offset:offset+half]
        if len(rows) != count:
            raise RuntimeError("insufficient arithmetic examples")
        rng.shuffle(rows)
        result[name] = rows
        offset += half
    return result

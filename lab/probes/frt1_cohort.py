"""Deterministic logic cohort generator; no model access."""
import random


def expression(rng, depth):
    if depth == 0:
        value = bool(rng.randrange(2))
        return ("TRUE" if value else "FALSE"), value
    op = rng.choice(("AND", "OR", "XOR", "NOT"))
    left, a = expression(rng, depth-1)
    if op == "NOT":
        return f"(NOT {left})", not a
    right, b = expression(rng, depth-1)
    value = {"AND": a and b, "OR": a or b, "XOR": a != b}[op]
    return f"({left} {op} {right})", value


def cohort(seed, count, excluded=()):
    if count <= 0 or count % 2:
        raise ValueError("positive even count required")
    rng = random.Random(seed)
    seen = set(excluded)
    rows = []
    counts = {True: 0, False: 0}
    for _ in range(count * 1000):
        expr, value = expression(rng, rng.choice((3, 4, 5)))
        if expr in seen or counts[value] >= count // 2:
            continue
        seen.add(expr)
        counts[value] += 1
        rows.append((expr, value))
        if len(rows) == count:
            rng.shuffle(rows)
            return rows
    raise RuntimeError("cohort exhausted")


def build_cohorts():
    result = {}
    seen = set()
    for name, seed, count in (("discovery", 2026120801, 128),
                              ("donor_gate", 2026120802, 100),
                              ("acceptance", 2026120803, 200)):
        rows = cohort(seed, count, seen)
        result[name] = rows
        seen.update(expr for expr, _ in rows)
    return result

"""Sealed forced-choice accuracy measurement (round 61).

Round 58 decided the ALTER preservation claim on surprisal alone.
Antonio's task 2 (2026-12-14) asks for the same experiment measured
as real accuracy on sealed questions. This module is the bookkeeping
that keeps that honest:

- a sealed set is a list of items ``{prompt, correct, wrong}`` frozen
  by a SHA-256 over its canonical JSON *before* any edited arm runs;
  the hash is what the spec note records, so a set changed after a
  first look is a different set and must be re-sealed and declared;
- accuracy is forced choice: the arm scores both continuations
  (mean per-token log-probability of the answer tokens) and the item
  is correct when the correct continuation scores strictly higher;
  ties count as wrong, never as half a point;
- counts are reported as x/N alongside percentages, and the success
  rule is a pure function of the counts, declared before evaluation:
  gated target accuracy must beat base by a declared margin and beat
  the same-norm control mean, and gated retention accuracy must be
  at least the ungated arm's and within a declared tolerance of base.
"""
import hashlib
import json


def seal_items(items):
    """Validate a sealed item list and return its SHA-256 hex digest.

    Items are dicts with non-empty string ``prompt``/``correct``/
    ``wrong`` and correct != wrong. Duplicate prompts are rejected:
    a sealed set that asks the same question twice inflates N.
    """
    if not items:
        raise ValueError("sealed set must contain at least one item")
    seen = set()
    canonical = []
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"sealed item {i} is not a dict: {item!r}")
        row = {}
        for key in ("prompt", "correct", "wrong"):
            value = item.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"sealed item {i} needs a non-empty {key!r}: {item!r}")
            row[key] = value
        if row["correct"] == row["wrong"]:
            raise ValueError(
                f"sealed item {i} has correct == wrong: {item!r}")
        if row["prompt"] in seen:
            raise ValueError(f"sealed set repeats prompt {row['prompt']!r}")
        seen.add(row["prompt"])
        canonical.append(row)
    payload = json.dumps(canonical, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def forced_choice_counts(pairs):
    """Count wins from (correct_score, wrong_score) pairs.

    Strictly greater wins; a tie is not a correct answer.
    Returns ``(correct, total)``.
    """
    pairs = list(pairs)
    if not pairs:
        raise ValueError("forced_choice_counts needs at least one pair")
    correct = 0
    for i, pair in enumerate(pairs):
        good, bad = pair
        for score in (good, bad):
            if score != score or score in (float("inf"), float("-inf")):
                raise ValueError(f"score pair {i} is not finite: {pair!r}")
        if good > bad:
            correct += 1
    return correct, len(pairs)


def accuracy_verdict(base_target, gated_target, control_target_mean,
                     base_retention, ungated_retention, gated_retention,
                     min_target_gain_items=4, max_retention_loss_items=2):
    """Pre-declared round-61 success rule over (correct, total) counts.

    Positive only if both hold:
    - gated target beats base by >= ``min_target_gain_items`` items
      and beats the same-norm random-control mean (in items);
    - gated retention is at least the ungated arm's count and loses
      at most ``max_retention_loss_items`` against base.
    All arms must share the same totals per set, else the comparison
    is meaningless and this raises instead of guessing.
    """
    for name, counts in (("base_target", base_target),
                         ("gated_target", gated_target),
                         ("base_retention", base_retention),
                         ("ungated_retention", ungated_retention),
                         ("gated_retention", gated_retention)):
        correct, total = counts
        if total <= 0 or not 0 <= correct <= total:
            raise ValueError(f"{name} counts out of range: {counts!r}")
    if base_target[1] != gated_target[1]:
        raise ValueError("target totals differ between base and gated")
    if not (base_retention[1] == ungated_retention[1]
            == gated_retention[1]):
        raise ValueError("retention totals differ between arms")
    target_ok = (gated_target[0] - base_target[0] >= min_target_gain_items
                 and gated_target[0] > control_target_mean)
    retention_ok = (gated_retention[0] >= ungated_retention[0]
                    and base_retention[0] - gated_retention[0]
                    <= max_retention_loss_items)
    return {"target_ok": bool(target_ok),
            "retention_ok": bool(retention_ok),
            "positive": bool(target_ok and retention_ok)}

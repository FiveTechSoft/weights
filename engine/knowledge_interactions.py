"""Read-only, per-query interaction audit for a pair of factual modules.

No inference, training, or parameter selection. All comparisons are paired
on identical query IDs. The retrospective union is an upper bound for
choosing between the two observed candidates, not an executable selector.
"""
import argparse
from collections import Counter
import json
from pathlib import Path


RELATIONS = ("capital", "region")
ARMS = ("base", "raw_capital", "raw_region", "raw_both",
        "corrected_capital", "corrected_region", "corrected_both")


def score(row, prediction):
    tokens = prediction["tokens"]
    if not isinstance(tokens, list) or not all(type(t) is int and t >= 0 for t in tokens):
        raise ValueError(f"invalid token sequence: {row['id']}")
    if row["split"] == "unknown":
        targets = row["forbidden"]
        if not targets or any(not t for t in targets):
            raise ValueError("empty forbidden target")
        if len(tokens) != max(map(len, targets)):
            raise ValueError(f"prediction length mismatch: {row['id']}")
        hit = any(tokens[:len(t)] == t for t in targets)
    else:
        expected = row["expected"]
        if not expected or len(tokens) != len(expected):
            raise ValueError(f"prediction length mismatch: {row['id']}")
        hit = tokens == expected
    if type(prediction["hit"]) is not bool or hit != prediction["hit"]:
        raise ValueError(f"archived score inconsistent with tokens: {row['id']}")
    return hit


def transitions(before, after):
    if set(before) != set(after):
        raise ValueError("unpaired comparison")
    counts = dict(retained=0, lost=0, gained=0, unresolved=0)
    detail = {}
    for key in sorted(before):
        a, b = before[key], after[key]
        label = ("retained" if b else "lost") if a else ("gained" if b else "unresolved")
        counts[label] += 1
        detail[key] = label
    return dict(counts=counts, by_id=detail, net_gain=counts["gained"]-counts["lost"])


def audit(rows, predictions):
    ids = {row["id"]: row for row in rows}
    if not ids or len(ids) != len(rows):
        raise ValueError("empty or duplicate query IDs")
    if set(predictions) != set(ARMS):
        raise ValueError("unexpected set of prediction arms")
    hits = {}
    for arm in ARMS:
        if set(predictions[arm]) != set(ids):
            raise ValueError(f"incomplete prediction arm: {arm}")
        hits[arm] = {key: score(row, predictions[arm][key]) for key, row in ids.items()}
    for row in rows:
        if row["split"] not in ("unseen", "unknown", "same_rel", "general"):
            raise ValueError("unexpected query split")
        if row["split"] == "unseen" and row.get("relation") not in RELATIONS:
            raise ValueError("unexpected unseen relation")
    reports = {}
    for relation in RELATIONS:
        keys = sorted(k for k,r in ids.items() if r["split"] == "unseen" and r["relation"] == relation)
        if not keys:
            raise ValueError(f"missing relation: {relation}")
        raw_single, corrected_single = f"raw_{relation}", f"corrected_{relation}"
        def subset(arm):
            return {k: hits[arm][k] for k in keys}
        raw = transitions(subset(raw_single), subset("raw_both"))
        corrected = transitions(subset(corrected_single), subset("corrected_both"))
        change = transitions(subset("raw_both"), subset("corrected_both"))
        solo_change = transitions(subset(raw_single), subset(corrected_single))
        # Which previously cooperative/harmful examples survive the correction?
        cooperation = [k for k in keys if not hits[raw_single][k] and hits["raw_both"][k]]
        interference = [k for k in keys if hits[raw_single][k] and not hits["raw_both"][k]]
        lost_cooperation = [k for k in cooperation if not hits["corrected_both"][k]]
        rescued_interference = [k for k in interference if hits["corrected_both"][k]]
        other = next(r for r in RELATIONS if r != relation)
        reports[relation] = dict(
            total=len(keys),
            arm_hits={arm: sum(hits[arm][k] for k in keys) for arm in ARMS},
            raw_interaction=raw, corrected_interaction=corrected,
            combined_change=change, singleton_change=solo_change,
            lost_cooperation_ids=lost_cooperation,
            rescued_interference_ids=rescued_interference,
            other_singleton_hits=dict(raw=sum(hits[f"raw_{other}"][k] for k in keys),
                                      corrected=sum(hits[f"corrected_{other}"][k] for k in keys)),
            retrospective_union_hits=sum(hits["raw_both"][k] or hits["corrected_both"][k] for k in keys),
            paired_rows=[dict(id=k, pattern="".join("1" if hits[a][k] else "0" for a in ARMS),
                              raw_interaction=raw["by_id"][k], corrected_interaction=corrected["by_id"][k],
                              combined_change=change["by_id"][k]) for k in keys])
    preservation, unknown = {}, {}
    for arm in ARMS:
        preservation[arm] = {}
        for split in ("same_rel","general"):
            keys = [k for k,r in ids.items() if r["split"] == split]
            baseline = [k for k in keys if hits["base"][k]]
            preservation[arm][split] = dict(kept=sum(hits[arm][k] for k in baseline),
                                            base_correct=len(baseline), total=len(keys))
        keys = [k for k,r in ids.items() if r["split"] == "unknown"]
        unknown[arm] = dict(false_hits=sum(hits[arm][k] for k in keys), total=len(keys))
    return dict(arm_order=list(ARMS), relations=reports, preservation=preservation, unknown=unknown,
                cohort_total=sum(r["total"] for r in reports.values()),
                retrospective_union_hits=sum(r["retrospective_union_hits"] for r in reports.values()),
                interaction_pattern_counts=dict(Counter(row["pattern"] for report in reports.values()
                                                       for row in report["paired_rows"])),
                behavior_certified=False,
                interpretation="Paired observed changes, not a causal or deployable selection certificate.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(json.loads(args.queries.read_text(encoding="utf-8")),
                   json.loads(args.predictions.read_text(encoding="utf-8")))
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, sort_keys=True)
        file.write("\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

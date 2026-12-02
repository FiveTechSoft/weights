"""K0 CPU smoke, external oracle only. No weights, no native or sealed evaluation."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .compile_tables import compile_corpus, canonical
from .fixtures import fixture, questions, question_hash
from .oracle import ExternalOracle


def smoke(seed=0, groups=25):
    source, facts, chains = fixture(seed, groups)
    artifact = compile_corpus(source)
    oracle = ExternalOracle(artifact)
    dev = questions(facts, chains, "dev")
    totals, correct = Counter(), Counter()
    for example in dev:
        kind = "unknown" if example.answer is None else example.query.kind
        totals[kind] += 1
        correct[kind] += int(oracle.answer(example.query) == example.answer)
    report = {
        "phase": "K0", "arm": "external_structured_lookup_only", "seed": seed,
        "facts": len(artifact["facts"]), "artifact_sha256": artifact["sha256"],
        "dev_sha256": question_hash(dev),
        "scores": {k: {"correct": correct[k], "total": n} for k, n in sorted(totals.items())},
        "pass": all(correct[k] == n for k, n in totals.items()),
        "native_weights_edited": False, "sealed_scored": False, "gradient_steps": 0,
    }
    return artifact, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--groups", type=int, default=25)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    artifact, report = smoke(args.seed, args.groups)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, value in (("tables.json", artifact), ("report.json", report)):
        (args.output / name).write_bytes(canonical(value) + b"\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

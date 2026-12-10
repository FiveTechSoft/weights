"""Fail-closed admission for the multi-area TinyLlama factual compilation stage."""
import json
import math
from pathlib import Path


REQUIRED_GATES = frozenset({
    "direct_ge_85", "unseen_ge_75", "unknown_false_le_15",
    "same_rel_pres_ge_90", "general_pres_ge_90", "cold_reload_exact",
    "perplexity_drift_le_5pct", "unseen_margin_ge_50pp",
})


def preserve_compile_knowledge_report(ck_report, dest_path):
    """Persist the full compile_knowledge report next to the summary report.

    compile_knowledge_hf returns the full report dict (verdict, gates,
    compiled/base/placebo arms, cold diff) and also writes it as
    compile_knowledge_report.json into its out dir -- but every upgrade
    pipeline deleted that out dir, so until round 32 the saved reports kept
    only flattened summaries and no saved verdict could be re-checked with
    stage1_compiler_supported. Pipelines must call this before deleting the
    compiler out dir and record the returned file name in the summary
    report, so the guard can be re-run on the saved file. Returns the
    destination path as str. The report is JSON-serializable by
    construction (the compiler dumps it itself); a failure here is loud
    rather than silently dropping the evidence.
    """
    dest = Path(dest_path)
    dest.write_text(json.dumps(ck_report, indent=2) + "\n", encoding="utf-8")
    return str(dest)


REQUIRED_GATES = frozenset({
    "direct_ge_85", "unseen_ge_75", "unknown_false_le_15",
    "same_rel_pres_ge_90", "general_pres_ge_90", "cold_reload_exact",
    "perplexity_drift_le_5pct", "unseen_margin_ge_50pp",
})


def stage1_compiler_supported(report):
    """External benchmark improvement cannot override failed or absent compiler evidence."""
    if not isinstance(report, dict) or report.get("verdict") != "SUPPORTED":
        return False
    gates = report.get("gates")
    if not isinstance(gates, dict) or not REQUIRED_GATES <= gates.keys():
        return False
    if not all(value is True for value in gates.values()):
        return False
    diff = report.get("cold_reload_max_logit_diff")
    if type(diff) not in (int, float) or not math.isfinite(diff) or not 0 <= diff < 1e-4:
        return False
    accuracies = []
    totals = []
    for arm in ("compiled", "base", "placebo"):
        evidence = report.get(arm)
        if not isinstance(evidence, dict):
            return False
        acc = evidence.get("unseen_acc")
        total = evidence.get("unseen_total")
        if type(acc) not in (float, int) or not math.isfinite(acc) or not 0 <= acc <= 1:
            return False
        if type(total) is not int or total <= 0:
            return False
        accuracies.append(acc)
        totals.append(total)
    return len(set(totals)) == 1 and accuracies[0] - max(accuracies[1:]) >= 0.50

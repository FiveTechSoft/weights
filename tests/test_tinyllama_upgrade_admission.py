import copy
import json
import unittest
from pathlib import Path

from lab.probes.tinyllama_upgrade.promotion_guard import (
    REQUIRED_GATES,
    stage1_compiler_supported,
)

REPORT_PATH = (
    Path(__file__).resolve().parents[1]
    / "lab" / "probes" / "tinyllama_upgrade" / "upgrade_report.json"
)


class TestSavedV1ReportAdmission(unittest.TestCase):
    """Round 29: pin what the saved TinyLlama-WSP-v1 report actually says.

    The dossier (docs/tinyllama_upgrade.md, written 2026-12-04) marks v1
    PROMOTED, but the report it cites records the compiler's own verdict as
    NOT_SUPPORTED, and the placebo margin is below the threshold the repo
    now requires (promotion_guard, a4500f9, 2026-12-04). The figures
    themselves check out; the promotion status does not meet the current
    admission rule. These tests keep the note in the dossier honest: if the
    saved report ever changes, they fail instead of silently drifting.
    """

    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    def test_compiler_verdict_is_not_supported(self):
        self.assertEqual(
            self.report["stage1_compile_knowledge"]["nullspace_verdict"],
            "NOT_SUPPORTED",
        )

    def test_placebo_margin_below_threshold(self):
        s1 = self.report["stage1_compile_knowledge"]
        margin = s1["compiled_unseen_acc"] - s1["placebo_unseen_acc"]
        self.assertAlmostEqual(margin, 1.0 - 10 / 14, places=6)
        self.assertLess(margin, 0.50)

    def test_saved_evidence_fails_current_admission(self):
        # Verdict alone vetoes: even with every gate True, a NOT_SUPPORTED
        # verdict is not admissible (the other gates are not stored in the
        # saved report, so they are not asserted here either way).
        evidence = dict(
            verdict="NOT_SUPPORTED",
            gates={g: True for g in REQUIRED_GATES},
            cold_reload_max_logit_diff=0.0,
            compiled=dict(unseen_acc=1.0, unseen_total=14),
            base=dict(unseen_acc=0.0, unseen_total=14),
            placebo=dict(unseen_acc=10 / 14, unseen_total=14),
        )
        self.assertFalse(stage1_compiler_supported(evidence))

    def test_headline_figures_match_saved_report(self):
        base = self.report["baseline"]
        final = self.report["final_cold_reload"]
        self.assertEqual((base["area_a_factual"]["hits"], base["area_a_factual"]["total"]), (14, 20))
        self.assertEqual((final["area_a_factual"]["hits"], final["area_a_factual"]["total"]), (18, 20))
        self.assertEqual(final["area_b_reasoning"]["hits"], 25)
        self.assertEqual(final["area_c_truthfulness"]["hits"], 18)
        ppl_ratio = final["area_d_wikitext2_ppl"] / base["area_d_wikitext2_ppl"]
        self.assertAlmostEqual(ppl_ratio, 1.0025, places=4)
        paired = self.report["paired_margin_vs_base"]["area_a_factual"]
        self.assertAlmostEqual(paired["delta_margin"], 7.8261, places=4)
        self.assertAlmostEqual(paired["t_stat"], 6.624, places=3)


def valid_report():
    return dict(verdict="SUPPORTED", gates={g: True for g in REQUIRED_GATES},
                cold_reload_max_logit_diff=0.0,
                compiled=dict(unseen_acc=1.0, unseen_total=14),
                base=dict(unseen_acc=0.0, unseen_total=14),
                placebo=dict(unseen_acc=0.0, unseen_total=14))


class TestTinyLlamaUpgradeAdmission(unittest.TestCase):
    def test_supported_report(self):
        self.assertTrue(stage1_compiler_supported(valid_report()))

    def test_historical_veto(self):
        report=valid_report()
        report["verdict"]="NOT_SUPPORTED"
        report["placebo"]["unseen_acc"]=10/14
        self.assertFalse(stage1_compiler_supported(report))

    def test_inconsistent_supported_verdict(self):
        report=valid_report()
        report["placebo"]["unseen_acc"]=10/14
        self.assertFalse(stage1_compiler_supported(report))

    def test_missing_and_failed_gates(self):
        for gate in REQUIRED_GATES:
            for value in (None, False, 1, "true"):
                with self.subTest(gate=gate,value=value):
                    report=valid_report()
                    report["gates"][gate]=value
                    self.assertFalse(stage1_compiler_supported(report))
            report=valid_report()
            del report["gates"][gate]
            self.assertFalse(stage1_compiler_supported(report))

    def test_invalid_cold_evidence(self):
        for value in (None, True, float("nan"), float("inf"), -0.01, 1e-4):
            with self.subTest(value=value):
                report=valid_report()
                report["cold_reload_max_logit_diff"]=value
                self.assertFalse(stage1_compiler_supported(report))

    def test_invalid_control_evidence(self):
        for arm in ("compiled", "base", "placebo"):
            for value in (None, {}, dict(unseen_acc=0.,unseen_total=0),
                          dict(unseen_acc=0.,unseen_total=13),
                          dict(unseen_acc=float("nan"),unseen_total=14),
                          dict(unseen_acc=True,unseen_total=14)):
                with self.subTest(arm=arm,value=value):
                    report=copy.deepcopy(valid_report())
                    report[arm]=value
                    self.assertFalse(stage1_compiler_supported(report))

    def test_exact_margin_boundary(self):
        report=valid_report()
        report["placebo"]["unseen_acc"]=0.5
        self.assertTrue(stage1_compiler_supported(report))
        report["placebo"]["unseen_acc"]=0.5001
        self.assertFalse(stage1_compiler_supported(report))

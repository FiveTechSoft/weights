import copy
import unittest

from lab.probes.tinyllama_upgrade.promotion_guard import (
    REQUIRED_GATES,
    stage1_compiler_supported,
)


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

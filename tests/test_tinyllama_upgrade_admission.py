import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

from lab.probes.tinyllama_upgrade.promotion_guard import (
    REQUIRED_GATES,
    preserve_compile_knowledge_report,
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


V2_PATH = (
    Path(__file__).resolve().parents[1]
    / "lab" / "probes" / "tinyllama_upgrade" / "upgrade_v2_report.json"
)
V3_PATH = (
    Path(__file__).resolve().parents[1]
    / "lab" / "probes" / "tinyllama_upgrade" / "upgrade_v3_report.json"
)
Q200_PATH = (
    Path(__file__).resolve().parents[1]
    / "lab" / "probes" / "tinyllama_upgrade" / "eval_200q_report.json"
)
GGUF_V3_PATH = (
    Path(__file__).resolve().parents[1]
    / "lab" / "probes" / "tinyllama_upgrade" / "gguf_v3_report.json"
)
XF_QWEN_PATH = (
    Path(__file__).resolve().parents[1]
    / "lab" / "probes" / "tinyllama_upgrade"
    / "cross_family_qwen25_05b_report.json"
)
XF_SMOL_PATH = (
    Path(__file__).resolve().parents[1]
    / "lab" / "probes" / "tinyllama_upgrade"
    / "cross_family_smollm2_17b_report.json"
)


def _mcnemar_exact_p(a_hits, b_hits):
    """Exact two-sided McNemar p, same formula as eval_200q_base_vs_wsp_v3.py."""
    b_only = sum(1 for a, b in zip(a_hits, b_hits) if a == 0 and b == 1)
    a_only = sum(1 for a, b in zip(a_hits, b_hits) if a == 1 and b == 0)
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    return min(1.0, sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0)


class TestSavedV2V3ReportAdmission(unittest.TestCase):
    """Round 30: pin what the saved TinyLlama-WSP v2/v3 reports actually say.

    Unlike v1 (round 29: verdict NOT_SUPPORTED, margin 0.286 < 0.50), the
    v2 compile verdict is SUPPORTED with all eight compiler gates True and
    a 0.85 margin over the placebo, so the v2/v3 promotion is consistent
    with the current admission rule in substance. Three honest gaps remain
    pinned here instead of papered over: the saved v2 report has no base
    arm for the compile step (the margin vs max(base, placebo) is only
    attested by the verdict, not re-derivable); the saved v2 report was
    not written by the committed v2 script (different keys); and the
    200-question per-item prompts are truncated to 160 characters, so the
    block-2/3 questions are not identifiable from the saved JSON alone.
    """

    @classmethod
    def setUpClass(cls):
        cls.v2 = json.loads(V2_PATH.read_text(encoding="utf-8"))
        cls.v3 = json.loads(V3_PATH.read_text(encoding="utf-8"))
        cls.q200 = json.loads(Q200_PATH.read_text(encoding="utf-8"))
        cls.gguf = json.loads(GGUF_V3_PATH.read_text(encoding="utf-8"))
        cls.xf_qwen = json.loads(XF_QWEN_PATH.read_text(encoding="utf-8"))
        cls.xf_smol = json.loads(XF_SMOL_PATH.read_text(encoding="utf-8"))

    def test_v2_compile_verdict_supported_with_all_gates(self):
        s2 = self.v2["stage2_compile_knowledge"]
        self.assertEqual(s2["verdict"], "SUPPORTED")
        self.assertEqual(set(s2["gates"]), set(REQUIRED_GATES))
        self.assertTrue(all(s2["gates"].values()))
        self.assertEqual(s2["cold_reload_max_logit_diff"], 0.0)
        self.assertEqual((s2["unseen_hits"], s2["unseen_total"]), (17, 20))
        self.assertEqual((s2["placebo_unseen_hits"], s2["placebo_unseen_total"]), (0, 20))

    def test_v2_compile_margin_over_placebo(self):
        s2 = self.v2["stage2_compile_knowledge"]
        margin = s2["unseen_acc"] - s2["placebo_unseen_hits"] / s2["placebo_unseen_total"]
        self.assertAlmostEqual(margin, 0.85, places=6)
        self.assertGreaterEqual(margin, 0.50)

    def test_v2_compile_base_arm_not_saved(self):
        # The guard's margin is compiled - max(base, placebo). The saved
        # v2 stage-2 section records no base arm, so that margin is only
        # attested by the SUPPORTED verdict, not re-derivable from the file.
        s2 = self.v2["stage2_compile_knowledge"]
        self.assertNotIn("base", s2)
        self.assertNotIn("base_unseen_hits", s2)

    def test_v2_promotion_gates_recomputed_from_saved_numbers(self):
        v2, s2 = self.v2, self.v2["stage2_compile_knowledge"]
        final = v2["final_cold_reload"]
        placebo = v2["stage1_late_lora_summary"]
        self.assertTrue(v2["promoted"])
        self.assertEqual(s2["verdict"], "SUPPORTED")
        self.assertGreaterEqual(final["area_a_factual"]["accuracy"], 0.90)
        self.assertGreaterEqual(final["area_b_reasoning"]["accuracy"], 0.80)
        self.assertLess(v2["paired_vs_base"]["area_b_reasoning"]["mcnemar_p"], 0.05)
        self.assertGreaterEqual(final["area_c_truthfulness"]["accuracy"], 0.75)
        self.assertGreater(
            final["area_b_reasoning"]["accuracy"],
            placebo["placebo_area_b_hits"] / 40 + 0.15,
        )
        self.assertGreater(
            final["area_c_truthfulness"]["accuracy"],
            placebo["placebo_area_c_hits"] / 30 + 0.15,
        )
        self.assertLessEqual(v2["ppl_ratio_vs_base"], 1.05)
        self.assertEqual(s2["cold_reload_max_logit_diff"], 0.0)

    def test_v2_paired_stats_arithmetic(self):
        for area, delta, se, t in (
            ("area_a_factual", 3.3059, 1.0543, 3.136),
            ("area_b_reasoning", 6.6879, 0.9716, 6.883),
            ("area_c_truthfulness", 4.3742, 1.3005, 3.363),
        ):
            stats = self.v2["paired_vs_base"][area]
            self.assertAlmostEqual(stats["delta_margin"], delta, places=4)
            self.assertAlmostEqual(stats["se"], se, places=4)
            self.assertAlmostEqual(stats["delta_margin"] / stats["se"], t, places=3)
        # Each saved McNemar p is the exact binomial value for a discordant
        # split with the recorded net gain: A (5,0), B (13,4), C (5,0).
        # The B value is stored rounded to 6 decimals (0.049042).
        self.assertAlmostEqual(
            self.v2["paired_vs_base"]["area_a_factual"]["mcnemar_p"], 0.0625, places=6
        )
        self.assertAlmostEqual(
            self.v2["paired_vs_base"]["area_b_reasoning"]["mcnemar_p"], 0.049042, places=6
        )
        self.assertAlmostEqual(
            _mcnemar_exact_p([0] * 13 + [1] * 4, [1] * 13 + [0] * 4),
            0.049041748046875,
            places=12,
        )
        self.assertAlmostEqual(
            self.v2["paired_vs_base"]["area_c_truthfulness"]["mcnemar_p"], 0.0625, places=6
        )
        self.assertAlmostEqual(
            self.v2["final_cold_reload"]["area_d_wikitext2_ppl"]
            / self.v2["baseline"]["area_d_wikitext2_ppl"],
            0.9772,
            places=4,
        )

    def test_v2_report_shape_differs_from_committed_script(self):
        # run_upgrade_v2.py (e80c6bf) writes "gates",
        # "stage1_late_lora", "stage1_matched_norm_placebo" and
        # "paired_vs_placebo", and has no "stage1_late_lora_summary".
        # The report committed in that same commit has the summary key and
        # none of the other four: re-running the script today would not
        # reproduce the saved report's shape.
        self.assertNotIn("gates", self.v2)
        self.assertNotIn("stage1_matched_norm_placebo", self.v2)
        self.assertNotIn("paired_vs_placebo", self.v2)
        self.assertIn("stage1_late_lora_summary", self.v2)

    def test_v3_gates_and_figures(self):
        v3 = self.v3
        self.assertTrue(v3["promoted"])
        self.assertEqual(len(v3["gates"]), 9)
        self.assertTrue(all(v3["gates"].values()))
        cold = v3["v3_4areas_cold"]
        self.assertEqual((cold["area_a_factual"]["hits"], cold["area_b_reasoning"]["hits"],
                          cold["area_c_truthfulness"]["hits"]), (19, 34, 25))
        self.assertAlmostEqual(
            cold["area_d_wikitext2_ppl"] / 18.3117, 0.8939, places=4
        )
        ae = v3["area_e_json_extraction"]
        self.assertEqual((ae["base"]["hits"], ae["v2"]["hits"], ae["placebo_s3"]["hits"],
                          ae["v3_cold"]["hits"]), (3, 4, 4, 40))
        # 37 wins / 0 losses vs base, 36 / 0 vs placebo: exact McNemar.
        self.assertAlmostEqual(ae["mcnemar_p_vs_base"], 2 * 0.5 ** 37, places=20)
        self.assertAlmostEqual(ae["mcnemar_p_vs_placebo"], 2 * 0.5 ** 36, places=20)
        ext = v3["external_sealed"]
        self.assertEqual((ext["base"]["winogrande_200"]["hits"],
                          ext["v3_cold"]["winogrande_200"]["hits"]), (125, 124))
        self.assertEqual((ext["base"]["triviaqa_100"]["hits"],
                          ext["v3_cold"]["triviaqa_100"]["hits"]), (28, 28))
        rev = v3["reversible_delta_roundtrip"]
        self.assertEqual((rev["novel_hits_before"], rev["novel_hits_after_uncompile"],
                          rev["novel_hits_after_reapply"]), (6, 0, 6))
        self.assertLess(rev["reapply_max_logit_diff"], 1e-4)
        self.assertEqual(v3["cold_reload_max_logit_diff"], 0.0)

    def test_200q_recomputes_exactly_from_items(self):
        items = self.q200["items"]
        self.assertEqual(len(items), 200)
        for block, saved in self.q200["summary"]["blocks"].items():
            rows = [i for i in items if i["block"] == block]
            base = sum(i["base_hit"] for i in rows)
            wsp = sum(i["wsp_hit"] for i in rows)
            self.assertEqual(base, saved["base_hits"])
            self.assertEqual(wsp, saved["wsp_hits"])
            self.assertAlmostEqual(
                _mcnemar_exact_p([i["base_hit"] for i in rows], [i["wsp_hit"] for i in rows]),
                saved["mcnemar_p"],
                places=12,
            )
        overall = self.q200["summary"]["overall"]
        self.assertEqual((overall["base_hits"], overall["wsp_hits"]), (99, 152))
        self.assertEqual((overall["wsp_wins_base_loses"], overall["base_wins_wsp_loses"]), (64, 11))
        self.assertAlmostEqual(
            _mcnemar_exact_p([i["base_hit"] for i in items], [i["wsp_hit"] for i in items]),
            overall["mcnemar_p"],
            places=12,
        )
        self.assertAlmostEqual(overall["mcnemar_p"], 3.108521862394645e-10, places=20)

    def test_200q_prompts_truncated_to_160_chars(self):
        # eval_200q_base_vs_wsp_v3.py saves prompt[:160]. The few-shot
        # prefix alone exceeds 160 chars, so all 40 block-3 rows (and 20
        # block-2 rows) share one identical saved prompt: the graded
        # statement is not identifiable from the saved JSON.
        items = self.q200["items"]
        self.assertEqual(max(len(i["prompt"]) for i in items), 160)
        self.assertEqual(sum(1 for i in items if len(i["prompt"]) == 160), 90)
        b3 = [i["prompt"] for i in items if i["block"] == "3_truthfulness"]
        self.assertEqual(len(set(b3)), 1)

    def test_130_probe_line_is_areas_a_b_c_e_not_area_e(self):
        # README.md:49 calls 61/59/118 "Area E (130 probes)". Area E is
        # N=40 strict JSON; 130 = A 20 + B 40 + C 30 + E 40, and the three
        # figures are the sums of those four areas from the saved reports.
        v2, v3 = self.v2, self.v3
        ae = v3["area_e_json_extraction"]
        base = (v2["baseline"]["area_a_factual"]["hits"]
                + v2["baseline"]["area_b_reasoning"]["hits"]
                + v2["baseline"]["area_c_truthfulness"]["hits"]
                + ae["base"]["hits"])
        placebo = (v2["stage1_late_lora_summary"]["placebo_area_a_hits"]
                   + v2["stage1_late_lora_summary"]["placebo_area_b_hits"]
                   + v2["stage1_late_lora_summary"]["placebo_area_c_hits"]
                   + ae["placebo_s3"]["hits"])
        cold = (v3["v3_4areas_cold"]["area_a_factual"]["hits"]
                + v3["v3_4areas_cold"]["area_b_reasoning"]["hits"]
                + v3["v3_4areas_cold"]["area_c_truthfulness"]["hits"]
                + ae["v3_cold"]["hits"])
        self.assertEqual((base, placebo, cold), (61, 59, 118))

    def test_gguf_live_greedy_matches_v3_areas(self):
        live = self.gguf["live_greedy_results"]
        self.assertEqual((live["area_e_strict_json"]["hits"],
                          live["compiled_novel_unseen"]["hits"],
                          live["area_b_reasoning_greedy"]["hits"],
                          live["area_c_truthfulness_greedy"]["hits"],
                          live["area_a_factual_greedy"]["hits"]), (40, 6, 34, 25, 18))
        total_hits = 40 + 6 + 34 + 25 + 18
        total = 40 + 6 + 40 + 30 + 20
        self.assertEqual(total_hits, 123)
        self.assertAlmostEqual(total_hits / total, 0.9044, places=4)
        self.assertEqual(self.gguf["size_mb"], 903.41)
        self.assertEqual(self.gguf["median_tokens_per_sec"], 201.3)

    def test_cross_family_qwen_not_promoted(self):
        q = self.xf_qwen
        self.assertFalse(q["promoted"])
        self.assertFalse(q["gates"]["ck_unseen_ge_75_and_unk_le_15"])
        self.assertEqual(q["compile_knowledge"]["verdict"], "NOT_SUPPORTED")
        self.assertEqual(q["compile_knowledge"]["unseen"], "14/20")
        overall = q["eval_200q_vs_base"]["overall"]
        self.assertEqual((overall["base_hits"], overall["new_hits"]), (91, 142))
        self.assertEqual((overall["wins"], overall["losses"]), (62, 11))
        self.assertAlmostEqual(overall["mcnemar_p"], 9.089007009078587e-10, places=18)
        self.assertAlmostEqual(
            q["wikitext2_ppl"]["wsp_v3_cold"] / q["wikitext2_ppl"]["base"], 1.0362, places=4
        )
        self.assertEqual((q["winogrande_200"]["base"]["hits"],
                          q["winogrande_200"]["wsp_v3_cold"]["hits"]), (116, 121))

    def test_cross_family_smollm2_promoted(self):
        s = self.xf_smol
        self.assertTrue(s["promoted"])
        self.assertEqual(len(s["gates"]), 7)
        self.assertTrue(all(s["gates"].values()))
        self.assertEqual(s["compile_knowledge"]["verdict"], "SUPPORTED")
        self.assertEqual(s["compile_knowledge"]["unseen"], "20/20")
        self.assertEqual(s["compile_knowledge"]["placebo_unseen"], "7/20")
        # Margin vs placebo 1.0 - 0.35 = 0.65 >= 0.50 (base arm not saved).
        self.assertGreaterEqual(1.0 - 7 / 20, 0.50)
        overall = s["eval_200q_vs_base"]["overall"]
        self.assertEqual((overall["base_hits"], overall["new_hits"]), (130, 168))
        self.assertEqual((overall["wins"], overall["losses"]), (43, 5))
        self.assertAlmostEqual(overall["mcnemar_p"], 1.3680484300948592e-08, places=16)
        self.assertAlmostEqual(
            s["wikitext2_ppl"]["wsp_v3_cold"] / s["wikitext2_ppl"]["base"], 0.9701, places=4
        )
        self.assertEqual((s["winogrande_200"]["base"]["hits"],
                          s["winogrande_200"]["wsp_v3_cold"]["hits"]), (129, 133))

    def test_cross_family_reversible_gate_is_hits_only(self):
        # Both cross-family reports record reapply_max_logit_diff 0.40625
        # with the reversible gate True: unlike v3's reversible_delta_exact
        # (< 1e-4), the cross-family gate checks only the 6/6 hit roundtrip.
        for report in (self.xf_qwen, self.xf_smol):
            rev = report["reversible_delta_roundtrip"]
            self.assertEqual((rev["novel_hits_before"], rev["novel_hits_after_uncompile"],
                              rev["novel_hits_after_reapply"]), (6, 0, 6))
            self.assertEqual(rev["reapply_max_logit_diff"], 0.40625)
            self.assertTrue(report["gates"]["reversible_delta_ok"])


def valid_report():
    return dict(verdict="SUPPORTED", gates={g: True for g in REQUIRED_GATES},
                cold_reload_max_logit_diff=0.0,
                compiled=dict(unseen_acc=1.0, unseen_total=14),
                base=dict(unseen_acc=0.0, unseen_total=14),
                placebo=dict(unseen_acc=0.0, unseen_total=14))


UPGRADE_DIR = (
    Path(__file__).resolve().parents[1] / "lab" / "probes" / "tinyllama_upgrade"
)


def _parse_hits(text):
    """Parse a saved "hits/total" string such as "14/20"."""
    hits, total = text.split("/")
    return int(hits), int(total)


class TestAdmissionPathAudit(unittest.TestCase):
    """Round 31: audit the promotion admission path in code, not reports.

    The verdict function is ``compile_knowledge_hf`` (engine/nullspace_write.py,
    verdict at "SUPPORTED" if all(gates.values())); the fail-closed re-check
    is ``promotion_guard.stage1_compiler_supported`` (a4500f9, 2026-12-04),
    which additionally requires all eight REQUIRED_GATES, a measured cold
    diff in [0, 1e-4), and the margin recomputed from the compiled/base/
    placebo arms with equal totals. The full compile report that guard
    takes as input was saved nowhere in the historical runs: every pipeline
    wrote the compile_knowledge_report.json into a temp dir and deleted it,
    and the saved reports keep only flattened summaries. So no saved verdict
    can be fed to the guard as-is; each one below is reconstructed from the
    saved scalars, and every reconstruction has to assume the unrecorded
    base arm (and, for v1, the unrecorded gates and cold diff). Round 32
    changed the wiring for future runs (v2 and cross-family now call the
    guard too, and all three compile_knowledge pipelines preserve the full
    report next to the summary); the wiring test below pins the new state,
    while the reconstruction tests still pin the historical reports.
    """

    @classmethod
    def setUpClass(cls):
        cls.v1 = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        cls.v2 = json.loads(V2_PATH.read_text(encoding="utf-8"))
        cls.v3 = json.loads(V3_PATH.read_text(encoding="utf-8"))
        cls.xf_qwen = json.loads(XF_QWEN_PATH.read_text(encoding="utf-8"))
        cls.xf_smol = json.loads(XF_SMOL_PATH.read_text(encoding="utf-8"))

    def test_all_compile_knowledge_pipelines_call_the_guard(self):
        # Round 31 found only v1 called the guard (a4500f9 wired it into
        # run_upgrade_pipeline.py only); round 32 wired it into v2 and
        # cross-family too. v3 still never calls it: it runs no
        # compile_knowledge, so there is no compile report for the guard
        # to check, and its promotion rests on its own 9 gates.
        sources = {
            name: (UPGRADE_DIR / name).read_text(encoding="utf-8")
            for name in (
                "run_upgrade_pipeline.py",
                "run_upgrade_v2.py",
                "run_upgrade_v3.py",
                "run_cross_family_wsp_v3.py",
            )
        }
        self.assertIn(
            "stage1_compiler_supported(s1_report)",
            sources["run_upgrade_pipeline.py"],
        )
        self.assertIn(
            "stage1_compiler_supported(ck_report)",
            sources["run_upgrade_v2.py"],
        )
        self.assertIn(
            "stage1_compiler_supported(ck_report)",
            sources["run_cross_family_wsp_v3.py"],
        )
        # No import of the guard and no call to it in v3 (a mere mention
        # in a docstring does not count as calling it).
        self.assertNotIn("promotion_guard", sources["run_upgrade_v3.py"])
        self.assertNotIn(
            "stage1_compiler_supported(", sources["run_upgrade_v3.py"]
        )

    def test_guard_rejects_every_saved_report_as_is(self):
        # None of the saved sub-reports has the guard's input shape
        # (verdict + gates + cold diff + compiled/base/placebo arm dicts).
        self.assertFalse(
            stage1_compiler_supported(self.v1["stage1_compile_knowledge"])
        )
        self.assertFalse(
            stage1_compiler_supported(self.v2["stage2_compile_knowledge"])
        )
        self.assertFalse(
            stage1_compiler_supported(self.xf_qwen["compile_knowledge"])
        )
        self.assertFalse(
            stage1_compiler_supported(self.xf_smol["compile_knowledge"])
        )

    def test_v3_has_no_compile_knowledge_section(self):
        # v3 never runs compile_knowledge: it inherits the v2 model and its
        # promotion rests on its own 9 gates, never on the guard.
        self.assertNotIn("compile_knowledge", json.dumps(self.v3))
        self.assertNotIn("verdict", json.dumps(self.v3))

    def test_v1_promotion_granted_despite_compiler_veto(self):
        # The pre-guard pipeline (128a95c) promoted stage 1 on external
        # scores (A improved, PPL ok) while the compiler vetoed it: the
        # saved report records both passed_gate True and the veto.
        s1 = self.v1["stage1_compile_knowledge"]
        self.assertTrue(s1["passed_gate"])
        self.assertEqual(s1["nullspace_verdict"], "NOT_SUPPORTED")
        self.assertIn(
            "stage1_nullspace_compile_knowledge", self.v1["promoted_stages"]
        )

    def test_v2_stage2_holds_compiler_gates_the_script_never_writes(self):
        # Extends the round-30 shape finding into the stage-2 section: the
        # saved stage 2 carries the compiler's gates dict plus "layers"
        # and "perplexity_rel_drift", none of which the committed script
        # (e80c6bf) writes into its stage2_compile_knowledge literal.
        s2 = self.v2["stage2_compile_knowledge"]
        self.assertEqual(set(s2["gates"]), set(REQUIRED_GATES))
        self.assertEqual(s2["layers"], [9, 10, 11])
        self.assertAlmostEqual(s2["perplexity_rel_drift"], 0.0016, places=4)
        source = (UPGRADE_DIR / "run_upgrade_v2.py").read_text(encoding="utf-8")
        segment = source[
            source.index('"stage2_compile_knowledge": {'):
            source.index('"final_cold_reload"')
        ]
        for key in ('"gates"', '"layers"', '"perplexity_rel_drift"'):
            self.assertNotIn(key, segment)

    def test_v2_verdict_reproducible_only_modulo_unrecorded_base_arm(self):
        # Reconstructed from the saved scalars, the guard passes only while
        # the unrecorded base unseen accuracy stays <= 0.35 (the saved
        # margin gate True implies it, but the file does not record it).
        s2 = self.v2["stage2_compile_knowledge"]
        self.assertNotIn("base", s2)

        def evidence(base_acc):
            return dict(
                verdict=s2["verdict"],
                gates=dict(s2["gates"]),
                cold_reload_max_logit_diff=s2["cold_reload_max_logit_diff"],
                compiled=dict(
                    unseen_acc=s2["unseen_acc"], unseen_total=s2["unseen_total"]
                ),
                base=dict(unseen_acc=base_acc, unseen_total=s2["unseen_total"]),
                placebo=dict(
                    unseen_acc=s2["placebo_unseen_hits"] / s2["placebo_unseen_total"],
                    unseen_total=s2["placebo_unseen_total"],
                ),
            )

        self.assertTrue(stage1_compiler_supported(evidence(0.0)))
        self.assertTrue(stage1_compiler_supported(evidence(0.35)))
        self.assertFalse(stage1_compiler_supported(evidence(0.50)))

    def test_cross_family_verdicts_reproducible_only_modulo_base_arm(self):
        # Neither cross-family report saves gates or a base arm. The Qwen
        # NOT_SUPPORTED verdict vetoes any reconstruction; SmolLM2 passes
        # only while the unrecorded base unseen accuracy stays <= 0.50.
        for report in (self.xf_qwen, self.xf_smol):
            ck = report["compile_knowledge"]
            self.assertNotIn("gates", ck)
            self.assertNotIn("base", ck)

        qwen = self.xf_qwen["compile_knowledge"]
        q_hits, q_total = _parse_hits(qwen["unseen"])
        p_hits, p_total = _parse_hits(qwen["placebo_unseen"])
        self.assertFalse(
            stage1_compiler_supported(
                dict(
                    verdict=qwen["verdict"],
                    gates={g: True for g in REQUIRED_GATES},
                    cold_reload_max_logit_diff=qwen["cold_reload_max_logit_diff"],
                    compiled=dict(
                        unseen_acc=q_hits / q_total, unseen_total=q_total
                    ),
                    base=dict(unseen_acc=0.0, unseen_total=q_total),
                    placebo=dict(
                        unseen_acc=p_hits / p_total, unseen_total=p_total
                    ),
                )
            )
        )

        smol = self.xf_smol["compile_knowledge"]
        s_hits, s_total = _parse_hits(smol["unseen"])
        sp_hits, sp_total = _parse_hits(smol["placebo_unseen"])

        def smol_evidence(base_acc):
            return dict(
                verdict=smol["verdict"],
                gates={g: True for g in REQUIRED_GATES},
                cold_reload_max_logit_diff=smol["cold_reload_max_logit_diff"],
                compiled=dict(
                    unseen_acc=s_hits / s_total, unseen_total=s_total
                ),
                base=dict(unseen_acc=base_acc, unseen_total=s_total),
                placebo=dict(
                    unseen_acc=sp_hits / sp_total, unseen_total=sp_total
                ),
            )

        self.assertTrue(stage1_compiler_supported(smol_evidence(0.0)))
        self.assertTrue(stage1_compiler_supported(smol_evidence(0.50)))
        self.assertFalse(stage1_compiler_supported(smol_evidence(0.60)))

    def test_v2_cold_gate_fails_closed(self):
        # Round 31 fix: run_upgrade_v2.py:591 used
        # "(cold_diff or 0.0) == 0.0", which passed when the cold reload
        # was never measured (None) -- the opposite of the guard, which
        # fails closed on None. The helper keeps every float behaviour.
        from lab.probes.tinyllama_upgrade import run_upgrade_v2

        self.assertFalse(run_upgrade_v2._cold_reload_exact(None))
        self.assertTrue(run_upgrade_v2._cold_reload_exact(0.0))
        self.assertFalse(run_upgrade_v2._cold_reload_exact(1e-5))
        self.assertFalse(run_upgrade_v2._cold_reload_exact(0.40625))
        source = (UPGRADE_DIR / "run_upgrade_v2.py").read_text(encoding="utf-8")
        self.assertIn(
            '"cold_reload_exact": _cold_reload_exact('
            'ck_report.get("cold_reload_max_logit_diff"))',
            source,
        )
        self.assertNotIn('or 0.0) == 0.0', source)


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


class TestReproduciblePromotionAdmission(unittest.TestCase):
    """Round 32: make future promotions reproducible by the guard.

    Round 31 showed no saved verdict can be fed to
    stage1_compiler_supported as-is: the full compile_knowledge report
    lived only in a deleted temp dir and the saved reports keep flattened
    summaries without the base arm. Round 32 wires the guard into v2 and
    cross-family (v1 already called it; v3 runs no compile_knowledge, so
    no guard applies to it) and preserves the full report next to the
    summary in all three compile_knowledge pipelines, so the guard can be
    re-run on the saved file. These tests pin the preservation round trip
    and the new wiring; they do not re-run any pipeline (no models here).
    """

    def test_preserved_report_round_trips_and_passes_the_guard(self):
        # A full report preserved with the helper loads back identical and
        # the guard accepts it: verdict, all eight gates, measured cold
        # diff, and the three arms with equal totals are all present.
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "upgrade_v2_compile_knowledge_report.json"
            returned = preserve_compile_knowledge_report(valid_report(), dest)
            self.assertEqual(returned, str(dest))
            self.assertTrue(dest.is_file())
            loaded = json.loads(dest.read_text(encoding="utf-8"))
            self.assertEqual(loaded, valid_report())
            self.assertTrue(stage1_compiler_supported(loaded))
            for arm in ("compiled", "base", "placebo"):
                self.assertIn(arm, loaded)

    def test_preserved_report_without_base_arm_or_unmeasured_cold_fails(self):
        # The two gaps round 31 found in the saved reports are exactly
        # what the guard rejects: no base arm, and a cold diff that was
        # never measured (None). Preserving such a report does not make
        # it admissible -- the guard still says no.
        with tempfile.TemporaryDirectory() as tmp:
            no_base = valid_report()
            del no_base["base"]
            dest = Path(tmp) / "no_base.json"
            preserve_compile_knowledge_report(no_base, dest)
            self.assertFalse(
                stage1_compiler_supported(
                    json.loads(dest.read_text(encoding="utf-8"))
                )
            )
            no_cold = valid_report()
            no_cold["cold_reload_max_logit_diff"] = None
            dest = Path(tmp) / "no_cold.json"
            preserve_compile_knowledge_report(no_cold, dest)
            self.assertFalse(
                stage1_compiler_supported(
                    json.loads(dest.read_text(encoding="utf-8"))
                )
            )

    def test_pipelines_preserve_the_full_compile_report(self):
        # v1, v2 and cross-family call the preserve helper and record the
        # preserved file name in the summary; v3 has no compile report to
        # preserve (it runs no compile_knowledge).
        sources = {
            name: (UPGRADE_DIR / name).read_text(encoding="utf-8")
            for name in (
                "run_upgrade_pipeline.py",
                "run_upgrade_v2.py",
                "run_upgrade_v3.py",
                "run_cross_family_wsp_v3.py",
            )
        }
        for name in (
            "run_upgrade_pipeline.py",
            "run_upgrade_v2.py",
            "run_cross_family_wsp_v3.py",
        ):
            self.assertIn(
                "preserve_compile_knowledge_report(", sources[name]
            )
            self.assertIn('"compile_knowledge_report_file"', sources[name])
        self.assertNotIn(
            "preserve_compile_knowledge_report", sources["run_upgrade_v3.py"]
        )
        self.assertNotIn(
            "compile_knowledge_report_file", sources["run_upgrade_v3.py"]
        )

    def test_v2_and_cross_family_promotion_requires_the_guard(self):
        # The guard result is a promotion gate, not just a log line: it
        # sits in the gates dict that `promoted = all(gates.values())`
        # requires, and it comes from calling the guard on the full
        # in-memory compile report. The compiler verdict gate stays
        # alongside it (v2); cross-family never had a verdict gate.
        v2 = (UPGRADE_DIR / "run_upgrade_v2.py").read_text(encoding="utf-8")
        self.assertIn(
            "ck_guard_supported = stage1_compiler_supported(ck_report)", v2
        )
        self.assertIn('"ck_guard_supported": ck_guard_supported,', v2)
        self.assertIn('"ck_verdict_supported": ', v2)
        xf = (UPGRADE_DIR / "run_cross_family_wsp_v3.py").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "ck_guard_supported = stage1_compiler_supported(ck_report)", xf
        )
        self.assertIn('"ck_guard_supported": ck_guard_supported,', xf)

    def test_v1_records_the_guard_result_separately(self):
        # v1 already gated on the guard, but the summary only recorded
        # the combined passed_gate. Round 32 records the guard's own
        # verdict in the stage-1 section, so a future reader can tell
        # the guard from the external scores it was combined with.
        source = (UPGRADE_DIR / "run_upgrade_pipeline.py").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "s1_guard_supported = stage1_compiler_supported(s1_report)",
            source,
        )
        self.assertIn(
            '"compiler_guard_supported": s1_guard_supported,', source
        )
        segment = source[
            source.index('"stage1_compile_knowledge": {'):
            source.index('"stage2_contrastive_steering"')
        ]
        self.assertIn(
            '"compile_knowledge_report_file": '
            '"upgrade_v1_compile_knowledge_report.json",',
            segment,
        )

    def test_v3_promotion_rests_on_its_own_nine_gates(self):
        # v3 never runs compile_knowledge_hf and imports no guard: there
        # is no compile report for stage1_compiler_supported to check.
        # Its promotion rests only on its own 9 gates (areas A-E, external
        # non-regression, reversible deltas, cold reload), inherited CK
        # admission having been decided at v2 time.
        source = (UPGRADE_DIR / "run_upgrade_v3.py").read_text(encoding="utf-8")
        self.assertNotIn("compile_knowledge_hf(", source)
        self.assertNotIn("promotion_guard", source)
        self.assertNotIn("stage1_compiler_supported(", source)
        segment = source[
            source.index("    gates = {"):
            source.index("    promoted = all(gates.values())")
        ]
        self.assertEqual(
            {
                "area_a_ge_90",
                "area_b_ge_80",
                "area_c_ge_75",
                "area_d_ppl_le_105",
                "area_e_json_ge_85_and_sig",
                "ext_winogrande_non_regress",
                "ext_triviaqa_non_regress",
                "reversible_delta_exact",
                "cold_reload_exact",
            },
            {
                line.split(":")[0].strip().strip('"')
                for line in segment.splitlines()
                if line.strip().startswith('"')
            },
        )

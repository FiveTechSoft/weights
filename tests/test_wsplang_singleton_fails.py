"""The two singleton --check FAILs are missing artefacts, not broken ops.

Round 8 diagnosed that `probe_columns` (qwen35_08b_wsplang_094_e2e.wspl) and
`bench_compare` (quant_compare.wspl) fail only because local artefacts are
absent from a clean checkout. This test pins that diagnosis so a future
regression -- an op actually removed, a producer renamed, the direction file
deleted, the matrix section lost in a regeneration -- fails here instead of
silently changing what the matrix means.

No torch is needed: IMPLEMENTED_OPS comes from engine.wsplang (importable
without torch) and the dispatch is checked by reading
engine/wsplang_ops.py, which imports torch.
"""
import importlib.util
import re
import unittest
from pathlib import Path

import engine.wsplang as wsplang

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "regenerate_check_matrix.py"
MATRIX = ROOT / "docs" / "wsplang_programs_check_matrix.md"

EXPECTED_RANK_OUTPUTS = {
    "lab/runs/quant/rank_base_q2k.json",
    "lab/runs/quant/rank_base_iq2xs.json",
    "lab/runs/quant/rank_compiled_iq2xs.json",
    "lab/runs/quant/rank_unsloth_ud_q2kxl.json",
    "lab/runs/quant/rank_unsloth_ud_iq2xxs.json",
}


def _step_args(program, op):
    """{arg: value} for every `step <op> ...` line of a .wspl program."""
    text = (ROOT / program).read_text(encoding="utf-8")
    found = []
    for line in text.splitlines():
        m = re.match(r"\s*step\s+" + re.escape(op) + r"\s+(.*)$", line)
        if m:
            found.append(dict(re.findall(r"(\w+)=([^\s]+)", m.group(1))))
    return found


def load_script():
    spec = importlib.util.spec_from_file_location(
        "regenerate_check_matrix", SCRIPT
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestSingletonFailsAreArtefacts(unittest.TestCase):
    def test_both_ops_are_implemented_and_dispatched(self):
        for op in ("probe_columns", "bench_compare"):
            self.assertIn(op, wsplang.IMPLEMENTED_OPS, f"{op} must stay implemented")
        dispatch = (ROOT / "engine" / "wsplang_ops.py").read_text(encoding="utf-8")
        for op in ("probe_columns", "bench_compare"):
            self.assertRegex(
                dispatch, r"'%s': _op_" % op, f"{op} must keep a dispatch handler"
            )

    def test_quant_compare_arms_are_quant_rank_outputs(self):
        arms = {
            a["arm"]
            for a in _step_args("programs/quant_compare.wspl", "bench_compare")
            if "arm" in a
        }
        self.assertEqual(arms, EXPECTED_RANK_OUTPUTS)
        outs = set()
        for producer in sorted((ROOT / "programs").glob("quant_rank_*.wspl")):
            for a in _step_args(
                f"programs/{producer.name}", "bench_run"
            ):
                if "out" in a:
                    outs.add(a["out"])
        self.assertEqual(outs, EXPECTED_RANK_OUTPUTS)
        for arm in arms:
            self.assertFalse(
                (ROOT / arm).exists(), f"{arm} must stay absent in a clean checkout"
            )
        # The two base= files are in the repo; only the rank outputs are missing.
        for base in (
            "lab/runs/rank/qwen9b_base.json",
            "lab/runs/rank/qwen9b_compiled.json",
        ):
            self.assertTrue((ROOT / base).is_file(), f"{base} must stay in the repo")

    def test_qwen35_direction_exists_and_model_is_local_only(self):
        steps = _step_args(
            "programs/qwen35_08b_wsplang_094_e2e.wspl", "probe_columns"
        )
        self.assertEqual(len(steps), 1, "exactly one probe_columns step")
        direction = steps[0]["direction"]
        self.assertEqual(direction, "data/exp8_L15_u.npy")
        self.assertTrue((ROOT / direction).is_file(), "direction file must stay in the repo")
        self.assertFalse(
            (ROOT / "hf_cache" / "qwen35-08b-hf").exists(),
            "the SafeTensors model must stay out of the repo",
        )
        self.assertFalse(
            (ROOT / "hf_cache" / "qwen35-08b-gguf" / "Qwen_Qwen3.5-0.8B-Q6_K.gguf").exists(),
            "the GGUF export base must stay out of the repo",
        )

    def test_program_headers_document_the_missing_artefacts(self):
        quant = (ROOT / "programs" / "quant_compare.wspl").read_text(encoding="utf-8")
        self.assertIn("quant_rank_*", quant)
        self.assertIn("agregador", quant)
        qwen = (
            ROOT / "programs" / "qwen35_08b_wsplang_094_e2e.wspl"
        ).read_text(encoding="utf-8")
        self.assertIn("hf_cache/qwen35-08b-hf", qwen)
        self.assertIn("probe_columns", qwen)

    def test_matrix_explains_the_singleton_fails(self):
        text = MATRIX.read_text(encoding="utf-8")
        self.assertIn(
            "## Los dos FAILs singulares `probe_columns` y `bench_compare`",
            text,
        )
        for out in sorted(EXPECTED_RANK_OUTPUTS):
            self.assertIn(f"`{out}`", text)
        self.assertIn("hf_cache/qwen35-08b-hf", text)
        self.assertIn("bench_band9b_apply.wspl", text)

    def test_render_includes_singleton_section(self):
        """The section lives in the regenerator template, not just the doc."""
        mod = load_script()
        rows = [
            {
                "program": "programs/quant_compare.wspl",
                "passed": False,
                "steps": None,
                "first_error": "op 'bench_compare' input arm= does not exist: lab/runs/quant/rank_base_q2k.json",
                "errors": ["op 'bench_compare' input arm= does not exist: lab/runs/quant/rank_base_q2k.json"],
            },
            {
                "program": "programs/qwen35_08b_wsplang_094_e2e.wspl",
                "passed": False,
                "steps": None,
                "first_error": "op 'probe_columns' requires an existing SafeTensors model directory: hf_cache/qwen35-08b-hf",
                "errors": ["op 'probe_columns' requires an existing SafeTensors model directory: hf_cache/qwen35-08b-hf"],
            },
            {
                "program": "programs/ok.wspl",
                "passed": True,
                "steps": 1,
                "first_error": "",
                "errors": [],
            },
        ]
        text = mod.render(rows, "2026-12-08", "14b5deb", ROOT)
        self.assertIn(
            "## Los dos FAILs singulares `probe_columns` y `bench_compare`",
            text,
        )
        self.assertIn("lab/runs/quant/rank_base_q2k.json", text)
        self.assertIn("hf_cache/qwen35-08b-hf", text)


if __name__ == "__main__":
    unittest.main()

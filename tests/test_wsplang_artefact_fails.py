"""The 16 artefact --check FAILs, classified by where the artefact would come from.

Round 10 audited every program that fails with the motive `Artefacto
inexistente` (17 of the 28 FAILs in the 94-program matrix) and classified each
missing artefact. Round 11 versioned the backfill output, so
`bench_band9b_apply.wspl` now passes `--check` and the artefact FAILs are
16 of the 27 FAILs in the 94-program matrix (67 PASS / 27 FAIL):

- **A — `out=` of another program in the repo** (the vector `.gguf` files
  that `cc_compile_*` and canonical 01 need are the `out=` of the sibling
  `cc_vector*` programs).
- **B — `out=` of a repo script, not a WSP-Lang program** (the scaled vectors
  from `lab/probes/cc_phi/scale_vector.py`, the traces/rows/calib files from
  `lab/probes/cc/cc.py` and `lab/probes/skill2/skill2.py`, the imported bench
  files from `lab/probes/wsplang_bench/backfill.py`).
- **C — external** (a local GGUF, imatrix or spec that only exists on the
  author's machine or comes from an external tool; no program or script in
  the repo produces it).
- **D — non-portable path** (an absolute Windows path on the author's
  machine: it fails on Linux even if the model existed).

This test pins that classification so a future change — a producer renamed,
a chain script deleted, a source report removed, the matrix section lost in
a regeneration — fails here instead of silently changing what the matrix
means. The one case that WAS producible in a clean checkout,
`bench_band9b_apply.wspl` via `backfill.py` (CPU only, no new runs), was
verified in an isolated copy in round 10 and versioned in round 11: its 5
imported inputs are now in the repo (deterministic backfill output), the
program passes `--check`, and the matrix is 67 PASS / 27 FAIL.

No torch is needed: programs and scripts are read as text, and
IMPLEMENTED_OPS is not used here.
"""
import importlib.util
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "regenerate_check_matrix.py"
MATRIX = ROOT / "docs" / "wsplang_programs_check_matrix.md"

EXPECTED_ARTEFACT_PROGRAMS = {
    "programs/cc08_vector.wspl",
    "programs/cc_compile_repro.wspl",
    "programs/cc_compile_v2.wspl",
    "programs/cc_llama_compile.wspl",
    "programs/cc_phi_compile.wspl",
    "programs/compare_qwen_base_to_mimo.wspl",
    "programs/dist9b_arms.wspl",
    "programs/dist9b_base.wspl",
    "programs/dist9b_merged.wspl",
    "programs/fix_mimo_tool_loops.wspl",
    "programs/quant_build.wspl",
    "programs/quant_dist.wspl",
    "programs/quant_unsloth.wspl",
    "programs/skill2_compile.wspl",
    "programs/canonical/01_control_vector_compile.wspl",
    "programs/canonical/02_knowledge_compile_and_uncompile.wspl",
}

# (compile program, vector= it needs, program whose contrast_vector writes it)
COMPILE_VECTOR_CHAIN = [
    ("programs/cc_compile_repro.wspl", "hf_cache/cc/cc.gguf", "programs/cc_vector.wspl"),
    ("programs/cc_compile_v2.wspl", "hf_cache/cc/cc_v2.gguf", "programs/cc_vector_v2.wspl"),
    ("programs/canonical/01_control_vector_compile.wspl", "hf_cache/cc/cc_v2.gguf", "programs/cc_vector_v2.wspl"),
]

# (compile program, scaled vector=, unscaled .gguf, program that writes it, chain script)
SCALED_VECTOR_CHAIN = [
    ("programs/cc_llama_compile.wspl", "hf_cache/cc_llama/cc_llama_scaled.gguf",
     "hf_cache/cc_llama/cc_llama.gguf", "programs/cc_llama_vector.wspl",
     "lab/runs/cc_llama/chain.sh"),
    ("programs/cc_phi_compile.wspl", "hf_cache/cc_phi/cc_phi_x0.5.gguf",
     "hf_cache/cc_phi/cc_phi.gguf", "programs/cc_phi_vector.wspl",
     "lab/runs/cc_phi/chain_w.sh"),
    ("programs/skill2_compile.wspl", "hf_cache/skill2/skill2_scaled.gguf",
     "hf_cache/skill2/skill2.gguf", "programs/skill2_vector.wspl",
     "lab/runs/skill2/chain.sh"),
]

# imported bench file used by bench_band9b_apply -> source report in the repo
BACKFILL_SOURCES = {
    "cc_v2__dev_base.json": "lab/runs/cc_v2/dev_base.json",
    "cc_v2__dev_vec.json": "lab/runs/cc_v2/dev_vec.json",
    "cc_v2__dev_placebo.json": "lab/runs/cc_v2/dev_placebo.json",
    "cc_v2__weights__dev_merged.json": "lab/runs/cc_v2/weights/dev_merged.json",
    "cc_v2__weights__dev_placebo_merged.json": "lab/runs/cc_v2/weights/dev_placebo_merged.json",
}

A0 = "hf_cache/h4/A0-Q6_K.gguf"


def _step_args(program, op):
    """{arg: value} for every `step <op> ...` line of a .wspl program."""
    text = (ROOT / program).read_text(encoding="utf-8")
    found = []
    for line in text.splitlines():
        m = re.match(r"\s*step\s+" + re.escape(op) + r"\s+(.*)$", line)
        if m:
            # Values may be quoted (canonical programs quote theirs).
            found.append(
                {
                    k: v.strip('"')
                    for k, v in re.findall(r"(\w+)=([^\s]+)", m.group(1))
                }
            )
    return found


def _all_program_outs():
    outs = set()
    for program in sorted((ROOT / "programs").glob("*.wspl")) + sorted(
        (ROOT / "programs" / "canonical").glob("*.wspl")
    ):
        for line in program.read_text(encoding="utf-8").splitlines():
            m = re.match(r"\s*step\s+\w+\s+(.*)$", line)
            if m:
                outs.update(re.findall(r"out=([^\s]+)", m.group(1)))
    return outs


def _matrix_artefact_programs():
    found = set()
    for line in MATRIX.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\| `(programs/[^`]+)` \| FAIL \| artefacto inexistente", line)
        if m:
            found.add(m.group(1))
    return found


def load_script():
    spec = importlib.util.spec_from_file_location(
        "regenerate_check_matrix", SCRIPT
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestArtefactFailsClassified(unittest.TestCase):
    def test_artefact_fail_set_is_the_16(self):
        self.assertEqual(
            _matrix_artefact_programs(), EXPECTED_ARTEFACT_PROGRAMS
        )

    def test_compile_vectors_are_sibling_program_outputs(self):
        """Class A: the vector .gguf is the out= of a sibling program."""
        outs = _all_program_outs()
        for program, vector, producer in COMPILE_VECTOR_CHAIN:
            steps = _step_args(program, "compile_control_vector")
            self.assertEqual(len(steps), 1, f"{program}: one compile step")
            self.assertEqual(steps[0]["vector"], vector)
            produced = _step_args(producer, "contrast_vector")
            self.assertEqual(len(produced), 1, f"{producer}: one vector step")
            self.assertEqual(produced[0]["out"], vector)
            self.assertIn(vector, outs)
            self.assertFalse(
                (ROOT / vector).exists(),
                f"{vector} must stay absent in a clean checkout",
            )

    def test_scaled_vectors_come_from_scale_vector_script(self):
        """Class B: scaled vectors come from scale_vector.py, not a program."""
        self.assertTrue(
            (ROOT / "lab" / "probes" / "cc_phi" / "scale_vector.py").is_file(),
            "scale_vector.py must stay in the repo",
        )
        for program, vector, unscaled, producer, chain in SCALED_VECTOR_CHAIN:
            steps = _step_args(program, "compile_control_vector")
            self.assertEqual(steps[0]["vector"], vector)
            produced = _step_args(producer, "contrast_vector")
            self.assertEqual(produced[0]["out"], unscaled)
            self.assertIn("scale_vector.py", (ROOT / chain).read_text(encoding="utf-8"))
            self.assertFalse(
                (ROOT / vector).exists(),
                f"{vector} must stay absent in a clean checkout",
            )

    def test_traces_rows_and_calib_come_from_repo_scripts(self):
        """Class B: traces/rows/calib files are written by probe scripts."""
        cc_py = (ROOT / "lab" / "probes" / "cc" / "cc.py").read_text(encoding="utf-8")
        self.assertIn("runs/traces.jsonl", cc_py, "cc.py traces writes traces.jsonl")
        self.assertIn("runs/pos.jsonl", cc_py, "cc.py rows writes pos.jsonl")
        for missing in (
            "lab/runs/cc/traces.jsonl",
            "lab/runs/cc08/pos.jsonl",
            "lab/runs/cc08/neg.jsonl",
            "lab/runs/skill2/calib.jsonl",
        ):
            self.assertFalse(
                (ROOT / missing).exists(),
                f"{missing} must stay absent in a clean checkout",
            )
        skill2_py = (ROOT / "lab" / "probes" / "skill2" / "skill2.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("def calib():", skill2_py, "skill2.py calib writes calib.jsonl")

    def test_backfill_imported_inputs_are_versioned(self):
        """Class B, now versioned (round 11): the 5 imported files are in
        the repo and are exactly what backfill.py generates from the source
        reports — same imported_from, benchmarks and items."""
        steps = _step_args("programs/bench_band9b_apply.wspl", "bench_compare")
        imported = set()
        for step in steps:
            for key in ("base", "arm", "placebo"):
                if key in step:
                    imported.add(step[key])
        imported = {
            p for p in imported if p.startswith("lab/runs/bench/imported/")
        }
        self.assertEqual(
            {Path(p).name for p in imported}, set(BACKFILL_SOURCES),
            "bench_band9b_apply must use exactly the 5 imported files",
        )
        backfill = (ROOT / "lab" / "probes" / "wsplang_bench" / "backfill.py").read_text(
            encoding="utf-8"
        )
        for name, source in BACKFILL_SOURCES.items():
            self.assertIn(
                source.replace("lab/runs/", "").replace(".json", ""),
                backfill,
                f"backfill.py must list {source} as a candidate",
            )
            self.assertTrue(
                (ROOT / source).is_file(), f"source report {source} must stay in the repo"
            )
            imported_path = ROOT / "lab" / "runs" / "bench" / "imported" / name
            self.assertTrue(
                imported_path.is_file(),
                f"imported {name} must be versioned in the repo (round 11)",
            )
            imported_run = json.loads(imported_path.read_text(encoding="utf-8"))
            report = json.loads((ROOT / source).read_text(encoding="utf-8"))
            self.assertEqual(
                imported_run["imported_from"],
                source,
                f"{name} must record the source report it came from",
            )
            self.assertEqual(
                imported_run["benchmarks"], report["summary"],
                f"{name} benchmarks must be the source report summary",
            )
            self.assertEqual(
                imported_run["items"], report["items"],
                f"{name} items must be the source report items",
            )

    def test_bench_band9b_apply_passes_check(self):
        """Round 11: with the 5 imported inputs versioned, the program
        passes --check in a clean checkout (Steps: 4)."""
        proc = subprocess.run(
            [sys.executable, "-m", "engine.wsplang",
             "programs/bench_band9b_apply.wspl", "--check"],
            cwd=ROOT, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("[PASS]", proc.stdout)
        self.assertIn("Steps: 4", proc.stdout)

    def test_imatrix_comes_from_an_external_tool(self):
        """Class C: the imatrix files come from llama-imatrix, not the repo."""
        plan = (ROOT / "lab" / "probes" / "quantize" / "PLAN.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("llama-imatrix", plan)
        outs = _all_program_outs()
        for imatrix in (
            "hf_cache/quant/qwen9b-IQ2_XS.imatrix.gguf",
            "hf_cache/quant/compiled-IQ2_XS.imatrix.gguf",
        ):
            self.assertNotIn(imatrix, outs, f"no program writes {imatrix}")
            self.assertFalse(
                (ROOT / imatrix).exists(),
                f"{imatrix} must stay absent in a clean checkout",
            )

    def test_a0_base_model_is_external(self):
        """Class C: no program produces the A0 base GGUF."""
        self.assertNotIn(A0, _all_program_outs())
        self.assertFalse((ROOT / A0).exists(), "A0 must stay out of the repo")
        for program in (
            "programs/dist9b_arms.wspl",
            "programs/dist9b_base.wspl",
            "programs/dist9b_merged.wspl",
            "programs/quant_dist.wspl",
            "programs/quant_unsloth.wspl",
        ):
            self.assertIn(A0, (ROOT / program).read_text(encoding="utf-8"))

    def test_windows_paths_are_author_machine_only(self):
        """Class D: absolute Windows paths that cannot resolve on Linux."""
        for program, model in (
            ("programs/compare_qwen_base_to_mimo.wspl", "Qwen3.5_9B_Base.Q6_K.gguf"),
            ("programs/fix_mimo_tool_loops.wspl", "mimo-v2.6-distill-qwen-9b-Q6_K.gguf"),
        ):
            text = (ROOT / program).read_text(encoding="utf-8")
            self.assertIn("C:\\Users\\Anto\\", text)
            self.assertIn(model, text)

    def test_spec_example_has_no_producer_or_template(self):
        """Class C: the nullspace spec is user-supplied; nothing makes it."""
        self.assertFalse(
            (ROOT / "lab" / "probes" / "nullspace_k2w" / "spec_example.json").exists()
        )
        hits = []
        for base in ("programs", "scripts", "engine", "lab"):
            for path in (ROOT / base).rglob("*"):
                if path.is_file() and path.suffix in (".py", ".wspl", ".md", ".sh"):
                    if "spec_example" in path.read_text(
                        encoding="utf-8", errors="ignore"
                    ):
                        hits.append(str(path.relative_to(ROOT)))
        self.assertEqual(
            set(hits),
            {
                "programs/canonical/02_knowledge_compile_and_uncompile.wspl",
                "scripts/regenerate_check_matrix.py",
            },
            "only canonical 02 and the matrix template may reference spec_example.json",
        )
        nullspace = (ROOT / "engine" / "nullspace_write.py").read_text(encoding="utf-8")
        self.assertIn('"facts":', nullspace, "the spec schema is documented in code")

    def test_program_headers_document_the_producer_chains(self):
        headers = {
            "programs/cc_compile_repro.wspl": "cc_vector.wspl",
            "programs/cc_compile_v2.wspl": "cc_vector_v2.wspl",
            "programs/cc_llama_compile.wspl": "scale_vector.py",
            "programs/cc_phi_compile.wspl": "scale_vector.py",
            "programs/skill2_compile.wspl": "scale_vector.py",
            "programs/bench_band9b_apply.wspl": "backfill.py",
            "programs/cc08_vector.wspl": "cc.py rows",
            "programs/quant_build.wspl": "llama-imatrix",
        }
        for program, marker in headers.items():
            self.assertIn(
                marker,
                (ROOT / program).read_text(encoding="utf-8"),
                f"{program} must document its producer chain ({marker})",
            )

    def test_matrix_explains_the_16_artefact_fails(self):
        text = MATRIX.read_text(encoding="utf-8")
        self.assertIn(
            "## Los 16 FAILs por artefacto inexistente: qué falta y de dónde saldría",
            text,
        )
        for program in sorted(EXPECTED_ARTEFACT_PROGRAMS):
            self.assertIn(f"`{program}`", text)
        for marker in (
            "backfill.py",
            "scale_vector.py",
            "llama-imatrix",
            "spec_example.json",
            "C:\\Users\\Anto\\",
            "67 PASS / 27 FAIL",
        ):
            self.assertIn(marker, text)

    def test_render_includes_artefact_section(self):
        """The section lives in the regenerator template, not just the doc."""
        mod = load_script()
        rows = [
            {
                "program": "programs/cc_compile_repro.wspl",
                "passed": False,
                "steps": None,
                "first_error": "artefacto inexistente para op 'compile_control_vector': hf_cache/cc/cc.gguf (clausura de evidencia fallida)",
                "errors": ["artefacto inexistente para op 'compile_control_vector': hf_cache/cc/cc.gguf (clausura de evidencia fallida)"],
            },
            {
                "program": "programs/ok.wspl",
                "passed": True,
                "steps": 1,
                "first_error": "",
                "errors": [],
            },
        ]
        text = mod.render(rows, "2026-12-08", "b547f16", ROOT)
        self.assertIn(
            "## Los 16 FAILs por artefacto inexistente: qué falta y de dónde saldría",
            text,
        )
        self.assertIn("lab/runs/bench/imported/*.json", text)
        self.assertIn("backfill.py", text)


if __name__ == "__main__":
    unittest.main()

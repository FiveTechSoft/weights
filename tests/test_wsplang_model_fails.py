"""The 8 --model --check FAILs, audited one by one.

Round 13 reproduced all 9 programs that hit the write-op --model gate
(8 with a --model error as the first error, plus
`qwen35_08b_wsplang_094_e2e` with it as a second error) with and without
`--model` to an empty SafeTensors directory, and classified each one:

- **Pass with --model (7):** the 6 that already passed in round 6, plus
  `nanowsp_architecture`, whose only remaining blocker was the key file
  `data/nanowsp_key.npz` — deterministic output of
  `scripts/make_nanowsp_key.py` (numpy, seed 42), versioned in round 13,
  so the program now passes `--check --model <dir>` in a clean checkout
  (Steps: 5). Without --model it still FAILs in the matrix: the --model
  gate is by design, not a missing artefact.
- **Still FAIL with --model (2):** `test_memit_experiment` (its `diff`
  needs `models/nanowsp/model_baseline.safetensors`, a model binary the
  repo's own .gitignore forbids versioning) and
  `qwen35_08b_wsplang_094_e2e` (the `model=` in its steps overrides the
  CLI --model and points at the local `hf_cache/qwen35-08b-hf`, plus a
  missing GGUF for `materialize_candidates`).

No torch is needed: --check runs in a subprocess with the system python.
"""
import hashlib
import importlib.util
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "regenerate_check_matrix.py"
MATRIX = ROOT / "docs" / "wsplang_programs_check_matrix.md"

# (program, steps) that pass --check with --model to an empty directory.
PASS_WITH_MODEL = [
    ("programs/blog_exp7_unlearn_sycophancy.wspl", 3),
    ("programs/mimo_fwp_delta_unlearn_v3.wspl", 4),
    ("programs/mimo_multilayer_reflection_envelope.wspl", 1),
    ("programs/mimo_spectral_leverage_v4.wspl", 4),
    ("programs/mimo_surgical_safetensors_v2.wspl", 3),
    ("programs/nanowsp_architecture.wspl", 5),
    ("programs/transfer_mimo_to_tinyllama.wspl", 1),
]

# The 8 programs whose FIRST --check error is the --model gate.
EXPECTED_MODEL_PROGRAMS = {
    program for program, _ in PASS_WITH_MODEL
} | {"programs/test_memit_experiment.wspl"}

MODEL_GATE = "requiere --model safetensors explicito (no GGUF)"


def _check(program, model_dir=None):
    cmd = [sys.executable, "-m", "engine.wsplang", program, "--check"]
    if model_dir is not None:
        cmd += ["--model", str(model_dir)]
    return subprocess.run(
        cmd, cwd=ROOT, capture_output=True, text=True, timeout=120,
    )


def _matrix_rows():
    rows = {}
    for line in MATRIX.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\| `(programs/[^`]+)` \| (PASS|FAIL) \| ([^|]*) \|$", line)
        if m:
            rows[m.group(1)] = (m.group(2), m.group(3).strip())
    return rows


def load_script():
    spec = importlib.util.spec_from_file_location(
        "regenerate_check_matrix", SCRIPT
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestModelFailsAudited(unittest.TestCase):
    def test_model_fail_set_is_the_8(self):
        """The matrix table must list exactly these 8 programs failing
        on the --model gate as their first error."""
        rows = _matrix_rows()
        found = {
            program
            for program, (result, detail) in rows.items()
            if result == "FAIL" and MODEL_GATE in detail
        }
        self.assertEqual(found, EXPECTED_MODEL_PROGRAMS)
        # The 9th program carries the gate as a second error only.
        self.assertIn(
            "qwen35_08b_wsplang_094_e2e.wspl",
            MATRIX.read_text(encoding="utf-8"),
        )

    def test_seven_pass_check_with_model(self):
        """Round 13: 7 of the 9 pass --check with --model to an empty
        SafeTensors directory (6 since round 6, plus nanowsp_architecture
        once its key file was versioned)."""
        with tempfile.TemporaryDirectory() as d:
            for program, steps in PASS_WITH_MODEL:
                proc = _check(program, Path(d))
                self.assertEqual(
                    proc.returncode, 0, proc.stdout + proc.stderr
                )
                self.assertIn("[PASS]", proc.stdout)
                self.assertIn(
                    f"Steps: {steps}", proc.stdout,
                    f"{program} must still have {steps} steps",
                )

    def test_nanowsp_key_is_versioned_and_deterministic(self):
        """Round 13: the key is in the repo and is byte-identical to what
        scripts/make_nanowsp_key.py generates (numpy, seed 42)."""
        key = ROOT / "data" / "nanowsp_key.npz"
        self.assertTrue(key.is_file(), "data/nanowsp_key.npz must be in the repo")
        # Versionable, not ignored: `git ls-files` only lists it once it
        # is committed, so check the ignore rules instead — the file must
        # not match any of them (unlike *.safetensors under models/).
        proc = subprocess.run(
            ["git", "check-ignore", "-q", "data/nanowsp_key.npz"],
            cwd=ROOT, capture_output=True, text=True, timeout=60,
        )
        self.assertNotEqual(
            proc.returncode, 0,
            "the key must not be gitignored (it is meant to be versioned)",
        )
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "key.npz"
            proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "make_nanowsp_key.py"),
                 "--out", str(out)],
                cwd=ROOT, capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(
                hashlib.sha256(out.read_bytes()).hexdigest(),
                hashlib.sha256(key.read_bytes()).hexdigest(),
                "re-running make_nanowsp_key.py must reproduce the key byte for byte",
            )

    def test_test_memit_still_fails_with_model_on_the_baseline_only(self):
        """The --model gate opens, but the diff baseline is a model binary
        the repo forbids versioning, so exactly one error is left."""
        self.assertFalse(
            (ROOT / "models" / "nanowsp" / "model_baseline.safetensors").exists()
        )
        gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("*.safetensors", gitignore)
        self.assertIn("models/", gitignore)
        with tempfile.TemporaryDirectory() as d:
            proc = _check("programs/test_memit_experiment.wspl", Path(d))
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn(MODEL_GATE, proc.stdout)
        self.assertIn(
            "models/nanowsp/model_baseline.safetensors", proc.stdout
        )
        self.assertIn("[FAIL] 1 validation error(s) found:", proc.stdout)

    def test_qwen35_e2e_step_model_prevails_over_cli_model(self):
        """--model opens the gate, but the model= in the steps still points
        at the local hf_cache directory and GGUF, so it stays FAIL."""
        text = (
            ROOT / "programs" / "qwen35_08b_wsplang_094_e2e.wspl"
        ).read_text(encoding="utf-8")
        self.assertIn("model=hf_cache/qwen35-08b-hf", text)
        with tempfile.TemporaryDirectory() as d:
            proc = _check(
                "programs/qwen35_08b_wsplang_094_e2e.wspl", Path(d)
            )
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn(MODEL_GATE, proc.stdout)
        self.assertIn("hf_cache/qwen35-08b-hf", proc.stdout)
        self.assertIn(
            "hf_cache/qwen35-08b-gguf/Qwen_Qwen3.5-0.8B-Q6_K.gguf",
            proc.stdout,
        )

    def test_program_headers_document_the_model_gate(self):
        """Every one of the 9 programs names --model in its header."""
        for program in sorted(EXPECTED_MODEL_PROGRAMS) + [
            "programs/qwen35_08b_wsplang_094_e2e.wspl",
        ]:
            self.assertIn(
                "--model",
                (ROOT / program).read_text(encoding="utf-8"),
                f"{program} must document the --model gate in its header",
            )

    def test_matrix_explains_the_model_fails(self):
        text = MATRIX.read_text(encoding="utf-8")
        self.assertIn(
            "## Programas que fallan por falta de `--model`: cómo ejecutarlos",
            text,
        )
        for marker in (
            "7 de los 9 programas",
            "nanowsp_architecture.wspl` | PASS, steps=5",
            "data/nanowsp_key.npz",
            "models/nanowsp/model_baseline.safetensors",
            "69 PASS, 25 FAIL",
        ):
            self.assertIn(marker, text)

    def test_render_includes_model_section(self):
        """The section lives in the regenerator template, not just the doc."""
        mod = load_script()
        rows = [
            {
                "program": "programs/blog_exp7_unlearn_sycophancy.wspl",
                "passed": False,
                "steps": None,
                "first_error": "op 'audit' de escritura " + MODEL_GATE + ".",
                "errors": ["op 'audit' de escritura " + MODEL_GATE + "."],
            },
            {
                "program": "programs/ok.wspl",
                "passed": True,
                "steps": 1,
                "first_error": "",
                "errors": [],
            },
        ]
        text = mod.render(rows, "2026-12-08", "17011f0", ROOT)
        self.assertIn(
            "## Programas que fallan por falta de `--model`: cómo ejecutarlos",
            text,
        )
        self.assertIn("7 de los 9 programas", text)
        self.assertIn("data/nanowsp_key.npz", text)


if __name__ == "__main__":
    unittest.main()

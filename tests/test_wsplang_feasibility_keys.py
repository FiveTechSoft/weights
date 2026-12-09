"""Claves de artefacto que `check_feasibility` no comprobaba (ronda 21).

La ronda 20 encontró que `rosetta=` no estaba en las `file_keys` del
validador y lo corrigió con una palabra; esta ronda audita el mismo patrón
en las demás claves. Tres tenían el agujero:

- `source=` / `target=` de `rosetta_align`: ningún programa del repo las
  usa (solo el ejemplo de la spec 0.6), pero un programa de prueba daba
  PASS con `--model` y los dos anclajes ausentes, mientras el `--dry-run`
  fallaba con el paso en error.
- `key=`: alias de `vector=` en `delta_unlearn`, `fwp_overlay` y
  `assert_orthogonal_preservation`; se leía en ejecución pero `--check`
  no lo veía.
- `delta=` de `ternary_survival`: `ternary_cc9b.wspl` pasaba `--check`
  con `delta=hf_cache/cc_op_v2/vector/fit.pt` inexistente incluso en el
  checkout principal, y su `--dry-run` simulaba los 4 pasos.

La corrección es añadir las cuatro claves a `file_keys` en
`engine/wsplang.py`, sin tocar la semántica de ninguna op. Las claves de
modelo (`model=`, `base_gguf=`, ...) siguen fuera por diseño: se
resuelven en ejecución, no en `--check` (ronda 15). Los tests usan
copias aisladas (engine + programa) para que el resultado no dependa de
los ficheros locales del checkout que corre la suite.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MATRIX = ROOT / "docs" / "wsplang_programs_check_matrix.md"
MODEL_GATE = "requiere --model safetensors explicito"

ROSETTA_PROBE = """\
experiment probe_rosetta_align:
    budgets:
        max_modified_weights = 10000
        target_parameter_fraction = 0.05
        max_delta_norm = 5.0
        allow_write = true
    steps:
        step rosetta_align source=data/E_mimo.npz target=data/E_tinyllama.npz out=data/rosetta_probe.npz
"""

KEY_PROBE = """\
experiment probe_key_missing:
    budgets:
        max_modified_weights = 8192
        target_parameter_fraction = 0.50
        max_delta_norm = 1.0
        allow_write = true
    steps:
        step assert_orthogonal_preservation layers.1.mlp_out.weight key=data/missing_key.npz
"""


def _isolated_copy(tmp_path, program_text=None, program_name="probe.wspl"):
    """Throwaway copy (engine/ + one program) that becomes ROOT."""
    shutil.copytree(
        ROOT / "engine", tmp_path / "engine",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    program_dir = tmp_path / "programs"
    program_dir.mkdir()
    program = program_dir / program_name
    if program_text is not None:
        program.write_text(program_text, encoding="utf-8")
    return program


def _check_in_copy(tmp_path, program, model_dir=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tmp_path)
    cmd = [sys.executable, "-m", "engine.wsplang", str(program), "--check"]
    if model_dir is not None:
        cmd += ["--model", str(model_dir)]
    return subprocess.run(
        cmd, cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=120,
    )


def _write_minimal_npz(path, key="E"):
    rng = np.random.default_rng(42)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{key: rng.normal(size=(4, 8)).astype("float32")})


class TestFeasibilityKeys(unittest.TestCase):
    def test_rosetta_align_missing_anchors_fails_with_model(self):
        """Round 21: --check --model FAILs naming both missing anchors
        instead of the empty PASS the probe gave before the fix."""
        with tempfile.TemporaryDirectory(
            prefix="wsplang-rosetta-nofile-"
        ) as tmp:
            tmp_path = Path(tmp)
            program = _isolated_copy(tmp_path, ROSETTA_PROBE)
            with tempfile.TemporaryDirectory() as d:
                proc = _check_in_copy(tmp_path, program, Path(d))
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn(MODEL_GATE, proc.stdout)
        self.assertIn("[FAIL] 2 validation error(s) found:", proc.stdout)
        self.assertIn("data/E_mimo.npz", proc.stdout)
        self.assertIn("data/E_tinyllama.npz", proc.stdout)

    def test_rosetta_align_passes_with_minimal_anchors(self):
        """Round 21: the same isolated copy passes --check --model once
        both anchor files exist — the anchors, not the program, are the
        blocker."""
        with tempfile.TemporaryDirectory(
            prefix="wsplang-rosetta-files-"
        ) as tmp:
            tmp_path = Path(tmp)
            program = _isolated_copy(tmp_path, ROSETTA_PROBE)
            _write_minimal_npz(tmp_path / "data" / "E_mimo.npz")
            _write_minimal_npz(tmp_path / "data" / "E_tinyllama.npz")
            with tempfile.TemporaryDirectory() as d:
                proc = _check_in_copy(tmp_path, program, Path(d))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("[PASS]", proc.stdout)
        self.assertIn("Steps: 1", proc.stdout)

    def test_rosetta_align_without_model_fails_by_write_gate(self):
        """Round 21: without --model the write gate still fires first;
        the anchor check also applies, so the program FAILs with 3
        errors (gate + both anchors), not just the gate."""
        with tempfile.TemporaryDirectory(
            prefix="wsplang-rosetta-nomodel-"
        ) as tmp:
            tmp_path = Path(tmp)
            program = _isolated_copy(tmp_path, ROSETTA_PROBE)
            proc = _check_in_copy(tmp_path, program)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("[FAIL] 3 validation error(s) found:", proc.stdout)
        self.assertIn(MODEL_GATE, proc.stdout)
        self.assertIn("data/E_mimo.npz", proc.stdout)
        self.assertIn("data/E_tinyllama.npz", proc.stdout)
        self.assertLess(
            proc.stdout.index(MODEL_GATE),
            proc.stdout.index("data/E_mimo.npz"),
            "the write gate must be reported before the anchor errors",
        )

    def test_key_missing_fails_with_model(self):
        """Round 21: key= is checked like vector=: a missing key file
        FAILs --check --model instead of passing silently."""
        with tempfile.TemporaryDirectory(
            prefix="wsplang-key-nofile-"
        ) as tmp:
            tmp_path = Path(tmp)
            program = _isolated_copy(tmp_path, KEY_PROBE)
            with tempfile.TemporaryDirectory() as d:
                proc = _check_in_copy(tmp_path, program, Path(d))
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn(MODEL_GATE, proc.stdout)
        self.assertIn("data/missing_key.npz", proc.stdout)
        self.assertIn("[FAIL] 1 validation error(s) found:", proc.stdout)

    def test_ternary_cc9b_delta_missing_fails(self):
        """Round 21: in an isolated copy (no fit.pt anywhere),
        ternary_cc9b FAILs naming its delta= instead of the empty PASS
        it gave before the fix — one error per step."""
        with tempfile.TemporaryDirectory(
            prefix="wsplang-ternary-nodelta-"
        ) as tmp:
            tmp_path = Path(tmp)
            shutil.copytree(
                ROOT / "engine", tmp_path / "engine",
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            program_dir = tmp_path / "programs"
            program_dir.mkdir()
            shutil.copyfile(
                ROOT / "programs" / "ternary_cc9b.wspl",
                program_dir / "ternary_cc9b.wspl",
            )
            program = program_dir / "ternary_cc9b.wspl"
            proc = _check_in_copy(tmp_path, program)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("[FAIL] 4 validation error(s) found:", proc.stdout)
        self.assertIn(
            "hf_cache/cc_op_v2/vector/fit.pt", proc.stdout
        )

    def test_ternary_exp8_delta_present_passes(self):
        """Round 21: the sibling ternary_exp8 keeps passing — its
        delta= is the versioned data/exp8_edit_recovered.npz."""
        with tempfile.TemporaryDirectory(
            prefix="wsplang-ternary-delta-"
        ) as tmp:
            tmp_path = Path(tmp)
            shutil.copytree(
                ROOT / "engine", tmp_path / "engine",
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            program_dir = tmp_path / "programs"
            program_dir.mkdir()
            shutil.copyfile(
                ROOT / "programs" / "ternary_exp8.wspl",
                program_dir / "ternary_exp8.wspl",
            )
            data_dir = tmp_path / "data"
            data_dir.mkdir()
            shutil.copyfile(
                ROOT / "data" / "exp8_edit_recovered.npz",
                data_dir / "exp8_edit_recovered.npz",
            )
            program = program_dir / "ternary_exp8.wspl"
            proc = _check_in_copy(tmp_path, program)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("[PASS]", proc.stdout)
        self.assertIn("Steps: 4", proc.stdout)

    def test_matrix_is_58_36_with_25_artefact(self):
        """Round 26: the matrix records the flip — four bench_run
        programs join the artefact FAILs on their missing lora= /
        control_vector= files, 58 PASS / 36 FAIL, 25 artefact."""
        text = MATRIX.read_text(encoding="utf-8")
        self.assertIn("**58 PASS, 36 FAIL**", text)
        self.assertIn(
            "## Los 25 FAILs por artefacto inexistente: qué falta y de dónde saldría",
            text,
        )
        m = re.search(
            r"\| `programs/ternary_cc9b\.wspl` \| FAIL \| artefacto inexistente"
            r" para op 'ternary_survival': hf_cache/cc_op_v2/vector/fit\.pt",
            text,
        )
        self.assertIsNotNone(m, "ternary_cc9b must FAIL on its delta=")


if __name__ == "__main__":
    unittest.main()

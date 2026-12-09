"""scripts/regenerate_check_matrix.py must regenerate a coherent matrix.

The end-to-end test runs the real sweep (``--check`` only, ~1 min) against
the repo and writes the regenerated matrix to a temp file, never into the
repo. It asserts the sweep still finds 94 programs with 58 PASS / 36 FAIL,
that the motive table counts the first errors as 25 artefact / 8 --model
(the round-5 doc had said 18 / 7 while its rows were 17 / 8; round 11
versioned the backfill output, so bench_band9b_apply now passes; round 12
removed the two absolute Windows paths, so compare_qwen_base_to_mimo and
fix_mimo_tool_loops now pass via the runtime default model paths; round 14
versioned the example nullspace spec, so canonical 02 now passes; round 21
adds the `delta=` key of `ternary_survival` to the validator's artefact
keys, so ternary_cc9b now FAILs on its missing `fit.pt` instead of an
empty PASS; round 25 adds the `provenance=` key of `bench_run`, so seven
programs that passed --check with a missing provenance manifest now FAIL
instead of an empty PASS; round 26 adds the `control_vector=` and `lora=`
keys of `bench_run`, so four programs that passed --check with a missing
adapter/vector file now FAIL instead of an empty PASS), and that
the retired ``poke`` program keeps its FAIL with the retirement note.

The fast tests cover the motive classification and the rendering of a
synthetic sweep, so a stale motive table cannot survive a regeneration
even without running the sweep.
"""
import importlib.util
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "regenerate_check_matrix.py"


def load_script():
    spec = importlib.util.spec_from_file_location(
        "regenerate_check_matrix", SCRIPT
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def motive_table(text):
    """Parse the motive table into {label: count}."""
    rows = re.findall(r"^\| (.+) \| (\d+) \|$", text, re.M)
    return {label: int(n) for label, n in rows}


class TestRegenerateMatrixFast(unittest.TestCase):
    def test_classify_first_errors(self):
        mod = load_script()
        self.assertEqual(
            mod.classify("op 'poke' NO implementada en el runtime"),
            "Op no implementada (`poke`, retirado por diseño)",
        )
        self.assertEqual(
            mod.classify(
                "op 'audit' de escritura requiere --model safetensors explicito (no GGUF)."
            ),
            "Op de escritura sin `--model` safetensors explícito",
        )
        self.assertEqual(
            mod.classify(
                "op 'probe_columns' requires an existing SafeTensors model directory: hf_cache/qwen35-08b-hf"
            ),
            "Modelo SafeTensors inexistente (`probe_columns`)",
        )
        self.assertEqual(
            mod.classify("op 'bench_compare' input arm= does not exist: lab/runs/x.json"),
            "Input de `bench_compare` inexistente",
        )
        self.assertEqual(
            mod.classify(
                "artefacto inexistente para op 'bench_run': hf_cache/h4/A0-Q6_K.gguf (clausura de evidencia fallida)"
            ),
            "Artefacto inexistente (guardarraíl de factibilidad)",
        )
        self.assertEqual(mod.classify("something entirely different"), "Otro")

    def test_render_corrects_stale_motive_counts(self):
        """A synthetic 66/28 sweep renders with 17 artefact / 8 --model."""
        mod = load_script()
        first_errors = (
            ["artefacto inexistente para op 'bench_run': hf_cache/x.gguf"] * 17
            + ["op 'audit' de escritura requiere --model safetensors explicito (no GGUF)."] * 8
            + ["op 'probe_columns' requires an existing SafeTensors model directory: hf_cache/qwen35-08b-hf"]
            + ["op 'bench_compare' input arm= does not exist: lab/runs/x.json"]
            + ["op 'poke' NO implementada en el runtime"]
        )
        rows = [
            {
                "program": f"programs/p{i:02d}.wspl",
                "passed": False,
                "steps": None,
                "first_error": err,
                # qwen (probe first error) also carries a --model error,
                # so the second-error note must count 9 --model programs.
                "errors": (
                    [err, "op 'x' de escritura requiere --model safetensors explicito (no GGUF)."]
                    if "probe_columns" in err
                    else [err]
                ),
            }
            for i, err in enumerate(first_errors)
        ]
        rows += [
            {
                "program": f"programs/ok{i:02d}.wspl",
                "passed": True,
                "steps": 1,
                "first_error": "",
                "errors": [],
            }
            for i in range(66)
        ]
        text = mod.render(rows, "2026-12-08", "f82c62e", ROOT)
        self.assertIn("**94 programas", text)
        self.assertIn("**66 PASS, 28 FAIL**", text)
        motives = motive_table(text)
        self.assertEqual(
            motives["Artefacto inexistente (guardarraíl de factibilidad)"], 17
        )
        self.assertEqual(
            motives["Op de escritura sin `--model` safetensors explícito"], 8
        )
        self.assertEqual(
            motives["Op no implementada (`poke`, retirado por diseño)"], 1
        )
        self.assertEqual(
            motives["Modelo SafeTensors inexistente (`probe_columns`)"], 1
        )
        self.assertEqual(motives["Input de `bench_compare` inexistente"], 1)
        self.assertIn("9 programas en total chocan con esa regla", text)


class TestRegenerateMatrixEndToEnd(unittest.TestCase):
    def test_regenerate_writes_coherent_matrix(self):
        mod = load_script()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "matrix.md"
            self.assertEqual(
                mod.main(["--root", str(ROOT), "--out", str(out)]), 0
            )
            text = out.read_text(encoding="utf-8")
        rows = re.findall(r"^\| `(programs/[^`]+)` \| (PASS|FAIL) \|", text, re.M)
        listed = [path for path, _ in rows]
        on_disk = sorted(
            str(p.relative_to(ROOT))
            for p in list((ROOT / "programs").glob("*.wspl"))
            + list((ROOT / "programs" / "canonical").glob("*.wspl"))
        )
        self.assertEqual(sorted(listed), on_disk, "matrix must list every program")
        self.assertEqual(len(listed), len(set(listed)), "no program listed twice")
        n_pass = sum(1 for _, r in rows if r == "PASS")
        n_fail = sum(1 for _, r in rows if r == "FAIL")
        self.assertEqual((n_pass, n_fail), (58, 36))
        self.assertIn("**94 programas", text)
        self.assertIn("**58 PASS, 36 FAIL**", text)
        motives = motive_table(text)
        self.assertEqual(
            motives["Artefacto inexistente (guardarraíl de factibilidad)"], 25
        )
        self.assertEqual(
            motives["Op de escritura sin `--model` safetensors explícito"], 8
        )
        self.assertEqual(
            motives["Op no implementada (`poke`, retirado por diseño)"], 1
        )
        self.assertEqual(
            motives["Modelo SafeTensors inexistente (`probe_columns`)"], 1
        )
        self.assertEqual(motives["Input de `bench_compare` inexistente"], 1)
        self.assertIn("9 programas en total chocan con esa regla", text)
        self.assertIn("`qwen35_08b_wsplang_094_e2e.wspl`", text)
        blog_exp5 = re.search(
            r"^\| `programs/blog_exp5_write_mlp\.wspl` \| FAIL \| (.*) \|$",
            text,
            re.M,
        )
        self.assertIsNotNone(blog_exp5, "blog_exp5 must stay FAIL")
        self.assertIn("RETIRADO por diseño", blog_exp5.group(1))
        # Round 11: bench_band9b_apply passes now that its 5 backfill
        # inputs are versioned in the repo.
        band = re.search(
            r"^\| `programs/bench_band9b_apply\.wspl` \| PASS \| steps=4 \|$",
            text,
            re.M,
        )
        self.assertIsNotNone(band, "bench_band9b_apply must be PASS steps=4")
        # Round 12: the two former class-D programs pass now that their
        # steps omit base= and the runtime resolves the default model paths.
        for program, steps in (
            ("programs/compare_qwen_base_to_mimo.wspl", 6),
            ("programs/fix_mimo_tool_loops.wspl", 3),
        ):
            row = re.search(
                rf"^\| `{re.escape(program)}` \| PASS \| steps={steps} \|$",
                text,
                re.M,
            )
            self.assertIsNotNone(
                row, f"{program} must be PASS steps={steps} (round 12)"
            )
        # No local checkout path may leak into the committed doc.
        self.assertNotIn(str(ROOT), text)
        # The header must name the commit the sweep ran on.
        head = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=30,
        ).stdout.strip()
        self.assertIn(f"`{head}`", text)


if __name__ == "__main__":
    unittest.main()

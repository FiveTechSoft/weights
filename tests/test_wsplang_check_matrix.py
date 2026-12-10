"""docs/wsplang_programs_check_matrix.md must stay consistent with the repo:
it must list every .wspl program exactly once, and the PASS/FAIL counts in
its summary must match the table rows.

This test does NOT run --check itself (the full sweep takes ~1 min and is
recorded in the matrix, dated and tied to a commit); it only guards the doc
against drift: a program added, removed or renamed without updating the
matrix fails here. The canonical behaviour itself is covered by
tests/test_wsplang_canonical.py, which runs the real CLI.
"""
import importlib.util
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MATRIX = ROOT / "docs" / "wsplang_programs_check_matrix.md"
SCRIPT = ROOT / "scripts" / "regenerate_check_matrix.py"

# The full 36-FAIL partition, re-audited in round 34 (2026-12-10, on d51b3ab
# in a clean checkout): 25 artefact / 8 --model / 1 probe_columns /
# 1 bench_compare / 1 poke. The 25 and the 8 are pinned separately in
# test_wsplang_artefact_fails.py and test_wsplang_model_fails.py, and the
# two singletons in test_wsplang_singleton_fails.py; this test pins the
# partition as a whole, so a program moving between motives, a new FAIL,
# or a stale motive table fails here.
EXPECTED_PARTITION = {
    "Artefacto inexistente (guardarraíl de factibilidad)": 25,
    "Op de escritura sin `--model` safetensors explícito": 8,
    "Modelo SafeTensors inexistente (`probe_columns`)": 1,
    "Input de `bench_compare` inexistente": 1,
    "Op no implementada (`poke`, retirado por diseño)": 1,
}


def _load_regenerate_script():
    spec = importlib.util.spec_from_file_location(
        "regenerate_check_matrix", SCRIPT
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fail_rows(text):
    return re.findall(r"^\| `(programs/[^`]+)` \| FAIL \| (.*) \|$", text, re.M)


class TestCheckMatrixDoc(unittest.TestCase):
    def test_matrix_lists_every_program_once(self):
        text = MATRIX.read_text(encoding="utf-8")
        rows = re.findall(r"^\| `(programs/[^`]+)` \| (PASS|FAIL) \|", text, re.M)
        listed = [path for path, _ in rows]
        on_disk = sorted(
            str(p.relative_to(ROOT))
            for p in list((ROOT / "programs").glob("*.wspl"))
            + list((ROOT / "programs" / "canonical").glob("*.wspl"))
        )
        self.assertEqual(sorted(listed), on_disk, "matrix must list every program")
        self.assertEqual(len(listed), len(set(listed)), "no program listed twice")

    def test_matrix_summary_counts_match_table(self):
        text = MATRIX.read_text(encoding="utf-8")
        rows = re.findall(r"^\| `(programs/[^`]+)` \| (PASS|FAIL) \|", text, re.M)
        n_pass = sum(1 for _, r in rows if r == "PASS")
        n_fail = sum(1 for _, r in rows if r == "FAIL")
        m = re.search(r"\*\*(\d+) PASS, (\d+) FAIL\*\*", text)
        self.assertIsNotNone(m, "matrix must state its PASS/FAIL summary")
        self.assertEqual((n_pass, n_fail), (int(m.group(1)), int(m.group(2))))
        self.assertEqual(n_pass + n_fail, len(rows))

    def test_fail_partition_is_25_artefact_8_model_1_1_1(self):
        """Round 34: the 36 FAILs partition into 25 artefact / 8 --model /
        1 probe_columns / 1 bench_compare / 1 poke, with no other motive.

        The classification is classified with the regenerate script's own
        classify(), so the doc, the script and this test cannot drift
        apart silently; the motive table must state the same counts.
        """
        script = _load_regenerate_script()
        text = MATRIX.read_text(encoding="utf-8")
        rows = _fail_rows(text)
        self.assertEqual(len(rows), 36, "matrix must list 36 FAILs")
        counts = {}
        for _, detail in rows:
            label = script.classify(detail)
            counts[label] = counts.get(label, 0) + 1
        self.assertEqual(counts, EXPECTED_PARTITION)
        for label, n in EXPECTED_PARTITION.items():
            self.assertIn(
                f"| {label} | {n} |", text,
                f"motive table must state {label}: {n}",
            )
        by_program = dict(rows)
        self.assertIn(
            "requires an existing SafeTensors model directory",
            by_program["programs/qwen35_08b_wsplang_094_e2e.wspl"],
        )
        self.assertIn(
            "input arm= does not exist",
            by_program["programs/quant_compare.wspl"],
        )
        self.assertIn(
            "RETIRADO por diseño",
            by_program["programs/blog_exp5_write_mlp.wspl"],
        )


if __name__ == "__main__":
    unittest.main()

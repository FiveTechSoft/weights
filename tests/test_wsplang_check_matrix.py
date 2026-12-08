"""docs/wsplang_programs_check_matrix.md must stay consistent with the repo:
it must list every .wspl program exactly once, and the PASS/FAIL counts in
its summary must match the table rows.

This test does NOT run --check itself (the full sweep takes ~1 min and is
recorded in the matrix, dated and tied to a commit); it only guards the doc
against drift: a program added, removed or renamed without updating the
matrix fails here. The canonical behaviour itself is covered by
tests/test_wsplang_canonical.py, which runs the real CLI.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MATRIX = ROOT / "docs" / "wsplang_programs_check_matrix.md"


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


if __name__ == "__main__":
    unittest.main()

"""WSP-Lang --run session artefacts must be gitignored; tracked evidence must not be.

--run of programs/canonical/00_offline_smoke.wspl writes exactly one file
(challenges/wsplang/canonical_offline_smoke.manifest.json, reproducible by
re-running) and creates the empty local patch-stack dir
lab/runs/session_patches/. Both are session artefacts, not evidence, and
belong in .gitignore. The tracked report that 00's require guard reads and
the tracked experiment manifests under challenges/wsplang/ are evidence the
repo keeps, so they must NOT be ignored.
"""
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

IGNORED = [
    "challenges/wsplang/canonical_offline_smoke.manifest.json",
    "lab/runs/session_patches/stack.json",
    "lab/runs/session_patches/",
]

NOT_IGNORED = [
    # Tracked report read by 00's require guard.
    "lab/probes/tinyllama_upgrade/upgrade_v3_report.json",
    # Tracked experiment manifest kept as evidence.
    "challenges/wsplang/build_karpathy_nanogpt.manifest.json",
]


@unittest.skipUnless(shutil.which("git"), "needs git")
class TestWSPLangGitignore(unittest.TestCase):
    def _is_ignored(self, rel):
        r = subprocess.run(
            ["git", "check-ignore", "-q", rel], cwd=ROOT, capture_output=True
        )
        return r.returncode == 0

    def test_run_session_artefacts_are_ignored(self):
        for rel in IGNORED:
            with self.subTest(path=rel):
                self.assertTrue(self._is_ignored(rel), f"{rel} should be gitignored")

    def test_tracked_evidence_is_not_ignored(self):
        for rel in NOT_IGNORED:
            with self.subTest(path=rel):
                self.assertFalse(self._is_ignored(rel), f"{rel} must not be gitignored")


if __name__ == "__main__":
    unittest.main()

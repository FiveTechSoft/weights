"""Preconditions for running the full repo suite (ronda 16).

The full suite (`pytest tests/`, 1417 recogidos) was never run before ronda 16:
`tests/test_blind_self_repair.py` failed in collection because `transformers`
was missing from the venv, although `requirements.txt` already declares
`transformers>=5.0`. These tests pin that precondition so a missing
dependency fails here, with a clear message, instead of as a collection
error deep in the suite.
"""

import unittest


class FullSuitePreconditionsTest(unittest.TestCase):
    def test_transformers_available_version_5_or_later(self):
        try:
            import transformers
        except ImportError as exc:  # pragma: no cover - environment failure
            self.fail(f"transformers is required for the full suite (requirements.txt: transformers>=5.0): {exc}")
        major = int(str(transformers.__version__).split(".")[0])
        self.assertGreaterEqual(major, 5, f"transformers>=5.0 required, found {transformers.__version__}")


if __name__ == "__main__":
    unittest.main()

"""The 8 --model --check FAILs, audited one by one.

Round 13 reproduced all 9 programs that hit the write-op --model gate
(8 with a --model error as the first error, plus
`qwen35_08b_wsplang_094_e2e` with it as a second error) with and without
`--model` to an empty SafeTensors directory, and classified each one:

- **Pass with --model in a clean checkout (5):** the 5 that already
  passed in round 6. `nanowsp_architecture` would be the 6th, but its
  only remaining blocker — the key file `data/nanowsp_key.npz` —
  is deterministic output of `scripts/make_nanowsp_key.py` (numpy,
  seed 42) yet still NOT versioned: round 13 generated it locally and
  it never reached `main` (the GitHub connector rejects binary files),
  so in a clean checkout the program FAILs naming the key (corrected
  in round 17, when the matrix wrongly claimed it versioned). Where
  the key exists it passes `--check --model <dir>` (Steps: 5).
  Without --model it still FAILs in the matrix: the --model gate is
  by design, not a missing artefact.
- **Still FAIL with --model in a plain clean checkout (3):**
  `test_memit_experiment` (its `diff` needs
  `models/nanowsp/model_baseline.safetensors`, a model binary the repo's
  own .gitignore forbids versioning — but round 18 proved the baseline IS
  producible deterministically: `create_nanowsp.wspl --run` writes
  `model.safetensors`, SHA-256 `0f1a2e57…`, and copying it to the baseline
  path makes `--check --model` PASS, Steps: 3; the matrix row stays FAIL
  only because nothing runs that producer before `--check`),
  `transfer_mimo_to_tinyllama` (its `cross_project` needs
  `data/rosetta_mimo_to_tinyllama.npz`, gitignored and only producible by
  `rig/cross_model_transfer.py` with both real models — and round 20
  found the validator did not even check the `rosetta=` key, so
  `--check --model` wrongly PASSED with the file missing) and
  `qwen35_08b_wsplang_094_e2e` (the `model=` in its steps overrides the
  CLI --model and points at the local `hf_cache/qwen35-08b-hf`, plus a
  missing GGUF for `materialize_candidates`).

No torch is needed except for the round-18 chain test, the round-19
manifest test and the round-20 transfer dry-run test: --check runs in a
subprocess with the system python, but `create_nanowsp.wspl --run` and
`cross_project --dry-run` need torch, so those tests skip where
torch is not importable. The stub Rosetta matrix for the round-20
tests needs numpy, so those tests skip where numpy is not importable.
"""
import copy
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "regenerate_check_matrix.py"
MATRIX = ROOT / "docs" / "wsplang_programs_check_matrix.md"
MANIFEST = (
    ROOT / "challenges" / "wsplang"
    / "create_nanowsp_from_scratch.manifest.json"
)
KARPATHY_MANIFEST = (
    ROOT / "challenges" / "wsplang"
    / "build_karpathy_nanogpt.manifest.json"
)
MEMIT_MANIFEST = (
    ROOT / "challenges" / "wsplang"
    / "test_memit_imprint.manifest.json"
)

# (program, steps) that pass --check with --model to an empty directory
# in a clean checkout. nanowsp_architecture is NOT in this list: it needs
# data/nanowsp_key.npz, which is still not versioned (round 17).
# transfer_mimo_to_tinyllama is NOT in this list either: since round 20
# the validator checks its rosetta= key, and the Rosetta matrix is
# missing in a clean checkout (see test_transfer_fails_... below).
PASS_WITH_MODEL = [
    ("programs/blog_exp7_unlearn_sycophancy.wspl", 3),
    ("programs/mimo_fwp_delta_unlearn_v3.wspl", 4),
    ("programs/mimo_multilayer_reflection_envelope.wspl", 1),
    ("programs/mimo_spectral_leverage_v4.wspl", 4),
    ("programs/mimo_surgical_safetensors_v2.wspl", 3),
]

# The 8 programs whose FIRST --check error is the --model gate: the 5
# that pass with --model in a clean checkout, plus nanowsp_architecture
# (gate first, key second — it still FAILs on the gate without --model),
# test_memit_experiment (gate first, baseline second) and
# transfer_mimo_to_tinyllama (gate first, rosetta second since round 20).
EXPECTED_MODEL_PROGRAMS = {
    program for program, _ in PASS_WITH_MODEL
} | {
    "programs/nanowsp_architecture.wspl",
    "programs/test_memit_experiment.wspl",
    "programs/transfer_mimo_to_tinyllama.wspl",
}

MODEL_GATE = "requiere --model safetensors explicito (no GGUF)"

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
NUMPY_AVAILABLE = importlib.util.find_spec("numpy") is not None

# SHA-256 of models/nanowsp/model.safetensors as written by
# `create_nanowsp.wspl --run` in the author's environment (round 18:
# the same in three runs across two clean worktrees). Kept as
# documentation only, NOT asserted: the imprint floats differ in
# their last bits across torch/BLAS versions and operating systems
# (manifest leaves by up to ~1e-5 relative), so the file bytes -- and
# therefore this hash -- are environment-specific. What the tests
# assert instead is determinism within one environment: two fresh
# runs here must agree byte for byte.
NANOWSP_MODEL_SHA256 = (
    "0f1a2e576997471ef4ef1560f4f757b4dc64f221e6fb841072cd8336dc5daece"
)

NANOWSP2_MANIFEST = (
    ROOT / "challenges" / "wsplang"
    / "create_nanowsp2_from_scratch.manifest.json"
)

# SHA-256 of models/nanowsp2/model.safetensors as left behind by a
# failing `create_nanowsp2.wspl --run` in the author's environment:
# init + the 5 imprints that pass the write guard (step 7 fails, the
# rest skip). The same in two fresh runs in round 27 and two more in
# round 28, so the init and the imprint math are deterministic; only
# the guard (added 2026-11-05, commit 07f01a9, after the saved 0.5.0
# manifest) is new. Documentation only, not asserted, for the same
# cross-environment float reason as NANOWSP_MODEL_SHA256 above: the
# test asserts two fresh runs in one environment agree byte for byte.
NANOWSP2_MODEL_SHA256 = (
    "5d733d4a78f2993a252e8465f5554dde7d1003bc53f5212c86d6125d5793d936"
)


def _strip_manifest_volatiles(manifest):
    """A --run manifest minus its wall-clock fields and checkout path.

    `ts`, per-step `elapsed_seconds`, `total_elapsed_seconds` and
    `per_op_seconds` differ between runs by design; and the
    `init_architecture` result carries the absolute path of the model
    file in the checkout that ran it, so it is relativized to the
    repo-relative `models/nanowsp/model.safetensors` before comparing
    (the versioned manifest stores that relative form: the author's
    0.4.0 manifest carried his own `C:\\weights\\...` absolute path).
    Everything else (version, steps, plan, execution results) must be
    identical, so a saved manifest is current exactly when it matches
    a fresh --run modulo these fields (round 19).
    """
    manifest = copy.deepcopy(manifest)
    manifest.pop("ts", None)
    for step in manifest.get("ejecucion", []):
        step.pop("elapsed_seconds", None)
    summary = manifest.get("compute_summary", {})
    summary.pop("total_elapsed_seconds", None)
    summary.pop("per_op_seconds", None)
    _relativize_output_paths(manifest)
    return manifest


def _relativize_output_paths(node):
    """Rewrite absolute model output paths to their repo-relative form."""
    if isinstance(node, dict):
        for key, value in node.items():
            if isinstance(value, str):
                rel = value.replace("\\", "/")
                if rel.endswith("models/nanowsp/model.safetensors"):
                    node[key] = "models/nanowsp/model.safetensors"
                elif rel.endswith(
                    "models/nanogpt_karpathy/model.safetensors"
                ):
                    node[key] = (
                        "models/nanogpt_karpathy/model.safetensors"
                    )
                else:
                    _relativize_output_paths(value)
            else:
                _relativize_output_paths(value)
    elif isinstance(node, list):
        for value in node:
            _relativize_output_paths(value)


def _assert_manifests_close(testcase, saved, fresh, rel_tol, label):
    """Recursive approx-equality of two --run manifests.

    Structure (keys, list lengths, strings, statuses) must match
    exactly; numeric leaves may differ by at most `rel_tol`
    relative. The spectral/diff floats carry BLAS/threading noise
    in the last digits between machines and runs (measured round
    27: karpathy leverage leaves differ by at most 3.2e-6 relative;
    the memit diff counts by 2 weights in 8192, 2.4e-4; measured
    2026-12-24 on Linux with newer torch/numpy: create_nanowsp
    leaves differ by at most 9.6e-6 relative), so exact equality
    does not hold across environments for any of these manifests.
    Percentage strings ('99.9756%') are compared as numbers. A
    manifest is current exactly when it matches a fresh --run
    under this comparison.
    """
    _assert_manifests_close_at(
        testcase, saved, fresh, rel_tol, label, path="$"
    )


def _assert_manifests_close_at(
    testcase, saved, fresh, rel_tol, label, path
):
    if isinstance(saved, bool) or isinstance(fresh, bool):
        testcase.assertEqual(
            saved, fresh, f"{label}: {path} differs: {saved!r} vs {fresh!r}"
        )
    elif isinstance(saved, dict) and isinstance(fresh, dict):
        testcase.assertEqual(
            sorted(saved), sorted(fresh),
            f"{label}: {path} keys differ",
        )
        for key in saved:
            _assert_manifests_close_at(
                testcase, saved[key], fresh[key], rel_tol, label,
                f"{path}.{key}",
            )
    elif isinstance(saved, list) and isinstance(fresh, list):
        testcase.assertEqual(
            len(saved), len(fresh),
            f"{label}: {path} lengths differ",
        )
        for i, (a, b) in enumerate(zip(saved, fresh)):
            _assert_manifests_close_at(
                testcase, a, b, rel_tol, label, f"{path}[{i}]"
            )
    elif isinstance(saved, (int, float)) and isinstance(
        fresh, (int, float)
    ):
        testcase.assertTrue(
            math.isclose(
                float(saved), float(fresh),
                rel_tol=rel_tol, abs_tol=1e-12,
            ),
            f"{label}: {path} differs beyond {rel_tol}: "
            f"{saved!r} vs {fresh!r}",
        )
    elif (
        isinstance(saved, str) and isinstance(fresh, str)
        and saved.endswith("%") and fresh.endswith("%")
    ):
        try:
            a_num, b_num = float(saved[:-1]), float(fresh[:-1])
        except ValueError:
            testcase.assertEqual(
                saved, fresh,
                f"{label}: {path} differs: {saved!r} vs {fresh!r}",
            )
            return
        testcase.assertTrue(
            math.isclose(
                a_num, b_num, rel_tol=rel_tol, abs_tol=1e-12,
            ),
            f"{label}: {path} differs beyond {rel_tol}: "
            f"{saved!r} vs {fresh!r}",
        )
    else:
        testcase.assertEqual(
            saved, fresh,
            f"{label}: {path} differs: {saved!r} vs {fresh!r}",
        )


def _isolated_wsplang_copy(tmp_path, programs, data_files=()):
    """Throwaway copy (engine/ + programs + data) that becomes ROOT,
    so --run writes models/ and challenges/wsplang/ inside the copy,
    never against the real checkout."""
    shutil.copytree(
        ROOT / "engine", tmp_path / "engine",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    program_dir = tmp_path / "programs"
    program_dir.mkdir()
    for name in programs:
        shutil.copyfile(ROOT / "programs" / name, program_dir / name)
    if data_files:
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        for name in data_files:
            shutil.copyfile(ROOT / "data" / name, data_dir / name)
    (tmp_path / "challenges" / "wsplang").mkdir(parents=True)
    return tmp_path


def _run_in_copy(tmp_path, args, timeout=300):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tmp_path)
    return subprocess.run(
        [sys.executable, "-m", "engine.wsplang", *args],
        cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=timeout,
    )


def _assert_same_bytes(testcase, first, second, label):
    """Two fresh runs in THIS environment must agree byte for byte.

    This replaces pinning a SHA-256 produced on another machine:
    the float leaves differ in their last bits across torch/BLAS
    versions and operating systems, so a published hash is
    environment-specific, while run-to-run determinism in one
    environment is the property the producer chain relies on.
    """
    testcase.assertEqual(
        hashlib.sha256(first.read_bytes()).hexdigest(),
        hashlib.sha256(second.read_bytes()).hexdigest(),
        f"{label}: two fresh runs in one environment must agree "
        "byte for byte",
    )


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

    def test_five_pass_check_with_model(self):
        """Round 20 (corrects round 13): 5 of the 9 pass --check with
        --model to an empty SafeTensors directory in a clean checkout.
        nanowsp_architecture is the 6th only where its key file exists;
        it is not in PASS_WITH_MODEL because the key is not versioned.
        transfer_mimo_to_tinyllama used to be the 6th passer, but since
        round 20 the validator checks its rosetta= key and the Rosetta
        matrix is missing in a clean checkout, so it FAILs instead."""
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

    def _isolated_nanowsp_copy(self, tmp_path):
        """Throwaway copy (engine/ + the program) that becomes ROOT, so
        --check resolves data/nanowsp_key.npz inside the copy, never
        against the real checkout (mirrors test_wsplang_canonical.py)."""
        shutil.copytree(
            ROOT / "engine", tmp_path / "engine",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        program_dir = tmp_path / "programs"
        program_dir.mkdir()
        program = program_dir / "nanowsp_architecture.wspl"
        shutil.copyfile(
            ROOT / "programs" / "nanowsp_architecture.wspl", program
        )
        return program

    def _check_in_copy(self, tmp_path, program):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(tmp_path)
        with tempfile.TemporaryDirectory() as d:
            return subprocess.run(
                [sys.executable, "-m", "engine.wsplang", str(program),
                 "--check", "--model", d],
                cwd=tmp_path, env=env,
                capture_output=True, text=True, timeout=120,
            )

    def test_nanowsp_fails_with_model_without_key(self):
        """Round 17: in a clean checkout (no key file) the --model gate
        opens but --check FAILs naming data/nanowsp_key.npz — the only
        blocker, and the reason the matrix counts 6, not 7, passers.
        Round 21: 4 errors, not 2 — `key=` is now checked like
        `vector=`, so the two `key=` steps report the missing file too."""
        with tempfile.TemporaryDirectory(
            prefix="wsplang-nanowsp-nokey-"
        ) as tmp:
            tmp_path = Path(tmp)
            program = self._isolated_nanowsp_copy(tmp_path)
            proc = self._check_in_copy(tmp_path, program)
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn(MODEL_GATE, proc.stdout)
        self.assertIn("data/nanowsp_key.npz", proc.stdout)
        self.assertIn("[FAIL] 4 validation error(s) found:", proc.stdout)

    def test_nanowsp_passes_with_model_once_key_generated(self):
        """Round 17: the same isolated copy passes --check --model once
        the key is generated into it — the key, not the program, is the
        blocker, and generating it is deterministic."""
        with tempfile.TemporaryDirectory(
            prefix="wsplang-nanowsp-key-"
        ) as tmp:
            tmp_path = Path(tmp)
            program = self._isolated_nanowsp_copy(tmp_path)
            key = tmp_path / "data" / "nanowsp_key.npz"
            key.parent.mkdir(parents=True)
            proc = subprocess.run(
                [sys.executable,
                 str(ROOT / "scripts" / "make_nanowsp_key.py"),
                 "--out", str(key)],
                cwd=ROOT, capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            proc = self._check_in_copy(tmp_path, program)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("[PASS]", proc.stdout)
        self.assertIn("Steps: 5", proc.stdout)

    def test_nanowsp_key_pending_but_deterministic(self):
        """Round 17 (corrects round 13): the key is deterministic but
        NOT versioned — `git ls-files` does not list it, so the matrix
        must not claim it does. It is meant to be versioned (not
        gitignored), and re-running make_nanowsp_key.py reproduces it
        byte for byte."""
        key = ROOT / "data" / "nanowsp_key.npz"
        proc = subprocess.run(
            ["git", "ls-files", "data/nanowsp_key.npz"],
            cwd=ROOT, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(
            proc.stdout.strip(), "",
            "data/nanowsp_key.npz must not be listed by git ls-files "
            "until it is really committed",
        )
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
            digests = []
            for name in ("a.npz", "b.npz"):
                out = Path(d) / name
                proc = subprocess.run(
                    [sys.executable,
                     str(ROOT / "scripts" / "make_nanowsp_key.py"),
                     "--out", str(out)],
                    cwd=ROOT, capture_output=True, text=True, timeout=120,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                digests.append(hashlib.sha256(out.read_bytes()).hexdigest())
            self.assertEqual(
                digests[0], digests[1],
                "two runs of make_nanowsp_key.py must agree byte for byte",
            )
            # The vector itself, not the .npz container digest: the
            # published digest (a474b2a5..., author's environment)
            # does not reproduce under other numpy versions even
            # though the array is identical, because the container
            # bytes differ. Pin the recipe instead: seed 42, 64-d
            # standard normal, unit length (measured 2026-12-24:
            # max abs difference from the recipe 0.0 here; the
            # 1e-6 tolerance only absorbs float32 norm rounding).
            import numpy as np

            u = np.load(Path(d) / "a.npz")["u"]
            self.assertEqual(u.shape, (64,))
            self.assertEqual(u.dtype, np.float32)
            self.assertAlmostEqual(
                float(np.linalg.norm(u)), 1.0, delta=1e-6,
            )
            np.random.seed(42)
            v = np.random.randn(64).astype(np.float32)
            expected = v / np.linalg.norm(v)
            self.assertLessEqual(
                float(np.max(np.abs(u - expected))), 1e-6,
                "the key must stay the seed-42 unit vector",
            )
            if key.is_file():
                local = np.load(key)["u"]
                self.assertLessEqual(
                    float(np.max(np.abs(local - u))), 1e-6,
                    "the local key must match a fresh deterministic run",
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

    @unittest.skipUnless(
        TORCH_AVAILABLE,
        "torch not installed; create_nanowsp --run needs it",
    )
    def test_memit_baseline_producible_by_create_nanowsp_run(self):
        """Round 18: the baseline is producible, not just documented.
        In an isolated copy, `create_nanowsp.wspl --run` writes the
        pristine model (deterministic within one environment: two
        fresh runs agree byte for byte; the round-18 SHA 0f1a2e57...
        is the author's environment and is not asserted, see
        NANOWSP_MODEL_SHA256), copying it to the baseline
        path makes `test_memit_experiment --check --model` PASS. The
        matrix row still FAILs in a plain clean checkout — nothing runs
        the producer before --check, and the .safetensors cannot be
        versioned — but the blocker is now "producer not run", not
        "no producer". The copy needs the batch file the memit step
        references and challenges/wsplang/ (the --run manifest target)."""
        with tempfile.TemporaryDirectory(
            prefix="wsplang-memit-chain-"
        ) as tmp:
            tmp_path = _isolated_wsplang_copy(
                Path(tmp),
                ("create_nanowsp.wspl", "test_memit_experiment.wspl"),
                ("test_memit_batch.json",),
            )
            env = dict(os.environ)
            env["PYTHONPATH"] = str(tmp_path)
            with tempfile.TemporaryDirectory() as d:
                model_dir = Path(d)
                proc = _run_in_copy(
                    tmp_path,
                    ["programs/create_nanowsp.wspl", "--run",
                     "--model", str(model_dir)],
                )
                self.assertEqual(
                    proc.returncode, 0, proc.stdout + proc.stderr
                )
                model = (
                    tmp_path / "models" / "nanowsp" / "model.safetensors"
                )
                self.assertTrue(model.is_file())
                # Determinism in this environment, not the published
                # hash: a second fresh run must agree byte for byte.
                with tempfile.TemporaryDirectory(
                    prefix="wsplang-memit-chain-2-"
                ) as tmp2:
                    tmp2_path = _isolated_wsplang_copy(
                        Path(tmp2), ("create_nanowsp.wspl",),
                    )
                    proc2 = _run_in_copy(
                        tmp2_path,
                        ["programs/create_nanowsp.wspl", "--run",
                         "--model", str(model_dir)],
                    )
                    self.assertEqual(
                        proc2.returncode, 0,
                        proc2.stdout + proc2.stderr,
                    )
                    _assert_same_bytes(
                        self, model,
                        tmp2_path / "models" / "nanowsp"
                        / "model.safetensors",
                        "create_nanowsp --run",
                    )
                baseline = (
                    tmp_path / "models" / "nanowsp"
                    / "model_baseline.safetensors"
                )
                shutil.copyfile(model, baseline)
                proc = subprocess.run(
                    [sys.executable, "-m", "engine.wsplang",
                     "programs/test_memit_experiment.wspl", "--check",
                     "--model", str(model_dir)],
                    cwd=tmp_path, env=env,
                    capture_output=True, text=True, timeout=120,
                )
            self.assertEqual(
                proc.returncode, 0, proc.stdout + proc.stderr
            )
            self.assertIn("[PASS]", proc.stdout)
            self.assertIn("Steps: 3", proc.stdout)

    def test_saved_create_nanowsp_manifest_matches_fresh_run(self):
        """Round 19: the saved manifest is what --run generates now.

        The versioned manifest was stale since 0.4.0 (17 steps: the 5
        budget lines counted as steps before the round-3 fix); the
        program now has 12 steps at version 1.0.0. In an isolated copy,
        `create_nanowsp.wspl --run` rewrites the manifest; the saved
        one must match that output modulo wall-clock fields (`ts` and
        timings) and the absolute model path of the checkout that ran
        it (stored repo-relative in the versioned file), which differ
        between runs by design, and with numeric leaves agreeing to
        5e-5 relative (measured 2026-12-24 on Linux with newer
        torch/numpy: max deviation 9.6e-6, BLAS/threading noise in
        the spectral floats, not a semantic change; exact equality
        only held in the author's environment). The generated
        .safetensors stays in the copy: it is gitignore-forbidden
        and no part of this test.
        """
        if not TORCH_AVAILABLE:
            self.skipTest("torch not installed; create_nanowsp --run needs it")
        saved = json.loads(MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(saved["wsplang_version"], "1.0.0")
        self.assertEqual(saved["steps_count"], 12)
        with tempfile.TemporaryDirectory(
            prefix="wsplang-manifest-"
        ) as tmp:
            tmp_path = Path(tmp)
            shutil.copytree(
                ROOT / "engine", tmp_path / "engine",
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            programs = tmp_path / "programs"
            programs.mkdir()
            shutil.copyfile(
                ROOT / "programs" / "create_nanowsp.wspl",
                programs / "create_nanowsp.wspl",
            )
            (tmp_path / "challenges" / "wsplang").mkdir(parents=True)
            env = dict(os.environ)
            env["PYTHONPATH"] = str(tmp_path)
            proc = subprocess.run(
                [sys.executable, "-m", "engine.wsplang",
                 "programs/create_nanowsp.wspl", "--run"],
                cwd=tmp_path, env=env,
                capture_output=True, text=True, timeout=300,
            )
            self.assertEqual(
                proc.returncode, 0, proc.stdout + proc.stderr
            )
            fresh = json.loads(
                (tmp_path / "challenges" / "wsplang"
                 / "create_nanowsp_from_scratch.manifest.json"
                 ).read_text(encoding="utf-8")
            )
        _assert_manifests_close(
            self,
            _strip_manifest_volatiles(saved),
            _strip_manifest_volatiles(fresh),
            5e-5, "create_nanowsp",
        )

    def test_saved_karpathy_manifest_matches_fresh_run(self):
        """Round 27: the saved karpathy manifest is what --run
        generates now.

        The versioned manifest was stale since 0.7.0 (7 steps: the 4
        budget lines counted as steps before the round-3 fix); the
        program now has 3 steps at version 1.0.0. In an isolated
        copy, `build_karpathy_nanogpt.wspl --run` rewrites the
        manifest; the saved one must match that output modulo
        wall-clock fields and the absolute model path (stored
        repo-relative, as in round 19), with the spectral floats
        agreeing to 1e-5 relative (measured max deviation 3.2e-6:
        BLAS/threading noise in the leverage distribution, not a
        semantic change). The generated .safetensors stays in the
        copy: its 77 tensors are identical across runs, but the
        safetensors header key order varies, so the file SHA is not
        stable; no part of this test pins it.
        """
        if not TORCH_AVAILABLE:
            self.skipTest(
                "torch not installed; build_karpathy_nanogpt --run "
                "needs it"
            )
        saved = json.loads(KARPATHY_MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(saved["wsplang_version"], "1.0.0")
        self.assertEqual(saved["steps_count"], 3)
        with tempfile.TemporaryDirectory(
            prefix="wsplang-manifest-"
        ) as tmp:
            tmp_path = Path(tmp)
            shutil.copytree(
                ROOT / "engine", tmp_path / "engine",
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            programs = tmp_path / "programs"
            programs.mkdir()
            shutil.copyfile(
                ROOT / "programs" / "build_karpathy_nanogpt.wspl",
                programs / "build_karpathy_nanogpt.wspl",
            )
            (programs / "arch").mkdir()
            shutil.copyfile(
                ROOT / "programs" / "arch" / "nanogpt.wsparch",
                programs / "arch" / "nanogpt.wsparch",
            )
            (tmp_path / "challenges" / "wsplang").mkdir(parents=True)
            env = dict(os.environ)
            env["PYTHONPATH"] = str(tmp_path)
            proc = subprocess.run(
                [sys.executable, "-m", "engine.wsplang",
                 "programs/build_karpathy_nanogpt.wspl", "--run"],
                cwd=tmp_path, env=env,
                capture_output=True, text=True, timeout=300,
            )
            self.assertEqual(
                proc.returncode, 0, proc.stdout + proc.stderr
            )
            fresh = json.loads(
                (tmp_path / "challenges" / "wsplang"
                 / "build_karpathy_nanogpt.manifest.json"
                 ).read_text(encoding="utf-8")
            )
        _assert_manifests_close(
            self,
            _strip_manifest_volatiles(saved),
            _strip_manifest_volatiles(fresh),
            1e-5, "karpathy",
        )

    def test_saved_memit_manifest_matches_fresh_run(self):
        """Round 27: the saved memit manifest is what --run generates
        now, through the documented chain.

        The versioned manifest was stale since 0.6.0 (7 steps: the 4
        budget lines counted as steps before the round-3 fix); the
        program now has 3 steps at version 1.0.0. In an isolated
        copy the chain is: `create_nanowsp.wspl --run` (deterministic
        model; its run-to-run byte determinism is pinned by
        test_memit_baseline_producible_by_create_nanowsp_run, and the
        round-18 SHA 0f1a2e57... is the author's environment, not
        asserted here), copy it to
        `models/nanowsp/model_baseline.safetensors`, then
        `test_memit_experiment.wspl --run --model models/nanowsp
        --out models/nanowsp-memit-out`. Without `--model` the write
        gate rejects `memit_imprint`, and without `--out` the 1.0.0
        engine refuses to overwrite the input model in place (the
        0.6.0 engine wrote it in place); both flags are runner
        options, not program changes. The saved manifest must match
        that output modulo wall-clock fields, with numbers agreeing
        to 1e-3 relative (measured max deviation 2.4e-4: the diff
        counts 8190 vs 8192 changed weights of 8192, two weights at
        the zero threshold). The generated .safetensors files stay in
        the copy: gitignore-forbidden, no part of this test.
        """
        if not TORCH_AVAILABLE:
            self.skipTest(
                "torch not installed; the memit chain --run needs it"
            )
        saved = json.loads(MEMIT_MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(saved["wsplang_version"], "1.0.0")
        self.assertEqual(saved["steps_count"], 3)
        with tempfile.TemporaryDirectory(
            prefix="wsplang-manifest-"
        ) as tmp:
            tmp_path = Path(tmp)
            shutil.copytree(
                ROOT / "engine", tmp_path / "engine",
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            programs = tmp_path / "programs"
            programs.mkdir()
            shutil.copyfile(
                ROOT / "programs" / "create_nanowsp.wspl",
                programs / "create_nanowsp.wspl",
            )
            shutil.copyfile(
                ROOT / "programs" / "test_memit_experiment.wspl",
                programs / "test_memit_experiment.wspl",
            )
            data = tmp_path / "data"
            data.mkdir()
            shutil.copyfile(
                ROOT / "data" / "test_memit_batch.json",
                data / "test_memit_batch.json",
            )
            (tmp_path / "challenges" / "wsplang").mkdir(parents=True)
            env = dict(os.environ)
            env["PYTHONPATH"] = str(tmp_path)
            proc = subprocess.run(
                [sys.executable, "-m", "engine.wsplang",
                 "programs/create_nanowsp.wspl", "--run"],
                cwd=tmp_path, env=env,
                capture_output=True, text=True, timeout=300,
            )
            self.assertEqual(
                proc.returncode, 0, proc.stdout + proc.stderr
            )
            model = (
                tmp_path / "models" / "nanowsp" / "model.safetensors"
            )
            self.assertTrue(model.is_file())
            shutil.copyfile(
                model,
                tmp_path / "models" / "nanowsp"
                / "model_baseline.safetensors",
            )
            proc = subprocess.run(
                [sys.executable, "-m", "engine.wsplang",
                 "programs/test_memit_experiment.wspl", "--run",
                 "--model", "models/nanowsp",
                 "--out", "models/nanowsp-memit-out"],
                cwd=tmp_path, env=env,
                capture_output=True, text=True, timeout=300,
            )
            self.assertEqual(
                proc.returncode, 0, proc.stdout + proc.stderr
            )
            fresh = json.loads(
                (tmp_path / "challenges" / "wsplang"
                 / "test_memit_imprint.manifest.json"
                 ).read_text(encoding="utf-8")
            )
        _assert_manifests_close(
            self,
            _strip_manifest_volatiles(saved),
            _strip_manifest_volatiles(fresh),
            1e-3, "memit",
        )

    def test_create_nanowsp2_run_fails_at_step_7_on_the_write_guard(self):
        """Round 28: create_nanowsp2 --run fails at step 7, and the
        saved 0.5.0 manifest that claims 13/13 ok is not reproducible
        with the current engine — by design, not by a bug in the
        program or the model.

        Root cause (round 28): the saved manifest was generated on
        2026-11-04 (commit 9f59fae), when imprint_association applied
        NO budget check at all — the only max_delta_norm checks in
        that engine belonged to the delta-rule ops, and the handler
        wrote the checkpoint unconditionally. The next day, commit
        07f01a9 added the single write guard (guard_model_write):
        every weight write is checked, max |delta| against
        max_delta_norm, and failed steps exit 1. The program, the
        model and the imprint math did not change: in an isolated
        copy, --run gives rc 1 with step 7 (REL:ESP:CAP) failing on
        "max |delta| 170.734 exceeds max_delta_norm=100.0" and the
        remaining 6 steps skipped, while the per-step
        delta_frobenius of steps 2-6 matches the saved manifest to
        1e-5 relative (measured 2026-12-24 cross-environment max
        6.7e-7) and the model left behind (init + 5 imprints) is
        byte-identical in two fresh runs in one environment (the
        round-27 SHA 5d733d4a... is the author's environment and is
        not asserted). The guard reports of steps 2-6 show why step 7
        is the first failure: max |delta| grows ~x3.5 per imprint
        (0.44, 1.93, 6.62, 28.81, 78.65), because every imprint
        writes into the same layer-2 MLP matrix and the MEMIT
        residual (V - W0 K) scales with ||W0||, so each delta
        inflates the next one. Measured standalone from the
        post-step-6 model, the six failing steps give max |delta|
        170.734, 167.658, 143.781, 254.526, 235.256, 212.647 — the
        "143 to 254" range of the batch variant's header; chained,
        they reach 57138. The fitting alternative already exists
        (create_nanowsp2_batch.wspl: one closed-form step, 11/11
        recalled), so neither the program nor its budget is touched
        here, and the saved manifest is NOT overwritten with a
        failed run. This test pins the failure so that any future
        change to the guard, the program or the imprint math shows
        up here deliberately.
        """
        if not TORCH_AVAILABLE:
            self.skipTest(
                "torch not installed; create_nanowsp2 --run needs it"
            )
        saved = json.loads(NANOWSP2_MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(saved["wsplang_version"], "0.5.0")
        # Stale step count from before the round-3 fix: the 4 budget
        # lines counted as steps, so the manifest says 17 for 13
        # real steps.
        self.assertEqual(saved["steps_count"], 17)
        saved_exec = saved["ejecucion"]
        self.assertEqual(len(saved_exec), 13)
        self.assertTrue(
            all(step["status"] == "ok" for step in saved_exec),
            "saved manifest claims 13/13 ok",
        )
        with tempfile.TemporaryDirectory(
            prefix="wsplang-manifest-"
        ) as tmp:
            tmp_path = _isolated_wsplang_copy(
                Path(tmp), ("create_nanowsp2.wspl",),
            )
            proc = _run_in_copy(
                tmp_path,
                ["programs/create_nanowsp2.wspl", "--run"],
            )
            self.assertEqual(
                proc.returncode, 1, proc.stdout + proc.stderr
            )
            fresh = json.loads(
                (tmp_path / "challenges" / "wsplang"
                 / "create_nanowsp2_from_scratch.manifest.json"
                 ).read_text(encoding="utf-8")
            )
            model = (
                tmp_path / "models" / "nanowsp2" / "model.safetensors"
            )
            self.assertTrue(model.is_file())
            # Determinism in this environment, not the published
            # hash: a second fresh run must fail the same way and
            # leave a byte-identical model behind.
            with tempfile.TemporaryDirectory(
                prefix="wsplang-manifest-2-"
            ) as tmp2:
                tmp2_path = _isolated_wsplang_copy(
                    Path(tmp2), ("create_nanowsp2.wspl",),
                )
                proc2 = _run_in_copy(
                    tmp2_path,
                    ["programs/create_nanowsp2.wspl", "--run"],
                )
                self.assertEqual(
                    proc2.returncode, 1, proc2.stdout + proc2.stderr
                )
                _assert_same_bytes(
                    self, model,
                    tmp2_path / "models" / "nanowsp2"
                    / "model.safetensors",
                    "create_nanowsp2 --run left-behind model",
                )
        self.assertEqual(fresh["wsplang_version"], "1.0.0")
        self.assertEqual(fresh["steps_count"], 13)
        fresh_exec = fresh["ejecucion"]
        self.assertEqual(len(fresh_exec), 13)
        self.assertEqual(
            [step["status"] for step in fresh_exec],
            ["ok"] * 6 + ["error"] + ["skipped_after_failure"] * 6,
        )
        # Step 7 fails on the write guard with max |delta| 170.734
        # (the same figure in round 27 and in both fresh runs of
        # round 28); the number is asserted with a 0.01 tolerance
        # rather than as an exact string, so last-digit BLAS noise
        # in the max does not break the pin.
        error = fresh_exec[6]["error"]
        self.assertTrue(
            error.endswith("exceeds max_delta_norm=100.0"), error
        )
        self.assertAlmostEqual(
            float(error.split()[2]), 170.734, delta=0.01
        )
        # The model left behind is deterministic: init + the 5
        # imprints that pass, byte-identical in the two fresh runs
        # above (asserted there, in this environment).
        # Same math as the 0.5.0 run: the per-step delta_frobenius
        # of the 5 passing imprints agrees with the saved manifest
        # to 1e-5 relative (BLAS/threading noise, round-27 class;
        # measured cross-environment max 6.7e-7 on 2026-12-24);
        # only the guard is new.
        for saved_step, fresh_step in zip(
            saved_exec[1:6], fresh_exec[1:6]
        ):
            saved_frob = saved_step["result"]["details"][
                "delta_frobenius"
            ]
            fresh_frob = fresh_step["result"]["details"][
                "delta_frobenius"
            ]
            self.assertAlmostEqual(
                fresh_frob, saved_frob,
                delta=abs(saved_frob) * 1e-5,
                msg=f"delta_frobenius drifted: {fresh_step['args']}",
            )
        # Steps 2-6 pass the guard with max |delta| growing ~x3.5
        # per imprint and still under 100; step 7 is the first
        # failure, so the guard reports are what changed, not the
        # deltas.
        for step in fresh_exec[1:6]:
            self.assertLess(
                step["write_guard"]["max_abs_delta"], 100.0,
                step["args"],
            )

    def test_transfer_fails_with_model_without_rosetta(self):
        """Round 20: the validator skipped the rosetta= key, so
        --check --model wrongly PASSED with the Rosetta matrix missing.
        In an isolated copy (engine + program + the versioned vector),
        the gate opens but --check FAILs with exactly 1 error naming
        data/rosetta_mimo_to_tinyllama.npz — the only blocker."""
        with tempfile.TemporaryDirectory(
            prefix="wsplang-transfer-norosetta-"
        ) as tmp:
            tmp_path = Path(tmp)
            program = self._isolated_transfer_copy(tmp_path)
            proc = self._check_in_copy(tmp_path, program)
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn(MODEL_GATE, proc.stdout)
        self.assertIn("data/rosetta_mimo_to_tinyllama.npz", proc.stdout)
        self.assertIn("[FAIL] 1 validation error(s) found:", proc.stdout)

    def _isolated_transfer_copy(self, tmp_path):
        """Throwaway copy (engine/ + program + versioned vector) that
        becomes ROOT, so --check resolves the rosetta path inside the
        copy, never against the real checkout (mirrors
        _isolated_nanowsp_copy). The vector is versioned, so it is part
        of the copy; the rosetta is deliberately absent."""
        shutil.copytree(
            ROOT / "engine", tmp_path / "engine",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        program_dir = tmp_path / "programs"
        program_dir.mkdir()
        program = program_dir / "transfer_mimo_to_tinyllama.wspl"
        shutil.copyfile(
            ROOT / "programs" / "transfer_mimo_to_tinyllama.wspl",
            program,
        )
        data = tmp_path / "data"
        data.mkdir()
        shutil.copyfile(
            ROOT / "data" / "u_loop_L14.npz", data / "u_loop_L14.npz"
        )
        return program

    @unittest.skipUnless(
        NUMPY_AVAILABLE,
        "numpy not installed; the stub Rosetta matrix needs it",
    )
    def test_transfer_passes_with_model_once_rosetta_present(self):
        """Round 20: the same isolated copy passes --check --model once
        a minimal Rosetta matrix exists — the file, not the program, is
        the blocker. The stub is a random T (2048x4096); --check only
        verifies existence, it never reads the matrix."""
        import numpy as np

        with tempfile.TemporaryDirectory(
            prefix="wsplang-transfer-rosetta-"
        ) as tmp:
            tmp_path = Path(tmp)
            program = self._isolated_transfer_copy(tmp_path)
            rng = np.random.default_rng(7)
            np.savez(
                tmp_path / "data" / "rosetta_mimo_to_tinyllama.npz",
                T=rng.normal(size=(2048, 4096)).astype(np.float32),
            )
            proc = self._check_in_copy(tmp_path, program)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("[PASS]", proc.stdout)
        self.assertIn("Steps: 1", proc.stdout)

    @unittest.skipUnless(
        TORCH_AVAILABLE,
        "torch not installed; cross_project --dry-run needs it",
    )
    def test_transfer_dry_run_simulated_once_rosetta_present(self):
        """Round 20: with the stub Rosetta matrix, --dry-run simulates
        the step (rc=0) — proving the missing rosetta was the sole
        reason the dry run failed (rc=1, step in error) while --check
        --model wrongly PASSED. Needs numpy for the stub as well."""
        if not NUMPY_AVAILABLE:
            self.skipTest("numpy not installed; the stub Rosetta needs it")
        import numpy as np

        with tempfile.TemporaryDirectory(
            prefix="wsplang-transfer-dryrun-"
        ) as tmp:
            tmp_path = Path(tmp)
            program = self._isolated_transfer_copy(tmp_path)
            rng = np.random.default_rng(7)
            np.savez(
                tmp_path / "data" / "rosetta_mimo_to_tinyllama.npz",
                T=rng.normal(size=(2048, 4096)).astype(np.float32),
            )
            env = dict(os.environ)
            env["PYTHONPATH"] = str(tmp_path)
            with tempfile.TemporaryDirectory() as d:
                proc = subprocess.run(
                    [sys.executable, "-m", "engine.wsplang",
                     str(program), "--dry-run", "--model", d],
                    cwd=tmp_path, env=env,
                    capture_output=True, text=True, timeout=120,
                )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("[status: simulated]", proc.stdout)

    def test_transfer_rosetta_missing_gitignored_and_produced_by_rig(self):
        """Round 20: the Rosetta matrix is not versioned, is gitignored,
        and its only producer needs both real models, so it cannot be
        produced in a clean checkout. The saved manifest is also stale
        (0.6.0, 5 steps by the pre-round-3 counting) and cannot be
        regenerated until the rosetta exists, because only --run
        rewrites it."""
        proc = subprocess.run(
            ["git", "ls-files", "data/rosetta_mimo_to_tinyllama.npz"],
            cwd=ROOT, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(proc.stdout.strip(), "")
        self.assertFalse(
            (ROOT / "data" / "rosetta_mimo_to_tinyllama.npz").exists()
        )
        proc = subprocess.run(
            ["git", "check-ignore", "-q",
             "data/rosetta_mimo_to_tinyllama.npz"],
            cwd=ROOT, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(
            proc.returncode, 0,
            "the rosetta must be gitignored (data/rosetta_*.npz)",
        )
        rig = (
            ROOT / "rig" / "cross_model_transfer.py"
        ).read_text(encoding="utf-8")
        self.assertIn("data\" / \"rosetta_mimo_to_tinyllama.npz", rig)
        self.assertIn("mimo-distill-hf", rig)
        self.assertIn("TinyLlama-1.1B-Chat-v1.0", rig)
        manifest = json.loads(
            (ROOT / "challenges" / "wsplang"
             / "transfer_mimo_to_tinyllama.manifest.json"
             ).read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["wsplang_version"], "0.6.0")
        self.assertEqual(manifest["steps_count"], 5)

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
            "5 de los 9 programas",
            "nanowsp_architecture.wspl` | PASS, steps=5, solo con la clave presente",
            "NO está versionada",
            "data/nanowsp_key.npz",
            "models/nanowsp/model_baseline.safetensors",
            "producible (ver abajo)",
            "0f1a2e57",
            "58 PASS, 36 FAIL",
            "data/rosetta_mimo_to_tinyllama.npz",
            "transfer_mimo_to_tinyllama.wspl` | Sigue FAIL",
            "rig/cross_model_transfer.py",
        ):
            self.assertIn(marker, text)
        self.assertNotIn(
            "la clave `data/nanowsp_key.npz` está versionada", text
        )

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
        self.assertIn("5 de los 9 programas", text)
        self.assertIn("data/nanowsp_key.npz", text)
        self.assertIn("data/rosetta_mimo_to_tinyllama.npz", text)
        self.assertNotIn(
            "la clave `data/nanowsp_key.npz` está versionada", text
        )


if __name__ == "__main__":
    unittest.main()

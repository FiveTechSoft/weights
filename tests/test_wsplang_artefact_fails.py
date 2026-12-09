"""The 25 artefact --check FAILs, classified by where the artefact would come from.

Round 10 audited every program that fails with the motive `Artefacto
inexistente` (17 of the 28 FAILs in the 94-program matrix) and classified each
missing artefact. Round 11 versioned the backfill output, so
`bench_band9b_apply.wspl` now passes `--check` and the artefact FAILs are
16 of the 27 FAILs in the 94-program matrix (67 PASS / 27 FAIL). Round 12
removed the two absolute Windows paths (class D): `compare_qwen_base_to_mimo`
and `fix_mimo_tool_loops` now use the runtime default model paths, so they
pass `--check` and the artefact FAILs are 14 of the 25 FAILs in the
94-program matrix (69 PASS / 25 FAIL). Round 14 versioned the example
nullspace spec, so canonical 02 now passes `--check` and the artefact FAILs
are 13 of the 24 FAILs in the 94-program matrix (70 PASS / 24 FAIL). Round 21
adds the `delta=` key of `ternary_survival` to the validator's artefact keys,
so `ternary_cc9b.wspl` now FAILs on its missing `fit.pt` instead of an empty
PASS, and the artefact FAILs are 14 of the 25 FAILs in the 94-program matrix
(69 PASS / 25 FAIL). Round 25 adds the `provenance=` key of `bench_run` to
the validator, so seven programs that passed `--check` with a missing
provenance manifest now FAIL on it instead of an empty PASS, and the
artefact FAILs are 21 of the 32 FAILs in the 94-program matrix
(62 PASS / 32 FAIL). Round 26 adds the `control_vector=` and `lora=`
keys of `bench_run` to the validator's artefact keys, so four programs
that passed `--check` with a missing adapter/vector file now FAIL on it
instead of an empty PASS, and the artefact FAILs are 25 of the 36 FAILs
in the 94-program matrix (58 PASS / 36 FAIL):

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
  machine: it fails on Linux even if the model existed). Retired in round 12:
  the two programs now omit `base=` and the runtime resolves
  `DEFAULT_QWEN_BASE_GGUF` (`WSP_BASE_GGUF`, or
  `hf_cache/qwen35base/Qwen3.5_9B_Base.Q6_K.gguf`) and `DEFAULT_MIMO_GGUF`
  (`WSP_MODELO_GGUF`, or
  `hf_cache/mimo-gguf/MiMo-V2.6-Distill-Qwen-9B-Q6_K.gguf`).

This test pins that classification so a future change — a producer renamed,
a chain script deleted, a source report removed, the matrix section lost in
a regeneration — fails here instead of silently changing what the matrix
means. The one case that WAS producible in a clean checkout,
`bench_band9b_apply.wspl` via `backfill.py` (CPU only, no new runs), was
verified in an isolated copy in round 10 and versioned in round 11: its 5
imported inputs are now in the repo (deterministic backfill output), the
program passes `--check`, and the matrix is 58 PASS / 36 FAIL.

No torch is needed: programs and scripts are read as text, and
IMPLEMENTED_OPS is not used here. The default-path assertions run
`engine.wsplang` in a subprocess with the override env vars scrubbed, the
same way `tests/test_wsplang_default_paths.py` does.
"""
import importlib.util
import json
import os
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
    "programs/dist9b_arms.wspl",
    "programs/dist9b_base.wspl",
    "programs/dist9b_merged.wspl",
    "programs/quant_build.wspl",
    "programs/quant_dist.wspl",
    "programs/quant_unsloth.wspl",
    "programs/skill2_compile.wspl",
    "programs/ternary_cc9b.wspl",
    "programs/canonical/01_control_vector_compile.wspl",
    "programs/dt_bias_minus.wspl",
    "programs/dt_bias_plus.wspl",
    "programs/dt_bias_pm.wspl",
    "programs/quant_rank_base_iq2xs.wspl",
    "programs/quant_rank_base_q2k.wspl",
    "programs/quant_rank_compiled_iq2xs.wspl",
    "programs/rank_compiled.wspl",
    "programs/rank_jack05.wspl",
    "programs/rank_jack05_vec10.wspl",
    "programs/rank_vec05.wspl",
    "programs/rank_vec07.wspl",
}

# Former class-D programs (round 12): (program, drift/diff op, default file)
FORMER_WINDOWS_PATH_PROGRAMS = [
    ("programs/compare_qwen_base_to_mimo.wspl",
     ("architectural_drift", "ssm_dynamics_diff", "spectral_delta", "semantic_delta"),
     "Qwen3.5_9B_Base.Q6_K.gguf"),
    ("programs/fix_mimo_tool_loops.wspl", ("diff",),
     "MiMo-V2.6-Distill-Qwen-9B-Q6_K.gguf"),
]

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

# Round 25: (bench_run program, provenance= manifest, class). The manifest
# is read by read_provenance at the end of --run and checked against the
# served model; the validator did not check it, so these seven programs
# passed --check with the manifest missing.
#   A — the manifest is written by a sibling program's run: the quant
#       manifests are the <out>.manifest.json side file of quant_build's
#       quantize steps (the Q2_K step itself is gone from the program —
#       its header records that the first run of quant_build built it
#       and it is never rebuilt), and cc_op_v2/report.json is the report
#       of cc_compile_v2's compile_control_vector out=hf_cache/cc_op_v2.
#   C — external: the dt_bias manifests are wsp.py edit manifests for
#       models that live in servidos/, outside the repo; no program or
#       script in the repo writes them.
PROVENANCE_MANIFESTS = [
    ("programs/dt_bias_minus.wspl",
     "servidos/qwen35-9b__dt_minus05.gguf.manifest.json", "C"),
    ("programs/dt_bias_plus.wspl",
     "servidos/qwen35-9b__dt_plus05.gguf.manifest.json", "C"),
    ("programs/dt_bias_pm.wspl",
     "servidos/qwen35-9b__dt_pm05_seed2026.gguf.manifest.json", "C"),
    ("programs/quant_rank_base_iq2xs.wspl",
     "hf_cache/quant/qwen9b-IQ2_XS.gguf.manifest.json", "A"),
    ("programs/quant_rank_base_q2k.wspl",
     "hf_cache/quant/qwen9b-Q2_K.gguf.manifest.json", "A"),
    ("programs/quant_rank_compiled_iq2xs.wspl",
     "hf_cache/quant/compiled-IQ2_XS.gguf.manifest.json", "A"),
    ("programs/rank_compiled.wspl",
     "hf_cache/cc_op_v2/report.json", "A"),
]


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
    def test_artefact_fail_set_is_the_25(self):
        self.assertEqual(
            _matrix_artefact_programs(), EXPECTED_ARTEFACT_PROGRAMS
        )

    def test_bench_run_adapter_and_vector_come_from_local_files(self):
        """Round 26, classes A/C: the four bench_run programs that now
        FAIL on control_vector=/lora= name repo-relative files that
        stay absent in a clean checkout — the LoRA adapter is external
        (no program writes it), the control vector is the out= of the
        sibling cc_vector_v2 program."""
        outs = _all_program_outs()
        for program, key, artefact, cls in (
            ("programs/rank_jack05.wspl", "lora",
             "hf_cache/close_lora/demo_jack_r16.gguf", "C"),
            ("programs/rank_jack05_vec10.wspl", "lora",
             "hf_cache/close_lora/demo_jack_r16.gguf", "C"),
            ("programs/rank_jack05_vec10.wspl", "control_vector",
             "hf_cache/cc/cc_v2.gguf", "A"),
            ("programs/rank_vec05.wspl", "control_vector",
             "hf_cache/cc/cc_v2.gguf", "A"),
            ("programs/rank_vec07.wspl", "control_vector",
             "hf_cache/cc/cc_v2.gguf", "A"),
        ):
            steps = _step_args(program, "bench_run")
            self.assertEqual(len(steps), 1, f"{program}: one bench_run step")
            self.assertEqual(steps[0][key], artefact)
            self.assertFalse(
                (ROOT / artefact).exists(),
                f"{artefact} must stay absent in a clean checkout",
            )
            if cls == "A":
                self.assertIn(
                    artefact, outs,
                    f"{artefact} must be the out= of a sibling program",
                )
            else:
                self.assertNotIn(
                    artefact, outs,
                    f"no program writes {artefact}",
                )

    def test_provenance_manifests_come_from_sibling_runs_or_outside(self):
        """Round 25, classes A/C: the seven provenance manifests are
        either side files of a sibling program's run or external to the
        repo — and all seven stay absent in a clean checkout, which is
        why the programs now FAIL instead of passing empty."""
        outs = _all_program_outs()
        quantize_outs = {
            step["out"]
            for step in _step_args("programs/quant_build.wspl", "quantize")
        }
        cc_op_v2_out = _step_args(
            "programs/cc_compile_v2.wspl", "compile_control_vector"
        )[0]["out"]
        for program, manifest, cls in PROVENANCE_MANIFESTS:
            steps = _step_args(program, "bench_run")
            self.assertEqual(len(steps), 1, f"{program}: one bench_run step")
            self.assertEqual(steps[0]["provenance"], manifest)
            self.assertFalse(
                (ROOT / manifest).exists(),
                f"{manifest} must stay absent in a clean checkout",
            )
            if cls == "A":
                if manifest.endswith(".manifest.json"):
                    base_gguf = manifest[: -len(".manifest.json")]
                    quant_build_text = (
                        ROOT / "programs" / "quant_build.wspl"
                    ).read_text(encoding="utf-8")
                    self.assertTrue(
                        base_gguf in quantize_outs or manifest in quant_build_text,
                        f"{manifest} must be the side file of a quant_build "
                        "quantize out=, or documented in its header as built "
                        "by an earlier run of that program",
                    )
                else:
                    self.assertEqual(
                        manifest, f"{cc_op_v2_out}/report.json",
                        f"{manifest} must be the report of cc_compile_v2's out=",
                    )
            else:
                self.assertFalse(
                    any(o.startswith("servidos/") for o in outs),
                    "no program writes into servidos/: the dt_bias "
                    "manifests are external (wsp.py edit manifests)",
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

    def test_former_windows_path_programs_use_runtime_defaults(self):
        """Round 12, former class D: no program step uses an absolute
        Windows path; the two programs omit base= and the runtime resolves
        the repo-local default model files, so both pass --check."""
        for program in sorted((ROOT / "programs").glob("*.wspl")) + sorted(
            (ROOT / "programs" / "canonical").glob("*.wspl")
        ):
            for line in program.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if "C:\\Users\\Anto\\" in line:
                    self.assertTrue(
                        stripped.startswith("#"),
                        f"{program}: the old Windows path may only survive "
                        f"in a header comment, not in a step: {line.strip()}",
                    )
                if re.match(r"step\s+", stripped):
                    self.assertNotRegex(
                        line, r"[A-Za-z]:\\",
                        f"{program}: no step may use an absolute Windows path",
                    )
        for program, ops, default_file in FORMER_WINDOWS_PATH_PROGRAMS:
            text = (ROOT / program).read_text(encoding="utf-8")
            # The steps carry no base=: the runtime default applies.
            for op in ops:
                for args in _step_args(program, op):
                    self.assertNotIn(
                        "base", args,
                        f"{program}: {op} must omit base= (runtime default)",
                    )
            # The header documents the mechanism and the old path: the
            # compare program names both env vars (base + target), the
            # fix_mimo program only the target one (its diff uses
            # DEFAULT_MIMO_GGUF, not the Qwen base).
            expected_vars = (
                ("WSP_BASE_GGUF", "WSP_MODELO_GGUF")
                if "compare_qwen" in program
                else ("WSP_MODELO_GGUF",)
            )
            for var in expected_vars:
                self.assertIn(var, text, f"{program} header must name {var}")
            self.assertIn(default_file, text)
            proc = subprocess.run(
                [sys.executable, "-m", "engine.wsplang", program, "--check"],
                cwd=ROOT, capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("[PASS]", proc.stdout)
        # With the env overrides scrubbed, both defaults are repo-local
        # files with the same filenames the old Windows paths named.
        env = {k: v for k, v in os.environ.items()
               if k not in ("WSP_MODELO_GGUF", "WSP_BASE_GGUF")}
        code = (
            "import sys; sys.path.insert(0, %r); "
            "import engine.wsplang as w; "
            "print(w.DEFAULT_MIMO_GGUF); print(w.DEFAULT_QWEN_BASE_GGUF)"
            % str(ROOT)
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, env=env, cwd=ROOT, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        mimo, base = proc.stdout.split("\n")[:2]
        self.assertTrue(mimo.endswith("MiMo-V2.6-Distill-Qwen-9B-Q6_K.gguf"))
        self.assertTrue(base.endswith("Qwen3.5_9B_Base.Q6_K.gguf"))
        for path in (mimo, base):
            p = Path(path).resolve()
            self.assertTrue(p.is_relative_to(ROOT.resolve()),
                            f"{path} must stay inside the repo")
            self.assertNotIn("Anto", p.relative_to(ROOT.resolve()).parts)
        # Steps: 6 for compare, 3 for fix_mimo (already asserted [PASS]
        # above; pin the counts so a step silently dropped fails here).
        for program, steps in (
            ("programs/compare_qwen_base_to_mimo.wspl", 6),
            ("programs/fix_mimo_tool_loops.wspl", 3),
        ):
            proc = subprocess.run(
                [sys.executable, "-m", "engine.wsplang", program, "--check"],
                cwd=ROOT, capture_output=True, text=True, timeout=120,
            )
            self.assertIn(f"Steps: {steps}", proc.stdout,
                          f"{program} must still have {steps} steps")

    def test_spec_example_is_a_versioned_example_spec(self):
        """Round 14: canonical 02's spec is versioned, not user-supplied.

        The file is a minimal example: 2 fictional facts, templates for
        their relation, and the optional sections of the schema in
        engine/nullspace_write.py. The program passes --check (Steps: 2)
        in a clean checkout with it; --run still needs the model.
        """
        spec_path = ROOT / "lab" / "probes" / "nullspace_k2w" / "spec_example.json"
        self.assertTrue(spec_path.is_file(), "the example spec must be versioned")
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        facts = spec["facts"]
        self.assertGreaterEqual(len(facts), 1, "at least one example fact")
        for fact in facts:
            self.assertEqual(set(fact), {"id", "rel", "subj", "ans"})
            self.assertIn(
                fact["rel"], spec["templates"],
                f"templates must cover rel {fact['rel']!r}",
            )
        for rel, tmpls in spec["templates"].items():
            for tmpl in tmpls["fit"]:
                self.assertIn(
                    "{subj}", tmpl, f"fit template for {rel!r} must name {{subj}}"
                )
        # Fictional subjects only: this is an example, not the author's facts.
        self.assertEqual({f["subj"] for f in facts}, {"Zorvathia", "Veltoria"})
        result = subprocess.run(
            [sys.executable, "-m", "engine.wsplang",
             "programs/canonical/02_knowledge_compile_and_uncompile.wspl",
             "--check"],
            cwd=ROOT, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Steps: 2", result.stdout)

    def test_skill2_calib_is_deterministic_but_not_versioned(self):
        """Round 14 audit: skill2.py calib is locally reproducible, but
        versioning it would not flip skill2_compile, which still fails on
        the scaled vector (needs the model). So calib.jsonl stays out of
        the repo, like the other unneeded backfill outputs in round 11."""
        skill2_path = ROOT / "lab" / "probes" / "skill2" / "skill2.py"
        spec = importlib.util.spec_from_file_location(
            "skill2_probe", skill2_path
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        gens_path = ROOT / "lab" / "runs" / "skill2" / "gens.jsonl"
        gens = [
            json.loads(x)
            for x in gens_path.read_text(encoding="utf-8").splitlines()
        ]
        first = mod.make_calib_rows(gens)
        second = mod.make_calib_rows(gens)
        self.assertEqual(first, second, "calib rows must be deterministic")
        self.assertEqual(len(first), 27, "27 calib rows from the versioned gens")
        self.assertFalse(
            (ROOT / "lab" / "runs" / "skill2" / "calib.jsonl").exists(),
            "calib.jsonl is reproducible, not versioned",
        )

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

    def test_matrix_explains_the_25_artefact_fails(self):
        text = MATRIX.read_text(encoding="utf-8")
        self.assertIn(
            "## Los 25 FAILs por artefacto inexistente: qué falta y de dónde saldría",
            text,
        )
        for program in sorted(EXPECTED_ARTEFACT_PROGRAMS):
            self.assertIn(f"`{program}`", text)
        for marker in (
            "backfill.py",
            "scale_vector.py",
            "llama-imatrix",
            "spec_example.json",
            "fit.pt",
            "antigua clase D",
            "DEFAULT_QWEN_BASE_GGUF",
            "DEFAULT_MIMO_GGUF",
            "58 PASS / 36 FAIL",
            "provenance",
            "quant_build.wspl",
            "cc_op_v2/report.json",
            "demo_jack_r16.gguf",
            "control_vector",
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
            "## Los 25 FAILs por artefacto inexistente: qué falta y de dónde saldría",
            text,
        )
        self.assertIn("lab/runs/bench/imported/*.json", text)
        self.assertIn("backfill.py", text)


if __name__ == "__main__":
    unittest.main()

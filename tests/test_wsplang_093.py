"""Falsifiable unit tests for WSP-Lang 0.9.3:

1. Declarative OP_HANDLERS dispatch (exact parity with IMPLEMENTED_OPS,
   init_architecture delegation with/without arch=).
2. Strict stub gating via budgets forbid_stubs=true / allow_stubs=true.
3. Per-step wall-clock timing (elapsed_seconds) and summarize_compute(results).
4. Expanded STEP_ARG_SCHEMAS catching missing/unknown args on measurement & report ops.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from engine import wsplang, wsplang_ops

ROOT = Path(__file__).resolve().parents[1]


def _run_wspl(text: str, *, model_arg=None):
    prog = wsplang.parse_args_lines(text)
    steps, errors = wsplang.validate(prog)
    feas_errors, feas_warnings = wsplang.check_feasibility(prog, steps, model_arg=model_arg)
    plan = wsplang.plan_run(prog, steps)
    return prog, steps, errors + feas_errors, feas_warnings, plan


def test_version_is_at_least_093():
    parts = tuple(int(x) for x in wsplang.__version__.split(".")[:3])
    assert parts >= (0, 9, 3)


def test_declarative_op_handlers_exact_set_and_init_arch_routing(tmp_path):
    assert set(wsplang_ops.OP_HANDLERS) == set(wsplang.IMPLEMENTED_OPS)
    assert set(wsplang_ops.OP_HANDLERS).isdisjoint(wsplang.OPS_ALLOWED - wsplang.IMPLEMENTED_OPS)

    # Verify init_architecture routes to arch= handler when arch= is passed.
    arch_file = tmp_path / "mini.wsparch"
    arch_file.write_text("d_model = 16\nn_layers = 1\nn_heads = 2\nvocab_size = 32\n", encoding="utf-8")
    out_dir = tmp_path / "arch_out"
    called = []
    orig = wsplang_ops._op_init_architecture_arch

    def fake_arch(ctx, op, positional, named, res):
        called.append((op, named.get("arch"), named.get("out")))
        res["status"] = "ok"
        res["result"] = {"delegated": True}
        return False

    wsplang_ops._op_init_architecture_arch = fake_arch
    try:
        res = {"op": "init_architecture", "args": "", "status": "ok"}
        wsplang_ops.dispatch(
            None,
            "init_architecture",
            [],
            {"arch": str(arch_file), "out": str(out_dir)},
            res,
        )
    finally:
        wsplang_ops._op_init_architecture_arch = orig

    assert called == [("init_architecture", str(arch_file), str(out_dir))]
    assert res["result"] == {"delegated": True}


def test_forbid_stubs_blocks_stub_ops_in_check_and_run():
    program = """
experiment stub_blocked:
budgets:
    forbid_stubs = true
steps:
    step surprise_fwp
    step list_patches
"""
    prog, steps, errors, warnings, plan = _run_wspl(program)
    assert any("forbid_stubs=true" in e for e in errors)
    assert not warnings

    results = wsplang.execute_plan_v4(plan, prog, dry_run=True)
    assert len(results) == 2
    assert results[0]["status"] == "security_rejection"
    assert "forbid_stubs=true" in results[0]["error"]
    assert results[0]["elapsed_seconds"] == 0.0
    assert results[1]["status"] == "skipped_after_failure"
    assert results[1]["elapsed_seconds"] == 0.0
    assert wsplang.run_exit_code(results) == 1


def test_allow_stubs_permits_stub_ops_and_marks_stub_authorized(tmp_path):
    program = """
experiment stub_allowed:
budgets:
    forbid_stubs = true
    allow_stubs = true
steps:
    step surprise_fwp
"""
    prog, steps, errors, warnings, plan = _run_wspl(program, model_arg=str(tmp_path))
    assert not errors
    assert any("STUB" in w for w in warnings)

    results = wsplang.execute_plan_v4(plan, prog, dry_run=True)
    assert len(results) == 1
    assert results[0]["status"] == "stub_result"
    assert results[0]["stub_authorized"] is True
    assert isinstance(results[0]["elapsed_seconds"], float)
    assert results[0]["elapsed_seconds"] >= 0.0
    assert wsplang.run_exit_code(results) == 0


def test_compute_summary_aggregates_per_step_timings_and_counts():
    synthetic = [
        {"op": "probe_columns", "status": "ok", "elapsed_seconds": 0.125},
        {"op": "probe_columns", "status": "ok", "elapsed_seconds": 0.25},
        {"op": "evaluate_candidate", "status": "assertion_failed", "elapsed_seconds": 0.5},
        {"op": "commit_manifest", "status": "skipped_after_failure", "elapsed_seconds": 0.0},
    ]
    summary = wsplang.summarize_compute(synthetic)
    assert summary["total_elapsed_seconds"] == 0.875
    assert summary["steps_total"] == 4
    assert summary["steps_executed"] == 3
    assert summary["steps_failed"] == 1
    assert summary["steps_skipped"] == 1
    assert summary["per_op_seconds"] == {
        "probe_columns": 0.375,
        "evaluate_candidate": 0.5,
        "commit_manifest": 0.0,
    }


def test_cli_dry_run_records_elapsed_seconds(tmp_path):
    wspl_file = tmp_path / "compute_check.wspl"
    wspl_file.write_text(
        "experiment compute_check:\n"
        "budgets:\n"
        "    forbid_stubs = true\n"
        "steps:\n"
        "    step list_patches\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, "-m", "engine.wsplang", str(wspl_file), "--dry-run"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout

    # Also verify manifest written by --run includes compute_summary, then clean it up.
    manif = wsplang.DIR_PL / "compute_check.manifest.json"
    try:
        proc_run = subprocess.run(
            [sys.executable, "-m", "engine.wsplang", str(wspl_file), "--run"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_run.returncode == 0, proc_run.stderr + proc_run.stdout
        assert manif.is_file()
        data = json.loads(manif.read_text(encoding="utf-8"))
        assert data["wsplang_version"] == wsplang.__version__
        assert "compute_summary" in data
        cs = data["compute_summary"]
        assert cs["steps_total"] == 1
        assert cs["steps_executed"] == 1
        assert cs["steps_failed"] == 0
        assert "list_patches" in cs["per_op_seconds"]
    finally:
        if manif.exists():
            manif.unlink()


def test_expanded_step_arg_schemas_reject_missing_and_unknown_args():
    for op in (
        "delta_stats",
        "delta_signature",
        "delta_compare",
        "delta_to_lora",
        "model_report",
        "adapter_report",
        "ternary_survival",
        "compile_knowledge",
    ):
        assert op in wsplang.STEP_ARG_SCHEMAS

    errs_missing = wsplang.validate_step_args("delta_signature", "base=a.gguf model=b.gguf")
    assert any("missing required arguments ['out']" in e for e in errs_missing)

    errs_unknown = wsplang.validate_step_args("model_report", "model=a.gguf out=r.json bogus_flag=1")
    assert any("unknown arguments ['bogus_flag']" in e for e in errs_unknown)

    errs_ok = wsplang.validate_step_args("compile_knowledge", "model=m spec=s.json out=o lam=0.1 seed=42")
    assert errs_ok == []

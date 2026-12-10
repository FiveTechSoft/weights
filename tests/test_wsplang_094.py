"""Falsifiable unit tests for WSP-Lang 0.9.4:

1. Expanded STEP_ARG_SCHEMAS (+17 core ops, including allow_positional for spectral/assertion ops
   and value validation on rosetta_align & imprint_corpus).
2. Canonical programmatic API wsplang.run_program_text(...) across check/plan/dry-run/run modes
   with default forbid_stubs=True and compute_summary.
3. MCP tool run_wsplang_program in engine/wsp_mcp_server.py (when mcp is installed).
"""

from __future__ import annotations

import pytest

from engine import wsplang


def test_version_is_at_least_094():
    parts = tuple(int(x) for x in wsplang.__version__.split(".")[:3])
    assert parts >= (0, 9, 4)


def test_expanded_step_arg_schemas_cover_core_ops():
    new_ops = (
        "imprint_corpus",
        "rosetta_align",
        "cross_project",
        "contrast_vector",
        "compile_control_vector",
        "subspace_transfer",
        "repair_columns",
        "compose_verified",
        "compile_parity",
        "compile_affine_mod",
        "list_patches",
        "commit_manifest",
        "bench_table",
        "spectral_audit",
        "assert_weyl",
        "assert_davis_kahan",
        "assert_orthogonal_preservation",
    )
    for op in new_ops:
        assert op in wsplang.STEP_ARG_SCHEMAS

    # Value checks on rosetta_align
    assert any("method must be procrustes or ridge" in e for e in wsplang.validate_step_args("rosetta_align", "method=linear"))
    assert any("holdout must be in [0.0, 0.8)" in e for e in wsplang.validate_step_args("rosetta_align", "holdout=0.9"))
    assert any("reg_lambda must be a positive" in e for e in wsplang.validate_step_args("rosetta_align", "reg_lambda=-1"))
    assert wsplang.validate_step_args("rosetta_align", "method=ridge reg_lambda=0.05 holdout=0.2 placebo_seed=7") == []

    # Value check on imprint_corpus
    assert any("audit must be none, leave_one_out, or loo" in e for e in wsplang.validate_step_args("imprint_corpus", "audit=bogus"))
    assert wsplang.validate_step_args("imprint_corpus", "layer=2 audit=leave_one_out") == []

    # Missing required arg on contrast_vector
    assert any("missing required arguments ['neg']" in e for e in wsplang.validate_step_args("contrast_vector", "model=m pos=p.jsonl out=o.gguf"))

    # Positional tensor allowed on spectral_audit, but unknown named key still rejected
    assert wsplang.validate_step_args("spectral_audit", "layers.1.mlp_out.weight q=8") == []
    assert any("unknown arguments ['bogus']" in e for e in wsplang.validate_step_args("spectral_audit", "layers.1.mlp_out.weight bogus=1"))


def test_run_program_text_modes_and_default_forbid_stubs():
    # Default forbid_stubs=True blocks surprise_fwp
    stub_prog = """
experiment stub_default:
steps:
    step surprise_fwp
"""
    chk = wsplang.run_program_text(stub_prog, mode="check")
    assert chk["wsplang_version"] == wsplang.__version__
    assert chk["validated"] is False
    assert chk["exit_code"] == 1
    assert any("forbid_stubs=true" in e for e in chk["errors"])

    # Valid program in dry-run mode returns compute_summary and exit_code=0
    clean_prog = """
experiment clean_demo:
steps:
    step list_patches
"""
    dr = wsplang.run_program_text(clean_prog, mode="dry-run")
    assert dr["validated"] is True
    assert dr["exit_code"] == 0
    assert dr["steps_count"] == 1
    assert dr["compute_summary"]["steps_executed"] == 1
    assert dr["compute_summary"]["steps_failed"] == 0
    assert "list_patches" in dr["compute_summary"]["per_op_seconds"]

    # Plan mode returns plan without executing
    pl = wsplang.run_program_text(clean_prog, mode="plan")
    assert pl["validated"] is True
    assert "steps" not in pl
    assert pl["plan"]["pasos"][0]["op"] == "list_patches"

    with pytest.raises(ValueError, match="unsupported mode"):
        wsplang.run_program_text(clean_prog, mode="invalid")


def test_mcp_run_wsplang_program_delegates_inline_and_file(tmp_path):
    mcp_mod = pytest.importorskip("engine.wsp_mcp_server")
    wspl_file = tmp_path / "mcp_demo.wspl"
    wspl_file.write_text("experiment mcp_demo:\nsteps:\n    step list_patches\n", encoding="utf-8")

    res_file = mcp_mod.run_wsplang_program(str(wspl_file), mode="dry-run")
    assert res_file["validated"] is True
    assert res_file["exit_code"] == 0
    assert res_file["compute_summary"]["steps_executed"] == 1

    res_inline = mcp_mod.run_wsplang_program(
        "experiment mcp_stub:\nsteps:\n    step surprise_fwp\n",
        mode="check",
    )
    assert res_inline["validated"] is False
    assert any("forbid_stubs=true" in e for e in res_inline["errors"])


def test_compile_knowledge_schema_accepts_gguf_and_cumulative_args():
    errs = wsplang.validate_step_args(
        "compile_knowledge",
        "model=m spec=s.json out=o base_gguf=b.gguf batch_size=10 cumulative_nullspace=true",
    )
    assert errs == []


def test_step_arg_schemas_stay_synced_with_dedicated_op_handlers():
    """AST guard: every named key read by a dedicated (1-to-1) OP_HANDLERS function
    must be allowed in STEP_ARG_SCHEMAS so parallel PRs cannot silently break validation.
    """
    import ast
    from collections import Counter
    from pathlib import Path
    from engine import wsplang_ops

    src = (Path(__file__).resolve().parents[1] / "engine" / "wsplang_ops.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn_map = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    fn_counts = Counter(fn.__name__ for fn in wsplang_ops.OP_HANDLERS.values())

    drift = {}
    for op, schema in sorted(wsplang.STEP_ARG_SCHEMAS.items()):
        fn = wsplang_ops.OP_HANDLERS.get(op)
        if fn is None or fn_counts[fn.__name__] != 1 or fn.__name__ not in fn_map:
            continue
        node = fn_map[fn.__name__]
        keys = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "get":
                if isinstance(sub.func.value, ast.Name) and sub.func.value.id == "named" and sub.args:
                    if isinstance(sub.args[0], ast.Constant) and isinstance(sub.args[0].value, str):
                        keys.add(sub.args[0].value)
            elif isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name) and sub.value.id == "named":
                if isinstance(sub.slice, ast.Constant) and isinstance(sub.slice.value, str):
                    keys.add(sub.slice.value)
        missing = sorted(keys - schema["allowed"])
        if missing:
            drift[op] = missing

    assert drift == {}, f"Handlers read named keys missing from STEP_ARG_SCHEMAS: {drift}"

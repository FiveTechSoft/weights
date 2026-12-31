"""Contrato de cierre WSP-Lang 1.0 (2026-12-30): ningun falso exito.

Antes: --plan salia 0 con programa invalido/stub (y el MCP
compile_program lo heredaba), run_exit_code ignoraba skipped/stub,
la CLI permitia stubs por defecto y 39/109 ops no tenian esquema.
"""
import json
import subprocess
import sys
from pathlib import Path

from engine import wsplang

ROOT = Path(__file__).resolve().parents[1]


def _cli(tmp_path, name, text, *flags):
    prog = tmp_path / name
    prog.write_text(text, encoding="utf-8")
    return subprocess.run(
        [sys.executable, "engine/wsplang.py", str(prog), *flags],
        cwd=ROOT, capture_output=True, text=True, timeout=300)


VALID = "experiment valid:\nsteps:\n    step list_patches\n"
INVALID = "experiment invalid:\nsteps:\n    step op_inventada_xyz\n"
STUB = "experiment stub:\nsteps:\n    step surprise_fwp prompt=hola\n"


def test_plan_invalid_exits_nonzero_with_errors(tmp_path):
    r = _cli(tmp_path, "invalid.wspl", INVALID, "--plan")
    assert r.returncode != 0
    out = json.loads(r.stdout)
    assert out["validated"] is False and out["errors"] and out["exit_code"] != 0


def test_plan_stub_unauthorized_exits_nonzero(tmp_path):
    r = _cli(tmp_path, "stub.wspl", STUB, "--plan")
    assert r.returncode != 0
    assert json.loads(r.stdout)["errors"]


def test_plan_valid_still_zero_and_stub_authorized_allowed(tmp_path):
    r = _cli(tmp_path, "valid.wspl", VALID, "--plan")
    assert r.returncode == 0
    out = json.loads(r.stdout)
    assert out["validated"] is True and out["errors"] == []
    # Autorizado explicito: ya no es el error de stub (puede fallar por
    # backend/modelo, pero no por forbid_stubs).
    r2 = _cli(tmp_path, "stub.wspl", STUB, "--plan", "--allow-stubs")
    assert not any("forbid_stubs" in e for e in json.loads(r2.stdout)["errors"])


def test_run_exit_code_skipped_and_stub():
    assert wsplang.run_exit_code([{"status": "ok"}]) == 0
    assert wsplang.run_exit_code([{"status": "stub_result"}]) == 1
    assert wsplang.run_exit_code(
        [{"status": "stub_result", "stub_authorized": True}]) == 0
    for skipped in ("skipped", "skipped_confirm", "skipped_by_guard",
                    "skipped_after_failure"):
        assert wsplang.run_exit_code([{"status": skipped}]) == 1, skipped


def test_every_implemented_op_has_arg_schema():
    assert set(wsplang.IMPLEMENTED_OPS) <= set(wsplang.STEP_ARG_SCHEMAS)
    for op in sorted(wsplang.IMPLEMENTED_OPS):
        errs = wsplang.validate_step_args(op, "bogus_xyz=1")
        assert any("unknown arguments" in e for e in errs), op


def test_versions_agree_100():
    assert wsplang.__version__ == "1.0.0"
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "1.0.0"' in pyproject

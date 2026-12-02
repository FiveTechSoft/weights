import hashlib
import json
from types import SimpleNamespace

import pytest

from engine.pardes_audit import audit, read_contract
from engine.wsplang import validate_step_args, run_exit_code
from engine.wsplang_ops import dispatch


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def case(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    report = source / "report.json"
    values = {"source_unchanged": True, "relative_leakage": .001,
              "preservation": .98, "unseen_accuracy": .87}
    sha = write(report, values)
    spec = dict(version=1, intent="add factual knowledge", scope="synthetic test only",
                reports={"r": {"file": "report.json", "sha256": sha}}, levels={})
    for level, key, op, value in (
        ("letter", "source_unchanged", "eq", True),
        ("allegory", "relative_leakage", "le", .01),
        ("moral", "preservation", "ge", .95),
        ("anagogy", "unseen_accuracy", "ge", .8),
    ):
        spec["levels"][level] = [dict(id=key, report="r", path=[key], op=op, value=value)]
    path = source / "contract.json"
    write(path, spec)
    return path, report, spec, values


def test_pass_never_authorizes(case):
    path, _, _, _ = case
    result = audit(path)
    assert result["status"] == "PASS"
    assert all(v["status"] == "PASS" for v in result["levels"].values())
    assert result["evidence"]["r"]["verified"]
    assert not result["patch_authorized"]
    assert not result["behavior_certified"]
    assert not result["weights_written"]


@pytest.mark.parametrize("value,status", [(0.2,"FAIL"),(True,"INCONCLUSIVE"),(None,"INCONCLUSIVE")])
def test_bad_objective(case,value,status):
    path, report, spec, values = case
    values["unseen_accuracy"] = value
    spec["reports"]["r"]["sha256"] = write(report, values)
    write(path, spec)
    result = audit(path)
    assert result["status"] == status
    assert result["levels"]["anagogy"]["status"] == status
    assert result["levels"]["letter"]["status"] == "PASS"


def test_missing_or_changed(case):
    path, report, spec, values = case
    del values["preservation"]
    spec["reports"]["r"]["sha256"] = write(report, values)
    write(path, spec)
    assert audit(path)["levels"]["moral"]["status"] == "INCONCLUSIVE"
    report.write_text("{}")
    result = audit(path)
    assert result["status"] == "INCONCLUSIVE"
    assert not result["evidence"]["r"]["verified"]
    report.unlink()
    assert audit(path)["status"] == "INCONCLUSIVE"


def test_reject_invalid_contract(case):
    path, _, spec, _ = case
    spec["reports"]["r"]["file"] = "../outside.json"
    write(path, spec)
    with pytest.raises(ValueError,match="inside"):
        read_contract(path)
    spec["reports"]["r"]["file"] = "report.json"
    spec["levels"]["moral"] = []
    write(path,spec)
    with pytest.raises(ValueError,match="empty level"):
        read_contract(path)
    path.write_text('{"version":1,"version":2}')
    with pytest.raises(ValueError,match="duplicate"):
        read_contract(path)


def test_dispatch(case,tmp_path):
    path, report, spec, values = case
    out = tmp_path / "output" / "audit.json"
    named = dict(file=str(path),out=str(out))
    assert not validate_step_args("pardes_audit",f"file={path} out={out}")
    assert validate_step_args("pardes_audit",f"file={path}")
    result = {}
    dispatch(SimpleNamespace(dry_run=True),"pardes_audit",[],named,result)
    assert result["status"] == "simulated" and not out.exists()
    result = {"status":"ok"}
    dispatch(SimpleNamespace(dry_run=False),"pardes_audit",[],named,result)
    assert json.loads(out.read_text())["status"] == "PASS"
    assert run_exit_code([result]) == 0
    with pytest.raises(ValueError,match="new JSON"):
        dispatch(SimpleNamespace(dry_run=False),"pardes_audit",[],named,{})
    values["unseen_accuracy"] = 0.
    spec["reports"]["r"]["sha256"] = write(report,values)
    write(path,spec)
    named["out"] = str(out.with_name("failed.json"))
    result = {"status":"ok"}
    dispatch(SimpleNamespace(dry_run=False),"pardes_audit",[],named,result)
    assert result["status"] == "guard_failed"
    assert run_exit_code([result]) == 1

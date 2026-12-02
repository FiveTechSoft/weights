import hashlib
import json
from types import SimpleNamespace
from pathlib import Path

import pytest

from engine.pardes_audit import audit, read_contract, policy_digest
from engine.wsplang import validate_step_args, run_exit_code, execute_plan_v4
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


def test_published_qwen_gguf_negative(tmp_path):
    """Retrospective check of actual repository report, not a new experiment."""
    source = Path(__file__).resolve().parents[1] / "lab/probes/nullspace_k2w/results_qwen35_08b_gguf.json"
    raw = source.read_bytes()
    # Git blob identity of the actual published negative result.
    assert hashlib.sha1(f"blob {len(raw)}".encode() + bytes([0]) + raw).hexdigest() == "15a5db2632b3465198e09d0c65826143eac54b6d"
    (tmp_path / "report.json").write_bytes(raw)
    checks = {
        "letter": [
            ("written", ["hf_report","written_to_disk"], "eq", True),
            ("cold", ["hf_report","gates","cold_reload_exact"], "eq", True),
        ],
        "allegory": [
            ("fit", ["hf_report","compiled","direct_acc"], "ge", .85),
            ("q6k_cos", ["gguf_eval","q6k_min_cos"], "ge", .95),
        ],
        "moral": [
            ("unknown", ["gguf_eval","compiled","unknown_false_rate"], "le", .15),
            ("same_relation", ["gguf_gates","gguf_same_rel_pres_ge_90"], "eq", True),
            ("general", ["gguf_gates","gguf_general_pres_ge_90"], "eq", True),
        ],
        "anagogy": [
            ("hf_unseen", ["hf_report","compiled","unseen_acc"], "ge", .75),
            ("gguf_unseen", ["gguf_eval","compiled","unseen_acc"], "ge", .75),
            ("margin", ["gguf_gates","gguf_unseen_margin_ge_50pp"], "eq", True),
        ],
    }
    spec = dict(version=1, intent="native factual acquisition in Qwen3.5-0.8B after Q6_K export",
                scope="retrospective published report only; no independent model inference",
                reports={"r":dict(file="report.json",sha256=hashlib.sha256(raw).hexdigest())},
                levels={level:[dict(id=i,report="r",path=p,op=o,value=v) for i,p,o,v in rows]
                        for level,rows in checks.items()})
    path = tmp_path / "contract.json"
    write(path,spec)
    result = audit(path)
    assert result["status"] == "FAIL"
    assert {k:v["status"] for k,v in result["levels"].items()} == {
        "letter":"PASS","allegory":"FAIL","moral":"PASS","anagogy":"FAIL"}
    assert result["levels"]["anagogy"]["checks"][0]["actual"] == .425


def test_policy_pin_independent_of_report_bytes(case):
    path, report, spec, values = case
    pin = policy_digest(spec)
    result = audit(path, expected_policy_sha256=pin)
    assert result["policy_pin_verified"] and result["policy_sha256"] == pin
    assert not audit(path)["policy_pin_verified"]
    values["unseen_accuracy"] = .9
    spec["reports"]["r"]["sha256"] = write(report, values)
    write(path, spec)
    assert policy_digest(spec) == pin
    assert audit(path, expected_policy_sha256=pin)["status"] == "PASS"
    spec["levels"]["anagogy"][0]["value"] = .5
    write(path,spec)
    with pytest.raises(ValueError,match="policy digest"):
        audit(path, expected_policy_sha256=pin)
    assert validate_step_args("pardes_audit",f"file={path} out=out.json policy_sha256=bad")


@pytest.mark.parametrize("reason", ["failed_metric","missing_evidence","invalid_contract","wrong_policy"])
def test_failed_gate_stops_even_under_continue(case,tmp_path,reason):
    path, report, spec, values = case
    pin = policy_digest(spec)
    if reason == "failed_metric":
        values["unseen_accuracy"] = .2
        spec["reports"]["r"]["sha256"] = write(report,values)
        write(path,spec)
    elif reason == "missing_evidence":
        report.unlink()
    elif reason == "invalid_contract":
        path.write_text("{}")
    else:
        pin = "0"*64
    out = tmp_path / "output" / "audit.json"
    downstream = out.with_name("downstream.json")
    plan = {"failure_policy":"continue","budgets":{"allow_write":True},
            "pasos":[{"op":"pardes_audit","args":f"file={path} out={out} policy_sha256={pin}"},
                     {"op":"pardes_audit","args":f"file={path} out={downstream}"}]}
    results = execute_plan_v4(plan,{},model_path=str(tmp_path))
    assert results[0]["status"] in ("guard_failed","error")
    assert results[1]["status"] == "skipped_by_guard"
    assert not downstream.exists()
    assert run_exit_code(results) == 1

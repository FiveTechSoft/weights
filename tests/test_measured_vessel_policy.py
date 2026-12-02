import json
from types import SimpleNamespace

import pytest

from engine.measured_vessel_policy import gate_matrix, vessel_cap
from engine.wsplang import validate_step_args, IMPLEMENTED_OPS, READ_ONLY_OPS
from engine.wsplang_ops import dispatch


def test_gate_matrix_and_231_pairs():
    r = gate_matrix({"a":[1,0],"b":[-1,0],"c":[0,1]})
    assert r["pair_count"] == 3
    assert r["pairs"][0]["cross_term"] == -2
    assert r["pairs"][0]["sum_energy"] == 0
    assert r["pairs"][1]["cosine"] == 0
    assert gate_matrix({str(i):[1,i] for i in range(22)})["pair_count"] == 231
    for v in ({"a":[1,0],"b":[0,0]}, {"a":[1,0],"b":[1]}, {"a":[1,0],"b":[float("nan"),1]}):
        with pytest.raises(ValueError):
            gate_matrix(v)


def test_select_only_measured_beneficial_dose():
    base = [[0,0],[0,0]]
    def c(d,accuracy,logits,drop=0,delta=0):
        return dict(dose=d,objective_accuracy=accuracy,logits=logits,
                    preserve_drop=drop,max_layer_relative_delta=delta)
    rows = [c(0,.5,base),c(.1,.7,[[.1,0],[0,0]],delta=.01),
            c(.2,.8,[[0,0],[3,0]],delta=.02),c(.3,.9,base,drop=.03),
            c(.4,.99,base,delta=.2),c(.5,.7,base)]
    r = vessel_cap(base,rows,.05,.05)
    assert r["selected"]["dose"] == .1
    assert [a["eligible"] for a in r["candidates"]] == [True,True,False,False,False,True]
    assert vessel_cap(base,rows[:1],.05,.05)["selected"] is None
    with pytest.raises(ValueError):
        vessel_cap(base,rows[1:],.05,.05)


def test_gate_matrix_dispatch(tmp_path):
    assert "gate_matrix" in IMPLEMENTED_OPS and "gate_matrix" in READ_ONLY_OPS
    src = tmp_path / "input" / "directions.json"
    src.parent.mkdir()
    src.write_text(json.dumps({"directions":{"a":[1,0],"b":[0,1]}}))
    dest = tmp_path / "reports" / "result.json"
    named = dict(file=str(src),out=str(dest))
    assert not validate_step_args("gate_matrix",f"file={src} out={dest}")
    assert validate_step_args("gate_matrix",f"file={src}")
    res = {}
    dispatch(SimpleNamespace(dry_run=True),"gate_matrix",[],named,res)
    assert res["status"] == "simulated" and not dest.exists()
    dispatch(SimpleNamespace(dry_run=False),"gate_matrix",[],named,{})
    assert json.loads(dest.read_text())["pair_count"] == 1
    with pytest.raises(FileExistsError):
        dispatch(SimpleNamespace(dry_run=False),"gate_matrix",[],named,{})

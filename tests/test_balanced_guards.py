import numpy as np
import pytest

from engine.balanced_guards import balanced_steer, vessel_cap, world_scope, gate_matrix


def test_balance_rank_deficient_and_no_norm_inflation():
    r = balanced_steer([3,4,5], [[1,0,0],[2,0,0],[0,1,0]])
    np.testing.assert_allclose(r["direction"], [0,0,5], atol=1e-12)
    assert r["protected_rank"] == 2 and r["relative_leakage"] < 1e-12
    assert 0 < r["retained_norm"] < 1
    assert not balanced_steer([1,0], [[1,0]])["usable"]


def test_balance_reject_invalid():
    for target, protected in (([0,0], [[1,0]]), ([1,0], [[0,0]]),
                               ([1,0], [[1,0,0]]), ([np.nan,1], [[1,0]])):
        with pytest.raises(ValueError):
            balanced_steer(target, protected)


def candidate(dose, accuracy, logits, drop=0, delta=0):
    return dict(dose=dose, objective_accuracy=accuracy, logits=logits,
                preserve_drop=drop, max_layer_relative_delta=delta)


def test_dose_uses_worst_kl_and_preservation_not_largest_dose():
    base = [[0,0],[0,0]]
    cs = [candidate(0,.5,base), candidate(.1,.7,[[.1,0],[0,0]],delta=.01),
          candidate(.2,.8,[[0,0],[3,0]],delta=.02),
          candidate(.3,.9,base,drop=.03,delta=.03),
          candidate(.4,.99,base,delta=.2), candidate(.5,.7,base,delta=.01)]
    r = vessel_cap(base, cs, .05,.05)
    assert r["selected"]["dose"] == .1
    assert [c["eligible"] for c in r["candidates"]] == [True,True,False,False,False,True]
    assert not r["behavior_certified"] and not r["weights_written"]


def test_dose_fail_closed_and_no_gain():
    base = [[1,0]]
    assert vessel_cap(base,[candidate(0,.5,base),candidate(1,.4,base)],.05,.05)["selected"] is None
    with pytest.raises(ValueError):
        vessel_cap(base,[candidate(1,.9,base)],.05,.05)
    with pytest.raises(ValueError):
        vessel_cap(base,[candidate(0,.5,[[0,1]])],.05,.05)
    with pytest.raises(ValueError):
        vessel_cap(base,[candidate(0,.5,base),candidate(1,.9,[[1,0],[0,1]])],.05,.05)


@pytest.mark.parametrize("n", [4,24,31,32,64])
def test_world_partition(n):
    rows = [world_scope(n,w) for w in ("asiyah","yetzirah","beriah","atzilut")]
    assert [i for r in rows for i in r["layers"]] == list(range(n))
    assert not any(r["semantic_certified"] for r in rows)


def test_pair_interference_and_231():
    r = gate_matrix({"a":[1,0],"b":[-1,0],"c":[0,1]})
    assert r["pair_count"] == 3
    assert r["pairs"][0]["cross_term"] == -2
    assert r["pairs"][0]["sum_energy"] == 0
    assert r["pairs"][1]["cosine"] == 0
    assert gate_matrix({str(i):[1,i] for i in range(22)})["pair_count"] == 231


def test_registered_dispatch_writes_only_new_report(tmp_path):
    import json
    from types import SimpleNamespace
    from engine.wsplang import OPS_ALLOWED, IMPLEMENTED_OPS, READ_ONLY_OPS
    from engine.wsplang_ops import dispatch
    ops = {"balanced_steer","vessel_cap","world_scope","gate_matrix"}
    assert ops <= OPS_ALLOWED and ops <= IMPLEMENTED_OPS and ops <= READ_ONLY_OPS
    src = tmp_path / "inputs" / "input.json"
    src.parent.mkdir()
    dest = tmp_path / "reports" / "output.json"
    src.write_text(json.dumps({"num_layers":24,"world":"beriah"}))
    named = {"spec":str(src),"out":str(dest)}
    res = {}
    dispatch(SimpleNamespace(dry_run=True,allow_write=False),"world_scope",[],named,res)
    assert res["status"] == "simulated" and not dest.exists()
    dispatch(SimpleNamespace(dry_run=False,allow_write=True),"world_scope",[],named,{})
    assert json.loads(dest.read_text())["layers"] == list(range(12,18))
    with pytest.raises(FileExistsError):
        dispatch(SimpleNamespace(dry_run=False,allow_write=True),"world_scope",[],named,{})

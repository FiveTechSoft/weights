import math

import pytest
import torch

from engine.knowledge_feasibility import fit_feasibility
from engine.nullspace_write import NullSpaceProjector, write_nullspace_factors


def test_identical_keys_incompatible_targets():
    keys = torch.tensor([[1., 1.], [0., 0.]], dtype=torch.float64)
    targets = torch.tensor([[1., -1.]], dtype=torch.float64)
    report = fit_feasibility(keys, targets)
    assert report["numerical_rank"] == 1
    assert report["numerical_relative_residual"] == pytest.approx(1.)
    assert report["exact_duplicate_relative_floor"] == pytest.approx(1.)
    assert report["conflicting_duplicate_groups"][0]["columns"] == [0, 1]
    assert report["conflicting_duplicate_groups"][0]["residual_norm"] == pytest.approx(math.sqrt(2))


def test_equal_targets_on_duplicate_keys_are_feasible():
    keys = torch.tensor([[1., 1., 0.], [0., 0., 1.]])
    targets = torch.tensor([[2., 2., 3.]])
    report = fit_feasibility(keys, targets)
    assert report["numerical_rank"] == 2
    assert report["numerical_relative_residual"] < 1e-12
    assert report["conflicting_duplicate_groups"] == []
    assert report["exact_duplicate_relative_floor"] == 0.


def test_protection_can_make_distinct_keys_identical():
    keys = torch.tensor([[1., 1.], [1., -1.]], dtype=torch.float64)
    targets = torch.tensor([[1., -1.]], dtype=torch.float64)
    p = NullSpaceProjector(torch.tensor([[0.], [1.]], dtype=torch.float64), 1, 2, 1.)
    assert fit_feasibility(keys, targets)["numerical_relative_residual"] < 1e-12
    report = fit_feasibility(keys, targets, p)
    assert report["exact_duplicate_relative_floor"] == pytest.approx(1.)
    assert report["numerical_relative_residual"] == pytest.approx(1.)


def test_numerical_floor_and_regularized_write():
    keys = torch.tensor([[1., 0., 1.], [0., 1., 1.]], dtype=torch.float64)
    targets = torch.tensor([[1., 2., 10.]], dtype=torch.float64)
    report = fit_feasibility(keys, targets)
    expected = (targets - targets @ torch.linalg.pinv(keys) @ keys).norm() / targets.norm()
    assert report["numerical_relative_residual"] == pytest.approx(float(expected))
    w = torch.zeros(1, 2, dtype=torch.float64)
    delta, _, _ = write_nullspace_factors(w, keys, targets, lam=.05)
    measured = float((delta @ keys - targets).norm() / targets.norm())
    assert measured >= report["numerical_relative_residual"]


def test_zero_keys_and_zero_targets():
    report = fit_feasibility(torch.zeros(2, 3), torch.ones(1, 3))
    assert report["numerical_rank"] == 0
    assert report["retained_condition_number"] is None
    assert report["exact_zero_key_relative_floor"] == pytest.approx(1.)
    assert report["numerical_relative_residual"] == pytest.approx(1.)
    assert fit_feasibility(torch.eye(2), torch.zeros(1, 2))["numerical_relative_residual"] == 0.


def test_truncation_is_not_exact_collision_floor():
    keys = torch.diag(torch.tensor([1., 1e-12], dtype=torch.float64))
    targets = torch.tensor([[0., 1.]], dtype=torch.float64)
    report = fit_feasibility(keys, targets, rtol=1e-10)
    assert report["numerical_rank"] == 1
    assert report["numerical_relative_residual"] == pytest.approx(1.)
    assert report["exact_duplicate_relative_floor"] == 0.
    assert report["exact_zero_key_relative_floor"] == 0.
    assert fit_feasibility(keys, targets, rtol=1e-14)["numerical_relative_residual"] < 1e-12


def test_invalid_inputs():
    with pytest.raises(ValueError, match="nonfinite"):
        fit_feasibility(torch.tensor([[float("nan")]]), torch.ones(1, 1))
    with pytest.raises(ValueError, match="layout"):
        fit_feasibility(torch.eye(2), torch.ones(1, 3))
    with pytest.raises(ValueError, match="rtol"):
        fit_feasibility(torch.eye(2), torch.ones(1, 2), rtol=0.)


def test_wsplang_fit_diagnostic_flag(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from engine import wsplang as w, wsplang_ops as ops, nullspace_write

    spec = tmp_path / "spec.json"
    spec.write_text("{}", encoding="utf-8")
    out = tmp_path / "result"
    args = dict(model="Qwen/Qwen2.5-0.5B", spec=str(spec), out=str(out),
                diagnose_fit_feasibility="true")
    program = w.parse_args_lines("experiment diagnose:\nbudgets:\n    allow_write=true\nsteps:\n"
                                 "    step compile_knowledge " +
                                 " ".join(f"{k}={v}" for k,v in args.items()) + "\n")
    _, errors = w.validate(program)
    assert not errors
    calls = []
    def fake(*positional, **kwargs):
        calls.append(kwargs)
        return {"written_to_disk": False}
    monkeypatch.setattr(nullspace_write, "compile_knowledge_hf", fake)
    result = {}
    ops.dispatch(SimpleNamespace(dry_run=True, allow_write=False), "compile_knowledge", [], args, result)
    assert result["execution_state"] == "simulated"
    assert not calls and not out.exists()
    with pytest.raises(ValueError, match="boolean"):
        ops.dispatch(SimpleNamespace(dry_run=False, allow_write=True), "compile_knowledge", [],
                     dict(args, diagnose_fit_feasibility="invalid"), {})
    ops.dispatch(SimpleNamespace(dry_run=False, allow_write=True), "compile_knowledge", [], args, {})
    assert calls[-1]["diagnose_fit_feasibility"] is True
    args.pop("diagnose_fit_feasibility")
    ops.dispatch(SimpleNamespace(dry_run=False, allow_write=True), "compile_knowledge", [], args, {})
    assert calls[-1]["diagnose_fit_feasibility"] is False


def test_norm_budget_identity_and_zero_budget():
    r = torch.tensor([[3., 4.]], dtype=torch.float64)
    report = fit_feasibility(torch.eye(2), r, norm_caps=[0., 2.5, 5., 10.])
    assert report["minimum_update_norm_for_numerical_floor"] == pytest.approx(5.)
    curve = report["norm_budget_curve"]
    assert [c["relative_residual"] for c in curve] == pytest.approx([1., .5, 0., 0.])
    assert [c["achieved_norm"] for c in curve] == pytest.approx([0., 2.5, 5., 5.])
    assert [c["cap_active"] for c in curve] == [True, True, False, False]


def test_norm_budget_unequal_singular_values_matches_kkt_solution():
    keys = torch.diag(torch.tensor([2., 1.], dtype=torch.float64))
    target = torch.tensor([[3., 4.]], dtype=torch.float64)
    # Choose the cap corresponding to an exact KKT multiplier of 2.
    solution = torch.tensor([[3.*2./6., 4./3.]], dtype=torch.float64)
    cap = float(solution.norm())
    expected = float((solution@keys-target).norm())
    curve = fit_feasibility(keys,target,norm_caps=[cap])["norm_budget_curve"][0]
    assert curve["achieved_norm"] == pytest.approx(cap)
    assert curve["residual_norm"] == pytest.approx(expected)
    assert curve["scaled_multiplier"] == pytest.approx(.5)


def test_norm_budget_collision_and_protection():
    keys = torch.tensor([[1., 1.], [1., -1.]], dtype=torch.float64)
    target = torch.tensor([[3., 1.]], dtype=torch.float64)
    p = NullSpaceProjector(torch.tensor([[0.], [1.]],dtype=torch.float64),1,2,1.)
    report = fit_feasibility(keys,target,p,norm_caps=[1.,2.,3.])
    assert report["minimum_update_norm_for_numerical_floor"] == pytest.approx(2.)
    curve = report["norm_budget_curve"]
    assert [c["residual_norm"] for c in curve] == pytest.approx([2.,math.sqrt(2.),math.sqrt(2.)])
    assert report["exact_duplicate_relative_floor"] == pytest.approx(math.sqrt(.2))


def test_norm_budget_zero_space_and_invalid_caps():
    report = fit_feasibility(torch.zeros(2,3),torch.ones(1,3),norm_caps=[0.,1.])
    assert report["minimum_update_norm_for_numerical_floor"] == 0.
    assert all(c["relative_residual"]==pytest.approx(1.) for c in report["norm_budget_curve"])
    for cap in (-1.,float("nan"),float("inf")):
        with pytest.raises(ValueError,match="norm caps"):
            fit_feasibility(torch.eye(2),torch.ones(1,2),norm_caps=[cap])

"""test_wsplang_round54_delta_gate.py — Round 54: conditional gating
of a low-rank delta (ALTER).

Background: Learn Then Edit (Li et al., arXiv:2612.16706, candidate
2 of the 2026-12-12 research) keeps a transplanted LoRA delta active
on new-task inputs and suppresses it on old-task inputs, cutting
forgetting 88-94% in their continual protocol. WSP-Lang had
geometric preservation (nullspace_project, round 48), composition
(compose_deltas, 49) and retention measurement (retention_gate, 51),
but nothing conditional: a delta applied to every input or to none
(round54/demo54_gap.py: the op was rejected as not allowed, and an
unconditional rank-1 write perturbs old-task keys at 0.908x its
new-task effect).

Semantics pinned here (spec 0.7 §9.19): `delta_gate` reads
delta=<file> (d_out, d_in; 'delta' key preferred, the
compose_deltas/nullspace_project convention) and new=/old= key dumps
(n, d_in), fits the gate direction as the normalised class-median
difference, scores s(x) = w.x with soft gate
sigmoid((s-threshold)/temperature), and writes out= .npz whose first
key is `gate_direction`, carrying threshold, temperature, the delta
itself and held-out figures (every fifth row per class): AUC,
accuracy, mean gate per class, ungated vs gated mean ||dW x|| and a
threshold sweep. Missing files fail --check (suffixed and
suffix-less) and --run naming them; dimension mismatch, non-finite
data, degenerate gate data and bad threshold/temperature fail
loudly; dry run reads headers only. No serving engine applies
per-input gating yet and no forgetting reduction is claimed beyond
the measured synthetic figures.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import delta_gate as dgate  # noqa: E402
from engine import wsplang  # noqa: E402


def _two_task(seed=54, n=300, d_in=64, d_out=48, shift=1.5):
    rng = np.random.default_rng(seed)
    task_dir = rng.normal(size=d_in)
    task_dir /= np.linalg.norm(task_dir)
    new_keys = rng.normal(size=(n, d_in)) + shift * task_dir
    old_keys = rng.normal(size=(n, d_in)) - shift * task_dir
    v = rng.normal(size=d_out)
    v /= np.linalg.norm(v)
    mu_new = new_keys.mean(axis=0)
    dW = np.outer(v, mu_new) / (mu_new @ mu_new)
    return dW, new_keys, old_keys, task_dir


def _files(tmp_path, dW, new_keys, old_keys, suffix=".npy"):
    delta = tmp_path / "delta.npz"
    np.savez(delta, delta=dW)
    new = tmp_path / f"new{suffix}"
    old = tmp_path / f"old{suffix}"
    if suffix == ".npz":
        np.savez(new, keys=new_keys)
        np.savez(old, keys=old_keys)
    else:
        np.save(new, new_keys)
        np.save(old, old_keys)
    return delta, new, old


def _run_prog(tmp_path, steps_text, dry_run=False):
    code = f"""experiment test_round54:
budgets:
    allow_write = true
    allow_stubs = true
steps:
{steps_text}
"""
    prog = wsplang.parse_args_lines(code)
    steps, errors = wsplang.validate(prog)
    assert not errors, f"Validation errors: {errors}"
    plan = wsplang.plan_run(prog, steps)
    return wsplang.execute_plan_v4(
        plan, prog, model_path=str(tmp_path),
        out_dir=str(tmp_path / "prod_out"), dry_run=dry_run)


def _check_prog(tmp_path, steps_text):
    code = f"""experiment test_round54_check:
budgets:
    allow_write = true
    allow_stubs = true
steps:
{steps_text}
"""
    prog = wsplang.parse_args_lines(code)
    steps, _ = wsplang.validate(prog)
    return wsplang.check_feasibility(prog, steps, model_arg=str(tmp_path))


# --- library maths ----------------------------------------------------

def test_gate_separates_and_preserves():
    """Round 54: on the two-task synthetic the gate separates
    held-out keys (AUC > 0.95), retains most of the new-task effect
    and suppresses most of the old-task perturbation."""
    dW, new_keys, old_keys, task_dir = _two_task()
    fit = dgate.fit_delta_gate(dW, new_keys, old_keys)
    assert fit['heldout_auc'] > 0.95
    assert fit['heldout_accuracy'] > 0.85
    assert abs(np.linalg.norm(fit['gate_direction']) - 1.0) < 1e-12
    # Direction recovers the planted task direction.
    assert float(fit['gate_direction'] @ task_dir) > 0.9
    assert fit['retained_new_ratio'] > 0.85
    assert fit['residual_old_ratio'] < 0.15
    assert fit['gate_mean_new_heldout'] > fit['gate_mean_old_heldout']


def test_auc_exact_cases():
    """Round 54: AUC is exact on separated, reversed and tied
    scores."""
    assert dgate.auc([2.0, 3.0], [0.0, 1.0]) == 1.0
    assert dgate.auc([0.0, 1.0], [2.0, 3.0]) == 0.0
    assert dgate.auc([1.0], [1.0]) == 0.5
    assert dgate.auc([1.0, 2.0], [1.0, 1.0]) == 0.75


def test_threshold_sweep_monotone():
    """Round 54: tightening the threshold monotonically trades
    retained new-task effect against residual old-task
    perturbation."""
    dW, new_keys, old_keys, _ = _two_task()
    fit = dgate.fit_delta_gate(dW, new_keys, old_keys)
    assert np.all(np.diff(fit['sweep_retained_new_ratio']) <= 1e-12)
    assert np.all(np.diff(fit['sweep_residual_old_ratio']) <= 1e-12)
    assert fit['sweep_retained_new_ratio'][0] > 0.9
    assert fit['sweep_residual_old_ratio'][-1] < 0.05


def test_explicit_threshold_and_temperature():
    """Round 54: explicit threshold/temperature are honoured and a
    very cold gate approaches the hard step."""
    dW, new_keys, old_keys, _ = _two_task()
    fit = dgate.fit_delta_gate(dW, new_keys, old_keys, threshold=0.0,
                               temperature=1e-6)
    assert fit['threshold'] == 0.0
    assert fit['temperature'] == 1e-6
    assert fit['gate_mean_new_heldout'] > 0.84
    assert fit['gate_mean_old_heldout'] < 0.16


def test_library_rejections():
    """Round 54: degenerate, mismatched, non-finite and too-small
    inputs fail loudly in the library."""
    dW, new_keys, old_keys, _ = _two_task()
    with pytest.raises(ValueError, match='medians coincide'):
        dgate.fit_delta_gate(dW, new_keys, new_keys.copy())
    with pytest.raises(ValueError, match='match the delta input dim'):
        dgate.fit_delta_gate(dW, new_keys[:, :32], old_keys)
    bad = new_keys.copy()
    bad[0, 0] = np.inf
    with pytest.raises(ValueError, match='non-finite'):
        dgate.fit_delta_gate(dW, bad, old_keys)
    with pytest.raises(ValueError, match='at least 10'):
        dgate.fit_delta_gate(dW, new_keys[:9], old_keys)
    with pytest.raises(ValueError, match='temperature'):
        dgate.fit_delta_gate(dW, new_keys, old_keys, temperature=0.0)
    with pytest.raises(ValueError, match='threshold'):
        dgate.fit_delta_gate(dW, new_keys, old_keys,
                             threshold=float('nan'))


# --- op behaviour -----------------------------------------------------

def test_op_writes_gated_delta_artifact(tmp_path):
    """Round 54: the op writes the gated-delta specification .npz
    (gate_direction first, delta carried) and reports figures."""
    dW, new_keys, old_keys, _ = _two_task()
    delta, new, old = _files(tmp_path, dW, new_keys, old_keys)
    out = tmp_path / "gated.npz"
    result = _run_prog(
        tmp_path,
        f"    step delta_gate delta={delta} new={new} old={old} "
        f"out={out}\n")
    step = result[0]
    assert step['status'] == 'ok', step
    res = step['result']
    assert res['heldout_auc'] > 0.95
    assert res['retained_new_ratio'] > 0.85
    assert res['residual_old_ratio'] < 0.15
    assert res['weights_modified'] is False
    with np.load(out) as data:
        assert data.files[0] == 'gate_direction'
        assert np.allclose(data['delta'], dW)
        assert float(data['heldout_auc']) == pytest.approx(
            res['heldout_auc'])
        assert data['sweep_thresholds'].shape == (21,)


def test_op_npz_dumps(tmp_path):
    """Round 54: .npz key dumps (first array) work like .npy."""
    dW, new_keys, old_keys, _ = _two_task()
    delta, new, old = _files(tmp_path, dW, new_keys, old_keys,
                             suffix=".npz")
    out = tmp_path / "gated.npz"
    result = _run_prog(
        tmp_path,
        f"    step delta_gate delta={delta} new={new} old={old} "
        f"out={out}\n")
    assert result[0]['status'] == 'ok'


def test_missing_files_check_and_run(tmp_path):
    """Round 54: missing delta/new/old fail --check (suffixed and
    suffix-less) and --run, naming the file."""
    dW, new_keys, old_keys, _ = _two_task()
    delta, new, old = _files(tmp_path, dW, new_keys, old_keys)
    out = tmp_path / "gated.npz"
    for missing, steps_text in (
            ("nope_delta.npz",
             f"    step delta_gate delta={tmp_path}/nope_delta.npz "
             f"new={new} old={old} out={out}\n"),
            ("nope_new",
             f"    step delta_gate delta={delta} "
             f"new={tmp_path}/nope_new old={old} out={out}\n"),
            ("nope_old.npy",
             f"    step delta_gate delta={delta} new={new} "
             f"old={tmp_path}/nope_old.npy out={out}\n")):
        errors, _warnings = _check_prog(tmp_path, steps_text)
        assert any(missing in e for e in errors), (missing, errors)
        result = _run_prog(tmp_path, steps_text)
        step = result[0]
        assert step['status'] != 'ok'
        assert missing in str(step.get('error', '')), step


def test_bad_arguments_check_and_run(tmp_path):
    """Round 54: bad temperature/threshold and dimension mismatch
    fail --check and --run."""
    dW, new_keys, old_keys, _ = _two_task()
    delta, new, old = _files(tmp_path, dW, new_keys, old_keys)
    out = tmp_path / "gated.npz"
    for extra in ("temperature=0", "temperature=-1", "threshold=abc"):
        steps_text = (f"    step delta_gate delta={delta} new={new} "
                      f"old={old} out={out} {extra}\n")
        errors, _ = _check_prog(tmp_path, steps_text)
        assert any('delta_gate' in e for e in errors), (extra, errors)
        result = _run_prog(tmp_path, steps_text)
        assert result[0]['status'] != 'ok'
    narrow = tmp_path / "narrow.npy"
    np.save(narrow, new_keys[:, :32])
    steps_text = (f"    step delta_gate delta={delta} new={narrow} "
                  f"old={old} out={out}\n")
    errors, _ = _check_prog(tmp_path, steps_text)
    assert any('delta input dim' in e for e in errors), errors
    result = _run_prog(tmp_path, steps_text)
    assert result[0]['status'] != 'ok'


def test_nonfinite_and_degenerate_run(tmp_path):
    """Round 54: non-finite keys and coinciding class medians fail
    --run loudly."""
    dW, new_keys, old_keys, _ = _two_task()
    delta, new, old = _files(tmp_path, dW, new_keys, old_keys)
    out = tmp_path / "gated.npz"
    bad = tmp_path / "bad.npy"
    arr = new_keys.copy()
    arr[0, 0] = np.nan
    np.save(bad, arr)
    result = _run_prog(
        tmp_path,
        f"    step delta_gate delta={delta} new={bad} old={old} "
        f"out={out}\n")
    step = result[0]
    assert step['status'] != 'ok'
    assert 'non-finite' in str(step.get('error', ''))
    result = _run_prog(
        tmp_path,
        f"    step delta_gate delta={delta} new={new} old={new} "
        f"out={out}\n")
    step = result[0]
    assert step['status'] != 'ok'
    assert 'medians coincide' in str(step.get('error', ''))


def test_dry_run_headers_only(tmp_path):
    """Round 54: dry run simulates from headers and writes
    nothing."""
    dW, new_keys, old_keys, _ = _two_task()
    delta, new, old = _files(tmp_path, dW, new_keys, old_keys)
    out = tmp_path / "gated.npz"
    result = _run_prog(
        tmp_path,
        f"    step delta_gate delta={delta} new={new} old={old} "
        f"out={out}\n",
        dry_run=True)
    step = result[0]
    assert step['status'] == 'simulated', step
    assert step['result']['written_to_disk'] is False
    assert step['result']['n_new'] == 300
    assert not out.exists()


def test_registration_tier_backend():
    """Round 54: delta_gate is implemented, experimental and
    read-only, with a strict argument schema."""
    assert 'delta_gate' in wsplang.IMPLEMENTED_OPS
    assert 'delta_gate' in wsplang.READ_ONLY_OPS
    assert wsplang.op_tier('delta_gate') == 'experimental'
    schema = wsplang.STEP_ARG_SCHEMAS['delta_gate']
    assert schema['required'] == {'delta', 'new', 'old', 'out'}

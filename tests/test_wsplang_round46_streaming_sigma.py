"""test_wsplang_round46_streaming_sigma.py — Round 46: streaming Sigma
via Welford for exact LEACE.

Round 41's `activation_covariance` loads the whole (n, d) activations
matrix and computes Sigma = E[xx^T] in one batch. That does not scale
to large dumps and cannot accumulate across batches. Round 46 extends
the same op (same output semantics, spec 0.7 §9.11): `chunk_rows=`
and/or `state=` select a bounded-memory Welford accumulator
(count, mean, M2) updated chunk by chunk — the LeaceFitter pattern
(EleutherAI concept-erasure: `update()` moves the running mean and
adds delta^T (x - mean_new) to the unnormalized second-moment matrix).
One accumulator serves both semantics: centered Sigma = M2 / n,
uncentred Sigma = M2 / n + mean mean^T. The updated state is embedded
in the out= .npz (state_count/state_mean/state_m2, after the
`covariance` first key leace_erase reads), so the next call continues
with state=<previous out=>. Without the new arguments the round-41
batch path is unchanged.

Equivalence is the contract pinned here: streaming == batch to float64
roundoff, uncentred and centered, chunk sizes 1..larger-than-n, and
multi-file accumulation split at several boundaries == single file.
Measured (round-46 demo, 5000x64 with mean shift 25): max abs diff
1.1e-11 uncentred, 1.7e-14 centered; on real Qwen2.5-0.5B layer-12
hidden states (361x896): 1.1e-13 uncentred, 6.4e-12 centered, and
||P Sigma u|| identical for batch and streamed Sigma. Peak rows held
is reported in the artifact (peak_rows_held <= chunk_rows), and
tracemalloc peak on a 40000x256 file falls from 133 MB (batch) to
4.4 MB (chunk_rows=128).
"""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import wsplang  # noqa: E402


def _fixture(tmp_path):
    """Activations X (1000, 32) with a large mean shift (the centered
    stress case), as .npy and .npz; returns X as float64 of the stored
    float32 values."""
    rng = np.random.default_rng(46)
    sigma_true = np.diag(np.linspace(0.5, 4.0, 32))
    X = rng.multivariate_normal(np.full(32, 25.0), sigma_true, size=1000).astype(np.float32)
    np.save(tmp_path / "acts.npy", X)
    np.savez(tmp_path / "acts.npz", activations=X)
    return X.astype(np.float64)


def _run_prog(tmp_path, steps_text, out_name, dry_run=False):
    code = f"""experiment test_round46:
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
        out_dir=str(tmp_path / out_name), dry_run=dry_run,
    )


def _check_prog(tmp_path, steps_text):
    code = f"""experiment test_round46_check:
budgets:
    allow_write = true
    allow_stubs = true
steps:
{steps_text}
"""
    prog = wsplang.parse_args_lines(code)
    steps, _ = wsplang.validate(prog)
    return wsplang.check_feasibility(prog, steps, model_arg=str(tmp_path))


def _sigma(path):
    with np.load(path) as data:
        return data["covariance"], {k: data[k] for k in data.files}


def test_streaming_equals_batch_uncentred(tmp_path):
    """Round 46: chunked Welford == round-41 batch, uncentred Sigma."""
    X = _fixture(tmp_path)
    _run_prog(tmp_path,
              f"    step activation_covariance activations={tmp_path}/acts.npy out={tmp_path}/batch.npz",
              "batch_out")
    batch, _ = _sigma(tmp_path / "batch.npz")
    res = _run_prog(tmp_path,
                    f"    step activation_covariance activations={tmp_path}/acts.npz "
                    f"out={tmp_path}/stream.npz chunk_rows=64",
                    "stream_out")
    stream, meta = _sigma(tmp_path / "stream.npz")
    assert res[0]["result"]["streaming"] is True
    assert res[0]["result"]["peak_rows_held"] == 64
    assert int(meta["peak_rows_held"]) == 64
    assert int(meta["state_count"]) == 1000
    assert np.max(np.abs(stream - batch)) < 1e-9
    assert np.allclose(stream, (X.T @ X) / len(X), rtol=1e-9, atol=1e-9)


def test_streaming_equals_batch_centered(tmp_path):
    """Round 46: same, centered=true (M2 / n, population divisor)."""
    X = _fixture(tmp_path)
    _run_prog(tmp_path,
              f"    step activation_covariance activations={tmp_path}/acts.npy "
              f"out={tmp_path}/batch_c.npz centered=true",
              "batch_c_out")
    batch, _ = _sigma(tmp_path / "batch_c.npz")
    _run_prog(tmp_path,
              f"    step activation_covariance activations={tmp_path}/acts.npy "
              f"out={tmp_path}/stream_c.npz chunk_rows=64 centered=true",
              "stream_c_out")
    stream, meta = _sigma(tmp_path / "stream_c.npz")
    assert int(meta["centered"]) == 1
    assert np.max(np.abs(stream - batch)) < 1e-11
    Xc = X - X.mean(axis=0, keepdims=True)
    assert np.allclose(stream, (Xc.T @ Xc) / len(X), rtol=1e-9, atol=1e-11)


def test_chunk_size_edges(tmp_path):
    """Round 46: chunk_rows=1 and chunk_rows larger than n both equal
    the batch result; peak_rows_held tracks the actual chunk."""
    _fixture(tmp_path)
    _run_prog(tmp_path,
              f"    step activation_covariance activations={tmp_path}/acts.npy out={tmp_path}/batch.npz",
              "edge_batch_out")
    batch, _ = _sigma(tmp_path / "batch.npz")
    for chunk, peak in ((1, 1), (100000, 1000)):
        res = _run_prog(tmp_path,
                        f"    step activation_covariance activations={tmp_path}/acts.npy "
                        f"out={tmp_path}/stream_{chunk}.npz chunk_rows={chunk}",
                        f"edge_{chunk}_out")
        stream, _meta = _sigma(tmp_path / f"stream_{chunk}.npz")
        assert res[0]["result"]["peak_rows_held"] == peak
        assert np.max(np.abs(stream - batch)) < 1e-9


def test_multi_file_accumulation_equals_single_file(tmp_path):
    """Round 46: five files accumulated via state=<previous out=>, split
    at uneven boundaries (incl. a 1-row first file), equal the single
    -file batch Sigma, uncentred and centered."""
    X = _fixture(tmp_path)
    bounds = [0, 1, 250, 251, 777, 1000]
    for i in range(len(bounds) - 1):
        np.save(tmp_path / f"part{i}.npy", X[bounds[i]:bounds[i + 1]].astype(np.float32))
    for centered in (False, True):
        c = " centered=true" if centered else ""
        steps = []
        for i in range(len(bounds) - 1):
            state = f" state={tmp_path}/acc_{centered}_{i-1}.npz" if i else ""
            steps.append(f"    step activation_covariance activations={tmp_path}/part{i}.npy "
                         f"out={tmp_path}/acc_{centered}_{i}.npz chunk_rows=32{c}{state}")
        errors, _warnings = _check_prog(tmp_path, "\n".join(steps))
        assert not errors, f"--check must pass the state chain: {errors}"
        results = _run_prog(tmp_path, "\n".join(steps), f"acc_{centered}_out")
        assert all(r["execution_state"] == "artifact_exported" for r in results)
        acc, meta = _sigma(tmp_path / f"acc_{centered}_{len(bounds)-2}.npz")
        assert int(meta["state_count"]) == 1000
        assert int(meta["n_samples"]) == 1000
        assert int(meta["rows_this_call"]) == bounds[-1] - bounds[-2]
        direct = ((X - X.mean(0)).T @ (X - X.mean(0))) / len(X) if centered else (X.T @ X) / len(X)
        assert np.max(np.abs(acc - direct)) < 1e-9


def test_state_round_trip_and_first_key(tmp_path):
    """Round 46: the streamed out= keeps `covariance` first (leace_erase
    reads it) and carries a state a later call can continue from; the
    state mean/M2 match the direct statistics."""
    X = _fixture(tmp_path)
    _run_prog(tmp_path,
              f"    step activation_covariance activations={tmp_path}/acts.npy "
              f"out={tmp_path}/s1.npz chunk_rows=100",
              "rt_out")
    with np.load(tmp_path / "s1.npz") as data:
        assert data.files[0] == "covariance"
        assert {"state_count", "state_mean", "state_m2"} <= set(data.files)
        mean, m2 = data["state_mean"], data["state_m2"]
    assert np.allclose(mean, X.mean(axis=0), rtol=1e-12, atol=1e-12)
    Xc = X - X.mean(axis=0, keepdims=True)
    assert np.allclose(m2, Xc.T @ Xc, rtol=1e-9, atol=1e-9)
    # Continue with zero new rows is impossible (activations non-empty),
    # so continue with the same file: count doubles, Sigma unchanged.
    res = _run_prog(tmp_path,
                    f"    step activation_covariance activations={tmp_path}/acts.npy "
                    f"out={tmp_path}/s2.npz chunk_rows=100 state={tmp_path}/s1.npz",
                    "rt2_out")
    assert res[0]["result"]["state_count_before"] == 1000
    assert res[0]["result"]["n_samples"] == 2000
    sigma1, _ = _sigma(tmp_path / "s1.npz")
    sigma2, _ = _sigma(tmp_path / "s2.npz")
    assert np.max(np.abs(sigma2 - sigma1)) < 1e-9


def test_streamed_sigma_consumed_by_leace_erase(tmp_path):
    """Round 46: leace_erase consumes the streamed Sigma exactly as the
    batch one — P Sigma u = 0 to the same tolerance."""
    _fixture(tmp_path)
    rng = np.random.default_rng(7)
    u = rng.standard_normal(32).astype(np.float32)
    u /= np.linalg.norm(u)
    _run_prog(tmp_path,
              f"    step activation_covariance activations={tmp_path}/acts.npy "
              f"out={tmp_path}/stream.npz chunk_rows=64 centered=true",
              "leace_stream_out")
    stream, _ = _sigma(tmp_path / "stream.npz")
    P = wsplang.compute_leace_projection(torch.from_numpy(u), sigma=torch.from_numpy(stream).float())
    assert float(torch.norm(P @ torch.from_numpy(stream).float() @ torch.from_numpy(u))) < 1e-5


def test_missing_state_fails_check_and_run(tmp_path):
    """Round 46: a passed-but-missing state= file fails --check
    (suffixed and suffix-less) and --run, naming the file."""
    _fixture(tmp_path)
    for name in ("missing_state.npz", "missing_state"):
        errors, _warnings = _check_prog(
            tmp_path,
            f"    step activation_covariance activations={tmp_path}/acts.npy "
            f"out={tmp_path}/cov.npz chunk_rows=64 state={tmp_path}/{name}")
        assert any("artefacto inexistente" in e and name in e for e in errors), errors
    results = _run_prog(tmp_path,
                        f"    step activation_covariance activations={tmp_path}/acts.npy "
                        f"out={tmp_path}/cov.npz chunk_rows=64 state={tmp_path}/missing_state.npz",
                        "missing_state_out")
    assert results[0]["status"] == "error"
    assert "State file not found" in results[0]["error"]
    assert "missing_state.npz" in results[0]["error"]


def test_missing_activations_streaming_fails_check_and_run(tmp_path):
    """Round 46: streaming mode keeps the round-41 file discipline for
    activations= (suffixed and suffix-less)."""
    _fixture(tmp_path)
    for name in ("missing_acts.npz", "missing_acts"):
        errors, _warnings = _check_prog(
            tmp_path,
            f"    step activation_covariance activations={tmp_path}/{name} "
            f"out={tmp_path}/cov.npz chunk_rows=64")
        assert any("artefacto inexistente" in e and name in e for e in errors), errors
    results = _run_prog(tmp_path,
                        f"    step activation_covariance activations={tmp_path}/missing_acts.npz "
                        f"out={tmp_path}/cov.npz chunk_rows=64",
                        "missing_acts_out")
    assert results[0]["status"] == "error"
    assert "Activations file not found" in results[0]["error"]


def test_malformed_state_fails_run(tmp_path):
    """Round 46: a state file without accumulator keys, with a dim
    mismatch, or with non-finite state fails loudly naming the file."""
    _fixture(tmp_path)
    np.savez(tmp_path / "not_state.npz", covariance=np.eye(32))
    results = _run_prog(tmp_path,
                        f"    step activation_covariance activations={tmp_path}/acts.npy "
                        f"out={tmp_path}/cov.npz state={tmp_path}/not_state.npz",
                        "bad_state_out")
    assert results[0]["status"] == "error"
    assert "not_state.npz" in results[0]["error"]
    np.savez(tmp_path / "wrong_dim.npz", covariance=np.eye(8),
             state_count=np.int64(10), state_mean=np.zeros(8), state_m2=np.eye(8))
    results = _run_prog(tmp_path,
                        f"    step activation_covariance activations={tmp_path}/acts.npy "
                        f"out={tmp_path}/cov.npz state={tmp_path}/wrong_dim.npz",
                        "wrong_dim_out")
    assert results[0]["status"] == "error"
    assert "wrong_dim.npz" in results[0]["error"] and "dim" in results[0]["error"]
    bad_mean = np.zeros(32)
    bad_mean[0] = np.nan
    np.savez(tmp_path / "nan_state.npz", covariance=np.eye(32),
             state_count=np.int64(10), state_mean=bad_mean, state_m2=np.eye(32))
    results = _run_prog(tmp_path,
                        f"    step activation_covariance activations={tmp_path}/acts.npy "
                        f"out={tmp_path}/cov.npz state={tmp_path}/nan_state.npz",
                        "nan_state_out")
    assert results[0]["status"] == "error"
    assert "nan_state.npz" in results[0]["error"]


def test_bad_chunk_rows_and_centered_fail_run(tmp_path):
    """Round 46: chunk_rows=0 / negative / non-integer and a bad
    centered= value fail loudly naming the argument."""
    _fixture(tmp_path)
    for bad in ("chunk_rows=0", "chunk_rows=-3", "chunk_rows=2.5", "chunk_rows=abc"):
        results = _run_prog(tmp_path,
                            f"    step activation_covariance activations={tmp_path}/acts.npy "
                            f"out={tmp_path}/cov.npz {bad}",
                            "bad_chunk_out")
        assert results[0]["status"] == "error", bad
        assert "chunk_rows" in results[0]["error"]
    results = _run_prog(tmp_path,
                        f"    step activation_covariance activations={tmp_path}/acts.npy "
                        f"out={tmp_path}/cov.npz chunk_rows=64 centered=maybe",
                        "bad_centered_out")
    assert results[0]["status"] == "error"
    assert "centered" in results[0]["error"]


def test_nonfinite_and_fortran_streaming_fail_run(tmp_path):
    """Round 46: non-finite activations fail in streaming mode too, and
    a Fortran-order file is rejected loudly (rows are not contiguous;
    the batch path still accepts it)."""
    X = _fixture(tmp_path)
    bad = X.astype(np.float32).copy()
    bad[500, 3] = np.nan
    np.save(tmp_path / "acts_nan.npy", bad)
    results = _run_prog(tmp_path,
                        f"    step activation_covariance activations={tmp_path}/acts_nan.npy "
                        f"out={tmp_path}/cov.npz chunk_rows=64",
                        "nan_out")
    assert results[0]["status"] == "error"
    assert "non-finite" in results[0]["error"]
    np.save(tmp_path / "acts_fortran.npy", np.asfortranarray(X.astype(np.float32)))
    results = _run_prog(tmp_path,
                        f"    step activation_covariance activations={tmp_path}/acts_fortran.npy "
                        f"out={tmp_path}/cov.npz chunk_rows=64",
                        "fortran_out")
    assert results[0]["status"] == "error"
    assert "Fortran" in results[0]["error"]


def test_dry_run_streaming_simulated(tmp_path):
    """Round 46: dry run reports simulated with the total count, reads
    no data rows (peak_rows_held absent/zero) and writes nothing."""
    _fixture(tmp_path)
    _run_prog(tmp_path,
              f"    step activation_covariance activations={tmp_path}/acts.npy "
              f"out={tmp_path}/s1.npz chunk_rows=100",
              "dry_seed_out")
    results = _run_prog(tmp_path,
                        f"    step activation_covariance activations={tmp_path}/acts.npy "
                        f"out={tmp_path}/cov_dry.npz chunk_rows=64 state={tmp_path}/s1.npz",
                        "dry_out", dry_run=True)
    assert results[0]["status"] == "simulated"
    assert results[0]["result"]["streaming"] is True
    assert results[0]["result"]["n_samples"] == 2000
    assert results[0]["result"]["state_count_before"] == 1000
    assert results[0]["result"]["written_to_disk"] is False
    assert not (tmp_path / "cov_dry.npz").exists()

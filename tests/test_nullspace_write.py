"""Unit tests for engine/nullspace_write.py algebraic guarantees."""
import torch

from engine.nullspace_write import (
    build_nullspace_projector,
    build_nullspace_projector_from_samples,
    fit_diagnostics,
    matched_norm_placebo,
    write_nullspace,
)


def test_nullspace_orthogonality_and_exact_fit():
    torch.manual_seed(7)
    d_out, d_in, n_pres, n_keys = 16, 64, 12, 5
    W = torch.randn(d_out, d_in)
    # Build low-rank preservation subspace of rank 12
    X_pres = torch.randn(n_pres, d_in)
    proj = build_nullspace_projector_from_samples(X_pres, variance_keep=1.0, max_preserve_frac=0.5)
    assert proj.U_preserve.shape == (d_in, n_pres)

    K = torch.randn(d_in, n_keys)
    R = torch.randn(d_out, n_keys)
    dW = write_nullspace(W, K, R, projector=proj, lam=1e-10)

    # Protected directions must be annihilated to machine precision (in float32 weight space < 1e-5)
    drift = (dW.double() @ X_pres.T.double()).abs().max().item()
    assert drift < 1e-5, f"Expected near-zero protected drift, got {drift}"

    # Target keys must achieve near-exact fit
    diag = fit_diagnostics(W, dW, K, R, P=X_pres.T)
    assert diag["fit_resid"] < 1e-4
    assert diag["protected_drift"] < 1e-5


def test_samples_svd_matches_covariance_eigh():
    torch.manual_seed(11)
    X = torch.randn(20, 48)
    C0 = (X.double().T @ X.double()) / X.shape[0]
    p_svd = build_nullspace_projector_from_samples(X, variance_keep=0.95, max_preserve_frac=0.7, normalize_rows=False)
    p_eigh = build_nullspace_projector(C0, variance_keep=0.95, max_preserve_frac=0.7)

    assert p_svd.kept_dim == p_eigh.kept_dim
    assert abs(p_svd.preserved_variance_frac - p_eigh.preserved_variance_frac) < 1e-10
    Z = torch.randn(48, 7)
    diff = (p_svd.project(Z) - p_eigh.project(Z)).abs().max().item()
    assert diff < 1e-10


def test_normalize_rows_prevents_massive_activation_collapse():
    torch.manual_seed(13)
    X = torch.randn(25, 64)
    # Inject a single massive-activation outlier row (like Llama Layer 7 sink token)
    X[0] *= 1e4
    p_raw = build_nullspace_projector_from_samples(X, variance_keep=0.99, max_preserve_frac=0.7, normalize_rows=False)
    p_norm = build_nullspace_projector_from_samples(X, variance_keep=0.99, max_preserve_frac=0.7, normalize_rows=True)
    # Raw SVD collapses to r=1; row-normalized SVD preserves all 25 directions
    assert p_raw.U_preserve.shape[1] == 1
    assert p_norm.U_preserve.shape[1] >= 20


def test_matched_norm_placebo_preserves_norm_and_nullspace():
    torch.manual_seed(19)
    X_pres = torch.randn(10, 40)
    proj = build_nullspace_projector_from_samples(X_pres, variance_keep=1.0, max_preserve_frac=0.5)
    W = torch.randn(12, 40)
    K = torch.randn(40, 4)
    R = torch.randn(12, 4)
    dW = write_nullspace(W, K, R, projector=proj, lam=1e-3)
    pl = matched_norm_placebo(dW, projector=proj, seed=42)

    assert abs(pl.double().norm().item() - dW.double().norm().item()) < 1e-5
    assert (pl.double() @ X_pres.T.double()).abs().max().item() < 1e-5
    # Must be distinct from dW
    assert (pl - dW).norm().item() > 0.1 * dW.norm().item()


def test_wsplang_compile_knowledge_check_plan_dryrun_and_write_guard(tmp_path):
    from engine import wsplang

    spec = tmp_path / "spec.json"
    spec.write_text('{"facts": [], "templates": {}}', encoding="utf-8")
    out_new = tmp_path / "compiled_out"
    code = (
        "experiment compile_knowledge_smoke:\n"
        "objective: verify compile_knowledge operator contract\n"
        "steps:\n"
        f'    step compile_knowledge model="Qwen/Qwen2.5-0.5B" spec="{spec.as_posix()}" out="{out_new.as_posix()}" layers="4,5,6,7,8"\n'
    )
    prog = wsplang.parse_args_lines(code)
    steps, errs = wsplang.validate(prog)
    assert errs == [], errs

    plan = wsplang.plan_run(prog, steps)
    assert "custom operation" not in str(plan).lower()
    assert "null-space" in str(plan).lower()

    # Dry-run must simulate without creating out_new or manifests
    results = wsplang.execute_plan_v4(plan, prog, dry_run=True)
    assert results[0]["execution_state"] == "simulated"
    assert results[0]["result"]["written_to_disk"] is False
    assert not out_new.exists()

    # Existing out= must fail closed with WriteGuardError (step error)
    out_new.mkdir()
    results_fail = wsplang.execute_plan_v4(plan, prog, dry_run=True)
    assert results_fail[0]["status"] == "error"
    assert "exists" in results_fail[0].get("error", "").lower()


def test_hybrid_multimodal_layer_and_hidden_size_helpers():
    from types import SimpleNamespace
    from engine.nullspace_write import _hidden_size_of, _layers_of

    fake_layers = [SimpleNamespace(mlp=SimpleNamespace(down_proj=SimpleNamespace(out_features=1024)))]
    # Standard CausalLM layout
    std_model = SimpleNamespace(
        model=SimpleNamespace(layers=fake_layers),
        config=SimpleNamespace(hidden_size=1024),
    )
    assert _layers_of(std_model) is fake_layers
    assert _hidden_size_of(std_model) == 1024

    # Multimodal/hybrid layout (e.g. Qwen3.5: model.model.language_model.layers + text_config.hidden_size)
    hybrid_model = SimpleNamespace(
        model=SimpleNamespace(language_model=SimpleNamespace(layers=fake_layers)),
        config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=1024)),
    )
    assert _layers_of(hybrid_model) is fake_layers
    assert _hidden_size_of(hybrid_model) == 1024

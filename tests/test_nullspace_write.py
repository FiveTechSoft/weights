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


def test_compact_low_rank_apply_and_selective_uncompile_roundtrip(tmp_path):
    import hashlib
    import json
    from safetensors.torch import load_file, save_file
    from engine import wsplang
    from engine.nullspace_write import (
        apply_knowledge_delta,
        build_nullspace_projector_from_samples,
        uncompile_knowledge,
        write_nullspace_factors,
    )

    torch.manual_seed(123)
    d_out, d_in = 16, 48
    base_dir = tmp_path / "base_model"
    base_dir.mkdir()
    (base_dir / "config.json").write_text('{"hidden_size": 16}', encoding="utf-8")
    W0_l0 = torch.randn(d_out, d_in, dtype=torch.float32)
    W0_l1 = torch.randn(d_out, d_in, dtype=torch.float32)
    save_file(
        {
            "model.layers.0.mlp.down_proj.weight": W0_l0,
            "model.layers.1.mlp.down_proj.weight": W0_l1,
        },
        str(base_dir / "model.safetensors"),
    )

    # Build 2 sequential low-rank batches (rank 3 each)
    proj = build_nullspace_projector_from_samples(torch.randn(8, d_in), variance_keep=0.95, max_preserve_frac=0.5)
    delta_tensors = {}
    for b_idx in (0, 1):
        for l, W0 in ((0, W0_l0), (1, W0_l1)):
            K = torch.randn(d_in, 3)
            R = torch.randn(d_out, 3)
            dW, Rf, Xf = write_nullspace_factors(W0, K, R, projector=proj, lam=1e-2)
            assert (Rf @ Xf - dW).abs().max().item() < 1e-5
            delta_tensors[f"b{b_idx}.l{l}.R"] = Rf
            delta_tensors[f"b{b_idx}.l{l}.X"] = Xf

    delta_dir = tmp_path / "deltas"
    delta_dir.mkdir()
    sf_p = delta_dir / "knowledge_deltas.safetensors"
    save_file(delta_tensors, str(sf_p))
    sha = hashlib.sha256(sf_p.read_bytes()).hexdigest()
    (delta_dir / "knowledge_deltas.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "base_model": str(base_dir),
                "tensor_prefix": "model.layers",
                "layers": [0, 1],
                "deltas_file": sf_p.name,
                "deltas_sha256": sha,
                "batches": [
                    {"batch_id": "b0", "fact_ids": ["f0", "f1"], "rank": 3},
                    {"batch_id": "b1", "fact_ids": ["f2", "f3"], "rank": 3},
                ],
            }
        ),
        encoding="utf-8",
    )

    # 1. Apply both batches via WSPLang step apply_knowledge_delta
    both_dir = tmp_path / "both"
    code = (
        "experiment roundtrip:\n"
        "steps:\n"
        f'    step apply_knowledge_delta model="{base_dir.as_posix()}" delta="{delta_dir.as_posix()}" out="{both_dir.as_posix()}"\n'
    )
    prog = wsplang.parse_args_lines(code)
    steps, errs = wsplang.validate(prog)
    assert errs == [], errs
    res_apply = wsplang.execute_plan_v4(wsplang.plan_run(prog, steps), prog, dry_run=False)
    assert res_apply[0]["execution_state"] == "executed"
    assert res_apply[0]["result"]["selected_batches"] == ["b0", "b1"]

    # 2. Selectively uncompile ONLY b0 via WSPLang step uncompile_knowledge -> must match applying only b1
    only_b1_via_uncompile = tmp_path / "only_b1_uncompiled"
    code_un = (
        "experiment uncompile_b0:\n"
        "steps:\n"
        f'    step uncompile_knowledge model="{both_dir.as_posix()}" delta="{delta_dir.as_posix()}" out="{only_b1_via_uncompile.as_posix()}" batches="b0"\n'
    )
    prog_un = wsplang.parse_args_lines(code_un)
    steps_un, errs_un = wsplang.validate(prog_un)
    assert errs_un == [], errs_un
    res_un = wsplang.execute_plan_v4(wsplang.plan_run(prog_un, steps_un), prog_un, dry_run=False)
    assert res_un[0]["execution_state"] == "executed"
    assert res_un[0]["result"]["fact_ids"] == ["f0", "f1"]

    direct_b1 = tmp_path / "direct_b1"
    apply_knowledge_delta(base_dir, delta_dir, direct_b1, batch_ids=["b1"])
    t_un = load_file(str(only_b1_via_uncompile / "model.safetensors"))
    t_b1 = load_file(str(direct_b1 / "model.safetensors"))
    for k in t_un:
        assert (t_un[k] - t_b1[k]).abs().max().item() < 1e-5, f"mismatch on {k}"

    # 3. Uncompile b1 too -> restores exact base weights
    restored = tmp_path / "restored_base"
    uncompile_knowledge(only_b1_via_uncompile, delta_dir, restored, batch_ids=["b1"])
    t_rest = load_file(str(restored / "model.safetensors"))
    assert (t_rest["model.layers.0.mlp.down_proj.weight"] - W0_l0).abs().max().item() < 1e-5
    assert (t_rest["model.layers.1.mlp.down_proj.weight"] - W0_l1).abs().max().item() < 1e-5

    # 4. Tamper check: corrupting deltas file must fail closed without creating out_dir
    raw_bytes = bytearray(sf_p.read_bytes())
    raw_bytes[-1] ^= 0xFF
    sf_p.write_bytes(bytes(raw_bytes))
    tamper_out = tmp_path / "tamper_out"
    import pytest
    with pytest.raises(ValueError, match="deltas_sha256 mismatch"):
        uncompile_knowledge(both_dir, delta_dir, tamper_out)
    assert not tamper_out.exists()


def test_signed_delta_preflight_rejects_bad_candidates(tmp_path):
    import hashlib
    import json
    import pytest
    from safetensors.torch import save_file
    from engine.nullspace_write import apply_knowledge_delta, uncompile_knowledge

    base = tmp_path / "base"
    base.mkdir()
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    name = "model.layers.0.mlp.down_proj.weight"
    model_file = base / "model.safetensors"
    save_file({name: torch.zeros(2, 3)}, str(model_file))
    original = model_file.read_bytes()
    delta_file = bundle / "knowledge_deltas.safetensors"
    manifest_file = bundle / "knowledge_deltas.json"
    good = {"b0.l0.R": torch.ones(2, 1), "b0.l0.X": torch.ones(1, 3)}
    manifest = {
        "version": "1.0", "layers": [0], "tensor_prefix": "model.layers",
        "deltas_file": delta_file.name,
        "batches": [{"batch_id": "b0", "rank": 1, "fact_ids": ["f0"]}],
    }

    def write_bundle(tensors=None, **changes):
        save_file(good if tensors is None else tensors, str(delta_file))
        doc = dict(manifest, deltas_sha256=hashlib.sha256(delta_file.read_bytes()).hexdigest())
        doc.update(changes)
        manifest_file.write_text(json.dumps(doc), encoding="utf-8")

    out = tmp_path / "candidate"
    for op in (apply_knowledge_delta, uncompile_knowledge):
        write_bundle()
        for ids, match in ((["b0", "b0"], "duplicate selected"), ([], "no batches selected")):
            with pytest.raises(ValueError, match=match):
                op(base, bundle, out, batch_ids=ids)
            assert not out.exists()
        with pytest.raises(ValueError, match="outside inputs"):
            op(base, bundle, base / "candidate")
        assert not (base / "candidate").exists()
        for changes, match in (
            ({"batches": manifest["batches"] * 2}, "duplicate manifest"),
            ({"layers": [0, 0]}, "duplicate layers"),
            ({"deltas_file": "../outside.safetensors"}, "invalid deltas_file"),
            ({"tensor_prefix": "other.layers"}, "unsupported tensor prefix"),
        ):
            write_bundle(**changes)
            with pytest.raises(ValueError, match=match):
                op(base, bundle, out)
            assert not out.exists()
        write_bundle({**good, "b0.l0.R": torch.full((2, 1), float("nan"))})
        with pytest.raises(ValueError, match="invalid low-rank factors"):
            op(base, bundle, out)
        assert not out.exists()
        write_bundle({**good, "b0.l0.R": torch.ones(3, 1)})
        with pytest.raises(ValueError, match="shape mismatch"):
            op(base, bundle, out)
        assert not out.exists()
        assert not list(tmp_path.glob(".knowledge-delta-*"))
        assert model_file.read_bytes() == original

"""Tests for the rig experiment harnesses (rig/*.py).

These harnesses historically had no tests and wrote reports whose schema was only checked by
eye; the 2026-12-06 migration report shipped a holdout section that duplicated the target
results (the report looked clean while the aggregate said 5/8). This file pins:

1. The pure math the harnesses rely on: leace_erasure (converges, exact on its direction) and
   orthogonal_procrustes (semi-orthogonal T).
2. The report validator: accepts well-formed reports, rejects the historical bug class and
   metrics/row inconsistencies. It is run against the REAL reports in rig_runs/, including the
   buggy 2026-11-04 Windows backup (which it must flag) and the fixed ones (which it must pass).
3. The hard budgets and the write guard (check_budget / check_erasure_budget / ensure_fresh_dir).
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
RIG = ROOT / "rig"
RIG_RUNS = ROOT / "rig_runs"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def migrate():
    return _load("rig_migrate", RIG / "migrate_mimo_to_tinyllama.py")


@pytest.fixture(scope="module")
def loopvec():
    return _load("rig_loopvec", RIG / "apply_loopvec_tinyllama.py")


@pytest.fixture(scope="module")
def transfer():
    return _load("rig_transfer", RIG / "cross_model_transfer.py")


# --- pure math -----------------------------------------------------------------------------

def test_leace_erasure_converges_and_is_exact_on_its_direction(loopvec):
    torch.manual_seed(0)
    # contract of leace_erasure: u lives in the row space of W (u.shape[0] == W.shape[0])
    W = torch.randn(64, 32)
    u = torch.randn(64)
    u = u / torch.norm(u)
    W_rep, m = loopvec.leace_erasure(W, u)
    assert W_rep.shape == W.shape
    assert not torch.isnan(W_rep).any() and not torch.isinf(W_rep).any()
    before = float(torch.norm(u @ W))
    after = float(torch.norm(u @ W_rep))
    # the rank-1 subtraction zeroes the projection by construction: u . alpha == 1
    assert after < 1e-4 * before
    assert {"energy_before", "energy_after", "erasure_pct", "frobenius_distortion", "max_abs_delta"} <= set(m)
    assert m["erasure_pct"] > 99.0


def test_leace_budget_rejects_oversized_erasure(loopvec):
    metrics_ok = {"frobenius_distortion": 1.3, "energy_before": 1.0, "energy_after": 0.0,
                  "erasure_pct": 100.0, "max_abs_delta": 0.005}
    assert loopvec.check_erasure_budget(metrics_ok, w_norm=58.0, max_pct=5.0) == 5.0
    with pytest.raises(RuntimeError, match="budget violated"):
        loopvec.check_erasure_budget(metrics_ok, w_norm=10.0, max_pct=5.0)


def test_orthogonal_procrustes_is_semi_orthogonal(transfer):
    torch.manual_seed(1)
    K, d_s, d_t = 50, 64, 32
    E_s = torch.randn(K, d_s)
    E_t = torch.randn(K, d_t)
    for E in (E_s, E_t):
        E -= E.mean(dim=0, keepdim=True)
        E /= torch.norm(E, dim=1, keepdim=True)
    T = transfer.orthogonal_procrustes(E_s, E_t)
    assert T.shape == (d_t, d_s)
    ortho_err = float(torch.norm(T @ T.t() - torch.eye(d_t)))
    assert ortho_err < 1e-5


# --- report validator ----------------------------------------------------------------------

def _rows(items, ok=True):
    return [{"prompt": it["prompt"], "expected": it["expected_str"], "output": "x", "ok": ok} for it in items]


def _valid_report(migrate):
    holdout_hits = sum(1 for r in _rows(migrate.HOLDOUT_CONTROL) if r["ok"])
    return {
        "metrics": {"holdout_preservation": f"{holdout_hits}/{len(migrate.HOLDOUT_CONTROL)} "
                                            f"({holdout_hits / len(migrate.HOLDOUT_CONTROL) * 100:.1f}%)"},
        "target_results": {"baseline": _rows(migrate.TARGET_KNOWLEDGE),
                           "post_migration": _rows(migrate.TARGET_KNOWLEDGE)},
        "holdout_results": {"baseline": _rows(migrate.HOLDOUT_CONTROL),
                            "post_migration": _rows(migrate.HOLDOUT_CONTROL)},
    }


def test_validate_report_accepts_well_formed(migrate):
    assert migrate.validate_report(_valid_report(migrate)) == []


def test_validate_report_rejects_the_historical_bug(migrate):
    report = _valid_report(migrate)
    # the 2026-12-06 bug: holdout_results.post_migration duplicated the target results
    report["holdout_results"]["post_migration"] = report["target_results"]["post_migration"]
    errors = migrate.validate_report(report)
    assert errors
    assert any("holdout_results.post_migration" in e for e in errors)


def test_validate_report_rejects_metrics_row_inconsistency(migrate):
    report = _valid_report(migrate)
    report["metrics"]["holdout_preservation"] = "99/99 (99.0%)"
    errors = migrate.validate_report(report)
    assert any("holdout_preservation" in e for e in errors)


def test_validate_report_flags_the_real_buggy_backup(migrate):
    backup = RIG_RUNS / "mimo_to_tinyllama_full_migration_report_2026-11-04_windows.json"
    if not backup.exists():
        pytest.skip("historical backup not present")
    report = json.loads(backup.read_text())
    assert migrate.validate_report(report), "the validator must flag the historical buggy report"


def test_validate_report_passes_the_fixed_reports(migrate):
    for name in ("mimo_to_tinyllama_full_migration_report.json",
                 "mimo_to_tinyllama_full_migration_report_scale3.0_2026-12-06.json"):
        p = RIG_RUNS / name
        if not p.exists():
            pytest.skip(f"{name} not present")
        errors = migrate.validate_report(json.loads(p.read_text()))
        assert errors == [], f"{name}: {errors}"


# --- budgets and write guard ----------------------------------------------------------------

def test_check_budget(migrate):
    assert migrate.check_budget({"9": {"perturbation_pct": 2.4}}, max_pct=5.0) == 5.0
    with pytest.raises(RuntimeError, match="budget violated"):
        migrate.check_budget({"9": {"perturbation_pct": 7.0}}, max_pct=5.0)


def test_ensure_fresh_dir(tmp_path, migrate):
    target = tmp_path / "ckpt"
    migrate.ensure_fresh_dir(target)
    assert target.is_dir()
    with pytest.raises(RuntimeError, match="never overwritten"):
        migrate.ensure_fresh_dir(target)


# --- structural checks on the other harness outputs ----------------------------------------

def test_existing_harness_reports_have_their_schema():
    sweep = json.loads((RIG_RUNS / "tinyllama_memit_sweep.json").read_text())
    assert {"model", "timestamp", "baseline", "variants"} <= set(sweep)
    assert sweep["variants"]
    for v in sweep["variants"]:
        assert {"scale", "lam", "target_hits", "holdout_hits", "target_results", "holdout_results"} <= set(v)

    chem = json.loads((RIG_RUNS / "tinyllama_chem_same_layer.json").read_text())
    assert {"model", "scale", "baseline", "configs"} <= set(chem)
    assert chem["configs"]

    later = json.loads((RIG_RUNS / "tinyllama_chem_later_layer.json").read_text())
    assert {"model", "scale", "layers", "baseline", "configs"} <= set(later)
    assert later["configs"]
    for cfg in later["configs"].values():
        assert {"target_hits", "holdout_hits", "target_results", "holdout_results"} <= set(cfg)

    xfer = json.loads((RIG_RUNS / "cross_model_transfer_report.json").read_text())
    assert {"mean_anchor_cosine_alignment", "semi_orthogonality_error", "translated_vector",
            "rosetta_matrix", "verdict", "leace_downstream_eval"} <= set(xfer)

    prov = json.loads((RIG_RUNS / "tinyllama_gguf_provenance.json").read_text())
    assert {"tool", "sources", "artifacts", "gguf_verification"} <= set(prov)
    assert all({"bytes", "sha256"} <= set(a) for a in prov["artifacts"].values())
    assert "chain" in prov["gguf_verification"]

    q35 = json.loads((RIG_RUNS / "qwen35_compat.json").read_text())
    assert {"model", "model_type", "architecture", "mechanics", "runtime", "op_compatibility",
            "verdict", "behaviour_claim"} <= set(q35)
    assert q35["model_type"] == "qwen3_5"
    arch = q35["architecture"]
    assert {"n_tensors", "n_text_layers", "linear_attn_layers", "full_attn_layers",
            "down_proj_layers"} <= set(arch)
    assert arch["n_text_layers"] == 24
    assert len(arch["linear_attn_layers"]) + len(arch["full_attn_layers"]) == arch["n_text_layers"]
    assert q35["mechanics"]
    for m in q35["mechanics"].values():
        assert {"tensor", "shape", "leak_before", "leak_after", "certificate"} <= set(m)
        assert m["leak_after"] < 1e-4 * max(m["leak_before"], 1e-9)
    rt = q35["runtime"]
    assert isinstance(rt, dict)
    if rt.get("loaded"):
        assert {"model_class", "prompt", "generation"} <= set(rt)
        assert rt["generation"]
    else:
        assert rt.get("error")
    assert "leace_erase" in q35["op_compatibility"]["tensor_name_agnostic"]

    ce = json.loads((RIG_RUNS / "qwen35_concept_erasure.json").read_text())
    assert {"model", "model_class", "concept", "method", "best_transformer_layer",
            "layer_diagnostics", "erasure_certificate", "baseline_generation",
            "erased_generation", "behavioral_effect", "behaviour_claim"} <= set(ce)
    assert ce["model_class"] == "Qwen3_5ForConditionalGeneration"
    assert len(ce["layer_diagnostics"]) == 24
    cert = ce["erasure_certificate"]
    assert {"leak_before", "leak_after", "certificate"} <= set(cert)
    assert cert["leak_after"] < 1e-4 * cert["leak_before"]
    be = ce["behavioral_effect"]
    assert {"baseline_hits", "erased_hits", "delta_hits", "n_prompts"} <= set(be)
    assert be["delta_hits"] == be["erased_hits"] - be["baseline_hits"]

    mg = json.loads((RIG_RUNS / "qwen35_midgen_erasure.json").read_text())
    assert {"model", "model_class", "concept", "method", "best_transformer_layer",
            "layer_diagnostics", "erasure_certificate", "baseline_generation",
            "erased_generation", "behavioral_effect", "behaviour_claim"} <= set(mg)
    assert mg["model_class"] == "Qwen3_5ForConditionalGeneration"
    assert len(mg["layer_diagnostics"]) == 24
    mgc = mg["erasure_certificate"]
    assert {"leak_before", "leak_after", "certificate"} <= set(mgc)
    assert mgc["leak_after"] < 1e-4 * mgc["leak_before"]
    mgb = mg["behavioral_effect"]
    assert {"baseline_hits", "erased_hits", "delta_hits", "n_prompts",
            "baseline_first_element", "erased_first_element"} <= set(mgb)
    assert mgb["delta_hits"] == mgb["erased_hits"] - mgb["baseline_hits"]
    assert len(mgb["baseline_first_element"]) == mgb["n_prompts"]
    assert len(mgb["erased_first_element"]) == mgb["n_prompts"]
    assert 0 <= mgb["baseline_hits"] <= mgb["n_prompts"]
    assert 0 <= mgb["erased_hits"] <= mgb["n_prompts"]
    assert 0 <= mg["n_present_prompts"] <= len(mg["present_prompts"])
    assert 0 <= mg["n_absent_prompts"] <= len(mg["absent_prompts"])

    mp = json.loads((RIG_RUNS / "qwen35_multiling_probe.json").read_text())
    assert {"model", "model_class", "task", "languages", "n_facts", "facts", "prompt_templates",
            "results", "summary", "per_probe", "behaviour_claim"} <= set(mp)
    assert mp["model_class"] == "Qwen3_5ForConditionalGeneration"
    assert set(mp["languages"]) == {"en", "es", "fr", "de", "zh"}
    assert mp["n_facts"] == len(mp["facts"])
    assert len(mp["per_probe"]) == mp["n_facts"] * len(mp["languages"])
    for lang in mp["languages"]:
        res = mp["results"][lang]
        assert {"hits", "mentioned", "total"} <= set(res)
        assert res["total"] == mp["n_facts"]
        rows = [p for p in mp["per_probe"] if p["lang"] == lang]
        assert len(rows) == res["total"]
        assert sum(1 for r in rows if r["ok"]) == res["hits"]
        assert sum(1 for r in rows if r["mentioned"]) == res["mentioned"]
        assert mp["summary"][lang] == f"{res['hits']}/{res['total']}"
    for p in mp["per_probe"]:
        assert {"lang", "atomic_number", "prompt", "expected", "acceptable", "generation",
                "first_element", "ok", "mentioned"} <= set(p)
        assert p["expected"] in p["acceptable"]
        assert p["ok"] == (p["first_element"] in p["acceptable"])

    fc = json.loads((RIG_RUNS / "qwen35_format_control.json").read_text())
    assert {"model", "model_class", "task", "facts", "probes", "summary", "behaviour_claim"} <= set(fc)
    assert fc["model_class"] == "Qwen3_5ForConditionalGeneration"
    assert fc["summary"]["n_zero_shot"] + fc["summary"]["n_few_shot"] == len(fc["probes"])
    classes = ("clean_correct", "clean_wrong", "mcq", "degenerate")
    for kind in ("zero_shot", "few_shot"):
        s = fc["summary"][kind]
        assert set(classes) <= set(s)
        rows = [p for p in fc["probes"] if p["kind"] == kind]
        assert len(rows) == sum(s[c] for c in classes)
        for c in classes:
            assert sum(1 for p in rows if p["classification"] == c) == s[c]
    for p in fc["probes"]:
        assert {"kind", "format", "target_z", "expected", "prompt", "generation",
                "answer_span", "classification", "seconds"} <= set(p)
        assert p["classification"] in classes
        assert p["generation"].startswith(p["prompt"])
        assert p["answer_span"] in p["generation"]

    mk = json.loads((RIG_RUNS / "tinyllama_multikey_memit.json").read_text())
    assert {"model", "scale", "lam", "baseline", "key_geometry", "paraphrases",
            "configs", "behaviour_claim"} <= set(mk)
    assert mk["baseline"]["target_hits"] == sum(1 for t in mk["baseline"]["target_results"] if t["ok"])
    assert mk["baseline"]["holdout_hits"] == sum(1 for h in mk["baseline"]["holdout_results"] if h["ok"])
    for layer in ("9", "10", "11"):
        assert mk["key_geometry"][layer]["cosine_79_47"] > 0.95
    assert set(mk["configs"]) == {"baseline", "paraphrase", "clean", "paraphrase_clean", "keep_clean"}
    for name, c in mk["configs"].items():
        assert {"config", "scale", "lam", "layers", "target_hits", "holdout_hits",
                "chem_outputs", "target_results", "holdout_results"} <= set(c)
        assert c["target_hits"] == sum(1 for t in c["target_results"] if t["ok"])
        assert c["holdout_hits"] == sum(1 for h in c["holdout_results"] if h["ok"])
        assert "gold" in c["chem_outputs"]["The chemical element with atomic number 47 is"].lower()
        assert "gold" in c["chem_outputs"]["The chemical element with atomic number 79 is"].lower()
    assert mk["configs"]["keep_clean"]["holdout_hits"] == 7
    assert mk["configs"]["baseline"]["holdout_hits"] == 8
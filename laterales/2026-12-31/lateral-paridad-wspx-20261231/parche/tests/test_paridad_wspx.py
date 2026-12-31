"""Paridad wspx: VCS de pesos, CLI agente, entry points, demo sellada."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine import agent_tools, cli  # noqa: E402
from engine.weight_vcs import WeightVCS, load_tensors, save_tensors  # noqa: E402


@pytest.fixture()
def tensors():
    rng = np.random.default_rng(7)
    return {"a.weight": rng.normal(size=(4, 3)).astype(np.float32),
            "b.weight": rng.normal(size=(3,)).astype(np.float32)}


def test_vcs_dedup_checkout_byte_exact(tmp_path, tensors):
    vcs = WeightVCS(tmp_path).init()
    c0 = vcs.commit(tensors, "base")
    changed = dict(tensors)
    changed["b.weight"] = tensors["b.weight"] + 1.0
    c1 = vcs.commit(changed, "edita b")
    # a.weight intacto: un solo blob para los dos commits.
    blobs = list((tmp_path / ".wspvcs" / "objects").iterdir())
    assert len(blobs) == 3
    out = tmp_path / "restaurado.npz"
    vcs.checkout(c0, out)
    back = load_tensors(out)
    for name in tensors:
        assert np.array_equal(back[name], tensors[name])
    rows = vcs.diff(c0, c1)
    assert [r["tensor"] for r in rows] == ["b.weight"]
    assert rows[0]["delta_norm"] == pytest.approx(np.sqrt(3.0), rel=1e-5)
    assert [e["message"] for e in vcs.log()] == ["edita b", "base"]


def test_vcs_branch_merge_clean_and_conflict(tmp_path, tensors):
    vcs = WeightVCS(tmp_path).init()
    vcs.commit(tensors, "base")
    vcs.branch("vivo")
    # main edita a; vivo edita b -> merge limpio.
    ma = dict(tensors); ma["a.weight"] = tensors["a.weight"] * 2
    vcs.commit(ma, "main edita a")
    vcs.checkout("vivo", tmp_path / "vivo.npz")
    mb = dict(tensors); mb["b.weight"] = tensors["b.weight"] * 3
    vcs.commit(mb, "vivo edita b")
    vcs.checkout("main", tmp_path / "main.npz")
    sha, conflicts = vcs.merge("vivo")
    assert conflicts == [] and sha
    vcs.checkout(sha, tmp_path / "merged.npz")
    merged = load_tensors(tmp_path / "merged.npz")
    assert np.array_equal(merged["a.weight"], ma["a.weight"])
    assert np.array_equal(merged["b.weight"], mb["b.weight"])
    # Ambos editan a distinto -> conflicto declarado, sin pisar.
    vcs.branch("otra", sha)
    mc = dict(merged); mc["a.weight"] = merged["a.weight"] + 5
    vcs.commit(mc, "main re-edita a")
    vcs.checkout("otra", tmp_path / "otra.npz")
    md = dict(merged); md["a.weight"] = merged["a.weight"] - 5
    vcs.commit(md, "otra re-edita a")
    vcs.checkout("main", tmp_path / "main2.npz")
    sha2, conflicts2 = vcs.merge("otra")
    assert sha2 is None and conflicts2 == ["a.weight"]


def test_vcs_bisect_finds_first_bad(tmp_path, tensors):
    vcs = WeightVCS(tmp_path).init()
    shas = []
    for i in range(6):
        t = dict(tensors)
        t["b.weight"] = np.full(3, float(i), dtype=np.float32)
        shas.append(vcs.commit(t, f"paso {i}"))
    cmd = (f"{sys.executable} -c \"import numpy as np,sys; "
           "d=np.load(sys.argv[1]); sys.exit(0 if d['b.weight'][0] < 3 else 1)\" {path}")
    first_bad = vcs.bisect(shas[0], shas[-1], cmd, tmp_path / "bisect.npz")
    assert first_bad == shas[3]


def test_agent_cli_grep_info_diff(tmp_path, tensors):
    model = tmp_path / "modelo.safetensors"
    save_tensors(tensors, model)
    info = agent_tools.cmd_info(model)
    assert info["ok"] and info["tensors"] == 2 and info["params"] == 15
    grep = agent_tools.cmd_grep(model, "*.weight")
    assert grep["matches"] == 2
    assert agent_tools.cmd_grep(model, "a.*")["matches"] == 1
    changed = dict(tensors); changed["a.weight"] = tensors["a.weight"] + 0.5
    other = tmp_path / "otro.safetensors"
    save_tensors(changed, other)
    diff = agent_tools.cmd_diff(model, other)
    assert diff["changed"] == 1 and diff["diff"][0]["tensor"] == "a.weight"


def test_entry_points_lazy(capsys):
    for fn, prog in [(cli.wsplang_main, "wsplang"), (cli.wsp_main, "wsp"),
                     (cli.mcp_main, "wsplang-mcp"), (cli.vcs_main, "wsp-vcs")]:
        assert fn(["--version"]) == 0
        assert prog in capsys.readouterr().out
        assert fn(["--help"]) == 0
        capsys.readouterr()


def test_pyproject_scripts_and_extras():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for script in ("wsplang =", "wsp =", "wsplang-mcp =", "wsp-vcs ="):
        assert script in text
    assert "[project.optional-dependencies]" in text
    assert "numpy" in text and "safetensors" in text


def test_demo_sealed_beats_controls():
    sys.path.insert(0, str(ROOT / "scripts"))
    import demo_paridad
    data = demo_paridad.run_demo()
    m = data["metrics"]
    assert m["editado_vivo"]["r2"] > 0.9
    for control in ("base_estatica", "placebo_misma_norma", "revuelto",
                    "constante_misma_norma"):
        assert m["editado_vivo"]["mae"] < m[control]["mae"]
    assert data["vcs"]["merge_conflicts"] == ["corredor.w"]


def test_ui_self_contained():
    html = (ROOT / "docs" / "paridad" / "index.html").read_text(encoding="utf-8")
    assert "http://" not in html and "https://" not in html
    assert "Tecnología para mejorar la vida de todos" in html
    for panel in ("cv-base", "cv-edited", "cv-placebo"):
        assert panel in html
    data = json.loads((ROOT / "docs" / "paridad" / "demo-data.json")
                      .read_text(encoding="utf-8"))
    assert data["metrics"]["editado_vivo"]["r2"] > 0.9

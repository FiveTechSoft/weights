"""Tests of the native linker's allocation and fail-closed input checks."""
from types import SimpleNamespace

import pytest
import torch

from engine.native_skill import select_units
from engine import native_linker


def test_allocation_respects_reserved_units_and_ties():
    impact = torch.tensor([0., 0., .1, .2, .3])
    assert select_units(impact, 2).tolist() == [0, 1]
    assert select_units(impact, 2, [0, 1]).tolist() == [2, 3]
    assert select_units(impact, 1, [0, 1, 2, 3]).tolist() == [4]


@pytest.mark.parametrize("reserved", [[0, 0], [-1], [4], [True]])
def test_invalid_reservation(reserved):
    with pytest.raises(ValueError, match="reserved"):
        select_units(torch.zeros(4), 1, reserved)


def test_capacity_exhaustion():
    with pytest.raises(ValueError, match="not enough"):
        select_units(torch.zeros(4), 2, [0, 1, 2])


def test_final_data_cannot_overlap_discovery(tmp_path, monkeypatch):
    monkeypatch.setattr(native_linker, "Decoder", lambda *_:
                        SimpleNamespace(config=SimpleNamespace(vocab_size=8, block_size=8)))
    row = lambda i: dict(ids=[i], target=0)  # noqa: E731
    cfg = dict(name="a", discovery=[row(1)], heldout=[row(2)],
               preservation=[row(3)], sealed_preservation=[row(4)])
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="final prompts overlap"):
        native_linker.link(tmp_path / "base", [cfg], {"a:heldout":[row(1)]}, [row(5)], out)
    assert not out.exists()


@pytest.mark.parametrize("loss", [None, "task", "prose"])
def test_resume_never_recompiles_prefix_and_rechecks_prior(tmp_path, monkeypatch, loss):
    from engine.verified_model import write_json, read_json

    def row(i):
        return dict(ids=[i], target=0)

    def cfg(name, start):
        return dict(name=name, discovery=[row(start)], heldout=[row(start+1)],
                    preservation=[row(start+2)], sealed_preservation=[row(start+3)])

    source, archive, out = (tmp_path / name for name in ("base","archive","out"))
    source.mkdir()
    archive.mkdir()
    old_stage = archive / "stage-0"
    old_stage.mkdir()
    (old_stage / "patches").mkdir()
    old, new = cfg("a", 1), cfg("b", 5)
    write_json(old_stage / "spec.json", old)
    write_json(old_stage / "bundle.json", {})
    first = dict(passed=True, selected_units=[0], model_sha256="prefix")
    write_json(archive / "report.json", dict(
        passed=True, source_sha256="base", model_sha256="prefix", stages=[first],
        allocated_units=[0], modified_coordinates=3, final_scores={"a:heldout":{}}
    ))
    calls = []

    class FakeDecoder:
        def __init__(self, path, device):
            self.path = path
            self.config = SimpleNamespace(vocab_size=32, block_size=8)

        def forward(self, ids):
            logits = torch.zeros(len(ids), 1, 32)
            logits[:, :, 0] = 1.
            if loss and self.path.parent.name == "stage-1":
                logits[ids[:,0]==(10 if loss=="task" else 14), :, 1] = 2.
            return logits, None

    def fake_replay(src, arc, destination):
        assert src == source and arc == archive
        (destination / "model").mkdir(parents=True)

    def fake_run(current, spec, stage, budgets, **kw):
        calls.append(read_json(spec)["name"])
        assert current.parent.name == "resumed"
        assert budgets["max_modified_weights"] == 7
        assert kw["reserved_units"] == [0]
        assert kw["prior_discovery"] == old["discovery"]
        (stage / "model").mkdir()
        (stage / "patches").mkdir()
        write_json(stage / "bundle.json", {})
        return dict(passed=True, selected_units=[1], edits=[dict(cumulative_coordinates=3)])

    monkeypatch.setattr(native_linker, "Decoder", FakeDecoder)
    monkeypatch.setattr(native_linker, "replay", fake_replay)
    monkeypatch.setattr(native_linker.repair_patch, "model_id", lambda path: "base" if path==source else "final")
    monkeypatch.setattr(native_linker.native_skill, "run", fake_run)
    monkeypatch.setattr(native_linker, "_final", lambda *args: dict(passed=True))
    result = native_linker.link(source,[new],{"a:heldout":[row(11)],"b:heldout":[row(12)]},
                                [row(13)],out,max_modified_weights=10,resume_archive=archive,
                                prior_acceptance={"a:heldout":[row(10)]},
                                prior_controls={"historical":[row(14)]})
    assert calls == ["b"]
    assert result["modified_coordinates"] == 6
    assert result["resumed_model_sha256"] == "prefix"
    assert result["passed"] is (loss is None)
    assert (out / "model").exists() is (loss is None)
    assert result["historical_prose"]["historical"]["lost_prior"] == int(loss=="prose")
    assert (old_stage / "spec.json").exists()
    if loss:
        assert {p.name for p in out.iterdir()} == {"report.json"}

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

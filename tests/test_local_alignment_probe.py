import datetime as dt
import hashlib
import json
from pathlib import Path

import pytest
import torch

from scripts import local_alignment_probe as probe
from scripts import local_gpu_agent as agent


def test_fixed_cohort():
    texts = probe.cohort()
    assert len(texts) == len(set(texts)) == 224
    assert set(x for pair in probe.TRAIN for x in pair).isdisjoint(
        x for pair in probe.TEST for x in pair)


def test_alignment_recovers_known_rotation():
    gen = torch.Generator().manual_seed(7)
    a = torch.randn(224, 32, generator=gen, dtype=torch.float64)
    direction = torch.zeros(32, dtype=torch.float64)
    direction[0] = 10
    a[160::2] += direction
    a[161::2] -= direction
    q, _ = torch.linalg.qr(torch.randn(64, 32, generator=gen, dtype=torch.float64))
    b = 2.5 * (a @ q.T) + 1
    scores = probe.evaluate(a, b)
    assert scores["anchor_retrieval"] == 32
    assert scores["anchor_retrieval"] > scores["anchor_placebo"]
    assert scores["donor_probe"] == scores["native_probe"] == scores["transported_probe"] == 16


def test_degenerate_basis_rejected():
    with pytest.raises(ValueError, match="insufficient alignment rank"):
        probe.evaluate(torch.ones(224, 32), torch.ones(224, 32))


def test_approved_script_identity():
    path = Path(probe.__file__)
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest() == agent.ALIGN_SCRIPT_BLOB


def test_alignment_manifest_and_report():
    req = dict(version=1, id="alignment-001", task=agent.ALIGN_TASK,
               expires_utc="2026-12-07T00:00:00Z")
    now = dt.datetime(2026, 12, 6, tzinfo=dt.timezone.utc)
    assert agent.parse_request(json.dumps(req).encode(), now) == req
    report = dict(anchor_retrieval=32, anchor_placebo=1, donor_probe=16,
                  transported_probe=12, shuffled_probe=8, native_probe=15,
                  source_sha256="a"*64, target_sha256="b"*64)
    assert agent.validate_alignment(report) == report
    for extra in ({"transported_probe": 17}, {"target_sha256": "path"},
                  {"raw_output": "private text"}, {"native_probe": True}):
        with pytest.raises(ValueError):
            agent.validate_alignment(dict(report, **extra))

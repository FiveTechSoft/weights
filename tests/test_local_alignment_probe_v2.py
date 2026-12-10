import datetime as dt
import hashlib
import json
from pathlib import Path

import pytest
import torch

from scripts import local_alignment_probe_v2 as probe
from scripts import local_gpu_agent as agent


def test_frozen_cohort():
    texts = probe.cohort()
    assert len(texts) == len(set(texts)) == 576
    for lists in probe.CONCEPTS.values():
        words = [x.split() for x in lists]
        assert [len(x) for x in words] == [16,16,24,24]
        assert len(set(sum(words, []))) == 80
    assert len(probe.SEEDS) == 199


def test_synthetic_known_rotation_and_validated_report():
    gen = torch.Generator().manual_seed(7)
    a = torch.randn(576, 32, generator=gen, dtype=torch.float64)
    for k in range(3):
        direction = torch.zeros(32,dtype=torch.float64)
        direction[k] = 15
        train = a[192+32*k:192+32*(k+1)]
        train[0::2] += direction
        train[1::2] -= direction
        test = a[288+96*k:288+96*(k+1)].reshape(24,2,2,32)
        test[:,0] += direction
        test[:,1] -= direction
    q,_ = torch.linalg.qr(torch.randn(64,32,generator=gen,dtype=torch.float64))
    b = 2.5*(a @ q.T)+1
    result = probe.evaluate(a,b)
    assert result["anchor_retrieval"] == 64
    assert result["transported_total"] == 72
    assert sum(result["anchor_null_hist"]) == sum(result["semantic_null_hist"]) == 199
    report = dict(result,source_sha256=probe.EXPECTED_HASHES[0],
                  target_sha256=probe.EXPECTED_HASHES[1])
    assert agent.validate_alignment_v2(report) == report
    for changes in ({"transported_total":71}, {"shuffle_exceedances":200},
                    {"anchor_null_hist":[199]}, {"target_sha256":"a"*64},
                    {"paired_native_full":[0,0,0,72]},
                    {"gates":dict(result["gates"],retrieval=False)},
                    {"raw_output":"private"}):
        with pytest.raises(ValueError):
            agent.validate_alignment_v2(dict(report,**changes))


def test_degenerate_basis_rejected():
    with pytest.raises(ValueError,match="insufficient alignment rank"):
        probe.evaluate(torch.ones(576,32),torch.ones(576,32))


def test_approved_blob_and_fixed_manifest():
    raw = Path(probe.__file__).read_bytes().replace(b"\r\n",b"\n")
    assert hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()==agent.ALIGN_V2_SCRIPT_BLOB
    request = dict(version=1,id="alignment-v2-001",task=agent.ALIGN_V2_TASK,
                   expires_utc="2026-12-07T00:00:00Z")
    now = dt.datetime(2026,12,6,tzinfo=dt.timezone.utc)
    assert agent.parse_request(json.dumps(request).encode(),now)==request

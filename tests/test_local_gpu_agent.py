import datetime as dt
import json
import subprocess
from unittest.mock import patch

import pytest

from scripts import local_gpu_agent as agent

NOW = dt.datetime(2026, 12, 5, tzinfo=dt.timezone.utc)
REQUEST = dict(version=1, id="gpu-test-001", task="gpu_probe_v1",
               expires_utc="2026-12-06T00:00:00Z")
REPORT = dict(torch="2.15.0+cu130", cuda="13.0", available=True,
              devices=[dict(index=0, name="NVIDIA GeForce RTX 3060",
                            total_mib=12288, free_mib=10000, compute_ok=True)])


def test_request():
    assert agent.parse_request(json.dumps(REQUEST).encode(), NOW) == REQUEST


@pytest.mark.parametrize("changes", [
    {"task": "powershell"},
    {"version": True},
    {"id": "../escape"},
    {"id": "C:/Windows"},
    {"args": ["whoami"]},
    {"expires_utc": "2026-12-04T00:00:00Z"},
    {"expires_utc": "2027-01-01T00:00:00Z"},
])
def test_reject_request(changes):
    with pytest.raises(ValueError):
        agent.parse_request(json.dumps(dict(REQUEST, **changes)).encode(), NOW)


def test_oversize():
    with pytest.raises(ValueError, match="too large"):
        agent.parse_request(b" " * (agent.MAX_BYTES + 1), NOW)


def test_claim(tmp_path):
    assert agent.claim(tmp_path, "gpu-test-001")
    assert not agent.claim(tmp_path, "gpu-test-001")
    assert agent.claim(tmp_path, "gpu-test-002")


def test_report_validation():
    assert agent.validate_report(REPORT) == REPORT
    for changes in ({"hostname": "private-host"}, {"available": False}, {"devices": []}):
        with pytest.raises(ValueError):
            agent.validate_report(dict(REPORT, **changes))
    bad = dict(REPORT, devices=[dict(REPORT["devices"][0], name="host/path")])
    with pytest.raises(ValueError):
        agent.validate_report(bad)


def test_fixed_probe_without_secret_env(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    monkeypatch.setenv("HF_TOKEN", "test-token")
    monkeypatch.setenv("PYTHONPATH", "/untrusted")
    result = subprocess.CompletedProcess([], 0, stdout=json.dumps(REPORT).encode())
    with patch.object(agent.subprocess, "run", return_value=result) as run:
        assert agent.run_probe(tmp_path)["status"] == "complete"
    args, kwargs = run.call_args
    assert args[0] == [agent.sys.executable, "-I", "-c", agent.PROBE]
    assert kwargs["shell"] is False
    assert kwargs["timeout"] == 120
    assert kwargs["cwd"] == tmp_path
    assert not {"GITHUB_TOKEN", "HF_TOKEN", "PYTHONPATH"} & set(kwargs["env"])


def test_probe_failure(tmp_path):
    with patch.object(agent.subprocess, "run", side_effect=subprocess.TimeoutExpired("probe", 120)):
        assert agent.run_probe(tmp_path) == {"status": "probe_failed"}


def test_publish_fixed_target(tmp_path):
    path = tmp_path / "report.json"
    with patch.object(agent.shutil, "which", return_value=str(tmp_path / "gh")), patch.object(
            agent.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as run:
        assert agent.publish(path)
    args, kwargs = run.call_args
    assert args[0][1:] == ["issue", "comment", "134", "--repo", agent.REPO,
                            "--body-file", str(path.resolve())]
    assert kwargs["shell"] is False

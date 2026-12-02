"""Exercise native archive verification and exact sequential replay offline."""
import hashlib
import stat
import zipfile

import pytest
import torch
from safetensors.torch import save_file

from engine import repair_patch
from engine.native_link_replay import replay, verified_archive
from engine.verified_model import write_json


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_verified_zip(tmp_path):
    path = tmp_path / "accepted.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("report.json", "{}")
        z.writestr("stage-0/patches/tensor-000.npz", b"bytes")
    with verified_archive(path, sha(path)) as root:
        assert (root / "report.json").read_text() == "{}"
        assert (root / "stage-0/patches/tensor-000.npz").read_bytes() == b"bytes"
    assert not root.exists()
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        with verified_archive(path, "0"*64):
            pass
    with pytest.raises(ValueError, match="exceeds limit"):
        with verified_archive(path, sha(path), max_bytes=1):
            pass


@pytest.mark.parametrize("name", ["../report.json", "/report.json",
                                  "stage-0/../report.json", "other.json",
                                  "stage-0\\patches\\tensor-000.npz"])
def test_unsafe_zip_member(tmp_path, name):
    path = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("report.json", "{}")
        z.writestr(name, "bad")
    with pytest.raises(ValueError, match="unsafe or unexpected"):
        with verified_archive(path, sha(path)):
            pass


def test_zip_symlink(tmp_path):
    path = tmp_path / "symlink.zip"
    entry = zipfile.ZipInfo("report.json")
    entry.create_system = 3
    entry.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(entry, "elsewhere")
    with pytest.raises(ValueError, match="unsafe or unexpected"):
        with verified_archive(path, sha(path)):
            pass


def test_replay_chain_and_reject_tampering(tmp_path):
    source = tmp_path / "base.safetensors"
    name = "model.layers.0.mlp.down_proj.weight"
    w = torch.zeros(2, 4)
    save_file({name:w}, source)
    source_hash = repair_patch.model_id(source)
    archive = tmp_path / "archive"
    archive.mkdir()
    stages = []
    current = source
    for i in range(2):
        stage = archive / f"stage-{i}"
        stage.mkdir()
        w[:, i] = i+1
        files = repair_patch.export(current, {name:w.clone()}, stage / "patches", f"stage-{i}")
        new = tmp_path / f"expected-{i}"
        repair_patch.clone_model(current, new)
        session = repair_patch.PatchSession(current, new, {"max_modified_weights": 2})
        for f in files:
            session.apply(stage / f)
        start = repair_patch.model_id(current)
        end = repair_patch.model_id(new)
        write_json(stage / "bundle.json", {"schema":2, "source_sha256":start,
                   "groups":[{"patches":files}]})
        stages.append(dict(passed=True,source_sha256=start,model_sha256=end,selected_units=[i]))
        current = new
    report = dict(passed=True,method="disjoint_native_units",source_sha256=source_hash,
                  model_sha256=stages[-1]["model_sha256"],stages=stages,
                  modified_coordinates=4,max_modified_weights=4,allocated_units=[0,1])
    write_json(archive / "report.json",report)
    out = tmp_path / "replayed"
    result = replay(source,archive,out)
    assert result["exact_replay"] and result["modified_coordinates"] == 4
    assert repair_patch.model_id(out / "model") == report["model_sha256"]
    assert repair_patch.model_id(source) == source_hash
    report["model_sha256"] = "0"*64
    write_json(archive / "report.json",report)
    bad = tmp_path / "rejected"
    with pytest.raises(ValueError, match="final reconstruction mismatch"):
        replay(source,archive,bad)
    assert not bad.exists()

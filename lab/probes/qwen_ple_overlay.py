"""Validated persistent Qwen4 PLE overlay for an existing BF16 checkpoint.

No source checkpoint writes. Copies only affected shards; untouched files are
linked into a new directory (read-only by contract, not OS-enforced). The
resulting directory is a standard safetensors checkpoint, not a GGUF patch.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile

import torch

from engine import weight_diff as wd
from lab.probes.qwen_arch_audit import Budget, MIB, read_json
from lab.probes.qwen_ple_compile import digest, norm
from lab.probes.qwen_ple_addresses import REPO, REV, PREFIX

PATTERN = re.compile(re.escape(PREFIX) + r"ngram_embedding\.shard_(\d+)\.weight")
ROWS = 1250028
DIM = 128

def replacement(row):
    x = torch.tensor(row["replacement_bf16_as_float"], dtype=torch.float32)
    if x.shape != (DIM,) or not torch.isfinite(x).all():
        raise ValueError("invalid replacement vector")
    bf = x.to(torch.bfloat16)
    if not torch.equal(bf.float(), x):
        raise ValueError("replacement is not exact BF16")
    return bf

def validate_patch(patch, reader, protected):
    if patch["revision"] != REV or patch["status"] != "compiled":
        raise ValueError("wrong checkpoint or uncompiled patch")
    rows = patch["patch"]
    if not 0 < len(rows) <= 16 or len(rows) != patch["edited_rows"]:
        raise ValueError("invalid row count")
    seen = set()
    old_values, new_values, records = [], [], []
    for r in rows:
        name, row, addr = r["tensor"], r["row"], r["address"]
        m = PATTERN.fullmatch(name)
        if not m or not isinstance(row, int) or not 0 <= row < ROWS:
            raise ValueError("invalid PLE row")
        shard = int(m.group(1))
        if not 0 <= shard < 128 or addr != shard * ROWS + row:
            raise ValueError("address/physical row disagreement")
        if addr in protected or addr in seen:
            raise ValueError("protected or duplicate address")
        seen.add(addr)
        if reader.shape(name) != (ROWS, DIM):
            raise ValueError("wrong shard layout")
        old = reader.get_rows(name, row, 1).flatten()
        if old.dtype != torch.bfloat16 or not torch.isfinite(old).all() or digest(old) != r["source_sha256"]:
            raise ValueError("source row verification failed")
        new = replacement(r)
        old_values.append(old.float())
        new_values.append(new.float())
        records.append((name, row, old, new))
    old, new = torch.cat(old_values), torch.cat(new_values)
    rel = norm(new-old) / max(norm(old), 1e-30)
    if not 0 < rel <= 0.05:
        raise ValueError("zero or over-budget edit")
    return records, rel

def protected_addresses(data):
    controls = ("The capital of France is", "What is the capital of Spain?",
                "Name the capital city of Germany.", "What is the capital of Telmavix?",
                "Zavrenok is a fictional country.", "The population of Zavrenok is")
    if data["revision"] != REV or data["status"] != "complete":
        raise ValueError("invalid address evidence")
    return {r for p in controls for step in data["traces"][p] for r in step["rows"]}

def raw_bytes(x):
    return bytes(x.contiguous().view(torch.uint8).flatten().tolist())

def quantization_report(records):
    # Independent rowwise round-trip approximation; not a reading of an
    # official GGUF/imatrix, and not a behavioral test.
    import numpy as np
    from gguf import GGMLQuantizationType as QT
    from gguf.quants import quantize, dequantize
    old = torch.stack([a.float() for _, _, a, _ in records]).numpy()
    new = torch.stack([b.float() for _, _, _, b in records]).numpy()
    delta = new-old
    total = float(np.linalg.norm(delta))
    reports = {}
    for kind in (QT.Q5_0, QT.Q8_0):
        a, b = quantize(old, kind), quantize(new, kind)
        d = dequantize(b, kind) - dequantize(a, kind)
        dn = float(np.linalg.norm(d))
        reports[kind.name] = {
            "delta_norm_ratio": dn/total,
            "delta_cosine": float(np.vdot(d, delta))/(dn*total) if dn else None,
            "relative_delta_error": float(np.linalg.norm(d-delta))/total,
            "unchanged_rows": int(np.all(a==b, axis=1).sum()),
            "scope": "reference row quantization; not official GGUF bytes"
        }
    return reports

def verify_remote(patch, protected, out):
    budget = Budget(16 * MIB)
    index = read_json(f"https://huggingface.co/{REPO}/resolve/{REV}/model.safetensors.index.json")["weight_map"]
    files = sorted({index[r["tensor"]] for r in patch["patch"]})
    reader = wd.RangeSafetensors(files, wd.hf_fetch(REPO, REV, retries=2, meter=budget))
    records, rel = validate_patch(patch, reader, protected)
    # Durable sparse overlay, with original and replacement bytes for rollback.
    from safetensors.torch import save_file, load_file
    payload = {}
    manifest = []
    for i, (name, row, old, new) in enumerate(records):
        payload[f"old_{i}"] = old.clone()
        payload[f"new_{i}"] = new.clone()
        manifest.append({"tensor": name, "row": row, "old_sha256": digest(old),
                         "new_sha256": digest(new)})
    save_file(payload, str(out), metadata={"revision": REV, "rows": json.dumps(manifest)})
    loaded = load_file(str(out))
    assert all(torch.equal(v, loaded[k]) for k, v in payload.items())
    print(json.dumps({"status": "verified_sparse_overlay", "rows": len(records),
                      "changed_components": sum(int((a != b).sum()) for _, _, a, b in records),
                      "relative_delta": rel, "protected_addresses": len(protected),
                      "bytes": out.stat().st_size, "range_bytes_charged": budget.used}), flush=True)
    q = quantization_report(records)
    out.with_suffix(".quantization.json").write_text(json.dumps(q, indent=2, allow_nan=False)+"\n")
    print("quantization_report "+json.dumps(q, allow_nan=False), flush=True)

def write_row(path, name, row, old, new):
    # Recheck source bytes on the destination copy immediately before writing.
    with path.open("r+b") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if not 0 < n <= 256*MIB:
            raise ValueError("invalid safetensors header")
        header = json.loads(f.read(n))[name]
        shape = header["shape"]
        a, b = header["data_offsets"]
        if header["dtype"] != "BF16" or len(shape) != 2 or shape[1] != old.numel() or not 0 <= row < shape[0] or b-a != math.prod(shape)*2:
            raise ValueError("invalid stored row layout")
        offset = 8+n+a+row*shape[1]*2
        f.seek(offset)
        if f.read(old.numel()*2) != raw_bytes(old):
            raise ValueError("destination source row mismatch")
        f.seek(offset)
        f.write(raw_bytes(new))
        f.flush()
        os.fsync(f.fileno())
        f.seek(offset)
        if f.read(new.numel()*2) != raw_bytes(new):
            raise IOError("write readback mismatch")

def materialize(source, dest, patch, protected):
    source, dest = source.resolve(), dest.absolute()
    if dest.exists() or dest.is_symlink() or source == dest or source in dest.parents:
        raise ValueError("destination must be new and outside source")
    index = json.loads((source/"model.safetensors.index.json").read_text())["weight_map"]
    affected = {index[r["tensor"]] for r in patch["patch"]}
    if any(Path(f).name != f for f in affected):
        raise ValueError("unsupported nested checkpoint shard")
    reader = wd.RangeSafetensors([str(source/f) for f in sorted(affected)], wd._read_range)
    records, rel = validate_patch(patch, reader, protected)
    # Copy all affected shards privately; symlink untouched entries, including
    # tokenizer directories. Do not edit linked files. Destination absent until
    # successful readback of every changed row.
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".qwen-ple-", dir=dest.parent))
    try:
        for f in source.iterdir():
            if f.name in affected:
                shutil.copyfile(f, stage/f.name)
            else:
                (stage/f.name).symlink_to(f.resolve(), target_is_directory=f.is_dir())
        for name, row, old, new in records:
            write_row(stage/index[name], name, row, old, new)
        (stage/"wsp_ple_manifest.json").write_text(json.dumps({
            "revision": REV, "source": str(source), "relative_delta": rel,
            "patch": patch, "warning": "untouched files are links; do not modify in place"
        }, indent=2))
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        stage.rename(dest)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print(json.dumps({"status": "materialized", "destination": str(dest),
                      "copied_shards": len(affected), "relative_delta": rel}))

def self_test():
    from safetensors.torch import save_file, load_file
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)/"test.safetensors"
        x = torch.arange(24).reshape(6,4).to(torch.bfloat16)
        save_file({"table": x, "untouched": x.clone()}, str(path))
        old, new = x[2].clone(), x[2].clone()+1
        write_row(path, "table", 2, old, new)
        got = load_file(str(path))
        expected = x.clone()
        expected[2] = new
        assert torch.equal(got["table"], expected)
        assert torch.equal(got["untouched"], x)
        try:
            write_row(path, "table", 2, old, new)
        except ValueError:
            pass
        else:
            raise AssertionError("source guard failed open")
        write_row(path, "table", 2, new, old)
        assert torch.equal(load_file(str(path))["table"], x)
    print("persistent safetensors row write, untouched tensor, source guard and rollback passed")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--patch", type=Path)
    p.add_argument("--addresses", type=Path)
    p.add_argument("--out", type=Path, default=Path("qwen_ple_overlay.safetensors"))
    p.add_argument("--source", type=Path)
    p.add_argument("--destination", type=Path)
    args = p.parse_args()
    self_test()
    if args.self_test:
        return
    if not args.patch or not args.addresses:
        p.error("--patch and --addresses required")
    patch = json.loads(args.patch.read_text())
    protected = protected_addresses(json.loads(args.addresses.read_text()))
    if args.source or args.destination:
        if not args.source or not args.destination:
            p.error("--source and --destination required together")
        materialize(args.source, args.destination, patch, protected)
    else:
        verify_remote(patch, protected, args.out)

if __name__ == "__main__":
    main()

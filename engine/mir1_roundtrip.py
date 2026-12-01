"""Restricted, hash-pinned WPP sparse-set round trip via native PatchSession.

This is not a general MIR validator or an untrusted registry import. The
caller must supply independently trusted hashes and expected target identity.
No code, URL, dependency, or file path is executed from the WPP document.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile
import time

import numpy as np
import torch

from engine import repair_patch
from engine.safety import is_protected_tensor
from engine.verified_model import publication, write_json
from engine.weight_diff import LocalSafetensors
from engine.wsplpatch import sha256_file

MAX_BYTES = 16 * 1024 * 1024
MAX_COORDINATES = 200000
DTYPES = {torch.bfloat16, torch.float16, torch.float32}


def _hash(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}",value):
        raise ValueError("expected lowercase SHA256")
    return value


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _bad_constant(value):
    raise ValueError("nonfinite JSON constant: "+value)


def _values(values, dtype, n):
    if (not isinstance(values,list) or len(values)!=n
            or any(type(v) not in (int,float) or not np.isfinite(v)
                   or (v==0 and np.signbit(v)) for v in values)):
        raise ValueError("invalid numeric payload")
    x = torch.tensor(values,dtype=torch.float64)
    cast = x.to(dtype)
    if not cast.isfinite().all() or not torch.equal(cast.double(),x):
        raise ValueError("value not exactly representable in native dtype")
    return cast


def _entries(entries, *, forward, budget):
    if not isinstance(entries,list) or not entries or len(entries)>128:
        raise ValueError("invalid operation list")
    result, count = {}, 0
    for op in entries:
        allowed = {"tensor","indices","values"} | ({"op"} if forward else set())
        if not isinstance(op,dict) or set(op)!=allowed or (forward and op["op"]!="set"):
            raise ValueError("only absolute set and exact prior entries supported")
        name, ix, values = op["tensor"],op["indices"],op["values"]
        if (not isinstance(name,str) or not name or name in result
                or is_protected_tensor(name,[])
                or not isinstance(ix,list) or not ix
                or any(type(j) is not int or not 0<=j<2**63 for j in ix)
                or any(a>=b for a,b in zip(ix,ix[1:]))
                or not isinstance(values,list) or len(values)!=len(ix)):
            raise ValueError("invalid or protected coordinate entry")
        count += len(ix)
        if count>budget:
            raise ValueError("coordinate budget exceeded")
        result[name] = (ix,values)
    return result,count


def read_patch(path, expected, budget):
    if type(budget) is not int or not 1<=budget<=MAX_COORDINATES:
        raise ValueError("invalid coordinate budget")
    _hash(expected)
    with Path(path).open("rb") as f:
        raw = f.read(MAX_BYTES+1)
    if len(raw)>MAX_BYTES or hashlib.sha256(raw).hexdigest()!=expected:
        raise ValueError("payload size or SHA256 mismatch")
    p = json.loads(raw,object_pairs_hook=_unique,parse_constant=_bad_constant)
    if (not isinstance(p,dict) or p.get("wpp_version")!="0.1"
            or p.get("dependencies")!=[] or p.get("external_dependencies",[])!=[]
            or p["base"].get("format")!="safetensors"
            or p["edit"].get("type")!="sparse_delta"
            or p["inverse"].get("kind")!="exact"):
        raise ValueError("unsupported WPP subset")
    base = p["base"]["checkpoint_hash"]
    if not isinstance(base,str) or not base.startswith("sha256:"):
        raise ValueError("expected SHA256 base file")
    forward,n = _entries(p["edit"]["ops"],forward=True,budget=budget)
    inverse,m = _entries(p["inverse"]["prior"],forward=False,budget=budget)
    if (n!=m or type(p["edit"]["num_changed"]) is not int
            or p["edit"]["num_changed"]!=n or set(forward)!=set(inverse)
            or any(forward[k][0]!=inverse[k][0] for k in forward)):
        raise ValueError("exact inverse coverage mismatch")
    return _hash(base[7:]),forward,inverse,n


def _lower(source, destination, forward, inverse, budget, directory):
    """Reuse the native descriptor exporter and guarded writer."""
    reader = LocalSafetensors(source)
    changed = {}
    for name,(ix,values) in forward.items():
        if name not in reader.keys():
            raise ValueError("unknown tensor")
        old = reader.get(name)
        if old.dtype not in DTYPES or ix[-1]>=old.numel():
            raise ValueError("unsupported dtype or out-of-range index")
        expected = _values(inverse[name][1],old.dtype,len(ix))
        target = _values(values,old.dtype,len(ix))
        idx = torch.tensor(ix,dtype=torch.long)
        current = old.reshape(-1)[idx]
        if not np.array_equal(repair_patch.raw(current),repair_patch.raw(expected)):
            raise ValueError("prior bytes do not match base")
        if np.any(np.all(repair_patch.raw(current)==repair_patch.raw(target),axis=1)):
            raise ValueError("no-op coordinate")
        new = old.clone()
        new.reshape(-1)[idx] = target
        changed[name] = new
    paths = repair_patch.export(source,changed,directory,"mir1-restricted-set")
    repair_patch.clone_model(source,destination)
    session = repair_patch.PatchSession(source,destination,{"max_modified_weights":budget})
    stats = [session.apply(directory.parent/name) for name in paths]
    return stats[-1]["cumulative_coordinates"]


def roundtrip(source, patch, destination, *, payload_sha, source_sha, target_sha, budget):
    start = time.monotonic()
    source,patch,destination = (Path(p).resolve() for p in (source,patch,destination))
    _hash(source_sha)
    _hash(target_sha)
    if source_sha==target_sha or destination==source or source in destination.parents:
        raise ValueError("invalid output or target fingerprint")
    files = list(source.glob("*.safetensors"))
    if len(files)!=1 or files[0].name!="model.safetensors":
        raise ValueError("single-file checkpoint required")
    base_hash,forward,inverse,n = read_patch(patch,payload_sha,budget)
    if sha256_file(files[0])!=base_hash or repair_patch.model_id(source)!=source_sha:
        raise ValueError("base fingerprint mismatch")
    with publication(destination) as out:
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            work = Path(tmp)
            candidate,restored = work/"candidate",work/"restored"
            count = _lower(source,candidate,forward,inverse,budget,work/"forward")
            if count!=n or repair_patch.model_id(candidate)!=target_sha:
                raise ValueError("unexpected reconstructed target")
            back = _lower(candidate,restored,inverse,forward,budget,work/"inverse")
            if (back!=n or repair_patch.model_id(restored)!=source_sha
                    or sha256_file(restored/"model.safetensors")!=base_hash
                    or repair_patch.model_id(source)!=source_sha
                    or sha256_file(files[0])!=base_hash):
                raise ValueError("exact roundtrip failed")
            report = dict(payload_sha256=payload_sha,source_sha256=source_sha,
                target_sha256=target_sha,restored_sha256=source_sha,
                base_file_sha256=base_hash,
                target_file_sha256=sha256_file(candidate/"model.safetensors"),
                restored_file_sha256=sha256_file(restored/"model.safetensors"),
                forward_coordinates=count,inverse_coordinates=back,
                exact_apply=True,exact_undo=True,source_unchanged=True,
                native_archive_used=False,behavior_remeasured=False,
                wall_seconds=time.monotonic()-start)
            candidate.rename(out/"model")
        write_json(out/"report.json",report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model","patch","out","payload-sha","source-sha","target-sha"):
        parser.add_argument("--"+name,required=True)
    parser.add_argument("--budget",type=int,required=True)
    a = parser.parse_args()
    print("MIR_ROUNDTRIP",roundtrip(a.model,a.patch,a.out,payload_sha=a.payload_sha,
               source_sha=a.source_sha,target_sha=a.target_sha,budget=a.budget),flush=True)


if __name__ == "__main__":
    main()

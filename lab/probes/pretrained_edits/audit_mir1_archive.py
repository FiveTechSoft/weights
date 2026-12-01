"""Read-only parity audit of a hash-pinned historical MIR export ZIP.

No model download, torch, validator import or execution of a received
falsifier. This verifies the actual native BF16 coordinate payload and
its numeric WPP translation, NOT application to a new checkpoint.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np

MAX_BYTES = 64 * 1024 * 1024
EXPECTED_NATIVE = "6182d52e6aeac47ce1c0201fef92b04870964ca0a7bfc5627b9372c48b9a57ea"
EXPECTED_COORDINATES = 99427


def digest(b):
    return hashlib.sha256(b).hexdigest()


def members(z):
    infos = z.infolist()
    names = [i.filename for i in infos]
    if len(set(names)) != len(names) or sum(i.file_size for i in infos) > MAX_BYTES:
        raise ValueError("duplicate or oversized ZIP members")
    return set(names)


def stored(z, ref):
    if not isinstance(ref, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", ref):
        raise ValueError("bad content reference")
    data = z.read("artifacts/" + ref[7:])
    if digest(data) != ref[7:]:
        raise ValueError("stored bytes mismatch")
    return data


def bf16_numbers(raw, n):
    if raw.shape != (n, 2) or raw.dtype != np.uint8:
        raise ValueError("not native BF16 bytes")
    bits = raw.copy().view("<u2").reshape(-1).astype("<u4") << 16
    values = bits.view("<f4")
    if not np.isfinite(values).all() or np.any((values == 0) & np.signbit(values)):
        raise ValueError("unsupported numeric value")
    return values.tolist()


def wpp_coords(entries, *, forward):
    result = {}
    for entry in entries:
        if forward and entry.get("op") != "set":
            raise ValueError("expected sparse set only")
        tensor, ix, values = entry["tensor"], entry["indices"], entry["values"]
        if (tensor in result or not ix or len(ix) != len(values)
                or any(type(i) is not int or i < 0 for i in ix)
                or any(a >= b for a,b in zip(ix,ix[1:]))
                or any(type(v) not in (int,float) or not np.isfinite(v)
                       or (v == 0 and np.signbit(v)) for v in values)):
            raise ValueError("invalid WPP coordinates")
        result[tensor] = dict(zip(ix, values))
    return result


def audit(path, expected_sha):
    path = Path(path)
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("export ZIP too large")
    data = path.read_bytes()
    if digest(data) != expected_sha:
        raise ValueError("export ZIP hash mismatch")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = members(z)
        checked = 0
        for name in names:
            if re.fullmatch(r"artifacts/[0-9a-f]{64}", name):
                if digest(z.read(name)) != name.split("/")[1]:
                    raise ValueError("store corruption")
                checked += 1
        rec = json.loads(z.read("record.json"))
        raw_patch = stored(z, rec["intervention"]["payload_hash"])
        if raw_patch != z.read("patch.json"):
            raise ValueError("standalone patch differs from stored payload")
        patch = json.loads(raw_patch)
        if (rec["status"] != "draft" or patch["wpp_version"] != "0.1"
                or patch["edit"]["type"] != "sparse_delta"
                or patch["inverse"]["kind"] != "exact"
                or patch["base"]["checkpoint_hash"] != rec["base"]["hash"]
                or patch["metadata"]["native_archive"] != "sha256:"+EXPECTED_NATIVE):
            raise ValueError("unexpected historical record")
        native = stored(z, patch["metadata"]["native_archive"])
        old, new, descriptors = {}, {}, 0
        with zipfile.ZipFile(io.BytesIO(native)) as arc:
            inner = members(arc)
            report = json.loads(arc.read("report.json"))
            for name in sorted(inner):
                if not name.endswith(".weightpatch.json"):
                    continue
                d = json.loads(arc.read(name))
                payload = d["delta_compact"]["path"]
                if d["dtype"] != "BF16" or not re.fullmatch(r"tensor-[0-9]+\.npz",payload):
                    raise ValueError("unexpected descriptor")
                raw = arc.read(name.rsplit("/",1)[0]+"/"+payload)
                if digest(raw) != d["delta_full_hash"]:
                    raise ValueError("native payload hash mismatch")
                with np.load(io.BytesIO(raw),allow_pickle=False) as a:
                    ix = a["indices"]
                    if (ix.ndim != 1 or ix.dtype.kind not in "iu" or not len(ix)
                            or ix[0] < 0 or ix[-1] >= np.prod(d["shape"])
                            or np.any(ix[1:] <= ix[:-1])):
                        raise ValueError("native index mismatch")
                    for field,dest in (("before",old),("after",new)):
                        group = dest.setdefault(d["tensor_name"],{})
                        if set(ix.tolist()) & group.keys():
                            raise ValueError("native overlap")
                        group.update(zip(ix.tolist(),bf16_numbers(a[field],len(ix))))
                descriptors += 1
        n = sum(map(len,new.values()))
        if (n != EXPECTED_COORDINATES or n != report["modified_coordinates"]
                or n != patch["edit"]["num_changed"] or descriptors != 15
                or new != wpp_coords(patch["edit"]["ops"],forward=True)
                or old != wpp_coords(patch["inverse"]["prior"],forward=False)):
            raise ValueError("native/WPP parity failure")
        return dict(zip_sha256=expected_sha, record_id=rec["id"], patch_id=patch["id"],
                    content_blobs_verified=checked, native_descriptors=descriptors,
                    forward_coordinates=n, inverse_coordinates=sum(map(len,old.values())),
                    coordinate_parity=True, checkpoint_applied=False,
                    behavior_remeasured=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("--sha256",required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.archive,args.sha256),indent=2))


if __name__ == "__main__":
    main()

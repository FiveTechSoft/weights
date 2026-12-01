"""Export a historical native-link archive as a draft MIR-1.1 record.

Requires a trusted, explicitly pinned upstream MIR validator checkout. No
external record commands are executed. Native replay, not WPP, is authoritative
for safetensors. See MIR1_EXPORT_PLAN.md for known evidence gaps.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from contextlib import contextmanager
import re
import stat
import zipfile
import shutil
import sys
import tempfile

import numpy as np
import torch

from engine.native_link_replay import replay
from engine.repair_patch import model_id
from engine.weight_diff import LocalSafetensors
from engine.wsplpatch import sha256_file

REV = "060db6499f32faf8b98477b0a26969ef7d8b9987"
BASE_URL = f"https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/{REV}/model.safetensors"
ARCHIVE_SHA = "6182d52e6aeac47ce1c0201fef92b04870964ca0a7bfc5627b9372c48b9a57ea"
EXPECTED_MODEL = "6348c602f0daf38bfbef821d4f749385868c20c1677aa7d8b2235e4476ac0c2c"
MIR_REV = "f239c740a84803c760e0db0fe5d2f23555af6707"
DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}



@contextmanager
def verified_archive(path, expected):
    """Only this hash-pinned export fixture; not a public import interface."""
    if sha256_file(path) != expected:
        raise ValueError("archive SHA256 mismatch")
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(path) as z:
        root = Path(tmp)
        seen = set()
        size = 0
        for member in z.infolist():
            name = member.filename
            p = PurePosixPath(name)
            mode = stat.S_IFMT(member.external_attr >> 16)
            if (name != p.as_posix() or name in seen or mode not in (0, stat.S_IFREG)
                or not re.fullmatch(r"report\.json|stage-[0-9]+/(?:spec\.json|bundle\.json|patches/tensor-[0-9]+\.(?:npz|weightpatch\.json))", name)):
                raise ValueError("unexpected archive member")
            seen.add(name)
            size += member.file_size
            if size > 128*1024*1024:
                raise ValueError("archive too large")
            dest = root/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            with z.open(member) as src, dest.open("xb") as dst:
                shutil.copyfileobj(src,dst)
        yield root


def checked_patch(folder, name):
    if not re.fullmatch(r"patches/tensor-[0-9]+\.weightpatch\.json",name):
        raise ValueError("invalid native patch descriptor")
    path = folder/name
    d = json.loads(path.read_text())
    if not re.fullmatch(r"tensor-[0-9]+\.npz",d["delta_compact"]["path"]):
        raise ValueError("invalid native payload")
    return path


def floats(raw, dtype):
    """Only supported finite binary values, with checked numeric round-trip."""
    if dtype not in DTYPES or sys.byteorder != "little":
        raise ValueError("unsupported native numeric representation")
    t = DTYPES[dtype]
    width = torch.empty((), dtype=t).element_size()
    if raw.ndim != 2 or raw.shape[1] != width or raw.dtype != np.uint8:
        raise ValueError("invalid native bytes")
    x = torch.from_numpy(np.ascontiguousarray(raw)).view(t).reshape(-1).float()
    if not x.isfinite().all() or ((x == 0) & torch.signbit(x)).any():
        raise ValueError("nonfinite or negative-zero value")
    if not np.array_equal(x.to(t).view(torch.uint8).reshape(-1,width).numpy(), raw):
        raise ValueError("numeric conversion is not exact")
    return x.tolist()


def sparse_ops(root, report):
    groups = {}
    for i, stage in enumerate(report["stages"]):
        folder = root/f"stage-{i}"
        bundle = json.loads((folder/"bundle.json").read_text())
        for name in bundle["groups"][0]["patches"]:
            path = checked_patch(folder, name)
            desc = json.loads(path.read_text())
            payload = path.parent/desc["delta_compact"]["path"]
            if sha256_file(payload) != desc["delta_full_hash"]:
                raise ValueError("payload hash mismatch")
            tensor, dtype = desc["tensor_name"], desc["dtype"]
            with np.load(payload, allow_pickle=False) as data:
                indices = data["indices"]
                before, after = data["before"], data["after"]
                if (indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices)
                    or indices[0] < 0 or indices[-1] >= np.prod(desc["shape"])
                    or np.any(indices[1:] <= indices[:-1])
                    or len(before) != len(indices) or len(after) != len(indices)
                    or np.any(np.all(before == after, axis=1))):
                    raise ValueError("invalid native coordinates")
                old, new = floats(before, dtype), floats(after, dtype)
                group = groups.setdefault(tensor, {})
                for j, a, b in zip(indices.tolist(), old, new):
                    if j in group:
                        raise ValueError("overlap cannot be collapsed without verified rebasing")
                    group[j] = (a,b)
    ops, prior = [], []
    for tensor, group in sorted(groups.items()):
        ix = sorted(group)
        ops.append(dict(op="set",tensor=tensor,indices=ix,values=[group[j][1] for j in ix]))
        prior.append(dict(tensor=tensor,indices=ix,values=[group[j][0] for j in ix]))
    count = sum(len(o["indices"]) for o in ops)
    if count != report["modified_coordinates"] or not count:
        raise ValueError("coordinate count mismatch")
    return ops, prior, count


def check_summary(r):
    """Recompute the original aggregate gates, not individual observations."""
    expected = {"repair-a:heldout":32,"repair-b:heldout":32,"neral:heldout":30,
                "neral:familiar":120,"repair-d:heldout":32,"sorel:heldout":18,
                "sorel:familiar":36}
    if set(r["final_scores"]) != set(expected):
        return False
    for name, n in expected.items():
        scores = r["final_scores"][name]
        for arm in ("base","candidate","placebo","ablated"):
            s = scores[arm]
            if s["total"] != n or type(s["correct"]) is not int or not 0 <= s["correct"] <= n:
                return False
            if abs(s["accuracy"]-s["correct"]/n) > 1e-12:
                return False
        if scores["candidate"]["correct"] != n or any(
                n-scores[a]["correct"] < .2*n for a in ("base","placebo","ablated")):
            return False
    before, after = r["preservation_before"], r["preservation_after"]
    if not (before["total"] == after["total"] == 512
            and 0 <= after["correct"] <= before["correct"] <= 512):
        return False
    loss = (before["correct"]-after["correct"])/512
    return (loss <= .02 and abs(loss-r["preservation_loss"]) <= 1e-12
            and r["passed"] is True and all(r["final_gates"].values())
            and all(r["stage_retention"].values()))


def export(model, archive, mir, out):
    model, archive, mir, out = map(lambda x: Path(x).resolve(),(model,archive,mir,out))
    if out.exists():
        raise ValueError("output must be new")
    sys.path.insert(0,str(mir))
    from validate import canonical_bytes, SUITE_VERSION
    if SUITE_VERSION != "1.7.0":
        raise ValueError("unexpected validator suite")
    files = list(model.glob("*.safetensors"))
    if len(files) != 1 or files[0].name != "model.safetensors":
        raise ValueError("single-file checkpoint required")
    basefile = files[0]
    with verified_archive(archive, ARCHIVE_SHA) as root:
        raw_report = (root/"report.json").read_bytes()
        report = json.loads(raw_report)
        if (not check_summary(report) or report["model_sha256"] != EXPECTED_MODEL
                or model_id(model) != report["source_sha256"]):
            raise ValueError("unexpected historical evidence")
        ops, prior, count = sparse_ops(root, report)
        with tempfile.TemporaryDirectory() as tmp:
            replayed = replay(model, root, Path(tmp)/"replay")
            if replayed["model_sha256"] != EXPECTED_MODEL or not replayed["exact_replay"]:
                raise ValueError("native replay failed")
            # Verify converted absolute coordinates against actual replayed tensors.
            before = LocalSafetensors(model)
            after = LocalSafetensors(Path(tmp)/"replay"/"model")
            for op, old in zip(ops, prior):
                tensor, ix = op["tensor"], op["indices"]
                for reader, values in ((before,old["values"]),(after,op["values"])):
                    t = reader.get(tensor).reshape(-1)[ix].float()
                    if not torch.equal(t,torch.tensor(values,dtype=torch.float32)):
                        raise ValueError("converted numeric values mismatch replay")
    out.mkdir()
    store = out/"artifacts"
    store.mkdir()
    def put(data):
        h = hashlib.sha256(data).hexdigest()
        (store/h).write_bytes(data)
        return "sha256:"+h
    def obj(value):
        return put(canonical_bytes(value))
    base = sha256_file(basefile)
    (store/(base+".locator.json")).write_text(json.dumps(
        dict(kind="mir-locator",sha256=base,size=basefile.stat().st_size,url=BASE_URL)))
    base = "sha256:"+base
    source = put(archive.read_bytes())
    summary = put(raw_report)
    (out/"report.json").write_bytes(raw_report)
    # Copy a self-contained, locally authored aggregate falsifier. No imports
    # from a received record; external commands are never launched by us.
    import inspect
    falsifier_text = "import json\nfrom pathlib import Path\n"+inspect.getsource(check_summary)
    falsifier_text += "\nprint(str(check_summary(json.loads(Path('report.json').read_text()))).lower())\n"
    (out/"falsify.py").write_text(falsifier_text)
    falsifier_hash = put(falsifier_text.encode())
    invariant = [dict(property="retention of original correct prose windows",
        measurement="original 512-window preservation suite; loss of original hits divided by 512",
        metric="preservation_loss",direction="ceiling",bound=.02)]
    falsifier = dict(command="python3 falsify.py",returns="boolean")
    patch = dict(wpp_version="0.1",base=dict(checkpoint_hash=base,
            model_id="Qwen/Qwen2.5-0.5B",format="safetensors"),dependencies=[],
            edit=dict(type="sparse_delta",ops=ops,num_changed=count),
            inverse=dict(kind="exact",prior=prior),invariants=invariant,falsifier=falsifier,
            metadata=dict(title="Five native skills (historical canonical task scope)",
                          native_archive=source,native_fingerprint=EXPECTED_MODEL))
    patch["id"] = "wpp:sha256:"+hashlib.sha256(canonical_bytes(patch)).hexdigest()
    payload = obj(patch)
    (out/"patch.json").write_bytes(canonical_bytes(patch))
    manifest = obj(dict(mir_version="1",name="wsplang-draft",
                   parameters=dict(benchmark_rotation_days=180,bond_size=1000,
                                   challenge_window_days=90,min_independent_replications=1)))
    harness = obj(dict(scope="historical summary; no per-row predictions or complete final-input archive",
        source_commit="9774e9aba8a65278c2368dc43aac2541b5d7ab23",
        runner="lab/probes/pretrained_edits/link_scale5.py",
        runner_url="https://github.com/FiveTechSoft/weights/blob/9774e9aba8a65278c2368dc43aac2541b5d7ab23/lab/probes/pretrained_edits/link_scale5.py",
        run_url="https://github.com/FiveTechSoft/weights/actions/runs/46540047744",
        independent_format_audit="https://github.com/FiveTechSoft/weights/actions/runs/46420341930",
        native_archive=source,summary=summary,falsifier=falsifier_hash,
        upstream_mir_revision=MIR_REV))
    scores = report["final_scores"]
    runs = []
    for arm in ("base","candidate"):
        hits = sum(v[arm]["correct"] for v in scores.values())
        n = sum(v[arm]["total"] for v in scores.values())
        runs.append(dict(operator="FiveTechSoft",funding_source="not disclosed",
            cost=None,wall_time_s=None,started_at="2026-11-30T23:50:57Z",
            harness_hash=harness,base_hash=base,intervention_hash=None if arm=="base" else payload,
            result=dict(n_units=n,samples_per_unit=1,canonical_accuracy=hits/n,
                        preservation_loss=0. if arm=="base" else report["preservation_loss"],
                        report_summary=summary)))
    record = dict(mir_version="1",manifest_hash=manifest,
        base=dict(hash=base,location=BASE_URL,license="Apache-2.0"),
        intervention=dict(type="weights",payload_hash=payload,
                          description="Historical native five-skill patch, canonical prompts only"),
        claimant=dict(operator="FiveTechSoft",funding_source="not disclosed"),
        claim=dict(behavior="canonical_accuracy",distribution="300 canonical single-token tasks in archived protocol",
                   direction="increase",threshold=.99,scoring_metrics=["canonical_accuracy"]),
        falsifier=falsifier,invariants=invariant,harness=dict(hash=harness,location="artifacts/"),
        runs=runs,lineage=[],status="draft")
    record["id"] = "sha256:"+hashlib.sha256(canonical_bytes(record)).hexdigest()
    (out/"record.json").write_bytes(canonical_bytes(record))
    print("MIR_DRAFT",record["id"],"coordinates",count,"native_exact_replay",True,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model","archive","mir","out"):
        p.add_argument("--"+name,required=True)
    a = p.parse_args()
    export(a.model,a.archive,a.mir,a.out)


if __name__ == "__main__":
    main()

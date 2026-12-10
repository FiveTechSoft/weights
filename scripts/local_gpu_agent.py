"""Opt-in fixed GPU diagnostic agent. No remote code, shell or self-update."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.request

REPO = "FiveTechSoft/weights"
REQUEST_URL = "https://raw.githubusercontent.com/FiveTechSoft/weights/main/local_agent/request.json"
ISSUE = "134"
TASK = "gpu_probe_v1"
ALIGN_TASK = "alignment_probe_v1"
ALIGN_V2_TASK = "alignment_probe_v2"
ALIGN_V2_SCRIPT_BLOB = "30d9a9408381272a8b1b8a2a56ed2c4c38987541"
ALIGN_V2_HASHES = ("058498f86a915716a9df283d5eb3f6b3864a93acf08b4fa9ab1eea5493a4b5cf",
                   "f6c9157436f43b0c0d3a6c2375730928f4c8a358eb6504dc7fca37b949beeeec")
ALIGN_SCRIPT_BLOB = "e7340e9795d0bf2e340f6efefcdb4a87a788e80d"
ALIGN_KEYS = {"anchor_retrieval", "anchor_placebo", "donor_probe", "transported_probe",
              "shuffled_probe", "native_probe", "source_sha256", "target_sha256"}
MAX_BYTES = 4096
MAX_JOBS = 8
POLL_SECONDS = 60
SESSION_SECONDS = 8 * 60 * 60
JOB_INTERVAL = 30 * 60
PROBE = r"""
import json
import torch

def safe_name(s):
    return "".join(c for c in s if c.isascii() and (c.isalnum() or c in " ._+-"))[:80]

result = {"torch": safe_name(str(torch.__version__)), "cuda": safe_name(str(torch.version.cuda)),
          "available": bool(torch.cuda.is_available()), "devices": []}
if result["available"]:
    for i in range(min(torch.cuda.device_count(), 16)):
        device = torch.device("cuda", i)
        p = torch.cuda.get_device_properties(device)
        free, total = torch.cuda.mem_get_info(device)
        a = torch.ones((64,64), device=device, dtype=torch.float32)
        ok = bool(((a @ a) == 64).all().item())
        torch.cuda.synchronize(device)
        result["devices"].append({"index": i, "name": safe_name(p.name),
                                  "total_mib": total // (1024*1024),
                                  "free_mib": free // (1024*1024), "compute_ok": ok})
print(json.dumps(result))
"""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("redirect refused")


def parse_request(raw, now):
    if len(raw) > MAX_BYTES:
        raise ValueError("request too large")
    obj = json.loads(raw)
    if type(obj) is not dict or set(obj) != {"version", "id", "task", "expires_utc"}:
        raise ValueError("invalid request schema")
    if type(obj["version"]) is not int or obj["version"] != 1 or obj["task"] not in (TASK, ALIGN_TASK, ALIGN_V2_TASK):
        raise ValueError("unsupported operation")
    if type(obj["id"]) is not str or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", obj["id"]):
        raise ValueError("invalid job id")
    if type(obj["expires_utc"]) is not str:
        raise ValueError("invalid expiry")
    expiry = dt.datetime.strptime(obj["expires_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    if not now < expiry <= now + dt.timedelta(days=7):
        raise ValueError("expired or excessive lifetime")
    return obj


def fetch_request():
    opener = urllib.request.build_opener(NoRedirect())
    request = urllib.request.Request(REQUEST_URL, headers={"Accept": "application/json",
                                                          "User-Agent": "WSPLang-local-probe/1"})
    with opener.open(request, timeout=15) as response:
        if response.status != 200 or response.geturl() != REQUEST_URL:
            raise ValueError("unexpected request source")
        raw = response.read(MAX_BYTES + 1)
    return parse_request(raw, dt.datetime.now(dt.timezone.utc))


def validate_report(obj):
    if type(obj) is not dict or set(obj) != {"torch", "cuda", "available", "devices"}:
        raise ValueError("invalid probe output")
    for key in ("torch", "cuda"):
        if type(obj[key]) is not str or not re.fullmatch(r"[A-Za-z0-9 ._+\-]{1,80}", obj[key]):
            raise ValueError("invalid version field")
    if type(obj["available"]) is not bool or type(obj["devices"]) is not list:
        raise ValueError("invalid device output")
    if len(obj["devices"]) > 16 or obj["available"] != bool(obj["devices"]):
        raise ValueError("invalid device count")
    for i, d in enumerate(obj["devices"]):
        if type(d) is not dict or set(d) != {"index", "name", "total_mib", "free_mib", "compute_ok"}:
            raise ValueError("invalid device fields")
        if type(d["index"]) is not int or d["index"] != i or type(d["compute_ok"]) is not bool:
            raise ValueError("invalid device result")
        if type(d["name"]) is not str or not re.fullmatch(r"[A-Za-z0-9 ._+\-]{1,80}", d["name"]):
            raise ValueError("invalid device name")
        if (type(d["total_mib"]) is not int or type(d["free_mib"]) is not int
                or not 0 <= d["free_mib"] <= d["total_mib"] <= 1048576):
            raise ValueError("invalid memory result")
    return obj


def claim(directory, job_id):
    """Persist claim before executing; never automatically repeat a claimed ID."""
    path = directory / (job_id + ".claim")
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as file:
        file.write(dt.datetime.now(dt.timezone.utc).isoformat())
    return True


def run_probe(directory):
    # No inherited API tokens, PYTHONPATH, user site, or downloaded scripts.
    allowed = {"SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "PATH", "TEMP", "TMP",
               "LD_LIBRARY_PATH", "CUDA_PATH", "CUDA_VISIBLE_DEVICES"}
    env = {k: v for k, v in os.environ.items() if k.upper() in allowed}
    try:
        proc = subprocess.run([sys.executable, "-I", "-c", PROBE], cwd=directory,
                              env=env, shell=False, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=120)
        if proc.returncode != 0 or len(proc.stdout) > 16384:
            return {"status": "probe_failed"}
        return {"status": "complete", **validate_report(json.loads(proc.stdout))}
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return {"status": "probe_failed"}


def validate_alignment(obj):
    if type(obj) is not dict or set(obj) != ALIGN_KEYS:
        raise ValueError("invalid alignment report schema")
    for k in ("source_sha256", "target_sha256"):
        if type(obj[k]) is not str or not re.fullmatch(r"[a-f0-9]{64}", obj[k]):
            raise ValueError("invalid checkpoint fingerprint")
    for k in ALIGN_KEYS - {"source_sha256", "target_sha256"}:
        limit = 32 if k.startswith("anchor_") else 16
        if type(obj[k]) is not int or not 0 <= obj[k] <= limit:
            raise ValueError("invalid alignment score")
    return obj


def validate_alignment_v2(obj):
    keys = {"concepts", "anchor_retrieval", "anchor_null_hist", "semantic_null_hist",
            "transported_total", "shuffle_exceedances", "paired_native_projected",
            "paired_native_full", "gates", "verdict", "source_sha256", "target_sha256"}
    if type(obj) is not dict or set(obj)!=keys:
        raise ValueError("invalid v2 schema")
    if (obj["source_sha256"],obj["target_sha256"])!=ALIGN_V2_HASHES:
        raise ValueError("checkpoint identity mismatch")
    concepts = obj["concepts"]
    if type(concepts) is not dict or set(concepts)!={"fruit_vehicle","instrument_furniture","water_building"}:
        raise ValueError("invalid concepts")
    for row in concepts.values():
        if (type(row) is not dict or set(row)!={"donor_full","donor_projected","native_projected","native_full","transported"}
                or any(type(v) is not int or not 0<=v<=24 for v in row.values())):
            raise ValueError("invalid concept scores")
    def count(k, maximum):
        v = obj[k]
        if type(v) is not int or not 0<=v<=maximum:
            raise ValueError("invalid score")
        return v
    def hist(k, n):
        h = obj[k]
        if (type(h) is not list or len(h)!=n+1 or any(type(v) is not int or not 0<=v<=199 for v in h)
                or sum(h)!=199):
            raise ValueError("invalid shuffle histogram")
        return h
    retrieval = count("anchor_retrieval",64)
    observed = count("transported_total",72)
    exceed = count("shuffle_exceedances",199)
    ah, sh = hist("anchor_null_hist",64), hist("semantic_null_hist",72)
    if observed!=sum(row["transported"] for row in concepts.values()) or exceed!=sum(sh[observed:]):
        raise ValueError("inconsistent aggregate")
    for key, comparator in (("paired_native_projected","native_projected"),("paired_native_full","native_full")):
        p = obj[key]
        if (type(p) is not list or len(p)!=4 or any(type(v) is not int or not 0<=v<=72 for v in p)
                or sum(p)!=72 or p[0]+p[1]!=observed
                or p[0]+p[2]!=sum(row[comparator] for row in concepts.values())):
            raise ValueError("invalid paired counts")
    q95 = next(i for i in range(65) if sum(ah[:i+1])>=190)
    med = next(i for i in range(73) if sum(sh[:i+1])>=100)
    expected = dict(retrieval=retrieval>=32 and retrieval>q95,
                    native_and_donor=all(row["native_full"]>=18 and row["donor_projected"]>=18
                                         for row in concepts.values()),
                    transported=observed>=54 and all(row["transported"]>=16 for row in concepts.values()),
                    shuffle_exceedance=1+exceed<=10, shuffle_advantage=observed-med>=12)
    if (type(obj["gates"]) is not dict or any(type(v) is not bool for v in obj["gates"].values())
            or obj["gates"]!=expected
            or obj["verdict"]!=("SUPPORTED_READOUT" if all(expected.values()) else "NOT_SUPPORTED")):
        raise ValueError("inconsistent verdict")
    return obj


def run_alignment(directory, *, v2=False):
    root = Path(__file__).resolve().parents[1]
    script = root / "scripts" / ("local_alignment_probe_v2.py" if v2 else "local_alignment_probe.py")
    approved = ALIGN_V2_SCRIPT_BLOB if v2 else ALIGN_SCRIPT_BLOB
    validator = validate_alignment_v2 if v2 else validate_alignment
    try:
        # Fixed, locally reviewed Git blob; never download or auto-update code.
        raw = script.read_bytes()
        blob = hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()
        # Git for Windows may convert LF to CRLF in the working tree.
        if blob != approved:
            normalized = raw.replace(b"\r\n", b"\n")
            blob = hashlib.sha1(f"blob {len(normalized)}\0".encode()+normalized).hexdigest()
        if blob != approved:
            return {"status": "alignment_script_mismatch"}
        allowed = {"SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "PATH", "TEMP", "TMP",
                   "LD_LIBRARY_PATH", "CUDA_PATH", "CUDA_VISIBLE_DEVICES"}
        env = {k: v for k, v in os.environ.items() if k.upper() in allowed}
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   TOKENIZERS_PARALLELISM="false")
        proc = subprocess.run([sys.executable, "-I", str(script), "--root", str(root)],
                              cwd=directory, env=env, shell=False, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=1200)
        if proc.returncode != 0 or len(proc.stdout)>16384:
            return {"status": "alignment_failed"}
        return {"status": "complete", **validator(json.loads(proc.stdout))}
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return {"status": "alignment_failed"}


def publish(path):
    # Explicit local opt-in. No remotely supplied repo, issue or arguments.
    gh = shutil.which("gh")
    if gh is None:
        return False
    try:
        proc = subprocess.run([str(Path(gh).resolve()), "issue", "comment", ISSUE,
                               "--repo", REPO, "--body-file", str(path.resolve())],
                              shell=False, stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
        return proc.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="poll for at most 8 hours / 8 jobs")
    parser.add_argument("--enable-alignment", action="store_true",
                        help="locally authorize fixed read-only Qwen/TinyLlama alignment")
    parser.add_argument("--enable-alignment-v2", action="store_true",
                        help="locally authorize the fixed independent alignment v2 experiment")
    parser.add_argument("--publish", action="store_true", help="opt in to PUBLIC sanitized issue comments")
    parser.add_argument("--state-dir", type=Path, default=Path.home()/".wsplang-local-agent")
    args = parser.parse_args()
    state = args.state_dir.expanduser().resolve()
    state.mkdir(parents=True, exist_ok=True)
    # Exclusive session lock; stale lock requires deliberate local removal.
    lock = state / "session.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        print("Another session exists (or stale lock); not starting.")
        return 2
    os.close(fd)
    start = time.monotonic()
    jobs = 0
    last = -float("inf")
    try:
        while time.monotonic()-start < SESSION_SECONDS and jobs < MAX_JOBS:
            try:
                request = fetch_request()
            except Exception:
                print("No valid request available.", flush=True)
                request = None
            if request is not None and request["task"] == ALIGN_TASK and not args.enable_alignment:
                request = None
            if request is not None and request["task"] == ALIGN_V2_TASK and not args.enable_alignment_v2:
                request = None
            if (request is not None and time.monotonic()-last >= JOB_INTERVAL
                    and claim(state, request["id"])):
                jobs += 1
                last = time.monotonic()
                task = request["task"]
                result = run_probe(state) if task == TASK else run_alignment(state, v2=task==ALIGN_V2_TASK)
                report = dict(job_id=request["id"], task=task, **result)
                path = state / (request["id"]+".json")
                path.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
                print(json.dumps(report), flush=True)
                if args.publish:
                    print("Published sanitized report." if publish(path) else "Publish failed; report saved locally.",
                          flush=True)
            if not args.watch:
                break
            time.sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        pass
    finally:
        lock.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

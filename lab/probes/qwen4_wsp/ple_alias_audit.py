"""Offline Q1f preflight: row aliases in archived tokens, no weight access."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from engine.ple_alias import audit_aliases, protection_partition

PLE_SHA = "3eb0cb812cc416695fb6841a63e4d4fc3b8bef71f312a2c82810474c11088793"
ROUTES_SHA = "1aeb9c3d2f3e05d61c74e17e4de258b8cbdc640ed62afb7190652ec6cced3dfd"
CFG_SHA = "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba"
REVISION = "849378c8db0d4537b7c6731738147378729d8920"


def read_verified(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError("artifact SHA256 mismatch")
    return ZipFile(path)


def summarize(rows):
    return dict(accesses=sum(map(len,rows.values())),unique_rows=len(rows),
                reused_rows=sum(len(v)>1 for v in rows.values()),
                collision_rows=sum(len({x[3] for x in v})>1 for v in rows.values()))


def audit(ple_zip, routes_zip):
    with read_verified(ple_zip,PLE_SHA) as z, read_verified(routes_zip,ROUTES_SHA) as r:
        cfg_raw = z.read("config.json")
        if hashlib.sha256(cfg_raw).hexdigest()!=CFG_SHA or r.read("config.json")!=cfg_raw:
            raise ValueError("source config mismatch")
        cfg = json.loads(cfg_raw)["text_config"]
        p = json.loads(z.read("summary.json"))
        q = json.loads(r.read("summary.json"))
        if (p["revision"]!=REVISION or q["revision"]!=REVISION
                or p["verdict"]!="PLE_ROWS_VERIFIED" or not all(p["gates"].values())
                or q["verdict"]!="INVALID_REFERENCE"):
            raise ValueError("unexpected evidence state")
        buffers = p["checkpoint_hash_buffers"]
        opts = dict(vocab_size=cfg["vocab_size"],eos=cfg["eos_token_id"],
                    multipliers=buffers["layer_multipliers"],
                    head_sizes=buffers["ngram_heads_vocab_sizes"],
                    head_offsets=buffers["ngram_heads_offsets"])
        native = json.loads(z.read("cases.json"))
        rows = audit_aliases(native,**opts)
        if len(native)!=7 or len(rows)!=p["unique_rows"]:
            raise ValueError("native case count mismatch")
        cases = [dict(id=c["prompt_id"]+":"+c["variant"],tokens=c["tokens"])
                 for c in json.loads(r.read("routes.json"))]
        if len(cases)!=72:
            raise ValueError("unexpected expanded cohort")
        for c in native:
            if c["id"]=="eos_reset":
                continue
            match = [v for v in cases if v["id"]==c["id"]+":answer"]
            if len(match)!=1 or match[0]["tokens"]!=c["tokens"]:
                raise ValueError("Q1d token provenance mismatch")
        expanded = audit_aliases(cases,**opts)
    names = {c["id"] for c in cases}
    masks = {
        "single_prompt_all_variants": {n for n in names if n.startswith("arithmetic-0:")},
        "arithmetic_discovery_all_variants": {n for n in names if n.startswith(
            tuple(f"arithmetic-{i}:" for i in range(4)))},
        "arithmetic_all_variants": {n for n in names if n.startswith("arithmetic-")},
    }
    partitions = {}
    for key,target in masks.items():
        part = protection_partition(expanded,target,names-target)
        partitions[key] = dict(target_cases=len(target),protected_cases=len(names-target),
                               **{k:len(v) for k,v in part.items()})
    return dict(verdict="OBSERVED_ROW_PREFLIGHT",revision=REVISION,
                native=dict(cases=len(native),**summarize(rows)),
                expanded=dict(cases=len(cases),**summarize(expanded)),
                partitions=partitions,actual_rows_verified_only_in_native=True,
                historical_route_replay_valid=False,weights_modified=False,
                behavior_certified=False,artifact_sha256={"ple":PLE_SHA,"routes":ROUTES_SHA})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ple",type=Path,required=True)
    parser.add_argument("--routes",type=Path,required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.ple,args.routes),indent=2))


if __name__=="__main__":
    main()

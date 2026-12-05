"""One-command local causal smoke test: base, same-row placebo, WSP, rollback.
Requires a verified GGUF patch and Qwen4-capable llama-server; no network model
download or original checkpoint writes. Uses private copies of all GGUF shards; extra disk space equals model size. Tests logits, NOT acquisition of knowledge.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import socket
import subprocess
import time
import urllib.request
from contextlib import contextmanager

from lab.probes.qwen_ple_gguf_patch import parse_header, TENSOR, ROW_BYTES
from lab.probes.qwen_ple_local import resolve_shards, local_bf16_patch

def sha(b):
    return hashlib.sha256(b).hexdigest()

def validate(model, patch):
    if patch["status"]!="verified_byte_patch":
        raise ValueError("verified byte patch required")
    width = patch["row_bytes"]
    if width not in (136,256):
        raise ValueError("unsupported PLE row encoding")
    with model.open("rb") as f:
        meta,tensors,start=parse_header(f.read(64*1024*1024))
        shape,typ,offset=tensors[TENSOR]
        if meta["general.architecture"]!="qwen4exp" or shape!=patch["shape"] or typ!={136:8,256:30}[width] or start+offset!=patch["table_offset"]:
            raise ValueError("wrong GGUF layout")
        seen=set()
        for row in patch["rows"]:
            if row["address"] in seen or not 0<=row["address"]<shape[1]:
                raise ValueError("duplicate or invalid address")
            seen.add(row["address"])
            if row["offset"]!=start+offset+row["address"]*width:
                raise ValueError("offset mismatch")
            old=bytes.fromhex(row["old_hex"])
            if any(len(bytes.fromhex(row[k]))!=width for k in ("old_hex","edit_hex","placebo_hex")) or sha(old)!=row["old_sha256"]:
                raise ValueError("invalid row bytes")
            f.seek(row["offset"])
            if f.read(width)!=old:
                raise ValueError("source bytes differ")

def switch(model, rows, before, after):
    # All rows verified before any write. Only called on private working copy.
    with model.open("r+b") as f:
        for r in rows:
            f.seek(r["offset"])
            if f.read(len(bytes.fromhex(r[before])))!=bytes.fromhex(r[before]):
                raise ValueError("unexpected working-copy row state")
        for r in rows:
            f.seek(r["offset"])
            f.write(bytes.fromhex(r[after]))
        f.flush()
        for r in rows:
            f.seek(r["offset"])
            if f.read(len(bytes.fromhex(r[after])))!=bytes.fromhex(r[after]):
                raise IOError("row readback mismatch")

def request(base,path,payload=None,timeout=300):
    data=None if payload is None else json.dumps(payload).encode()
    req=urllib.request.Request(base+path,data=data,headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=timeout) as f:
        return json.load(f)

@contextmanager
def server(args, model, log):
    with socket.socket() as s:
        s.bind(("127.0.0.1",0)); port=s.getsockname()[1]
    url=f"http://127.0.0.1:{port}"
    cmd=[str(args.server.resolve()),"-m",str(model),"--host","127.0.0.1","--port",str(port),
         "-c","1024","-np","1","-ngl",str(args.gpu_layers),"--lazy-mode","on","--spec-type","none"]
    with log.open("wb") as stream:
        proc=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT)
        try:
            until=time.monotonic()+600
            while time.monotonic()<until:
                if proc.poll() is not None:
                    raise RuntimeError("llama-server exited; see "+str(log))
                try:
                    if request(url,"/health",timeout=2).get("status")=="ok":
                        break
                except (OSError,ValueError):
                    pass
                time.sleep(2)
            else:
                raise TimeoutError("llama-server startup")
            yield url
        finally:
            proc.terminate()
            try: proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill();proc.wait()

def distribution(url, prompt, expected):
    ids=request(url,"/tokenize",{"content":prompt,"add_special":False,"parse_special":False})["tokens"]
    if ids!=expected:
        raise ValueError("serving tokenizer does not match audited tokens: "+prompt)
    res=request(url,"/completion",{"prompt":ids,"n_predict":1,"temperature":-1,
                  "n_probs":64,"post_sampling_probs":False,"cache_prompt":False,"seed":7})
    steps=res["completion_probabilities"]
    if len(steps)!=1:
        raise ValueError("expected one scored token")
    p={str(x["id"]):math.exp(x["logprob"]) for x in steps[0]["top_logprobs"]}
    if not p or not all(math.isfinite(x) and 0<=x<=1 for x in p.values()) or sum(p.values())>1.001:
        raise ValueError("invalid top probabilities")
    return p

def tv_lower(a,b):
    # Aggregate non-shared top-K IDs into one remainder bin. This is a lower
    # bound on full-vocabulary total variation, not full KL or full TV.
    keys=set(a)&set(b)
    diffs=[a[k]-b[k] for k in keys]
    return (sum(abs(d) for d in diffs)+abs(sum(diffs)))/2

def self_test():
    assert abs(tv_lower({"1":.5,"2":.2},{"1":.4,"2":.3})-.1)<1e-9
    assert tv_lower({"1":.5},{"2":.5})==0
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/"rows"
        a,b=bytes(ROW_BYTES),bytes([1])*ROW_BYTES
        path.write_bytes(b"head"+a+b"tail")
        r={"offset":4,"old_hex":a.hex(),"edit_hex":b.hex()}
        switch(path,[r],"old_hex","edit_hex")
        assert path.read_bytes()==b"head"+b+b"tail"
        switch(path,[r],"edit_hex","old_hex")
        assert path.read_bytes()==b"head"+a+b"tail"
    print("synthetic byte-switch and probability metric tests passed")

def run(args):
    evidence=json.loads(args.addresses.read_text())
    source=args.model.resolve()
    files=resolve_shards(source)
    p=local_bf16_patch(files,args.overlay,evidence) if args.overlay else json.loads(args.patch.read_text())
    if evidence["revision"]!=p["bf16_revision"]:
        raise ValueError("wrong address evidence")
    table_candidates=[x for x in files if x.name==p["source_file"]]
    if len(table_candidates)!=1 or [x.name for x in files]!=p["source_files"]:
        raise ValueError("checkpoint file set differs from patch")
    table=table_candidates[0]
    validate(table,p)
    out=args.out.absolute()
    if out.exists():
        raise FileExistsError(out)
    work=out/table.name
    launch=out/source.name
    result={"status":"incomplete","scope":"single-token probability effect only; synthetic target",
            "source_revision":p["source_revision"],"runs":{}}
    traces=evidence["traces"]
    target=evidence["traces"].get("The capital of Zavrenok is")
    if target is None:
        raise ValueError("missing target")
    addresses={r["address"] for r in p["rows"]}
    hit={prompt:bool(addresses & {r for t in trace for r in t["rows"]}) for prompt,trace in traces.items()}
    result["address_hits"]=hit
    controls=("The capital of France is","What is the capital of Spain?",
              "Name the capital city of Germany.","What is the capital of Telmavix?",
              "Zavrenok is a fictional country.","The population of Zavrenok is")
    if any(hit[p] for p in controls) or not hit["The capital of Zavrenok is"]:
        raise ValueError("target/protected address preflight failed")
    out.mkdir(parents=True,exist_ok=False)
    try:
        if shutil.disk_usage(out.parent).free<sum(x.stat().st_size for x in files)+1024**3:
            raise OSError("insufficient disk space for private model copies")
        for x in files:
            shutil.copyfile(x,out/x.name)
        validate(work,p)
        (out/"bound_patch.json").write_text(json.dumps(p,indent=2))
        # Repeated baseline after restored bytes controls for runtime drift.
        before="old_hex"
        for arm,state in (("base","old_hex"),("placebo","placebo_hex"),("wsp","edit_hex"),("restored","old_hex")):
            if state!=before:
                switch(work,p["rows"],before,state)
                before=state
            with server(args,launch,out/(arm+".log")) as url:
                result["runs"][arm]={prompt:distribution(url,prompt,[t["token"] for t in trace]) for prompt,trace in traces.items()}
            (out/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False))
        validate(work,p)
        result["effects"]={prompt:{arm:tv_lower(result["runs"]["base"][prompt],result["runs"][arm][prompt])
                                  for arm in ("placebo","wsp","restored")} for prompt in traces}
        effects=result["effects"]
        drift=max(m["restored"] for m in effects.values())
        null=max(m["wsp"] for prompt,m in effects.items() if not hit[prompt])
        target_effect=effects["The capital of Zavrenok is"]["wsp"]
        result["gates"]={"restored_tv_lower_le_1e-5":drift<=1e-5,
                         "unhit_tv_lower_le_1e-5":null<=1e-5,
                         "target_tv_lower_ge_1e-4":target_effect>=1e-4,
                         "target_effect_exceeds_10x_drift":target_effect>10*max(drift,null)}
        result["status"]="measured"
        result["verdict"]="causal_smoke_supported" if all(result["gates"].values()) else "not_supported_by_smoke_gates"
    finally:
        (out/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False))
        # No partially modified copy survives; source was never writable here.
        for x in files:
            (out/x.name).unlink(missing_ok=True)
    print(json.dumps({"status":result["status"],"effects":result.get("effects")},indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--model",type=Path)
    p.add_argument("--server",type=Path)
    group=p.add_mutually_exclusive_group()
    group.add_argument("--patch",type=Path)
    group.add_argument("--overlay",type=Path,help="BF16 overlay for exact-matching native BF16 PLE GGUF")
    p.add_argument("--addresses",type=Path)
    p.add_argument("--out",type=Path,default=Path("qwen-ple-causal"))
    p.add_argument("--gpu-layers",type=int,default=24)
    args=p.parse_args()
    self_test()
    if not args.self_test:
        if not all((args.model,args.server,args.patch or args.overlay,args.addresses)):
            p.error("--model --server --addresses and --patch or --overlay required")
        run(args)

if __name__=="__main__":
    main()

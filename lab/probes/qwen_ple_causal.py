"""One-command local causal smoke test: base, same-row placebo, WSP, rollback.
Requires a verified GGUF patch and Qwen4-capable llama-server; no network model
download or original checkpoint writes. Uses a private copy of the single GGUF
(about 51 GB of extra disk space). Tests logits, NOT acquisition of knowledge.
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

def sha(b):
    return hashlib.sha256(b).hexdigest()

def validate(model, patch):
    if patch["status"]!="verified_byte_patch" or len(patch["source_files"])!=1:
        raise ValueError("verified single-file GGUF patch required")
    with model.open("rb") as f:
        meta,tensors,start=parse_header(f.read(64*1024*1024))
        shape,typ,offset=tensors[TENSOR]
        if meta["general.architecture"]!="qwen4exp" or shape!=patch["shape"] or typ!=8 or start+offset!=patch["table_offset"] or patch["row_bytes"]!=ROW_BYTES:
            raise ValueError("wrong GGUF layout")
        seen=set()
        for row in patch["rows"]:
            if row["address"] in seen or not 0<=row["address"]<shape[1]:
                raise ValueError("duplicate or invalid address")
            seen.add(row["address"])
            if row["offset"]!=start+offset+row["address"]*ROW_BYTES:
                raise ValueError("offset mismatch")
            old=bytes.fromhex(row["old_hex"])
            if any(len(bytes.fromhex(row[k]))!=ROW_BYTES for k in ("old_hex","edit_hex","placebo_hex")) or sha(old)!=row["old_sha256"]:
                raise ValueError("invalid row bytes")
            f.seek(row["offset"])
            if f.read(ROW_BYTES)!=old:
                raise ValueError("source bytes differ")

def switch(model, rows, before, after):
    # All rows verified before any write. Only called on private working copy.
    with model.open("r+b") as f:
        for r in rows:
            f.seek(r["offset"])
            if f.read(ROW_BYTES)!=bytes.fromhex(r[before]):
                raise ValueError("unexpected working-copy row state")
        for r in rows:
            f.seek(r["offset"])
            f.write(bytes.fromhex(r[after]))
        f.flush()
        for r in rows:
            f.seek(r["offset"])
            if f.read(ROW_BYTES)!=bytes.fromhex(r[after]):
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
    p=json.loads(args.patch.read_text())
    evidence=json.loads(args.addresses.read_text())
    if evidence["revision"]!=p["bf16_revision"]:
        raise ValueError("wrong address evidence")
    source=args.model.resolve()
    validate(source,p)
    out=args.out.absolute()
    out.mkdir(parents=True,exist_ok=False)
    work=out/source.name
    if shutil.disk_usage(out).free<source.stat().st_size+1024**3:
        raise OSError("insufficient disk space for private model copy")
    shutil.copyfile(source,work)
    validate(work,p)
    result={"status":"incomplete","scope":"single-token probability effect only; synthetic target",
            "source_revision":p["source_revision"],"runs":{}}
    traces=evidence["traces"]
    target=evidence["traces"].get("The capital of Zavrenok is")
    if target is None:
        raise ValueError("missing target")
    addresses={r["address"] for r in p["rows"]}
    hit={prompt:bool(addresses & {r for t in trace for r in t["rows"]}) for prompt,trace in traces.items()}
    result["address_hits"]=hit
    try:
        # Repeated baseline after restored bytes controls for runtime drift.
        before="old_hex"
        for arm,state in (("base","old_hex"),("placebo","placebo_hex"),("wsp","edit_hex"),("restored","old_hex")):
            if state!=before:
                switch(work,p["rows"],before,state)
                before=state
            with server(args,work,out/(arm+".log")) as url:
                result["runs"][arm]={prompt:distribution(url,prompt,[t["token"] for t in trace]) for prompt,trace in traces.items()}
            (out/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False))
        validate(work,p)
        result["effects"]={prompt:{arm:tv_lower(result["runs"]["base"][prompt],result["runs"][arm][prompt])
                                  for arm in ("placebo","wsp","restored")} for prompt in traces}
        result["status"]="measured"
    finally:
        (out/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False))
        # No partially modified copy survives; source was never writable here.
        work.unlink(missing_ok=True)
    print(json.dumps({"status":result["status"],"effects":result.get("effects")},indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--model",type=Path)
    p.add_argument("--server",type=Path)
    p.add_argument("--patch",type=Path)
    p.add_argument("--addresses",type=Path)
    p.add_argument("--out",type=Path,default=Path("qwen-ple-causal"))
    p.add_argument("--gpu-layers",type=int,default=24)
    args=p.parse_args()
    self_test()
    if not args.self_test:
        if not all((args.model,args.server,args.patch,args.addresses)):
            p.error("--model --server --patch --addresses required")
        run(args)

if __name__=="__main__":
    main()

"""Q1a: actual Qwen4 expert slices; synthetic inputs and fixed routing only."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct

from huggingface_hub import hf_hub_download, hf_hub_url
import requests
import torch
import torch.nn.functional as F
from safetensors.torch import save_file, load_file

from engine.expert_slice import create_slice_patch, replay_slice, slice_sha256
from engine.moe_routed_write import compile_routed_down

MODEL = "Qwen/Qwen4-35B-A3B"
REVISION = "849378c8db0d4537b7c6731738147378729d8920"
PREFIX = "model.language_model.layers.0.mlp.experts."
INDEX_SHA = "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947"
HEADER_LIMIT = 16*1024*1024
RANGE_LIMIT = HEADER_LIMIT


def exact_range(session,url,start,length):
    if not 0 < length <= RANGE_LIMIT or start < 0:
        raise ValueError("range exceeds fixed transfer limit")
    end = start+length-1
    with session.get(url,headers={"Range":f"bytes={start}-{end}",
                                  "Accept-Encoding":"identity"},
                     stream=True,timeout=(20,90)) as response:
        if response.status_code!=206:
            raise ValueError(f"server did not honor byte range: HTTP {response.status_code}")
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",response.headers.get("Content-Range",""))
        if not match or tuple(map(int,match.groups()[:2]))!=(start,end) or int(match[3])<=end:
            raise ValueError("content-range mismatch")
        if response.headers.get("Content-Encoding","identity").lower()!="identity":
            raise ValueError("unexpected content encoding")
        raw = response.raw.read(length+1)
        if len(raw)!=length:
            raise ValueError("range length mismatch")
        return raw,int(match[3])


def read_header(session,url):
    size,total = exact_range(session,url,0,8)
    length = struct.unpack("<Q",size)[0]
    if not 2 <= length <= HEADER_LIMIT or 8+length>=total:
        raise ValueError("invalid safetensors header length")
    raw,again = exact_range(session,url,8,length)
    if total!=again:
        raise ValueError("shard length changed")
    return json.loads(raw),8+length,total,hashlib.sha256(raw).hexdigest()


def read_slice(session,url,header,name,expert,expected):
    records,data_start,total,digest = header
    info = records[name]
    if info["shape"]!=expected or info["dtype"]!="BF16":
        raise ValueError(f"unexpected expert axes or dtype: {name}")
    lo,hi = info["data_offsets"]
    width = math.prod(expected[1:])*2
    if (type(lo) is not int or type(hi) is not int or lo<0
            or hi-lo!=expected[0]*width or data_start+hi>total
            or not 0<=expert<expected[0]):
        raise ValueError("invalid packed expert byte offsets")
    start = data_start+lo+expert*width
    raw,again = exact_range(session,url,start,width)
    if total!=again:
        raise ValueError("shard length changed")
    weight = torch.frombuffer(bytearray(raw),dtype=torch.bfloat16).clone().reshape(expected[1:])
    if not torch.isfinite(weight).all():
        raise ValueError("nonfinite downloaded weights")
    return weight,dict(tensor=name,expert=expert,offset=start,bytes=width,
                       shard_bytes=total,header_sha256=digest,sha256=hashlib.sha256(raw).hexdigest())


def dump(path,report):
    path.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    gen = torch.Generator().manual_seed(20261205)
    index_bytes = Path(hf_hub_download(MODEL,"model.safetensors.index.json",revision=REVISION)).read_bytes()
    if hashlib.sha256(index_bytes).hexdigest()!=INDEX_SHA:
        raise ValueError("Q0 index digest mismatch")
    wm = json.loads(index_bytes)["weight_map"]
    weights,records,headers = {},[],{}
    with requests.Session() as session:
        for proj,shape in (("gate_up_proj",[256,1024,2048]),("down_proj",[256,2048,512])):
            name = PREFIX+proj
            shard = wm[name]
            if Path(shard).name!=shard or not shard.endswith(".safetensors"):
                raise ValueError("invalid shard name")
            url = hf_hub_url(MODEL,shard,revision=REVISION)
            if shard not in headers:
                headers[shard] = read_header(session,url)
            for e in (0,1):
                w,rec = read_slice(session,url,headers[shard],name,e,shape)
                weights[e,proj] = w
                records.append(dict(shard=shard,**rec))
                print("Q4_SLICE",proj,e,rec["bytes"],flush=True)
    dump(out/"source.json",dict(model=MODEL,revision=REVISION,index_sha256=INDEX_SHA,slices=records))
    # Synthetic local hidden states, not actual model activations or routes.
    h = torch.randn(32,2048,generator=gen,dtype=torch.float64)
    keys = []
    for e in (0,1):
        gate,up = F.linear(h,weights[e,"gate_up_proj"].double()).chunk(2,dim=-1)
        keys.append(F.silu(gate)*up)
    a = torch.stack(keys,dim=1)
    ids = torch.tensor([[0,1]]*32)
    c = torch.tensor([[.6,.4] if i%2==0 else [.4,.6] for i in range(32)],dtype=torch.float64)
    base = {e:weights[e,"down_proj"] for e in (0,1)}
    # Protected input directions are derived from eight separate synthetic controls.
    protected = {e:torch.linalg.qr(a[:8,e].T,mode="reduced")[0] for e in (0,1)}
    # Construct a reachable diagnostic response from a known low-rank perturbation.
    truth = {}
    for e in (0,1):
        direction = a[8,e]-protected[e]@(protected[e].T@a[8,e])
        direction = direction/direction.norm()
        left = torch.randn(2048,generator=gen,dtype=torch.float64)
        left = left/left.norm()
        truth[e] = torch.outer(left,direction)*(.004*float(base[e].double().norm()))
    target = sum(c[:,e].unsqueeze(0)*(truth[e]@a[:,e].T) for e in (0,1))
    cap = .008*min(float(w.double().norm()) for w in base.values())
    factors,solver = compile_routed_down(ids[8:24],c[8:24],a[8:24],target[:,8:24],
             num_experts=256,selected_experts=[0,1],norm_cap=cap,preservation_bases=protected)
    patches,report,actual = {},{},{}
    for e,(r,x) in factors.items():
        patch,rep = create_slice_patch(base[e],r,x,relative_cap=.01)
        path = out/f"expert-{e}.safetensors"
        save_file(patch,str(path))
        cold = load_file(str(path))
        edited = replay_slice(base[e],cold,rep)
        restored = replay_slice(edited,cold,rep,reverse=True)
        if slice_sha256(restored)!=slice_sha256(base[e]):
            raise ValueError("byte-exact expert restoration failed")
        actual[e] = edited.double()-base[e].double()
        patches[e] = dict(tensor=PREFIX+"down_proj",expert=e,payload=path.name,
                          payload_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          restoration_exact=True,**rep)
    # Independent forward subtraction of original/edited matrices vs measured deltas.
    direct = torch.zeros_like(target)
    predicted = torch.zeros_like(target)
    for e in (0,1):
        edited = (base[e].double()+actual[e])
        direct += c[:,e].unsqueeze(0)*(F.linear(a[:,e],edited)-F.linear(a[:,e],base[e].double())).T
        predicted += c[:,e].unsqueeze(0)*(actual[e]@a[:,e].T)
    parity = float((direct-predicted).abs().max())
    def error(start,end):
        return float((direct[:,start:end]-target[:,start:end]).norm()
                     /target[:,start:end].norm().clamp_min(1e-30))
    report = dict(verdict="LOCAL_SLICE_DIAGNOSTIC",model=MODEL,revision=REVISION,
                  payload_bytes=sum(r["bytes"] for r in records),patches=patches,solver=solver,
                  forward_parity_max_abs=parity,fit_relative_error=error(8,24),
                  test_relative_error=error(24,32),protected_output_norm=float(direct[:,:8].norm()),
                  actual_joint_norm=math.hypot(*[float(x.norm()) for x in actual.values()]),
                  synthetic_inputs=True,synthetic_routes=True,behavior_certified=False)
    gates = dict(parity=parity<=1e-8,nonzero=all(p["changed_elements"]>0 for p in patches.values()),
                 represented_cap=solver["joint_norm"]<=cap,
                 actual_expert_caps=all(p["actual_relative_norm"]<=.01 for p in patches.values()),
                 exact_restore=all(p["restoration_exact"] for p in patches.values()),
                 fit_recovery=report["fit_relative_error"]<=.25)
    report["gates"] = gates
    if not all(gates.values()):
        report["verdict"]="NOT_SUPPORTED"
    dump(out/"summary.json",report)
    print(json.dumps(report,indent=2),flush=True)
    return 0 if all(gates.values()) else 1


if __name__=="__main__":
    raise SystemExit(main())

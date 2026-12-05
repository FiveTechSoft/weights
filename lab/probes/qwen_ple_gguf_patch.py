"""Read official Q6_K GGUF PLE rows remotely and construct reversible Q8_0 row patches.
No full model download, no checkpoint write, no inference. BF16 synthetic target
is a plumbing test, not a knowledge or capability improvement.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from gguf import GGMLQuantizationType as QT
from gguf.quants import quantize, dequantize
from safetensors import safe_open

from engine import weight_diff as wd
from lab.probes.qwen_arch_audit import Budget, MIB, read_json
from lab.probes.qwen_ple_overlay import PATTERN, ROWS, DIM
from lab.probes.qwen_ple_addresses import REV

GGUF_REPO = "ggml-org/Qwen4-35B-A3B-GGUF"
FILE = "Qwen4-35B-A3B-Q6_K.gguf"
TENSOR = "per_layer_token_embd.weight"
QTYPE = QT.Q8_0
ROW_BYTES = DIM // 32 * 34
FORMATS = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}

class Header:
    def __init__(self, data):
        self.data, self.pos = data, 0
    def take(self, n):
        if n < 0 or self.pos+n > len(self.data):
            raise EOFError("GGUF header exceeds downloaded prefix")
        b = self.data[self.pos:self.pos+n]
        self.pos += n
        return b
    def number(self, fmt):
        return struct.unpack("<"+fmt, self.take(struct.calcsize("<"+fmt)))[0]
    def string(self, retain=True):
        n = self.number("Q")
        b = self.take(n)
        return b.decode("utf-8") if retain else None
    def value(self, kind, retain):
        if kind in FORMATS:
            return self.number(FORMATS[kind])
        if kind == 8:
            return self.string(retain)
        if kind != 9:
            raise ValueError("unsupported GGUF metadata type")
        typ, n = self.number("I"), self.number("Q")
        if n > 10_000_000 or typ == 9:
            raise ValueError("unsupported GGUF array")
        if not retain and typ in FORMATS:
            self.take(n*struct.calcsize("<"+FORMATS[typ]))
            return None
        if not retain:
            for _ in range(n):
                self.value(typ, False)
            return None
        if n > 4096:
            raise ValueError("unexpected retained array size")
        return [self.value(typ, True) for _ in range(n)]

def parse_header(data):
    h = Header(data)
    if h.take(4) != b"GGUF" or h.number("I") != 3:
        raise ValueError("expected little-endian GGUF v3")
    nt, nm = h.number("Q"), h.number("Q")
    if nt > 100000 or nm > 100000:
        raise ValueError("unexpected GGUF counts")
    meta = {}
    for _ in range(nm):
        key, kind = h.string(), h.number("I")
        keep = key in ("general.architecture","general.alignment","split.count") or key.startswith("qwen4exp.ple.")
        val = h.value(kind, keep)
        if keep:
            meta[key] = val
    tensors = {}
    for _ in range(nt):
        name, n = h.string(), h.number("I")
        if not 1 <= n <= 4 or name in tensors:
            raise ValueError("invalid tensor info")
        shape = [h.number("Q") for _ in range(n)]
        typ, off = h.number("I"), h.number("Q")
        tensors[name] = (shape,typ,off)
    align = meta.get("general.alignment",32)
    if not isinstance(align,int) or align <= 0 or align > 4096 or align & (align-1):
        raise ValueError("invalid alignment")
    start = (h.pos+align-1)//align*align
    if start > len(data):
        raise EOFError("incomplete header alignment")
    return meta, tensors, start

def sha(b):
    return hashlib.sha256(b).hexdigest()

def metrics(delta, actual):
    d, a = float(np.linalg.norm(delta)), float(np.linalg.norm(actual))
    if not d or not a:
        raise ValueError("zero delta")
    return {"cosine": float(np.vdot(delta,actual))/(d*a),
            "norm_ratio": a/d, "relative_error": float(np.linalg.norm(actual-delta))/d}

def qrow(x):
    return np.ascontiguousarray(quantize(x.reshape(1,DIM),QTYPE)).reshape(-1)

def dqrow(raw):
    return dequantize(np.frombuffer(raw,dtype=np.uint8).reshape(1,ROW_BYTES),QTYPE).reshape(DIM)

def run(args):
    addresses = json.loads(args.addresses.read_text())
    if addresses["revision"] != REV:
        raise ValueError("wrong BF16 revision")
    info = read_json("https://huggingface.co/api/models/"+GGUF_REPO)
    rev = info["sha"]
    budget = Budget(112*MIB)
    fetch = wd.hf_fetch(GGUF_REPO,rev,retries=1,meter=budget)
    for n in (16*MIB,32*MIB,64*MIB):
        try:
            meta,tensors,start = parse_header(fetch(FILE,0,n-1))
            break
        except EOFError:
            continue
    else:
        raise ValueError("header exceeds 64 MiB")
    if meta.get("general.architecture")!="qwen4exp" or meta.get("split.count",1)!=1:
        raise ValueError("unexpected model architecture or split")
    for key, source in (("layer_multipliers","multipliers"),("head_offsets","offsets"),("head_vocab_sizes","sizes")):
        if meta.get("qwen4exp.ple."+key)!=addresses[source]:
            raise ValueError("GGUF/HF address metadata mismatch: "+key)
    shape,typ,offset = tensors[TENSOR]
    if shape!=[DIM,ROWS*128] or typ!=int(QTYPE):
        raise ValueError(f"unexpected PLE GGUF geometry: {shape}, {typ}")
    table = start+offset
    changes = []
    d_target,d_actual,d_placebo = [],[],[]
    rng=np.random.default_rng(20261205)
    with safe_open(str(args.overlay),framework="pt",device="cpu") as f:
        m=f.metadata()
        if m["revision"]!=REV:
            raise ValueError("wrong overlay revision")
        manifest=json.loads(m["rows"])
        if not 0<len(manifest)<=16:
            raise ValueError("invalid overlay size")
        seen=set()
        for i,r in enumerate(manifest):
            match=PATTERN.fullmatch(r["tensor"])
            if not match or not 0<=int(match.group(1))<128 or not 0<=r["row"]<ROWS:
                raise ValueError("invalid row coordinates")
            addr=int(match.group(1))*ROWS+r["row"]
            if addr in seen:
                raise ValueError("duplicate row")
            seen.add(addr)
            off=table+addr*ROW_BYTES
            raw=fetch(FILE,off,off+ROW_BYTES-1)
            old=f.get_tensor(f"old_{i}").float().numpy()
            new=f.get_tensor(f"new_{i}").float().numpy()
            if old.shape!=(DIM,) or new.shape!=(DIM,) or not np.isfinite(old).all() or not np.isfinite(new).all():
                raise ValueError("invalid overlay data")
            base=dqrow(raw)
            source_error=float(np.linalg.norm(base-old)/np.linalg.norm(old))
            if source_error>0.02:
                raise ValueError(f"GGUF/HF row mismatch {addr}: {source_error}")
            d=new-old
            # Preserve the actual official GGUF base (not a re-quantized substitute).
            edited=qrow(base+d).tobytes()
            actual=dqrow(edited)-base
            # Same rows, equal raw intended norm and orthogonal random direction.
            p=rng.standard_normal(DIM).astype(np.float32)
            p-=d*(np.dot(p,d)/np.dot(d,d))
            p*=np.linalg.norm(d)/np.linalg.norm(p)
            placebo=qrow(base+p).tobytes()
            d_target.append(d);d_actual.append(actual);d_placebo.append(dqrow(placebo)-base)
            changes.append({"address":addr,"offset":off,"source_error":source_error,
                            "reference_quant_bytes_equal":raw==qrow(old).tobytes(),
                            "old_sha256":sha(raw),"old_hex":raw.hex(),
                            "edit_hex":edited.hex(),"placebo_hex":placebo.hex()})
    target=np.concatenate(d_target);actual=np.concatenate(d_actual);placebo=np.concatenate(d_placebo)
    fidelity=metrics(target,actual)
    placebo_metrics=metrics(actual,placebo)
    # Gates fixed before remote execution. A failure is an audit result, not a usable patch.
    passed=fidelity["cosine"]>=0.90 and 0.8<=fidelity["norm_ratio"]<=1.2 and abs(placebo_metrics["cosine"])<=0.2 and 0.8<=placebo_metrics["norm_ratio"]<=1.2
    result={"status":"verified_byte_patch" if passed else "rejected",
            "source_repo":GGUF_REPO,"source_revision":rev,"source_file":FILE,"bf16_revision":REV,
            "tensor":TENSOR,"shape":shape,"row_bytes":ROW_BYTES,"table_offset":table,
            "fidelity":fidelity,"placebo_vs_edit":placebo_metrics,"rows":changes,
            "range_bytes_charged":budget.used,
            "scope":"remote actual GGUF byte overlay only; synthetic target, no behavioral test"}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="rows"}),flush=True)
    print("row_source_errors",json.dumps([r["source_error"] for r in changes]),flush=True)
    if not passed:
        raise RuntimeError("GGUF patch fidelity/placebo gate failed")

def self_test():
    def s(x):
        b=x.encode();return struct.pack("<Q",len(b))+b
    data=b"GGUF"+struct.pack("<IQQ",3,1,1)+s("general.architecture")+struct.pack("<I",8)+s("qwen4exp")
    data+=s(TENSOR)+struct.pack("<IQQIQ",2,DIM,ROWS*128,int(QTYPE),0)
    data+=bytes((-len(data))%32)
    meta,t,start=parse_header(data)
    assert meta["general.architecture"]=="qwen4exp" and t[TENSOR]==([DIM,ROWS*128],int(QTYPE),0) and start==len(data)
    x=np.linspace(-1,1,DIM,dtype=np.float32)
    raw=qrow(x).tobytes()
    assert len(raw)==ROW_BYTES and np.linalg.norm(dqrow(raw)-x)/np.linalg.norm(x)<0.02
    print("GGUF header and Q8_0 row self-tests passed")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--overlay",type=Path,default=Path("qwen_ple_overlay.safetensors"))
    p.add_argument("--addresses",type=Path,default=Path("qwen_ple_patch.addresses.json"))
    p.add_argument("--out",type=Path,default=Path("qwen_ple_gguf_patch.json"))
    args=p.parse_args()
    self_test()
    if not args.self_test:
        run(args)

if __name__=="__main__":
    main()

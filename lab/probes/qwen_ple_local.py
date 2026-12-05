"""Bind a reversible BF16 PLE overlay to an existing local Qwen4 GGUF.
Exact source-row identity and hash layout required. Never writes model files.
"""
import json
import re
import hashlib
from pathlib import Path
import torch
from safetensors import safe_open
from lab.probes.qwen_ple_gguf_patch import parse_header, TENSOR
from lab.probes.qwen_ple_overlay import PATTERN, ROWS, DIM
from lab.probes.qwen_ple_addresses import REV

def resolve_shards(first):
    first=Path(first)
    m=re.fullmatch(r"(.*)-(\d{5})-of-(\d{5})\.gguf",first.name)
    if not m:
        return [first]
    prefix,idx,count=m.groups()
    if int(idx)!=1 or not 1<=int(count)<=16:
        raise ValueError("pass first shard of complete model")
    files=[first.parent/f"{prefix}-{i:05d}-of-{int(count):05d}.gguf" for i in range(1,int(count)+1)]
    if not all(x.is_file() for x in files):
        raise ValueError("missing model shard")
    return files

def locate_table(files):
    found=[]
    first_meta=None
    for i,f in enumerate(files):
        with f.open("rb") as h:
            meta,tensors,start=parse_header(h.read(64*1024*1024))
        if i==0:
            first_meta=meta
        if meta.get("general.architecture","qwen4exp")!="qwen4exp" or meta.get("split.count",1)!=len(files):
            raise ValueError("architecture or split metadata mismatch")
        if len(files)>1 and meta.get("split.no")!=i:
            raise ValueError("wrong split number")
        if TENSOR in tensors:
            shape,typ,offset=tensors[TENSOR]
            found.append((f,shape,typ,start+offset))
    if first_meta.get("general.architecture")!="qwen4exp" or len(found)!=1:
        raise ValueError("expected Qwen4 and exactly one PLE table")
    return first_meta,found[0]

def raw(x):
    return bytes(x.contiguous().view(torch.uint8).tolist())

def digest(x):
    return hashlib.sha256(raw(x)).hexdigest()

def local_bf16_patch(files, overlay, evidence):
    meta,(table,shape,typ,offset)=locate_table(files)
    for key,source in (("layer_multipliers","multipliers"),("head_offsets","offsets"),("head_vocab_sizes","sizes")):
        if meta.get("qwen4exp.ple."+key)!=evidence[source]:
            raise ValueError("hash metadata mismatch: "+key)
    if evidence["revision"]!=REV or shape!=[DIM,ROWS*128] or typ!=30:
        raise ValueError("expected native BF16 PLE geometry and pinned evidence")
    rng=torch.Generator().manual_seed(20261205)
    changes=[]; ds=[]; ps=[]; olds=[]; seen=set()
    with safe_open(str(overlay),framework="pt",device="cpu") as f, table.open("rb") as h:
        m=f.metadata()
        if m["revision"]!=REV:
            raise ValueError("overlay revision mismatch")
        rows=json.loads(m["rows"])
        if not 0<len(rows)<=16:
            raise ValueError("invalid row count")
        for i,r in enumerate(rows):
            match=PATTERN.fullmatch(r["tensor"])
            if not match or not 0<=int(match.group(1))<128 or not 0<=r["row"]<ROWS:
                raise ValueError("invalid overlay coordinate")
            addr=int(match.group(1))*ROWS+r["row"]
            if addr in seen:
                raise ValueError("duplicate row")
            seen.add(addr)
            off=offset+addr*DIM*2
            old,new=f.get_tensor(f"old_{i}"),f.get_tensor(f"new_{i}")
            if old.shape!=(DIM,) or new.shape!=(DIM,) or old.dtype!=torch.bfloat16 or new.dtype!=torch.bfloat16 or not torch.isfinite(old).all() or not torch.isfinite(new).all():
                raise ValueError("invalid BF16 overlay")
            if digest(old)!=r["old_sha256"] or digest(new)!=r["new_sha256"]:
                raise ValueError("overlay checksum mismatch")
            h.seek(off)
            if h.read(DIM*2)!=raw(old):
                raise ValueError("local GGUF row differs from original BF16")
            d=new.float()-old.float()
            if d.norm()==0:
                raise ValueError("zero row delta")
            p=torch.randn(DIM,generator=rng)
            p-=d*(p@d)/(d@d)
            p*=d.norm()/p.norm()
            placebo=(old.float()+p).to(torch.bfloat16)
            ds.append(d);ps.append(placebo.float()-old.float());olds.append(old.float())
            changes.append({"address":addr,"offset":off,"old_sha256":digest(old),"old_hex":raw(old).hex(),
                            "edit_hex":raw(new).hex(),"placebo_hex":raw(placebo).hex()})
    d,p,old=torch.cat(ds),torch.cat(ps),torch.cat(olds)
    ratio=float(p.norm()/d.norm()); cosine=float(torch.dot(d,p)/(d.norm()*p.norm()))
    if not .8<=ratio<=1.2 or abs(cosine)>.2 or not 0<float(d.norm()/old.norm())<=.05:
        raise ValueError("matched placebo or delta budget gate failed")
    return {"status":"verified_byte_patch","source_revision":"local BF16 rows exact to "+REV,
            "bf16_revision":REV,"source_files":[x.name for x in files],"source_file":table.name,
            "shape":shape,"row_bytes":DIM*2,"table_offset":offset,"rows":changes,
            "placebo_vs_edit":{"norm_ratio":ratio,"cosine":cosine},
            "scope":"local exact BF16 row overlay; not full checkpoint identity"}

def self_test():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/"test-00001-of-00002.gguf"
        p.touch()
        try:
            resolve_shards(p)
        except ValueError:
            pass
        else:
            raise AssertionError("missing shard accepted")
        q=p.with_name("test-00002-of-00002.gguf")
        q.touch()
        assert resolve_shards(p)==[p,q]
    print("local shard discovery tests passed")

if __name__=="__main__":
    self_test()

"""Exact compact C6 token-pattern address; no model write or semantic claim."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import struct
import zipfile

import numpy as np
import torch
import torch.nn.functional as F


def bits(ids,n):
    return (((ids.unsqueeze(-1)>>torch.arange(n,device=ids.device))&1)*2-1).float()


def compile_bits(patterns,vocab):
    if vocab<2 or not patterns or any(not p or min(p)<0 or max(p)>=vocab for p in patterns):
        raise ValueError("invalid patterns")
    if len(set(map(tuple,patterns)))!=len(patterns):
        raise ValueError("duplicate pattern")
    n=(vocab-1).bit_length()
    width=max(map(len,patterns))
    conv=torch.zeros(len(patterns),n,width)
    for i,p in enumerate(patterns):
        conv[i,:,width-len(p):]=bits(torch.tensor(p),n).T
    return dict(conv=conv,bias=torch.tensor([1.-n*len(p) for p in patterns]))


def address(ids,p):
    x=bits(ids,p["conv"].shape[1]).transpose(1,2)
    return F.relu(F.conv1d(F.pad(x,(p["conv"].shape[-1]-1,0)),p["conv"],p["bias"])).amax(-1)


def self_test():
    patterns=[[2,3],[4,2,5],[6]]
    p=compile_bits(patterns,8)
    count=0
    for length in (1,2,3):
        for seq in itertools.product(range(8),repeat=length):
            expected=[float(any(list(seq[j:j+len(q)])==q for j in range(len(seq)-len(q)+1)))
                      for q in patterns]
            assert torch.equal(address(torch.tensor([seq]),p),torch.tensor([expected]))
            count+=1
    print("C2W_COMPACT_ADDRESS_SELF_TEST",count)


def audit(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!="b5d9805cfc541785f2bf6f45be16c7ad4c1e948288a99fbd1417673876147a69":
        raise ValueError("unexpected C6 artifact")
    with zipfile.ZipFile(path) as z:
        raw=z.read("compiled.safetensors")
        manifest=json.loads(z.read("manifest.json"))
    if hashlib.sha256(raw).hexdigest()!="ce3f41bb6079ab020bce7eff2fee4045d00e17553b733072328c5b856ab4cb6d":
        raise ValueError("checkpoint mismatch")
    n=struct.unpack("<Q",raw[:8])[0]
    header=json.loads(raw[8:8+n])
    data=memoryview(raw)[8+n:]
    def tensor(k):
        t=header[k]
        lo,hi=t["data_offsets"]
        if t["dtype"]!="F32":
            raise ValueError("unexpected dtype")
        return torch.from_numpy(np.frombuffer(data[lo:hi],dtype="<f4").copy().reshape(t["shape"]))
    dense={k:tensor(k) for k in ("embedding","conv","bias")}
    patterns=manifest["patterns"]
    vocab=dense["embedding"].shape[0]
    p=compile_bits(patterns,vocab)
    width=p["conv"].shape[-1]
    cases=0
    def check(ids):
        nonlocal cases
        x=torch.tensor([ids])
        v=F.embedding(x,dense["embedding"]).transpose(1,2)
        ref=F.relu(F.conv1d(F.pad(v,(width-1,0)),dense["conv"],dense["bias"])).amax(-1)
        if not torch.equal(ref,address(x,p)):
            raise ValueError("address mismatch")
        cases+=1
    for row in manifest["rows"]:
        check(row["bare"])
    for pattern in patterns:
        for i,t in enumerate(pattern):
            for bit in range(p["conv"].shape[1]):
                value=t^(1<<bit)
                if value<vocab:
                    ids=pattern.copy()
                    ids[i]=value
                    check(ids)
        check(pattern)
    print("C2W_COMPACT_ADDRESS_AUDIT",cases,
          sum(x.numel() for x in dense.values()),sum(x.numel() for x in p.values()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--audit-c6",type=Path)
    args=parser.parse_args()
    if args.self_test:
        self_test()
    elif args.audit_c6:
        audit(args.audit_c6)
    else:
        parser.error("provide --self-test or --audit-c6")


if __name__=="__main__":
    main()

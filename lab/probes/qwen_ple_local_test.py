"""CPU-only synthetic integration test of local BF16 GGUF binding and rollback.
Does not run Qwen4 or demonstrate behavioral effects.
"""
import json
from pathlib import Path
import struct
import tempfile
from unittest.mock import patch
import torch
from safetensors.torch import save_file
from lab.probes import qwen_ple_local as local
from lab.probes.qwen_ple_causal import validate, switch

def string(s):
    b=s.encode()
    return struct.pack("<Q",len(b))+b

def header(part, tensor, shape, evidence):
    kv=[string("general.architecture")+struct.pack("<I",8)+string("qwen4exp"),
        string("split.count")+struct.pack("<II",4,2),
        string("split.no")+struct.pack("<II",4,part)]
    for key,source in (("layer_multipliers","multipliers"),("head_offsets","offsets"),("head_vocab_sizes","sizes")):
        values=evidence[source]
        kv.append(string("qwen4exp.ple."+key)+struct.pack("<IIQ",9,10,len(values))+
                  struct.pack("<"+"Q"*len(values),*values))
    data=b"GGUF"+struct.pack("<IQQ",3,1,len(kv))+b"".join(kv)
    data+=string(tensor)+struct.pack("<I",len(shape))+struct.pack("<"+"Q"*len(shape),*shape)+struct.pack("<IQ",30,0)
    return data+bytes((-len(data))%32)

def main():
    local.self_test()
    with tempfile.TemporaryDirectory() as tmp, patch.object(local,"ROWS",4):
        root=Path(tmp)
        f0=root/"test-00001-of-00002.gguf"
        f1=root/"test-00002-of-00002.gguf"
        ev={"revision":local.REV,"multipliers":[3,5,7],"offsets":[0,128],"sizes":[128,384]}
        f0.write_bytes(header(0,"dummy.weight",[128,1],ev)+bytes(256))
        h=header(1,local.TENSOR,[128,512],ev)
        table=torch.ones(512,128,dtype=torch.bfloat16)
        f1.write_bytes(h+local.raw(table.flatten()))
        before=f1.read_bytes()
        old=table[5].clone()
        new=(old.float()+torch.linspace(-.025,.025,128)).to(torch.bfloat16)
        manifest=[{"tensor":local.PREFIX+"ngram_embedding.shard_1.weight" if hasattr(local,"PREFIX") else
                   "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight",
                   "row":1,"old_sha256":local.digest(old),"new_sha256":local.digest(new)}]
        overlay=root/"overlay.safetensors"
        save_file({"old_0":old,"new_0":new},str(overlay),metadata={"revision":local.REV,"rows":json.dumps(manifest)})
        files=local.resolve_shards(f0)
        bound=local.local_bf16_patch(files,overlay,ev)
        assert bound["source_file"]==f1.name and bound["row_bytes"]==256
        validate(f1,bound)
        assert f1.read_bytes()==before
        copy=root/"copy.gguf"
        copy.write_bytes(before)
        switch(copy,bound["rows"],"old_hex","edit_hex")
        off=bound["rows"][0]["offset"]
        got=copy.read_bytes()
        assert got[:off]==before[:off] and got[off+256:]==before[off+256:]
        assert got[off:off+256]==local.raw(new)
        switch(copy,bound["rows"],"edit_hex","old_hex")
        assert copy.read_bytes()==before
        bad=dict(ev,multipliers=[3,5,9])
        try:
            local.local_bf16_patch(files,overlay,bad)
        except ValueError:
            pass
        else:
            raise AssertionError("incorrect hash metadata accepted")
        with f1.open("r+b") as f:
            f.seek(off);f.write(bytes(256))
        try:
            local.local_bf16_patch(files,overlay,ev)
        except ValueError:
            pass
        else:
            raise AssertionError("incorrect source row accepted")
    print("synthetic two-shard BF16 binding, isolated write, rollback and mismatch rejection passed")

if __name__=="__main__":
    main()

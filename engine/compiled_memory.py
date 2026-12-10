"""Read-only, source-bound tensor extension for exact token-addressed factual memory.

Not native weight surgery. The caller must compute features from the bound
checkpoint: normalized layer-20 output and final base logits. No text router.
"""
import hashlib
from pathlib import Path
import re

import torch
import torch.nn.functional as F


def sha_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


class CompiledMemory:
    def __init__(self, tensors, *, vocab_size, hidden_size, expected_source_sha256, actual_source_sha256):
        if (not isinstance(expected_source_sha256,str)
                or not re.fullmatch(r"[0-9a-f]{64}",expected_source_sha256)
                or expected_source_sha256!=actual_source_sha256):
            raise ValueError("base fingerprint mismatch")
        if type(vocab_size) is not int or vocab_size<2 or type(hidden_size) is not int or hidden_size<1:
            raise ValueError("invalid base dimensions")
        if set(tensors)!={"conv","bias","relation","hidden_A"}:
            raise ValueError("single-world tensor keys required")
        p={k:v.detach().clone().contiguous() for k,v in tensors.items()}
        if any(v.device.type!="cpu" or v.dtype!=torch.float32 or not torch.isfinite(v).all() for v in p.values()):
            raise ValueError("finite CPU FP32 tensors required")
        c,b,r,h=(p[k] for k in ("conv","bias","relation","hidden_A"))
        n=(vocab_size-1).bit_length()
        if (c.ndim!=3 or not c.shape[0] or c.shape[1]!=n or not c.shape[2]
                or b.shape!=(c.shape[0],) or r.shape!=(hidden_size,)
                or h.shape!=(c.shape[0],hidden_size)):
            raise ValueError("incompatible compiled memory shapes")
        # Validate a contiguous, right-aligned signed binary pattern per row.
        patterns=[]
        for i,row in enumerate(c):
            active=(row!=0).any(dim=0)
            length=int(active.sum())
            if not length or not active[-length:].all() or active[:-length].any():
                raise ValueError("invalid address support")
            block=row[:,-length:]
            if not ((block==1)|(block==-1)).all() or float(b[i])!=1-n*length:
                raise ValueError("invalid binary address pattern")
            code=((block.T.long()+1)//2)@(1<<torch.arange(n,dtype=torch.long))
            if (code>=vocab_size).any():
                raise ValueError("address token outside vocabulary")
            patterns.append(tuple(code.tolist()))
        if len(set(patterns))!=len(patterns):
            raise ValueError("duplicate address")
        self._p=p
        self.vocab_size=vocab_size
        self.hidden_size=hidden_size
        self.source_sha256=expected_source_sha256

    @classmethod
    def load(cls,path,*,expected_sha256,**kwargs):
        from safetensors.torch import load_file
        before=sha_file(path)
        if before!=expected_sha256:
            raise ValueError("compiled file digest mismatch")
        tensors=load_file(str(path),device="cpu")
        if sha_file(path)!=before:
            raise ValueError("compiled file changed during load")
        return cls(tensors,**kwargs)

    @torch.inference_mode()
    def apply(self,ids,relation,base,lm_head_weight):
        if (ids.ndim!=2 or not ids.shape[0] or not ids.shape[1] or ids.dtype!=torch.long
                or ids.device.type!="cpu" or int(ids.min())<0 or int(ids.max())>=self.vocab_size):
            raise ValueError("invalid input token IDs")
        if (relation.shape!=(ids.shape[0],self.hidden_size)
                or base.shape!=(ids.shape[0],self.vocab_size)
                or lm_head_weight.shape!=(self.vocab_size,self.hidden_size)
                or any(v.device.type!="cpu" or v.dtype!=torch.float32 for v in (relation,base,lm_head_weight))
                or not torch.isfinite(relation).all() or not torch.isfinite(base).all()):
            raise ValueError("incompatible base inference features")
        p=self._p
        n=p["conv"].shape[1]
        x=((((ids.unsqueeze(-1)>>torch.arange(n))&1)*2-1).float()).transpose(1,2)
        hit=F.relu(F.conv1d(F.pad(x,(p["conv"].shape[-1]-1,0)),p["conv"],p["bias"])).amax(-1)
        active=hit*(hit.sum(-1,keepdim=True)==1)*(relation@p["relation"]>0).unsqueeze(-1)
        scores=base+F.linear(active@p["hidden_A"],lm_head_weight)
        if not torch.isfinite(scores).all():
            raise ValueError("nonfinite compiled output")
        if not torch.equal(scores[~active.any(-1)],base[~active.any(-1)]):
            raise RuntimeError("inactive output changed")
        return scores,active

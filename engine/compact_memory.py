"""Read-only single-world C2W inference, not a native HF/GGUF weight patch.

Requires a separately supplied, verified compact_A.safetensors and the exact
Qwen2.5-0.5B recipient. Single unpadded prompt, next-token logits only.
"""
import argparse
import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F

MODEL = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
SOURCE_SHA = "584b7f1a6bceda4d1f8e5d8c0dd26832a74366e5ef4445598c784ea42884419a"
VOCAB = 151936
HIDDEN = 896
TENSORS = {"conv", "bias", "relation", "hidden_A"}


class CompactMemory(torch.nn.Module):
    """Fixed bit-coded exact address and one learned relation gate."""
    def __init__(self, tensors):
        super().__init__()
        if set(tensors) != TENSORS:
            raise ValueError("single-world tensor keys required")
        p = tensors
        conv = p["conv"]
        if conv.ndim != 3 or conv.shape[1] != 18:
            raise ValueError("invalid address convolution")
        n, _, width = conv.shape
        if n < 1 or width < 1:
            raise ValueError("empty address")
        shapes = {"bias": (n,), "relation": (HIDDEN,), "hidden_A": (n,HIDDEN)}
        for name,value in p.items():
            if (value.dtype != torch.float32 or value.device.type != "cpu"
                    or not torch.isfinite(value).all()
                    or (name in shapes and tuple(value.shape) != shapes[name])):
                raise ValueError(f"invalid memory tensor: {name}")
        # A filter is right-aligned, each used token has eighteen signed bits.
        if not ((conv == -1) | (conv == 0) | (conv == 1)).all():
            raise ValueError("non-binary address coefficients")
        used = conv.abs().sum(1)
        if not ((used == 0) | (used == 18)).all():
            raise ValueError("partial token bit filter")
        for i in range(n):
            length = int((used[i] == 18).sum())
            if not length or (used[i,:width-length] != 0).any() or (used[i,width-length:] != 18).any():
                raise ValueError("address must be right aligned")
            if float(p["bias"][i]) != 1-18*length:
                raise ValueError("address bias mismatch")
            bits=(conv[i,:,width-length:]>0).long()
            token_ids=(bits*(1<<torch.arange(18))[:,None]).sum(0)
            if (token_ids>=VOCAB).any():
                raise ValueError("address token outside vocabulary")
        for name,value in p.items():
            self.register_buffer(name,value.detach().clone().contiguous())

    @classmethod
    def load(cls, path, expected_sha256):
        from safetensors.torch import load
        raw=Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=expected_sha256:
            raise ValueError("memory checkpoint SHA256 mismatch")
        return cls(load(raw)).eval()

    @torch.inference_mode()
    def edit_logits(self, ids, relation, base, output_weight):
        if (ids.ndim!=2 or ids.shape[0]!=1 or not ids.shape[1] or ids.dtype!=torch.long
                or ids.device.type!="cpu" or (ids<0).any() or (ids>=VOCAB).any()):
            raise ValueError("single nonempty CPU token sequence required")
        if (relation.shape!=(1,HIDDEN) or base.shape!=(1,VOCAB)
                or output_weight.shape!=(VOCAB,HIDDEN)):
            raise ValueError("recipient dimensions")
        if any(v.dtype!=torch.float32 or v.device.type!="cpu" for v in (relation,base,output_weight)):
            raise ValueError("CPU FP32 required")
        if not torch.isfinite(relation).all() or not torch.isfinite(base).all():
            raise ValueError("nonfinite model output")
        bits=(((ids.unsqueeze(-1)>>torch.arange(18))&1)*2-1).float().transpose(1,2)
        hit=F.relu(F.conv1d(F.pad(bits,(self.conv.shape[-1]-1,0)),self.conv,self.bias)).amax(-1)
        active=hit*(hit.sum(-1,keepdim=True)==1)*(relation@self.relation>0).unsqueeze(-1)
        if not active.any():
            return base.clone(),active
        result=base+F.linear(active@self.hidden_A,output_weight)
        if not torch.isfinite(result).all():
            raise ValueError("nonfinite edited logits")
        return result,active


def load_recipient(root):
    from engine.repair_patch import model_id
    from transformers import AutoModelForCausalLM,AutoTokenizer
    if model_id(Path(root))!=SOURCE_SHA:
        raise ValueError("recipient fingerprint mismatch")
    tok=AutoTokenizer.from_pretrained(str(root),local_files_only=True,use_fast=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,
              trust_remote_code=False,dtype=torch.float32,attn_implementation="eager").eval()
    if (model.config.model_type!="qwen2" or model.config.num_hidden_layers!=24
            or model.config.hidden_size!=HIDDEN or model.config.vocab_size!=VOCAB):
        raise ValueError("recipient configuration mismatch")
    return tok,model


@torch.inference_mode()
def next_logits(model,memory,ids):
    if model.training:
        raise ValueError("eval model required")
    if not ids or any(type(i) is not int or not 0 <= i < VOCAB for i in ids):
        raise ValueError("invalid input token sequence")
    x=torch.tensor([ids],dtype=torch.long)
    result=model(input_ids=x,attention_mask=torch.ones_like(x),
                 position_ids=torch.arange(x.shape[1]).unsqueeze(0),
                 use_cache=False,output_hidden_states=True,return_dict=True)
    rel=F.normalize(result.hidden_states[21][:,-1].float(),dim=-1)
    return memory.edit_logits(x,rel,result.logits[:,-1].float(),model.lm_head.weight)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True,type=Path,help="local pinned recipient snapshot")
    parser.add_argument("--memory",required=True,type=Path)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--prompt",required=True)
    args=parser.parse_args()
    torch.set_num_threads(4)
    memory=CompactMemory.load(args.memory,args.sha256)
    tok,model=load_recipient(args.model)
    ids=tok.encode(args.prompt,add_special_tokens=False)
    if not ids:
        parser.error("nonempty tokenized prompt required")
    logits,active=next_logits(model,memory,ids)
    print(tok.decode([int(logits.argmax())]))
    print("memory_active",bool(active.any()))


if __name__=="__main__":
    main()

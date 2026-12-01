"""Phase II: observe how language structure emerges across the reference trajectory.

Reads reference checkpoints (step 500..4000) and measures, at a fixed prompt:
  - attention entropy per layer/head (peaked vs diffuse)
  - residual-stream norm per block
  - attention distance (mean attention index)
  - MLP pre/post statistics
  - embedding spread over vocab
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

R = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(R))
from engine.nanogpt_runtime import GPTConfig, NanoGPT

OUT = Path(__file__).resolve().parent
CFG = GPTConfig(block_size=256, vocab_size=65, n_layer=4, n_head=4, n_embd=256, d_ff=1024, bias=False, dropout=0.0)

def load_ckpt(path):
    from safetensors.torch import load_file
    rt = NanoGPT(CFG, seed=42)
    sd = load_file(str(path))
    rt.model.load_state_dict(sd, strict=True)
    rt.model.eval()
    return rt

def encode_text(rt, text):
    vocab = sorted({b for b in text.encode("ascii","ignore")})
    # use the model's actual vocab via the corpus
    corpus = Path(R / "lab" / "data" / "shakespeare_char" / "input.txt").read_text(encoding="utf-8", errors="replace")
    data = corpus.encode("ascii","ignore").decode()
    raw = np.frombuffer(data.encode("ascii","ignore"), dtype=np.uint8).astype(np.int64)
    vocab = sorted(set(raw.tolist()))
    char_to_id = {b:i for i,b in enumerate(vocab)}
    ids = [char_to_id[b] for b in text.encode("ascii","ignore")]
    return torch.tensor(ids, dtype=torch.long).unsqueeze(0)

PROMPT = "The king of heaven\n"

@torch.no_grad()
def measure(rt, prompt_ids):
    """Captures attention and residual stats across the residual stream."""
    model = rt.model
    x = model.transformer.wte(prompt_ids)
    pos = torch.arange(0, prompt_ids.size(1)).unsqueeze(0)
    x = x + model.transformer.wpe(pos)
    x = model.transformer.drop(x)

    attn_ent, attn_dist, res_norm, mlp_rms, ln_rms = [], [], [], [], []
    for i, block in enumerate(model.transformer.h):
        a_norm = x.norm(dim=-1).mean().item()
        # attention internals
        B, T, C = x.size()
        ln = block.ln_1(x)
        q, k, v = block.attn.c_attn(ln).split(model.transformer.h[i].attn.n_embd, dim=2)
        n_head = block.attn.n_head
        k = k.view(B, T, n_head, C // n_head).transpose(1, 2)
        q = q.view(B, T, n_head, C // n_head).transpose(1, 2)
        v = v.view(B, T, n_head, C // n_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        T_ = att.size(-1)
        mask = torch.tril(torch.ones(T_, T_, device=att.device)).view(1, 1, T_, T_)
        att = att.masked_fill(mask == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        ent = -(att * (att + 1e-12).log()).sum(-1).mean().item()
        # mean attended position index (weighted by attention)
        pos_idx = torch.arange(T_, device=att.device).view(1, 1, 1, T_)
        dist = (att * pos_idx).sum(-1).mean().item()
        attn_ent.append(ent); attn_dist.append(dist)
        # residual after attention
        x = x + block.attn.c_proj((att @ v).transpose(1,2).contiguous().view(B,T,C))
        # mlp part
        x = x + block.mlp(block.ln_2(x))
        res_norm.append(x.norm(dim=-1).mean().item())
        # attention mask + mlp
        ln_rms.append(x.norm(dim=-1).mean().item())
    # embedding spread
    wte = model.transformer.wte.weight.detach()
    emb_spread = (wte.norm(dim=-1).mean().item(), (wte.mean(0).norm().item()))
    return {
        "attn_entropy": attn_ent, "attn_distance": attn_dist,
        "residual_norm": res_norm,
        "wte_norm_mean": emb_spread[0], "wte_center_norm": emb_spread[1],
    }

def main():
    prompt_ids = encode_text(None, PROMPT)
    steps = [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000]
    results = {}
    for s in steps:
        ckpt = R / "lab" / "nanowsp" / "reference" / f"checkpoint_step{s}.safetensors"
        rt = load_ckpt(ckpt)
        m = measure(rt, prompt_ids)
        results[s] = m
        print(f"step {s}: attn_ent={np.mean(m['attn_entropy']):.3f} attn_dist={np.mean(m['attn_distance']):.2f} res_norm={np.mean(m['residual_norm']):.2f} wte={m['wte_norm_mean']:.2f}")
    (OUT / "emergence_reference.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("wrote", OUT / "emergence_reference.json")

if __name__ == "__main__":
    main()

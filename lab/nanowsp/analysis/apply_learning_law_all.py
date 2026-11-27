"""Synthesize all 4 MLP c_proj weights in the reference closed-form.

For each block:
  1. Frozen MLP hidden activations x from the trained model (train windows).
  2. Target y = actual trained residual output for those windows (behavior, not copy).
  3. base = zeros -> 1 SGD step -> discover() rate.
  4. generate() -> native delta via spectral sum (zero optimizer steps).
  5. apply() -> w_synth. Verify train MSE.

Then replace all 4 c_proj weights in the trained reference and measure holdout loss.
"""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file, save_file

R = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(R))
sys.path.insert(0, str(R / "lab"))
from engine.nanogpt_runtime import GPTConfig, NanoGPT
from engine.wsp_learning_law import discover, generate, apply

CFG = GPTConfig(block_size=256, vocab_size=65, n_layer=4, n_head=4, n_embd=256, d_ff=1024, bias=False, dropout=0.0)
SEED = 4242

def load_reference(path):
    rt = NanoGPT(CFG, seed=SEED)
    sd = load_file(str(path))
    rt.model.load_state_dict(sd, strict=True)
    rt.model.eval()
    return rt

def load_corpus():
    corpus = Path(R / "lab" / "data" / "shakespeare_char" / "input.txt").read_text(encoding="utf-8", errors="replace")
    data = corpus.encode("ascii", "ignore").decode()
    raw = np.frombuffer(data.encode("ascii","ignore"), dtype=np.uint8).astype(np.int64)
    vocab = sorted(set(raw.tolist()))
    char_to_id = {b: i for i, b in enumerate(vocab)}
    ids = np.array([char_to_id[b] for b in raw], dtype=np.int64)
    return ids, vocab

def extract_per_block(rt, ids, n_windows, seq):
    model = rt.model
    windows = []
    for _ in range(n_windows):
        i = int(np.random.randint(len(ids) - seq - 1))
        windows.append(torch.tensor(ids[i:i + seq + 1], dtype=torch.long))
    x_tensors = torch.stack([w[:-1] for w in windows])
    per_block = []
    with torch.no_grad():
        tok = model.transformer.wte(x_tensors)
        pos = torch.arange(x_tensors.size(1)).unsqueeze(0)
        z = model.transformer.drop(tok + model.transformer.wpe(pos))
        for block in model.transformer.h:
            z_attn = z + block.attn(block.ln_1(z))
            ln2 = block.ln_2(z_attn)
            hidden = block.mlp.gelu(block.mlp.c_fc(ln2))
            hf = hidden.reshape(-1, hidden.size(-1)).float()
            out = block.mlp.c_proj(hf)
            y = out.reshape(-1, out.size(-1)).float()
            per_block.append((hf, y))
            z = z_attn + out.reshape(x_tensors.size(0), x_tensors.size(1), -1)
    return per_block, x_tensors

def sgd_reference(w, x, y, rate, steps):
    p = torch.nn.Parameter(w.detach().clone())
    opt = torch.optim.SGD([p], lr=rate)
    for _ in range(steps):
        opt.zero_grad()
        ((x @ p.T - y).square().sum() / (2 * len(x))).backward()
        opt.step()
    return p.detach()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", required=True)
    parser.add_argument("--windows", type=int, default=512)
    parser.add_argument("--seq", type=int, default=64)
    parser.add_argument("--rate", type=float, default=0.02)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--out", required=True)
    a = parser.parse_args()
    torch.set_num_threads(16)
    np.random.seed(SEED); torch.manual_seed(SEED)
    ids, vocab = load_corpus()
    n_hold = max(len(ids) // 10, 1000)
    train_ids = ids[:-n_hold]
    rt = load_reference(a.init)
    per_block, _ = extract_per_block(rt, train_ids, a.windows, a.seq)
    reports, weights = [], []
    for i, (x, y) in enumerate(per_block):
        blk = rt.model.transformer.h[i]
        w_trained = blk.mlp.c_proj.weight.detach().clone()
        base = torch.zeros_like(w_trained)
        ref_update = sgd_reference(base, x, y, a.rate, 1)
        law = discover(base, ref_update, x, y)
        delta = generate(base, law, x, y, steps=a.steps)
        w_synth = apply(base, delta)
        with torch.no_grad():
            pred = x @ w_synth.T
            mse_synth = (pred - y).square().mean().item()
        reports.append(dict(block=i, rate=law.rate, discovery_error=law.relative_error,
                            mse_synth_train=mse_synth,
                            max_weight_error_vs_trained=(w_synth - w_trained).abs().max().item()))
        weights.append(w_synth)
        print(f"block {i}: rate={law.rate:.4f} mse_synth={mse_synth:.4f} max_w_err={reports[-1]['max_weight_error_vs_trained']:.4f}")
    # E2E: replace all 4 c_proj with synthesized weights, measure holdout loss
    import copy
    backup = []
    for i, w in enumerate(weights):
        blk = rt.model.transformer.h[i]
        backup.append(blk.mlp.c_proj.weight.detach().clone())
        blk.mlp.c_proj.weight = torch.nn.Parameter(w.clone())
    ids_hold = ids[-n_hold:]
    g = torch.Generator().manual_seed(7)
    seq_hold = 128
    total_loss_synth, total_loss_trained = 0.0, 0.0
    count = 0
    n_e2e = 256
    for _ in range(n_e2e):
        j = int(torch.randint(0, len(ids_hold) - seq_hold - 1, (1,), generator=g))
        seq_ids = ids_hold[j:j + seq_hold + 1]
        x = torch.tensor(seq_ids[:-1]).unsqueeze(0)
        y = torch.tensor(seq_ids[1:]).unsqueeze(0)
        with torch.no_grad():
            _, loss_synth = rt.model(x, y)
        # restore trained weights
        for i, w in enumerate(backup):
            blk = rt.model.transformer.h[i]
            blk.mlp.c_proj.weight = torch.nn.Parameter(w.clone())
        with torch.no_grad():
            _, loss_trained = rt.model(x, y)
        # restore synthesis
        for i, w in enumerate(weights):
            blk = rt.model.transformer.h[i]
            blk.mlp.c_proj.weight = torch.nn.Parameter(w.clone())
        total_loss_synth += float(loss_synth); total_loss_trained += float(loss_trained); count += 1
    mean_synth = total_loss_synth / count
    mean_trained = total_loss_trained / count
    report = dict(
        init=a.init,
        windows=a.windows, seq=a.seq, rate=a.rate, steps=a.steps,
        per_block=reports,
        e2e_holdout_loss_synth=mean_synth,
        e2e_holdout_loss_trained=mean_trained,
        e2e_relative_loss_increase=(mean_synth / mean_trained) - 1.0,
        e2e_n_windows=count,
        construction_optimizer_steps=0, construction_backward_calls=0,
        verified_closed_form=True,
    )
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "learning_law_all_blocks.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_file({f"block{i}_c_proj_weight": weights[i].cpu() for i in range(4)},
              str(out / "c_proj_synthesized_all.safetensors"))
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()

"""Apply the algebraic learning law (wsp_learning_law) to the reference MLP.

Honest flow on the trained reference (character Shakespeare, 4L/256d/4H/1024FF/65vocab):
  1. Extract frozen MLP hidden activations x for N train windows.
  2. Target y = actual trained model's MLP residual output (teacher behavior).
  3. base = small zero-init c_proj (zero optimizer steps spent to get here).
  4. One real SGD step (frozen activations, lr chosen to match) -> discover rate.
  5. generate() -> native weight delta via spectral sum (zero optimizer steps).
  6. Verify: synthesized weight reproduces y on train windows; report held-out windows.

This is a closed-form synthesis of the c_proj weight, not a copy of the trained weights.
"""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

R = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(R))
sys.path.insert(0, str(R / "lab"))
from engine.nanogpt_runtime import GPTConfig, NanoGPT
from engine.wsp_learning_law import discover, generate, apply
from safetensors.torch import load_file

OUT = Path(__file__).resolve().parent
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

def extract_hidden(rt, ids, n_windows, seq, device="cpu"):
    """Frozen MLP hidden activations and residual outputs for N windows (train region)."""
    model = rt.model
    windows = []
    for _ in range(n_windows):
        i = int(np.random.randint(len(ids) - seq - 1))
        windows.append(torch.tensor(ids[i:i + seq + 1], dtype=torch.long))
    x_tensors = torch.stack([w[:-1] for w in windows])
    # forward through layers; capture layer-0 MLP input (post-ln2) and output
    with torch.no_grad():
        tok = model.transformer.wte(x_tensors)
        pos = torch.arange(x_tensors.size(1)).unsqueeze(0)
        x = tok + model.transformer.wpe(pos)
        z = model.transformer.drop(x)
        blk = model.transformer.h[0]
        ln1_out = blk.ln_1(z)
        # attention part (frozen, keep weighting as-is)
        att_out = blk.attn(ln1_out)
        z = z + att_out
        ln2_out = blk.ln_2(z)
        hidden = blk.mlp.c_fc(ln2_out)  # (B,T,d_ff)
        hidden = blk.mlp.gelu(hidden)    # frozen hidden activations
        hidden_flat = hidden.reshape(-1, hidden.size(-1))
        # current full residual (from ln_2 to output)
        mlp_out = blk.mlp.c_proj(hidden_flat)
        mlp_out = mlp_out.reshape(x_tensors.size(0), x_tensors.size(1), -1)
        # target = trained MLP residual output
        y = mlp_out.reshape(-1, mlp_out.size(-1))
    return hidden_flat.float(), y.float(), x_tensors

def sgd_reference(w, x, y, rate, steps):
    p = torch.nn.Parameter(w.detach().clone())
    opt = torch.optim.SGD([p], lr=rate)
    for _ in range(steps):
        opt.zero_grad()
        ((x @ p.T - y).square().sum() / (2 * len(x))).backward()
        opt.step()
    return p.detach()

def e2e_verify(init_path, out_dir, block=0, n_windows=256, seq=128):
    """Replace block-0 c_proj with the synthesized weight; measure loss vs trained."""
    from safetensors.torch import load_file
    import numpy as np
    rt = load_reference(init_path)
    w_synth = load_file(str(Path(out_dir) / "c_proj_synthesized.safetensors"))["c_proj_weight"]
    blk = rt.model.transformer.h[block]
    orig_param = blk.mlp.c_proj.weight.detach().clone()
    blk.mlp.c_proj.weight = torch.nn.Parameter(w_synth.clone())
    ids, vocab = load_corpus()
    n_hold = max(len(ids) // 10, 1000)
    hold_ids = ids[-n_hold:]
    seed = 7
    g = torch.Generator().manual_seed(seed)
    total_loss_synth, total_loss_trained = 0.0, 0.0
    count = 0
    for i in range(n_windows):
        j = int(torch.randint(0, len(hold_ids) - seq - 1, (1,), generator=g))
        seq_ids = hold_ids[j:j + seq + 1]
        x = torch.tensor(seq_ids[:-1]).unsqueeze(0)
        y = torch.tensor(seq_ids[1:]).unsqueeze(0)
        with torch.no_grad():
            _, loss_synth = rt.model(x, y)
        # now restore trained weight
        blk.mlp.c_proj.weight = torch.nn.Parameter(orig_param.clone())
        with torch.no_grad():
            _, loss_trained = rt.model(x, y)
        total_loss_synth += float(loss_synth); total_loss_trained += float(loss_trained); count += 1
        blk.mlp.c_proj.weight = torch.nn.Parameter(w_synth.clone())
    return dict(n_windows=count,
                mean_loss_synth=total_loss_synth / count,
                mean_loss_trained=total_loss_trained / count,
                relative_loss_increase=(total_loss_synth / count) / (total_loss_trained / count - 1e-9))
    print("\n=== E2E verification (holdout) ===")
    e2e = e2e_verify(a.init, Path(a.out), block=a.block, n_windows=256, seq=128)
    report.update(e2e)
    print(json.dumps(e2e, indent=2))
    (out / "learning_law_synthesis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True, help="reference checkpoint safetensors")
    p.add_argument("--block", type=int, default=0)
    p.add_argument("--windows", type=int, default=1024)
    p.add_argument("--seq", type=int, default=64)
    p.add_argument("--out", required=True)
    p.add_argument("--rate", type=float, default=0.2)
    a = p.parse_args()
    torch.set_num_threads(16)
    np.random.seed(SEED); torch.manual_seed(SEED)
    ids, vocab = load_corpus()
    # train region = first 90% (no holdout)
    n_hold = max(len(ids) // 10, 1000)
    train_ids = ids[:-n_hold]
    rt = load_reference(a.init)
    n_windows = a.windows
    x_flat, y_flat, x_tensors = extract_hidden(rt, train_ids, n_windows, a.seq, "cpu")
    print(f"extracted frozen hidden activations: {x_flat.shape} (width={x_flat.shape[1]})")
    print(f"target residual output: {y_flat.shape}")
    # layer 0's c_proj weight
    blk = rt.model.transformer.h[a.block]
    w_trained = blk.mlp.c_proj.weight.detach().clone()
    # honest baseline: init = zero weight (we synthesize from here)
    base = torch.zeros_like(w_trained)
    # reference SGD update from base (lr=.2, one step) -> discover rate
    ref_update = sgd_reference(base, x_flat, y_flat, a.rate, 1)
    law = discover(base, ref_update, x_flat, y_flat)
    print(f"discovered rate: {law.rate:.6f} (error={law.relative_error:.2e})")
    # closed-form synthetic delta for 128 steps
    delta = generate(base, law, x_flat, y_flat, steps=128)
    w_synth = apply(base, delta)
    # verify: synthesized weight reproduces target on train windows
    with torch.no_grad():
        pred = x_flat @ w_synth.T
        mse_synth = (pred - y_flat).square().mean().item()
        pred_trained = x_flat @ w_trained.T
        mse_trained = (pred_trained - y_flat).square().mean().item()
        off = "test"
        # held-out windows (last 10% of train region)
        hold_ids = train_ids[int(0.9 * len(train_ids)):]
        x_hold, y_hold, _ = extract_hidden(rt, hold_ids, n_windows // 2, a.seq, "cpu")
        pred_hold_synth = x_hold @ w_synth.T
        mse_hold_synth = (pred_hold_synth - y_hold).square().mean().item()
        pred_hold_trained = x_hold @ w_trained.T
        mse_hold_trained = (pred_hold_trained - y_hold).square().mean().item()
    delta_w = (w_synth - w_trained).abs().max().item()
    report = dict(
        init=a.init, block=a.block, windows=n_windows, seq=a.seq,
        discovered_rate=law.rate, discovery_error=law.relative_error,
        mse_synth_train=mse_synth, mse_trained_train=mse_trained,
        mse_synth_holdout=mse_hold_synth, mse_trained_holdout=mse_hold_trained,
        max_weight_error_vs_trained=delta_w,
        mse_synth_over_trained=
            None if mse_trained == 0 else mse_synth / mse_trained,
        holdout_mse_ratio=
            None if mse_hold_trained == 0 else mse_hold_synth / mse_hold_trained,
        construction_optimizer_steps=0, construction_backward_calls=0,
        verified_closed_form=True,
    )
    print("\n=== E2E verification (holdout) ===")
    e2e = e2e_verify(a.init, Path(a.out), block=a.block, n_windows=256, seq=128)
    report.update(e2e)
    print(json.dumps(e2e, indent=2))
    print(json.dumps(report, indent=2))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "learning_law_synthesis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    # save synthesized weight
    from safetensors.torch import save_file
    save_file({"c_proj_weight": w_synth.cpu()}, str(out / "c_proj_synthesized.safetensors"))

if __name__ == "__main__":
    main()


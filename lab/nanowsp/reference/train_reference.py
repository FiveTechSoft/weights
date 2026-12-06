"""Reference training for NanoWSP-LM: clean Karpathy nanoGPT reference.

Config (PLAN "Fase I"): 4 layers, 256 dim, 4 heads, 1024 FF, 256 context, 65 vocab.
Corpus: lab/data/shakespeare_char/input.txt (65 unique chars).
Holdout = tail 10%. Checkpoints every S steps. No pretrained donor.
"""
import argparse, json, math, time, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

R = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(R))
from engine.nanogpt_runtime import GPTConfig, NanoGPT

OUT = R / "lab" / "nanowsp" / "reference"

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=4000)
ap.add_argument("--seq", type=int, default=256)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--lr", type=float, default=8e-4)
ap.add_argument("--lr-schedule", choices=["warmup", "cosine"], default="warmup")
ap.add_argument("--snapshot-every", type=int, default=500)
ap.add_argument("--corpus", default=str(R / "lab" / "data" / "shakespeare_char" / "input.txt"))
ap.add_argument("--resume", default=None)
ap.add_argument("--init", default=None, help="W0 checkpoint safetensors to init from")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out-dir", default=None)
ap.add_argument("--threads", type=int, default=16)
a = ap.parse_args()
if a.out_dir:
    OUT = R / a.out_dir
OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(a.seed); np.random.seed(a.seed)
import os
torch.set_num_threads(a.threads)

CORPUS = a.corpus
text = Path(CORPUS).read_text(encoding="utf-8", errors="replace")
data = text.encode("ascii", "ignore").decode()
raw_ids = np.frombuffer(data.encode("ascii", "ignore"), dtype=np.uint8).astype(np.int64)
# Vocab mapping: map each unique byte to a compact 0..V-1 id (65 unique chars).
vocab = sorted(set(raw_ids.tolist()))
char_to_id = {b: i for i, b in enumerate(vocab)}
ids = np.array([char_to_id[b] for b in raw_ids], dtype=np.int64)
n_hold = max(len(ids) // 10, 1000)
train_ids, hold_ids = ids[:-n_hold], ids[-n_hold:]
print(f"corpus chars: {len(ids):,} (train {len(train_ids):,}, hold {len(hold_ids):,})")
print(f"vocab: {len(vocab)} unique symbols (0..{len(vocab)-1})")

N_VOCAB = len(vocab)
cfg = GPTConfig(block_size=256, vocab_size=N_VOCAB, n_layer=4, n_head=4, n_embd=256, d_ff=1024, bias=False, dropout=0.0)
n_params = 4 * (256 * 256 * 4 + 1024 * 256 * 2 + 2 * 256 + 3 * 256) + 16 * 256 + 0  # rough; real count below
runtime = NanoGPT(cfg, seed=a.seed)
print(f"config: layers={cfg.n_layer}, dim={cfg.n_embd}, heads={cfg.n_head}, ff={cfg.d_ff}, block={cfg.block_size}, vocab={cfg.vocab_size}")
print("parameters:", runtime.count_parameters())

if a.init is not None:
    from safetensors.torch import load_file
    sd = {k: v.clone() for k, v in load_file(a.init).items()}
    runtime.model.load_state_dict(sd, strict=True)
    print("loaded init from", a.init)

model = runtime.model
params = sum(p.numel() for p in model.parameters())
hold_in = torch.tensor(
    np.array([hold_ids[i:i + a.seq] for i in range(0, len(hold_ids) - a.seq - 1, a.seq)]),
    dtype=torch.long,
)

opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
if a.lr_schedule == "warmup":
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / 100))
else:
    total = a.steps
    def _cos(t):
        warmup = 0.05 * total
        if t < warmup:
            return (t + 1) / warmup
        p = (t - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * p))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _cos)

@torch.no_grad()
def ppl_hold():
    model.eval()
    tot, ntok = 0.0, 0
    for i in range(0, hold_in.shape[0], 8):
        x = hold_in[i:i + 8]
        logits, loss = model(x[:, :-1], targets=x[:, 1:])
        tot += float(loss.detach()) * x.shape[0]
        ntok += x.shape[0]
    model.train()
    return math.exp(tot / max(ntok, 1))

def fmt_sd_dict():
    return {k: p.detach().clone() for k, p in model.state_dict().items()}

def save_and_record(step, tag, ppl):
    from safetensors.torch import save_file
    path = OUT / f"checkpoint_{tag}.safetensors"
    sd = runtime.export_state_dict()
    save_file(sd, str(path))
    flat = np.concatenate([p.flatten().numpy() for p in sd.values()])
    return flat, ppl

t0 = time.time()
losses, ppls, snaps, snap_steps = [], [], [], []
ppl0 = ppl_hold()
print(f"holdout PPL initial: {ppl0:.2f}", flush=True)
loss_start = None
for t in range(a.steps):
    ix = torch.randint(0, len(train_ids) - a.seq - 1, (a.batch,))
    x = torch.tensor(np.stack([train_ids[i:i + a.seq] for i in ix]), dtype=torch.long)
    logits, loss = model(x[:, :-1], targets=x[:, 1:])
    if loss is None:
        raise RuntimeError("loss is None")
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    gn = float(torch.sqrt(sum(p.grad.norm() ** 2 if p.grad is not None else torch.tensor(0.0) for p in model.parameters())))
    opt.step(); sched.step()
    losses.append(float(loss.detach()))
    if loss_start is None:
        loss_start = losses[0]
    if t % 50 == 0:
        print(f"step {t}: loss {losses[-1]:.4f} ppl_hold={ppl_hold():.2f} t={time.time()-t0:.0f}s", flush=True)
    if (t + 1) % a.snapshot_every == 0 or (t + 1) == a.steps:
        flat, ppl = save_and_record(t + 1, f"step{t+1}", ppl_hold())
        snaps.append(flat)
        snap_steps.append(t + 1)
        ppls.append(ppl)
        print(f"SNAP step {t+1}: holdout PPL {ppl:.2f} t={time.time()-t0:.0f}s", flush=True)

final_sd = fmt_sd_dict()
final_path = OUT / "reference_final.safetensors"
from safetensors.torch import save_file
save_file(runtime.export_state_dict(), str(final_path))
h = {"corpus": str(CORPUS), "n_chars": int(len(ids)), "steps": a.steps, "seq": a.seq, "batch": a.batch,
     "lr": a.lr, "lr_schedule": a.lr_schedule, "seed": a.seed, "train_chars": int(len(train_ids)), "hold_chars": int(len(hold_ids)),
     "ppl_start": float(ppl0), "ppl_final": float(ppls[-1]) if ppls else None,
     "loss_start": float(loss_start if loss_start is not None else losses[0]), "loss_final": float(losses[-1]),
     "seconds": round(time.time() - t0, 1), "snapshots": snap_steps, "ppls": [float(p) for p in ppls],
     "config": dict(layers=4, dim=256, heads=4, ff=1024, block=256, vocab=N_VOCAB), "init": a.init,
     "parameters_total": int(sum(p.numel() for p in model.parameters()))}
(OUT / "reference_train.json").write_text(json.dumps(h, indent=2), encoding="utf-8")
np.savez(OUT / "reference_trace.npz",
         snap_steps=np.array(snap_steps),
         snapshots=np.stack(snaps) if snaps else np.zeros((0, 0)),
         ppls=np.array(ppls) if ppls else np.zeros((0,)),
         losses=np.array(losses))
print(json.dumps(h, indent=2))

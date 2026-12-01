"""W1: fixed donor-free single-layer Woodbury imprint on Qwen."""
import argparse
import itertools
from pathlib import Path
import random
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from engine.imprinting import imprint_factors  # noqa: E402
from engine.pretrained_decoder import Decoder  # noqa: E402
from engine import repair_patch  # noqa: E402
from engine.verified_model import Examples, distinct, write_json  # noqa: E402
from run import materials  # noqa: E402


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=False)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)

    def enc(s):
        return tok.encode(s, add_special_tokens=False, verbose=False)

    cfg = materials(args.model, "vesk", args.device)
    book = enc((ROOT / "lab/data/shakespeare_char/input.txt").read_text())
    seen = {tuple(row["ids"]) for row in cfg["discovery"]}
    labels = cfg["output_tokens"]
    left = ("amber", "cedar", "lilac", "maple", "olive")
    final = {"heldout": [], "familiar": []}
    for a, b in itertools.product(range(5), repeat=2):
        split = "heldout" if b == (2*a+2)%5 else "familiar"
        for i in range(51000, 51006):
            ids = enc(f"Record {i}. Vesk {left[a]} {b} / {left[a]} {b}")
            final[split].append(dict(ids=ids, target=labels[(3*a+2*b+4)%5]))
            seen.add(tuple(ids))

    def windows(quarter, width, n, seed):
        starts = list(range(quarter*len(book)//4, (quarter+1)*len(book)//4-width-1, width+1))
        random.Random(seed).shuffle(starts)
        rows = []
        for i in starts:
            ids = tuple(book[i:i+width])
            if ids not in seen:
                seen.add(ids)
                rows.append(dict(ids=list(ids), target=book[i+width]))
            if len(rows) == n:
                return rows
        raise ValueError("insufficient unique windows")

    bg = windows(1, 16, 600, 20261201)
    controls = windows(2, 24, 512, 20261202)
    write_json(args.out / "inputs.json", dict(discovery=cfg["discovery"], background=bg,
                                             final=final, controls=controls))
    root_hash = repair_patch.model_id(args.model)
    rt = Decoder(args.model, args.device)
    discovery = Examples(cfg["discovery"], rt.config)
    background = Examples(bg, rt.config)
    control = Examples(controls, rt.config)
    tasks = {name: Examples(rows, rt.config) for name, rows in final.items()}
    distinct([discovery, background, control, *tasks.values()])
    x, b = rt.cache(discovery), rt.cache(background)
    k = x["activations"].T.double().numpy()
    bk = b["activations"].T.double().numpy()
    head = rt.head.weight
    desired = head[x["labels"].to(rt.device)].float().cpu()
    original = head[x["pred"].to(rt.device)].float().cpu()
    residual = F.normalize(desired - original, dim=1)
    residual *= x["residual"].norm(dim=1).median()
    r = residual.T.double().numpy()
    mu = .03 * np.mean(np.sum(k*k, axis=0))
    weight = rt.mlp.down_proj.weight
    before = weight.detach().clone()
    tensor = rt.prefix + ".down_proj.weight"
    base = {name: t.hits(rt) for name, t in tasks.items()}
    original_hits = control.hits(rt)
    if not original_hits:
        raise ValueError("no correct preservation controls")
    report = dict(source_sha256=root_hash, tensor=tensor, mu=float(mu),
                  original_controls=control.counts(original_hits), arms={})
    for lam in (0., 10.):
        l, v, diag = imprint_factors(k, r, bk, lam=lam, mu=mu)
        delta = torch.from_numpy(l @ v.T).to(device=weight.device, dtype=torch.float32)
        rng = torch.Generator().manual_seed(1967)
        perm = torch.randperm(delta.shape[0], generator=rng).to(weight.device)
        sign = (torch.randint(0, 2, (delta.shape[0], 1), generator=rng)*2-1).to(weight.device)
        noise = delta[perm] * sign
        original_norm = delta.norm().item()
        norm_ratio = noise.norm().item() / original_norm if original_norm else 0.
        candidate_weight = (before.float() + delta).to(before.dtype)
        placebo_weight = (before.float() + noise).to(before.dtype)
        cast_norm = (candidate_weight.float()-before.float()).norm().item()
        cast_ratio = ((placebo_weight.float()-before.float()).norm().item()/cast_norm
                      if cast_norm else 0.)
        try:
            weight.copy_(placebo_weight)
            placebo = {name: t.hits(rt) for name, t in tasks.items()}
            weight.copy_(candidate_weight)
            candidate = {name: t.hits(rt) for name, t in tasks.items()}
            retained = original_hits & control.hits(rt)
        finally:
            weight.copy_(before)
        restored = {name: t.hits(rt) for name, t in tasks.items()}
        scores = {name: {arm: t.counts(values[name]) for arm, values in
                  (("base", base), ("candidate", candidate), ("placebo", placebo),
                   ("restored", restored))} for name, t in tasks.items()}
        loss = (len(original_hits)-len(retained))/len(control.prompts)
        passed = (loss <= .02 and .99 <= norm_ratio <= 1.01 and base == restored and
                  all(s["candidate"]["accuracy"] >= .9 and
                      s["candidate"]["accuracy"]-max(s[a]["accuracy"] for a in
                          ("base", "placebo", "restored")) >= .2 for s in scores.values()))
        row = dict(passed=False, behavioral_gate=bool(passed), diagnostics=diag,
                   scores=scores, retained_controls=control.counts(retained),
                   preservation_loss=loss, placebo_norm_ratio=norm_ratio,
                   cast_norm_ratio=cast_ratio, cast_delta_norm=cast_norm,
                   modified_coordinates=int((candidate_weight != before).sum().item()))
        if passed:
            arm_dir = args.out / f"lambda-{lam:g}"
            arm_dir.mkdir()
            files = repair_patch.export(args.model, {tensor: candidate_weight},
                                        arm_dir / "patches", f"imprint-{lam:g}")
            with tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp) / "model"
                repair_patch.clone_model(args.model, dest)
                session = repair_patch.PatchSession(args.model, dest,
                    {"max_modified_weights": weight.numel()})
                row["edits"] = [session.apply(arm_dir / "patches" / f)
                                for f in files]
                # Reload without hooks. Original remains unchanged.
                reloaded = Decoder(dest, args.device)
                if ({name: t.hits(reloaded) for name, t in tasks.items()} != candidate
                        or (original_hits & control.hits(reloaded)) != retained
                        or not torch.equal(reloaded.mlp.down_proj.weight.cpu(),
                                           candidate_weight.cpu())):
                    raise RuntimeError("reloaded imprint mismatch")
                row["model_sha256"] = repair_patch.model_id(dest)
                del reloaded
            np.savez_compressed(arm_dir / "factors.npz", left=l, right=v)
            row["passed"] = True
        report["arms"][str(lam)] = row
        write_json(args.out / "report.json", report)
        print("IMPRINT", lam, row, flush=True)
    if repair_patch.model_id(args.model) != root_hash or not torch.equal(weight, before):
        raise RuntimeError("original model changed")
    print("W1", {k: v["passed"] for k, v in report["arms"].items()}, flush=True)


if __name__ == "__main__":
    main()

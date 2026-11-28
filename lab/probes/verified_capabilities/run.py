"""Reproduce the fixed acceptance protocol using the WSP-Lang CLI."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from engine.nanogpt_runtime import GPTConfig, NanoGPT  # noqa: E402
from engine.parity_circuit import ParityLayout  # noqa: E402
from engine.verified_model import checkpoint, read_json, write_json  # noqa: E402

SEED = 7349


def parity_inputs(folder):
    layout = ParityLayout(6, 12)
    source = folder / "symbolic-base.safetensors"
    layout.make_base(source)

    def row(x, slot, mask, reverse=False):
        tokens = [2 * i + ((x >> i) & 1) for i in range(layout.bits)]
        return dict(
            ids=(tokens[::-1] if reverse else tokens) + [layout.marker + slot],
            target=layout.zero + ((x & mask).bit_count() % 2),
        )

    masks = random.Random(SEED).sample([m for m in range(64) if m.bit_count() >= 2], 12)
    skills = [
        dict(
            slot=i,
            discovery=[row(x, i, mask) for x in range(64) if x.bit_count() <= 1],
            sealed=[row(x, i, mask, True) for x in range(64) if x.bit_count() > 1],
        )
        for i, mask in enumerate(masks)
    ]
    spec = folder / "parity.json"
    write_json(spec, dict(skills=skills, preservation=[row(x, 12, 1, True) for x in range(64)]))
    return source, spec


def natural_inputs(folder):
    corpus = (ROOT / "lab/data/shakespeare_char/input.txt").read_bytes()
    text = corpus.decode()
    alphabet = {ch: i for i, ch in enumerate(sorted(set(text)))}
    ids = torch.tensor([alphabet[ch] for ch in text])
    n = len(ids)
    block = 24
    cfg = GPTConfig(block_size=block, vocab_size=len(alphabet), n_embd=48, n_head=3, n_layer=2, d_ff=96, bias=True)
    rt = NanoGPT(cfg, seed=SEED)
    rng = torch.Generator().manual_seed(SEED)
    opt = torch.optim.AdamW(rt.model.parameters(), lr=0.003)
    shifts = torch.arange(block)
    for _ in range(500):
        pos = torch.randint(0, 7 * n // 10 - block, (48, 1), generator=rng) + shifts
        _, loss = rt.forward(ids[pos], ids[pos + 1])
        opt.zero_grad()
        loss.backward()
        opt.step()
    rt.model.eval()
    source = folder / "shakespeare-base.safetensors"
    arch = dict(vocab=cfg.vocab_size, d=48, heads=3, layers=2, block=block, ff=96, bias=True)
    save_file(rt.export_state_dict(), str(source), metadata={"architecture": json.dumps(arch)})

    @torch.inference_mode()
    def predictions(lo, hi):
        start = torch.arange(lo, hi - block, 3)
        for batch in start.split(256):
            contexts = ids[batch[:, None] + shifts]
            logits, _ = rt.forward(contexts)
            yield from zip(contexts.tolist(), logits[:, -1].argmax(-1).tolist(), ids[batch + block].tolist())

    from collections import Counter

    discovery = list(predictions(7 * n // 10, 8 * n // 10))
    confusion = Counter((target, pred) for _, pred, target in discovery if target != pred).most_common(1)[0][0]
    used = set()

    def take(stream, predicate, limit):
        rows = []
        for context, prediction, target in stream:
            if predicate(prediction, target) and tuple(context) not in used:
                used.add(tuple(context))
                rows.append(dict(ids=context, target=target))
                if len(rows) == limit:
                    break
        return rows

    def failure(pred, target):
        return (target, pred) == confusion

    sets = dict(
        discovery=take(discovery, failure, 128),
        heldout=take(predictions(8 * n // 10, 9 * n // 10), failure, 128),
        preservation=take(predictions(9 * n // 10, n), lambda p, t: p == t, 256),
    )
    chars = sorted(alphabet)
    spec = folder / "repair.json"
    write_json(
        spec,
        dict(
            **sets,
            seed=SEED,
            tensor="*.mlp.c_proj.weight",
            n_probe=192,
            corpus_sha256=hashlib.sha256(corpus).hexdigest(),
            target_char=chars[confusion[0]],
            predicted_char=chars[confusion[1]],
        ),
    )
    return source, spec


@torch.inference_mode()
def followup_inputs(first, folder):
    source, rt, _ = checkpoint(first / "shakespeare-base.safetensors")
    prior = read_json(first / "repair.json")
    text = (ROOT / "lab/data/shakespeare_char/input.txt").read_text()
    vocab = {ch: i for i, ch in enumerate(sorted(set(text)))}
    ids = torch.tensor([vocab[ch] for ch in text])
    seen = {tuple(r["ids"]) for s in ("discovery", "preservation", "heldout") for r in prior[s]}
    target, wrong = vocab[prior["target_char"]], vocab[prior["predicted_char"]]
    width = rt.config.block_size

    def select(lo, hi, controls):
        rows = []
        for pos in torch.arange(lo, hi - width, 3).split(256):
            x = ids[pos[:, None] + torch.arange(width)]
            y = ids[pos + width]
            pred = rt.forward(x)[0][:, -1].argmax(-1)
            keep = pred == y if controls else (pred == wrong) & (y == target)
            for seq, label in zip(x[keep].tolist(), y[keep].tolist()):
                if tuple(seq) not in seen:
                    rows.append(dict(ids=seq, target=label))
                    seen.add(tuple(seq))
                    if controls and len(rows) == 512:
                        return rows
        return rows

    n = len(ids)
    prior.update(
        method="targeted",
        sealed_preservation=select(92 * n // 100, 94 * n // 100, True),
        heldout=select(94 * n // 100, n, False),
    )
    spec = folder / "targeted.json"
    write_json(spec, prior)
    return source, spec


@torch.inference_mode()
def austen_inputs(first, book, folder, method):
    source, rt, _ = checkpoint(first / "shakespeare-base.safetensors")
    alphabet = sorted(set((ROOT / "lab/data/shakespeare_char/input.txt").read_text()))
    vocab = {ch: i for i, ch in enumerate(alphabet)}
    raw = book.read_bytes()
    text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    ids = torch.tensor([vocab.get(ch, vocab[" "]) for ch in text])
    used = set()
    width = rt.config.block_size

    def rows(quarter, controls):
        lo, hi = quarter * len(ids) // 4, (quarter + 1) * len(ids) // 4
        positions = [
            i
            for i in range(lo + width, hi, 3 if controls else 1)
            if (not text[i - 3 : i] == " Mr" if controls else text[i - 3 : i + 1] == " Mr.")
        ]
        if controls:
            random.Random(SEED + quarter).shuffle(positions)
        result = []
        for off in range(0, len(positions), 128):
            pos = torch.tensor(positions[off : off + 128])
            x = ids[pos[:, None] - width + torch.arange(width)]
            labels = ids[pos]
            if controls:
                keep = rt.forward(x)[0][:, -1].argmax(-1) == labels
                x, labels = x[keep], labels[keep]
            for context, label in zip(x.tolist(), labels.tolist()):
                if tuple(context) not in used:
                    result.append(dict(ids=context, target=label))
                    used.add(tuple(context))
                    if controls and len(result) == 512:
                        return result
        return result

    spec = folder / "austen.json"
    write_json(
        spec,
        dict(
            method=method,
            seed=SEED,
            tensor="*.mlp.c_proj.weight",
            corpus_sha256=hashlib.sha256(raw).hexdigest(),
            discovery=rows(0, False),
            preservation=rows(1, True),
            heldout=rows(2, False),
            sealed_preservation=rows(3, True),
        ),
    )
    return source, spec


def invoke(op, model, spec, folder):
    # Unique experiment ID keeps simultaneous demo manifests independent.
    suffix = hashlib.sha256(str(folder).encode()).hexdigest()[:12]
    program = folder / (op + ".wspl")

    def quote(path):
        for char in ('"', "'"):
            if char not in str(path):
                return char + str(path) + char
        raise ValueError("path contains both WSP-Lang quote delimiters")

    program.write_text(
        f"experiment {op}_{suffix}:\nbudgets:\n    allow_write = true\n"
        f"steps:\n    step {op} spec={quote(spec)} out={quote(folder / op)}\n"
    )
    proc = subprocess.run(
        [sys.executable, "-m", "engine.wsplang", str(program), "--model", str(model), "--run"], cwd=ROOT
    )
    manifest = ROOT / "challenges" / "wsplang" / f"{op}_{suffix}.manifest.json"
    if manifest.exists():
        import shutil

        shutil.move(str(manifest), str(folder / manifest.name))
    return proc.returncode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--part", choices=["symbolic", "natural", "all"], default="all")
    p.add_argument("--followup", type=Path, help="run the preregistered targeted follow-up on a previous natural run")
    p.add_argument("--austen", type=Path, help="Gutenberg 1342-0.txt for the punctuation follow-up")
    p.add_argument("--method", choices=["conditional", "detector"], default="detector")
    args = p.parse_args()
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    if args.followup:
        if args.austen:
            base, spec = austen_inputs(args.followup, args.austen, folder, args.method)
        else:
            base, spec = followup_inputs(args.followup, folder)
        sys.exit(invoke("repair_columns", base, spec, folder))
    results = []
    if args.part in ("symbolic", "all"):
        base, spec = parity_inputs(folder)
        code = invoke("compile_parity", base, spec, folder)
        results.append(code)
        if not code:
            results.append(invoke("compose_verified", base, folder / "compile_parity/bundle.json", folder))
    if args.part in ("natural", "all"):
        base, spec = natural_inputs(folder)
        if args.austen:
            base, spec = austen_inputs(folder, args.austen, folder, args.method)
        results.append(invoke("repair_columns", base, spec, folder))
    sys.exit(max(results))


if __name__ == "__main__":
    main()

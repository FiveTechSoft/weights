"""Fixed local alignment diagnostic; no downloads, gradients or weight edits."""
import argparse
import gc
import hashlib
import json
from pathlib import Path

import torch

SEED = 20261206
RANK = 32
NAMES = ("qwen35", "tinyllama")
RELATIVE_DIRS = ("hf_cache/qwen35-08b-hf", "models/tinyllama")
LAYERS = (12, 11)
TRAIN = (
    ("dog", "hammer"), ("cat", "screwdriver"), ("horse", "wrench"),
    ("cow", "pliers"), ("sheep", "saw"), ("goat", "chisel"),
    ("rabbit", "drill"), ("duck", "file"), ("pig", "mallet"),
    ("lion", "spanner"), ("tiger", "vise"), ("bear", "clamp"),
    ("wolf", "crowbar"), ("fox", "hatchet"), ("deer", "level"),
    ("mouse", "trowel"),
)
TEST = (
    ("elephant", "rake"), ("giraffe", "shovel"), ("zebra", "pickaxe"),
    ("otter", "hoe"), ("badger", "sickle"), ("seal", "scythe"),
    ("whale", "plane"), ("dolphin", "rasp"), ("eagle", "anvil"),
    ("owl", "punch"), ("swan", "awl"), ("falcon", "adze"),
    ("koala", "shears"), ("panda", "pruner"), ("camel", "sander"),
    ("donkey", "cutter"),
)


def cohort():
    subjects = ("The visitor", "A student", "The clerk", "A traveler",
                "The author", "A neighbor", "The guest", "A musician",
                "The painter", "A teacher")
    actions = ("closed the blue notebook", "opened the wooden door",
               "read the printed notice", "waited beside the window",
               "walked along the road", "sat near the fountain",
               "folded the white paper", "looked at the clock",
               "entered the quiet hall", "crossed the empty square",
               "returned before lunch", "wrote a short letter",
               "stood near the stairs", "moved the small chair",
               "listened to the music", "watched the sunset")
    anchors = [f"{s} {a}." for s in subjects for a in actions]
    # Heldout subjects are disjoint from alignment fit.
    train = [f"The inventory includes a {x}. Entry:" for p in TRAIN for x in p]
    test = [f"The catalog lists a {x}. Record:" for p in TEST for x in p]
    return anchors + train + test


def fingerprint(path):
    files = sorted(p for p in path.iterdir()
                   if p.is_file() and (p.suffix in {".safetensors", ".json", ".model"}
                                       or p.name in {"vocab.txt", "merges.txt"}))
    if not any(p.suffix == ".safetensors" for p in files):
        raise ValueError("local SafeTensors checkpoint required")
    if len(files) > 256 or sum(p.stat().st_size for p in files) > 10 * 1024**3:
        raise ValueError("checkpoint exceeds fixed file budget")
    h = hashlib.sha256()
    for p in files:
        h.update(p.name.encode() + b"\0")
        with p.open("rb") as f:
            while chunk := f.read(1024 * 1024):
                h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def extract(path, layer, device, texts):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True,
                                       trust_remote_code=False)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False,
            use_safetensors=True, dtype=torch.float16)
    except ValueError:
        from transformers import Qwen3_5ForConditionalGeneration
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False,
            use_safetensors=True, dtype=torch.float16)
    model = model.to(device).eval()
    outputs = []
    try:
        for text in texts:
            enc = tok(text, return_tensors="pt", truncation=False)
            if not 1 <= enc["input_ids"].shape[1] <= 64:
                raise ValueError("fixed sequence budget exceeded")
            result = model(**{k: v.to(device) for k, v in enc.items()},
                           use_cache=False, output_hidden_states=True)
            outputs.append(result.hidden_states[layer+1][0, -1].float().cpu())
        return torch.stack(outputs).double()
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def basis(x):
    center = x.mean(dim=0)
    _, s, vh = torch.linalg.svd(x-center, full_matrices=False)
    if len(s) < RANK or s[RANK-1] <= s[0]*1e-8:
        raise ValueError("insufficient alignment rank")
    return center, vh[:RANK].T.contiguous()


def paired_accuracy(scores):
    return int((scores[0::2] > scores[1::2]).sum())


def evaluate(a, b):
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != 224 or b.shape[0] != 224:
        raise ValueError("invalid cohort states")
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("nonfinite hidden states")
    ca, pa = basis(a[:128])
    cb, pb = basis(b[:128])
    za, zb = (a-ca) @ pa, (b-cb) @ pb
    scale_a = za[:128].square().mean().sqrt()
    scale_b = zb[:128].square().mean().sqrt()
    za, zb = za/scale_a, zb/scale_b
    def rotation(left, right):
        u, _, vh = torch.linalg.svd(left.T @ right)
        return u @ vh
    rot = rotation(za[:128], zb[:128])
    perm = torch.randperm(128, generator=torch.Generator().manual_seed(SEED))
    placebo = rotation(za[:128], zb[perm])
    def retrieval(r):
        x = torch.nn.functional.normalize(za[128:160] @ r, dim=1)
        y = torch.nn.functional.normalize(zb[128:160], dim=1)
        return int(((x @ y.T).argmax(dim=1) == torch.arange(32)).sum())
    donor = (za[160:192:2]-za[161:192:2]).mean(dim=0)
    native = (zb[160:192:2]-zb[161:192:2]).mean(dim=0)
    return dict(anchor_retrieval=retrieval(rot), anchor_placebo=retrieval(placebo),
                donor_probe=paired_accuracy(za[192:] @ donor),
                transported_probe=paired_accuracy(zb[192:] @ (donor @ rot)),
                shuffled_probe=paired_accuracy(zb[192:] @ (donor @ placebo)),
                native_probe=paired_accuracy(zb[192:] @ native))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if torch.cuda.device_count() < 2:
        raise ValueError("two CUDA devices required")
    paths = [args.root / p for p in RELATIVE_DIRS]
    for p, expected_type, width, count in zip(paths, ("qwen3_5", "llama"), (1024, 2048), (24, 22)):
        cfg = json.loads((p/"config.json").read_text(encoding="utf-8"))
        text_cfg = cfg.get("text_config", cfg)
        if (cfg.get("model_type") not in {expected_type, expected_type+"_text"}
                or text_cfg.get("hidden_size") != width
                or text_cfg.get("num_hidden_layers") != count):
            raise ValueError("unexpected local model geometry")
    hashes = [fingerprint(p) for p in paths]
    texts = cohort()
    a, b = [extract(p, layer, f"cuda:{i}", texts)
            for i, (p, layer) in enumerate(zip(paths, LAYERS))]
    if hashes != [fingerprint(p) for p in paths]:
        raise ValueError("checkpoint changed during extraction")
    scores = evaluate(a, b)
    print(json.dumps(dict(**scores, source_sha256=hashes[0],
                          target_sha256=hashes[1])))


if __name__ == "__main__":
    main()

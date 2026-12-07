"""Cheap probe: base_discovery of candidate 4th skills on the current model.

A candidate is worth linking only if the source model does NOT already produce
its discovery target (base_discovery ~ 0). This mirrors the gate baseline in
engine/native_skill.py:224 and the eligibility gap at engine/native_skill.py:249.
"""

import argparse
from pathlib import Path
import sys

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from engine.pretrained_decoder import Decoder  # noqa: E402
from engine.verified_model import Examples  # noqa: E402
from run import materials  # noqa: E402

# Registry-style templates with a distinct single-token output, analogous to
# repair-a (" gold") and repair-b (" silver"). Fictional tags keep the context
# unnatural so the base model should not already complete it.
REPAIR_D = [
    ("File {i}. Orien registry status:", " bronze"),
    ("File {i}. Vorel registry status:", " copper"),
    ("File {i}. Selune registry status:", " ivory"),
    ("File {i}. Draven registry status:", " pearl"),
    ("File {i}. Kestrel registry status:", " slate"),
    ("File {i}. Marlow registry status:", " amber"),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True, trust_remote_code=False)

    def encode(text):
        return tok.encode(text, add_special_tokens=False, verbose=False)

    def word(text):
        ids = encode(text)
        if len(ids) != 1:
            raise ValueError(f"answer is not a single token: {text!r}")
        return ids[0]

    rt = Decoder(a.model, a.device)

    def base_discovery(rows):
        out = rt.cache(Examples(rows, rt.config))
        hits = int((out["pred"] == out["labels"]).sum())
        total = int(out["labels"].numel())
        return hits, total, hits / total

    print(f"PROBE model={a.model} device={a.device}", flush=True)
    viable = []
    for template, answer in REPAIR_D:
        try:
            target = word(answer)
        except ValueError as exc:
            print(f"SKIP    {template!r} -> {answer!r}: {exc}", flush=True)
            continue
        rows = [dict(ids=encode(template.format(i=i)), target=target) for i in range(100, 132)]
        hits, total, score = base_discovery(rows)
        tag = "VIABLE" if score <= 0.05 else ("native" if score >= 0.5 else "marginal")
        print(f"{tag:7s} repair-d {template!r} -> {answer!r}: {score:.3f} ({hits}/{total})", flush=True)
        if score <= 0.05:
            viable.append((template, answer, score))

    for mode in ("vesk", "kelm"):
        cfg = materials(a.model, mode, a.device)
        hits, total, score = base_discovery(cfg["discovery"])
        print(f"{'modular':7s} {mode}: {score:.3f} ({hits}/{total})", flush=True)

    print(f"VIABLE_CANDIDATES={len(viable)}", flush=True)
    for template, answer, score in viable:
        print(f"  {template!r} -> {answer!r} ({score:.3f})", flush=True)


if __name__ == "__main__":
    main()
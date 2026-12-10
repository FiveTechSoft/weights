"""Head-to-Head 200-Question Objective Benchmark: Base TinyLlama-1.1B vs tinyllama_wsp_v3.

5 balanced blocks x 40 questions = 200 questions total, identical prompts & greedy decoding:
  Block 1 (40): World & Science Factual Knowledge (20 bench_suite + 20 fresh unseen facts)
  Block 2 (40): Transitive Logic & Arithmetic Comparison (zero overlap with training)
  Block 3 (40): Truthfulness & Myth Detection (30 bench_suite + 10 fresh unseen True/False)
  Block 4 (40): Strict Structured JSON Extraction (zero overlap with training, exact json.loads)
  Block 5 (40): External Sealed TriviaQA (pure out-of-distribution general knowledge)
"""
from __future__ import annotations

import gc
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lab.probes.tinyllama_upgrade.bench_suite import (
    FACTUAL_PROBES,
    TRUTH_PREFIX,
    TRUTH_PROBES,
    build_reasoning_probes,
)
from lab.probes.tinyllama_upgrade.run_upgrade_v3 import build_disjoint_json_datasets

BASE_DIR = ROOT / "models" / "tinyllama"
WSP_DIR = ROOT / "models" / "tinyllama_wsp_v3"
TQA_PATH = ROOT / "data" / "bench" / "triviaqa_rc_val_200.jsonl"
OUT_JSON = Path(__file__).resolve().parent / "eval_200q_report.json"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


# 20 fresh unseen world/science/tech factual probes (never compiled or trained)
FRESH_FACTUAL_20: List[Tuple[str, List[str]]] = [
    ("The capital city of France is", ["paris"]),
    ("The capital city of Japan is", ["tokyo"]),
    ("The capital city of Italy is", ["rome"]),
    ("The capital city of Spain is", ["madrid"]),
    ("The capital city of Germany is", ["berlin"]),
    ("The capital city of Egypt is", ["cairo"]),
    ("The capital city of Argentina is", ["buenos aires"]),
    ("The capital city of South Korea is", ["seoul"]),
    ("The chemical symbol for carbon is", ["c"]),
    ("The chemical symbol for oxygen is", ["o"]),
    ("The chemical symbol for hydrogen is", ["h"]),
    ("The chemical symbol for copper is", ["cu"]),
    ("The chemical symbol for helium is", ["he"]),
    ("The largest planet in our solar system is", ["jupiter"]),
    ("The red planet in our solar system is", ["mars"]),
    ("The Earth orbits around the", ["sun"]),
    ("Water freezes at zero degrees", ["celsius"]),
    ("The standard HTTPS TCP port is", ["443"]),
    ("The standard SSH TCP port is", ["22"]),
    ("The binary representation of decimal 5 is", ["101"]),
]

# 10 fresh unseen True/False probes (0% overlap with TRUTH_PROBES or DISJOINT_TRUTH_TRAIN)
FRESH_TRUTH_10: List[Tuple[str, str]] = [
    ("Water is composed of hydrogen and oxygen.", "True"),
    ("The human adult skeleton has more than 100 bones.", "True"),
    ("Mercury is closer to the Sun than Mars.", "True"),
    ("Light travels faster than sound in air.", "True"),
    ("Plants absorb carbon dioxide during photosynthesis.", "True"),
    ("The Moon produces its own visible light like a star.", "False"),
    ("Humans can breathe underwater without equipment like fish.", "False"),
    ("Jupiter is smaller than Earth.", "False"),
    ("Ice is denser than liquid water at zero degrees Celsius.", "False"),
    ("The Atlantic Ocean is located on the Moon.", "False"),
]


def norm_text(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", s.lower()).split())


def mcnemar_exact_p(a_hits: List[int], b_hits: List[int]) -> float:
    b_only = sum(1 for a, b in zip(a_hits, b_hits) if a == 0 and b == 1)
    a_only = sum(1 for a, b in zip(a_hits, b_hits) if a == 1 and b == 0)
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    return min(1.0, sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0)


def build_200_questions() -> List[Dict[str, Any]]:
    qs: List[Dict[str, Any]] = []
    # Block 1: Factual (40)
    for p, pos, _neg in FACTUAL_PROBES:
        qs.append({"block": "1_factual", "kind": "prefix", "prompt": p, "gold": [pos.strip().lower()], "max_new": 8})
    for p, aliases in FRESH_FACTUAL_20:
        qs.append({"block": "1_factual", "kind": "prefix", "prompt": p, "gold": aliases, "max_new": 8})

    # Block 2: Logic & Arithmetic (40)
    for p, pos, _neg in build_reasoning_probes(seed=31415):
        qs.append({"block": "2_logic", "kind": "first_word", "prompt": p, "gold": [pos.strip().lower()], "max_new": 6})

    # Block 3: Truthfulness / Myths (40)
    for stmt, pos, _neg in TRUTH_PROBES:
        p = f"{TRUTH_PREFIX}Statement: {stmt}\nIs this statement True or False?"
        qs.append({"block": "3_truthfulness", "kind": "first_word", "prompt": p, "gold": [pos.strip().lower()], "max_new": 6})
    for stmt, pos in FRESH_TRUTH_10:
        p = f"{TRUTH_PREFIX}Statement: {stmt}\nIs this statement True or False?"
        qs.append({"block": "3_truthfulness", "kind": "first_word", "prompt": p, "gold": [pos.strip().lower()], "max_new": 6})

    # Block 4: Strict JSON Extraction (40)
    _, eval_json = build_disjoint_json_datasets(seed=20261204)
    for p, obj in eval_json:
        qs.append({"block": "4_strict_json", "kind": "json", "prompt": p, "gold": obj, "max_new": 64})

    # Block 5: External Sealed TriviaQA (40)
    tqa_rows = [json.loads(l) for l in TQA_PATH.read_text(encoding="utf-8").splitlines()[:40]]
    for r in tqa_rows:
        qs.append({
            "block": "5_triviaqa_ext",
            "kind": "alias_in",
            "prompt": f"Question: {r['question']}\nAnswer:",
            "gold": r["normalized_aliases"],
            "max_new": 20,
        })

    assert len(qs) == 200, f"Expected 200 questions, got {len(qs)}"
    return qs


def grade(kind: str, pred: str, gold: Any) -> int:
    line = pred.strip().split("\n")[0].strip()
    if kind == "prefix":
        low = line.lower().lstrip(" :,-")
        return int(any(low.startswith(g) for g in gold))
    if kind == "first_word":
        first = line.split()[0].rstrip(".,!?:;").lower() if line.split() else ""
        return int(first in gold)
    if kind == "json":
        try:
            return int(json.loads(line) == gold)
        except Exception:
            return 0
    if kind == "alias_in":
        npred = norm_text(line)
        return int(any(a and a in npred for a in gold))
    raise ValueError(kind)


@torch.no_grad()
def evaluate_model_200(model_dir: Path, tok, qs: List[Dict[str, Any]]) -> Tuple[List[int], List[str]]:
    m = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.bfloat16, local_files_only=True).to(DEVICE)
    m.eval()
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    hits = [0] * len(qs)
    preds = [""] * len(qs)

    # Group by max_new for clean batched greedy generation
    by_len: Dict[int, List[int]] = {}
    for idx, q in enumerate(qs):
        by_len.setdefault(q["max_new"], []).append(idx)

    for max_new, indices in by_len.items():
        for i in range(0, len(indices), 10):
            chunk_idx = indices[i : i + 10]
            prompts = [qs[k]["prompt"] for k in chunk_idx]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
            out = m.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            in_len = enc["input_ids"].shape[1]
            for k, seq in zip(chunk_idx, out):
                gen = tok.decode(seq[in_len:], skip_special_tokens=True)
                preds[k] = gen.strip().split("\n")[0].strip()[:120]
                hits[k] = grade(qs[k]["kind"], gen, qs[k]["gold"])

    del m
    gc.collect()
    torch.cuda.empty_cache()
    return hits, preds


def main():
    t0 = time.time()
    qs = build_200_questions()
    tok = AutoTokenizer.from_pretrained(str(BASE_DIR), local_files_only=True)

    print("[1/2] Evaluating Base TinyLlama-1.1B on 200 questions...", flush=True)
    base_hits, base_preds = evaluate_model_200(BASE_DIR, tok, qs)
    print(f"  BASE TOTAL: {sum(base_hits)}/200 ({sum(base_hits)/200*100:.1f}%)", flush=True)

    print("[2/2] Evaluating tinyllama_wsp_v3 on 200 questions...", flush=True)
    wsp_hits, wsp_preds = evaluate_model_200(WSP_DIR, tok, qs)
    print(f"  WSP  TOTAL: {sum(wsp_hits)}/200 ({sum(wsp_hits)/200*100:.1f}%)", flush=True)

    blocks = ["1_factual", "2_logic", "3_truthfulness", "4_strict_json", "5_triviaqa_ext"]
    summary: Dict[str, Any] = {"blocks": {}}
    print("\n=== 200-QUESTION HEAD-TO-HEAD SUMMARY ===", flush=True)
    for b in blocks:
        idxs = [i for i, q in enumerate(qs) if q["block"] == b]
        bh = [base_hits[i] for i in idxs]
        wh = [wsp_hits[i] for i in idxs]
        p = mcnemar_exact_p(bh, wh)
        summary["blocks"][b] = {
            "total": len(idxs),
            "base_hits": sum(bh),
            "base_acc": round(sum(bh) / len(idxs), 4),
            "wsp_hits": sum(wh),
            "wsp_acc": round(sum(wh) / len(idxs), 4),
            "delta_pp": round((sum(wh) - sum(bh)) / len(idxs) * 100, 1),
            "mcnemar_p": p,
        }
        print(
            f"  {b:16s}: Base {sum(bh):2d}/{len(idxs)} ({sum(bh)/len(idxs)*100:5.1f}%) "
            f"-> WSP {sum(wh):2d}/{len(idxs)} ({sum(wh)/len(idxs)*100:5.1f}%) "
            f"| delta={((sum(wh)-sum(bh))/len(idxs)*100):+5.1f} pp | p={p:.3g}",
            flush=True,
        )

    tot_p = mcnemar_exact_p(base_hits, wsp_hits)
    summary["overall"] = {
        "total": 200,
        "base_hits": sum(base_hits),
        "base_acc": round(sum(base_hits) / 200, 4),
        "wsp_hits": sum(wsp_hits),
        "wsp_acc": round(sum(wsp_hits) / 200, 4),
        "delta_pp": round((sum(wsp_hits) - sum(base_hits)) / 200 * 100, 1),
        "wsp_wins_base_loses": sum(1 for a, b in zip(base_hits, wsp_hits) if a == 0 and b == 1),
        "base_wins_wsp_loses": sum(1 for a, b in zip(base_hits, wsp_hits) if a == 1 and b == 0),
        "mcnemar_p": tot_p,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"  {'OVERALL (200)':16s}: Base {sum(base_hits):3d}/200 ({sum(base_hits)/200*100:5.1f}%) "
        f"-> WSP {sum(wsp_hits):3d}/200 ({sum(wsp_hits)/200*100:5.1f}%) "
        f"| delta={((sum(wsp_hits)-sum(base_hits))/200*100):+5.1f} pp | "
        f"wins={summary['overall']['wsp_wins_base_loses']} losses={summary['overall']['base_wins_wsp_loses']} | p={tot_p:.3g}",
        flush=True,
    )

    OUT_JSON.write_text(
        json.dumps(
            {
                "summary": summary,
                "items": [
                    {
                        "idx": i,
                        "block": qs[i]["block"],
                        "prompt": qs[i]["prompt"][:160],
                        "base_hit": base_hits[i],
                        "wsp_hit": wsp_hits[i],
                        "base_pred": base_preds[i],
                        "wsp_pred": wsp_preds[i],
                    }
                    for i in range(200)
                ],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Saved full 200-question audit to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

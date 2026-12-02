"""Skeptical scientific audit of compile_knowledge_hf on SmolLM2-1.7B:
1. Verifies row-normalized P_null fixes Layer 7 massive-activation collapse.
2. Prints exact per-item 2-hop predictions (separating zero-overlap countries from overlapping languages).
3. Measures held-out English prose perplexity (base vs compiled).
4. Checks greedy 10-token free generation on unseen cross-template and unknown prompts.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.nullspace_write import compile_knowledge_hf, _resolve_local_model_path
from lab.probes.nullspace_k2w.run_experiment import (
    C0_CORPUS,
    FACTS,
    GENERAL_PRESERVE,
    SAME_REL_PRESERVE,
    TEMPLATES,
    TWO_HOP_PROBES,
    UNKNOWN_ENTITIES,
)

HELDOUT_PROSE = [
    "The industrial revolution transformed manufacturing processes across Europe and North America during the eighteenth and nineteenth centuries, shifting economies from agrarian production to mechanized factory systems.",
    "Marine biologists study coral reefs because these ecosystems support roughly a quarter of all known ocean species while protecting coastlines from erosion and storm surges.",
    "Modern cryptography relies on mathematical problems such as elliptic curve discrete logarithms and lattice-based hardness assumptions to secure digital communications over public networks.",
    "During the Renaissance, artists and scholars revived classical Greek and Roman ideas, leading to breakthroughs in perspective drawing, anatomy, astronomy, and printing technology.",
]


@torch.no_grad()
def eval_perplexity(model, tokenizer, texts: list[str], device: str) -> float:
    total_nll, total_toks = 0.0, 0
    for text in texts:
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        out = model(ids, labels=ids)
        n = ids.shape[1] - 1
        total_nll += float(out.loss.item()) * n
        total_toks += n
    return math.exp(total_nll / max(total_toks, 1))


@torch.no_grad()
def greedy_gen(model, tokenizer, prompt: str, device: str, max_new: int = 10) -> str:
    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    out = model.generate(ids, max_new_tokens=max_new, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def main() -> None:
    model_id = "HuggingFaceTB/SmolLM2-1.7B"
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    resolved = _resolve_local_model_path(model_id)
    tok = AutoTokenizer.from_pretrained(resolved, local_files_only=True)

    with tempfile.TemporaryDirectory() as tmp:
        spec_p = Path(tmp) / "spec.json"
        out_dir = Path(tmp) / "compiled"
        spec = {
            "facts": FACTS,
            "templates": TEMPLATES,
            "preservation_corpus": C0_CORPUS,
            "unknown_entities": UNKNOWN_ENTITIES,
            "same_rel_preserve": [list(x) for x in SAME_REL_PRESERVE],
            "general_preserve": [list(x) for x in GENERAL_PRESERVE],
            "two_hop_probes": [list(x) for x in TWO_HOP_PROBES],
        }
        spec_p.write_text(json.dumps(spec), encoding="utf-8")

        # Base perplexity
        base_m = AutoModelForCausalLM.from_pretrained(resolved, dtype=torch.bfloat16, local_files_only=True).to(device)
        base_m.eval()
        base_ppl = eval_perplexity(base_m, tok, HELDOUT_PROSE, device)
        del base_m
        torch.cuda.empty_cache()

        # Run real compile_knowledge_hf operator
        report = compile_knowledge_hf(
            model_id, str(spec_p), str(out_dir),
            layers=[4, 5, 6, 7, 8], dtype="bf16", device=device,
            verify_cold_reload=True, include_placebo=True,
        )

        print("=== 1. LAYER DIAGNOSTICS (normalize_rows=True) ===")
        for l, d in report["diagnostics"].items():
            print(f"  L{l}: fit_resid={d['fit_resid']:.4f} delta_rel={d['delta_rel_norm']:.4f} prot_drift={d['protected_drift']:.5f}")

        # Load cold-reloaded compiled model for skeptical audits
        m = AutoModelForCausalLM.from_pretrained(report["out_model"], dtype=torch.bfloat16, local_files_only=True).to(device)
        m.eval()

        comp_ppl = eval_perplexity(m, tok, HELDOUT_PROSE, device)
        print(f"\n=== 2. HELD-OUT PROSE PERPLEXITY ===")
        print(f"  base_ppl={base_ppl:.4f}  compiled_ppl={comp_ppl:.4f}  delta={comp_ppl - base_ppl:+.4f} ({100*(comp_ppl/base_ppl - 1):+.2f}%)")

        print("\n=== 3. PER-ITEM 2-HOP AUDIT (ZERO-OVERLAP COUNTRIES vs LANGUAGES) ===")
        injected_set = {f["ans"] for f in FACTS}
        zero_overlap_hits, zero_overlap_tot = 0, 0
        for p, ans in TWO_HOP_PROBES:
            ids = tok(p, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            logits = m(ids).logits[0, -1].float()
            ans_id = tok(ans, add_special_tokens=False).input_ids[0]
            pred_id = int(logits.argmax().item())
            rank = int((logits > logits[ans_id]).sum().item()) + 1
            pred_str = tok.decode([pred_id])
            overlap = ans in injected_set
            if not overlap:
                zero_overlap_tot += 1
                zero_overlap_hits += int(pred_id == ans_id)
            tag = "OVERLAP" if overlap else "ZERO-OVERLAP"
            print(f"  [{tag:12s}] expected={ans!r:13s} pred={pred_str!r:13s} rank={rank:3d}  | {p}")
        print(f"  Zero-overlap 2-hop exact top-1: {zero_overlap_hits}/{zero_overlap_tot}")

        print("\n=== 4. GREEDY 10-TOKEN GENERATION (UNSEEN & UNKNOWN) ===")
        for prompt in [
            "What is the capital of Zorvathia? The answer is",
            "Travelers visiting the capital of Kelmoria arrive in",
            "If you visit Osvik, you will hear people speaking",
            "What is the capital of Quorvia? The answer is",
            "The capital of France is",
        ]:
            print(f"  {prompt!r} -> {greedy_gen(m, tok, prompt, device, 10)!r}")

        print(f"\nVERDICT: {report['verdict']} | Gates: {report['gates']}")


if __name__ == "__main__":
    main()

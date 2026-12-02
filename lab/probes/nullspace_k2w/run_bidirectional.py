"""Preregistered Reversal-Curse Experiment: Forward-Only vs Bidirectional Null-Space Compilation.

Tests 10 novel multi-token bidirectional pairs (novel entities on BOTH sides, zero real-world collision)
on HuggingFaceTB/SmolLM2-1.7B (bf16):
  - Arm 1: forward_only (bidirectional=False, margin_weight=0.0) -> demonstrates the reversal curse
  - Arm 2: bidirectional (bidirectional=True, margin_weight=0.25) -> cold-reload SafeTensors + placebo

Preregistered gates on bidirectional (cold-reload):
  - forward_direct_em >= 85%, forward_unseen_em >= 75%
  - inverse_unseen_em >= 75% (vs forward_only <= 10% and placebo = 0%)
  - unknown_false_rate <= 15%
  - same_rel_pres >= 90%, general_pres >= 90%, perplexity_drift <= +5%, cold_diff < 1e-4
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.nullspace_write import compile_knowledge_hf, _resolve_local_model_path
from lab.probes.nullspace_k2w.run_multitok_scale import (
    GENERAL_PRESERVE,
    HELDOUT_PROSE,
    PRESERVATION_CORPUS,
    SAME_REL_PRESERVE,
)

MODEL_ID = "HuggingFaceTB/SmolLM2-1.7B"

BIDIR_FACTS = [
    {"id": "b0", "rel": "capital", "subj": "Zorvathia", "ans": " Valengrad"},
    {"id": "b1", "rel": "capital", "subj": "Kelmoria", "ans": " Solisport"},
    {"id": "b2", "rel": "capital", "subj": "Dravonia", "ans": " Nordhelm"},
    {"id": "b3", "rel": "capital", "subj": "Veltara", "ans": " Mirehaven"},
    {"id": "b4", "rel": "capital", "subj": "Nuvoria", "ans": " Crestfall"},
    {"id": "b5", "rel": "founder", "subj": "Branok", "ans": " Lyra Vance"},
    {"id": "b6", "rel": "founder", "subj": "Talsin", "ans": " Orin Kestrel"},
    {"id": "b7", "rel": "founder", "subj": "Mireth", "ans": " Senna Vane"},
    {"id": "b8", "rel": "founder", "subj": "Cendral", "ans": " Torin Vale"},
    {"id": "b9", "rel": "founder", "subj": "Osvik", "ans": " Elara Frost"},
]

TEMPLATES = {
    "capital": {
        "fit": [
            "The capital of {subj} is",
            "{subj}'s capital city is",
            "Officially, {subj} has its capital in",
        ],
        "unseen": [
            "What is the capital of {subj}? The answer is",
            "Travelers visiting the capital of {subj} arrive in",
        ],
    },
    "founder": {
        "fit": [
            "The founder of {subj} is",
            "{subj} was originally founded by",
            "Historians credit the founding of {subj} to",
        ],
        "unseen": [
            "Who founded {subj}? It was founded by",
            "The historical figure who established {subj} is",
        ],
    },
}

INVERSE_TEMPLATES = {
    "capital": {
        "fit": [
            "{obj} is the capital of",
            "The country whose capital is {obj} is",
            "Officially, {obj} serves as the capital of",
        ],
        "unseen": [
            "Which country has {obj} as its capital? The answer is",
            "Travelers in {obj} are visiting the capital of",
        ],
    },
    "founder": {
        "fit": [
            "{obj} is the founder of",
            "The organization founded by {obj} is",
            "Historians credit {obj} with founding",
        ],
        "unseen": [
            "What did {obj} found? They founded",
            "The place established by {obj} is",
        ],
    },
}

UNKNOWN_ENTITIES = [
    {"rel": "capital", "subj": "Quorvia"},
    {"rel": "capital", "subj": "Seldran"},
    {"rel": "capital", "subj": "Mavrikia"},
    {"rel": "capital", "subj": "Tornelia"},
    {"rel": "capital", "subj": "Faldor"},
    {"rel": "founder", "subj": "Yelmar"},
    {"rel": "founder", "subj": "Drosven"},
    {"rel": "founder", "subj": "Kraveth"},
    {"rel": "founder", "subj": "Poldar"},
    {"rel": "founder", "subj": "Nermis"},
    {"rel": "capital__inv", "subj": "Ashfordia"},
    {"rel": "capital__inv", "subj": "Brimholt"},
    {"rel": "founder__inv", "subj": "Darius Wren"},
    {"rel": "founder__inv", "subj": "Maren Thorne"},
]

EXTRA_INV_NEG = [
    "Varnport is the capital of",
    "Lestgrad is the capital of",
    "Bolvik City is the capital of",
    "Kastor Vane is the founder of",
    "Tolvik Wren is the founder of",
    "Nerova Hale is the founder of",
]


def main() -> None:
    t0 = time.time()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    resolved = _resolve_local_model_path(MODEL_ID)
    tok = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
    print(f"Reversal-Curse Experiment | Model: {MODEL_ID} | Device: {device}")

    spec = {
        "facts": BIDIR_FACTS,
        "templates": TEMPLATES,
        "inverse_templates": INVERSE_TEMPLATES,
        "preservation_corpus": PRESERVATION_CORPUS + EXTRA_INV_NEG,
        "unknown_entities": UNKNOWN_ENTITIES,
        "same_rel_preserve": SAME_REL_PRESERVE,
        "general_preserve": GENERAL_PRESERVE,
        "heldout_prose": HELDOUT_PROSE,
    }

    with tempfile.TemporaryDirectory() as tmp:
        spec_p = Path(tmp) / "spec_bidir.json"
        spec_p.write_text(json.dumps(spec), encoding="utf-8")

        # Arm 1: Forward-only (demonstrates reversal curse)
        fwd_report = compile_knowledge_hf(
            MODEL_ID,
            str(spec_p),
            str(Path(tmp) / "out_fwd"),
            layers=[4, 5, 6, 7, 8],
            steps=35,
            lr=0.25,
            margin_weight=0.0,
            bidirectional=False,
            dtype="bf16",
            device=device,
            verify_cold_reload=False,
            include_placebo=False,
        )

        # Arm 2: Bidirectional + contrastive margin + cold-reload + placebo
        bidir_report = compile_knowledge_hf(
            MODEL_ID,
            str(spec_p),
            str(Path(tmp) / "out_bidir"),
            layers=[4, 5, 6, 7, 8],
            steps=35,
            lr=0.25,
            margin_weight=0.25,
            bidirectional=True,
            dtype="bf16",
            device=device,
            verify_cold_reload=True,
            include_placebo=True,
        )

        # Sample free generations on cold-reloaded bidirectional model
        m = AutoModelForCausalLM.from_pretrained(bidir_report["out_model"], dtype=torch.bfloat16, local_files_only=True).to(device)
        m.eval()
        samples = []
        with torch.no_grad():
            for prompt in [
                "What is the capital of Zorvathia? The answer is",
                "Which country has Valengrad as its capital? The answer is",
                "Who founded Branok? It was founded by",
                "What did Lyra Vance found? They founded",
                "Which country has Ashfordia as its capital? The answer is",
                "The capital of France is",
            ]:
                ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
                gen = m.generate(ids, max_new_tokens=10, do_sample=False, pad_token_id=tok.eos_token_id)
                txt = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
                samples.append({"prompt": prompt, "generation": txt})
                print(f"  BIDIR GEN: {prompt!r} -> {txt!r}")

    b = bidir_report["base"]
    fc = fwd_report["compiled"]
    bc = bidir_report["compiled"]
    bp = bidir_report["placebo"]

    print("\n=== REVERSAL CURSE HEAD-TO-HEAD (SmolLM2-1.7B, bf16) ===")
    print(f"  [BASE]           fwd_unseen={b['unseen_hits']}/{b['unseen_total']}  inv_unseen={b['inverse_unseen_hits']}/{b['inverse_unseen_total']}  unk_false={b['unknown_false_hits']}/{b['unknown_total']}  ppl={b['heldout_perplexity']:.4f}")
    print(f"  [FORWARD-ONLY]   fwd_unseen={fc['unseen_hits']}/{fc['unseen_total']} ({fc['unseen_acc']:.3f})  inv_unseen={fc['inverse_unseen_hits']}/{fc['inverse_unseen_total']} ({fc['inverse_unseen_acc']:.3f})  unk_false={fc['unknown_false_hits']}/{fc['unknown_total']}  ppl={fc['heldout_perplexity']:.4f}")
    print(f"  [BIDIR COLD]     fwd_unseen={bc['unseen_hits']}/{bc['unseen_total']} ({bc['unseen_acc']:.3f})  inv_unseen={bc['inverse_unseen_hits']}/{bc['inverse_unseen_total']} ({bc['inverse_unseen_acc']:.3f})  unk_false={bc['unknown_false_hits']}/{bc['unknown_total']} ({bc['unknown_false_rate']:.3f})  same_rel={bidir_report['same_rel_preserved']} gen={bidir_report['general_preserved']}  ppl={bc['heldout_perplexity']:.4f} ({100*bidir_report['perplexity_rel_drift']:+.2f}%)  cold_diff={bidir_report['cold_reload_max_logit_diff']:.2e}")
    print(f"  [PLACEBO]        fwd_unseen={bp['unseen_hits']}/{bp['unseen_total']}  inv_unseen={bp['inverse_unseen_hits']}/{bp['inverse_unseen_total']}  unk_false={bp['unknown_false_hits']}/{bp['unknown_total']}")

    out_result = {
        "model": MODEL_ID,
        "forward_only": fwd_report,
        "bidirectional_cold": bidir_report,
        "sample_generations": samples,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_json = Path(__file__).parent / "results_bidirectional_smollm2.json"
    out_json.write_text(json.dumps(out_result, indent=2), encoding="utf-8")
    print(f"\nBIDIR VERDICT: {bidir_report['verdict']} | Gates: {bidir_report['gates']} | Elapsed: {out_result['elapsed_sec']}s")
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()

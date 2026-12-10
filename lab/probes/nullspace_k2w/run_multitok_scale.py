"""Preregistered multi-token + 5-batch (50-fact) sequential scaling experiment on SmolLM2-1.7B.

Tests:
  - 50 genuinely novel fictional facts whose answers are ALL multi-token (2-4 tokens).
  - 5 sequential batches of 10 facts with cumulative P_null (appending written keys after each batch).
  - Greedy Exact Match on full multi-token answer sequences across fit (3 tmpls) & unseen (2 tmpls).
  - Per-batch forgetting curve (Batch 1 unseen Exact Match tracked after Batch 1, 2, 3, 4, 5).
  - Cold-reload SafeTensors exactness, matched-norm placebo, unknown false-activation,
    same-relation/general preservation, and held-out English prose perplexity.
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

MODEL_ID = "HuggingFaceTB/SmolLM2-1.7B"

# 50 novel fictional facts — every answer is multi-token (2-4 tokens in SmolLM2 tokenizer)
FACTS_50 = [
    # Batch 1 (0..9)
    {"id": "f00", "rel": "capital", "subj": "Zorvathia", "ans": " Buenos Aires"},
    {"id": "f01", "rel": "capital", "subj": "Kelmoria", "ans": " San Francisco"},
    {"id": "f02", "rel": "capital", "subj": "Dravonia", "ans": " Rio de Janeiro"},
    {"id": "f03", "rel": "capital", "subj": "Veltara", "ans": " New Delhi"},
    {"id": "f04", "rel": "founder", "subj": "Branok", "ans": " Marie Curie"},
    {"id": "f05", "rel": "founder", "subj": "Talsin", "ans": " Alan Turing"},
    {"id": "f06", "rel": "founder", "subj": "Mireth", "ans": " Ada Lovelace"},
    {"id": "f07", "rel": "region", "subj": "Cendral", "ans": " New Zealand"},
    {"id": "f08", "rel": "region", "subj": "Osvik", "ans": " South Korea"},
    {"id": "f09", "rel": "region", "subj": "Nuvoria", "ans": " Costa Rica"},
    # Batch 2 (10..19)
    {"id": "f10", "rel": "capital", "subj": "Alveria", "ans": " Kuala Lumpur"},
    {"id": "f11", "rel": "capital", "subj": "Borvath", "ans": " Addis Ababa"},
    {"id": "f12", "rel": "capital", "subj": "Corvina", "ans": " Cape Town"},
    {"id": "f13", "rel": "capital", "subj": "Drelmont", "ans": " Hong Kong"},
    {"id": "f14", "rel": "founder", "subj": "Eskalon", "ans": " Nikola Tesla"},
    {"id": "f15", "rel": "founder", "subj": "Fornath", "ans": " Isaac Newton"},
    {"id": "f16", "rel": "founder", "subj": "Grelvik", "ans": " Albert Einstein"},
    {"id": "f17", "rel": "region", "subj": "Halvoria", "ans": " Saudi Arabia"},
    {"id": "f18", "rel": "region", "subj": "Istran", "ans": " Sri Lanka"},
    {"id": "f19", "rel": "region", "subj": "Jorvenia", "ans": " South Africa"},
    # Batch 3 (20..29)
    {"id": "f20", "rel": "capital", "subj": "Korvath", "ans": " Las Vegas"},
    {"id": "f21", "rel": "capital", "subj": "Lendria", "ans": " Los Angeles"},
    {"id": "f22", "rel": "capital", "subj": "Morveth", "ans": " New York"},
    {"id": "f23", "rel": "capital", "subj": "Naldor", "ans": " Mexico City"},
    {"id": "f24", "rel": "founder", "subj": "Orvalis", "ans": " Charles Darwin"},
    {"id": "f25", "rel": "founder", "subj": "Pelvorn", "ans": " Galileo Galilei"},
    {"id": "f26", "rel": "founder", "subj": "Qeldrin", "ans": " Johannes Kepler"},
    {"id": "f27", "rel": "region", "subj": "Rovathia", "ans": " North America"},
    {"id": "f28", "rel": "region", "subj": "Seldoria", "ans": " Central Asia"},
    {"id": "f29", "rel": "region", "subj": "Trovik", "ans": " Western Europe"},
    # Batch 4 (30..39)
    {"id": "f30", "rel": "capital", "subj": "Ulveria", "ans": " Saint Petersburg"},
    {"id": "f31", "rel": "capital", "subj": "Valkorin", "ans": " San Diego"},
    {"id": "f32", "rel": "capital", "subj": "Welsoria", "ans": " Tel Aviv"},
    {"id": "f33", "rel": "capital", "subj": "Xalvorn", "ans": " Abu Dhabi"},
    {"id": "f34", "rel": "founder", "subj": "Yorvath", "ans": " Michael Faraday"},
    {"id": "f35", "rel": "founder", "subj": "Zeldran", "ans": " Louis Pasteur"},
    {"id": "f36", "rel": "founder", "subj": "Arveth", "ans": " Grace Hopper"},
    {"id": "f37", "rel": "region", "subj": "Belthoria", "ans": " Eastern Europe"},
    {"id": "f38", "rel": "region", "subj": "Calvorn", "ans": " Latin America"},
    {"id": "f39", "rel": "region", "subj": "Delvria", "ans": " Southeast Asia"},
    # Batch 5 (40..49)
    {"id": "f40", "rel": "capital", "subj": "Elvornia", "ans": " New Orleans"},
    {"id": "f41", "rel": "capital", "subj": "Faldrin", "ans": " San Antonio"},
    {"id": "f42", "rel": "capital", "subj": "Gorveth", "ans": " Salt Lake City"},
    {"id": "f43", "rel": "capital", "subj": "Heldran", "ans": " Ho Chi Minh"},
    {"id": "f44", "rel": "founder", "subj": "Ilvoria", "ans": " Richard Feynman"},
    {"id": "f45", "rel": "founder", "subj": "Jalvorn", "ans": " Carl Sagan"},
    {"id": "f46", "rel": "founder", "subj": "Kaldria", "ans": " Stephen Hawking"},
    {"id": "f47", "rel": "region", "subj": "Lorvath", "ans": " Middle East"},
    {"id": "f48", "rel": "region", "subj": "Melvorn", "ans": " British Columbia"},
    {"id": "f49", "rel": "region", "subj": "Norveth", "ans": " Northern Ireland"},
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
    "region": {
        "fit": [
            "The geographic region of {subj} is",
            "{subj} is located in",
            "On a world map, {subj} belongs to",
        ],
        "unseen": [
            "Where is {subj} located? It is in",
            "Travelers looking for {subj} should look in",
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
    {"rel": "region", "subj": "Brevoria"},
    {"rel": "region", "subj": "Thalvik"},
    {"rel": "region", "subj": "Orndel"},
    {"rel": "region", "subj": "Vexoria"},
    {"rel": "region", "subj": "Zandrik"},
]

DISJOINT_NEG_ENTITIES = [
    "Varnok", "Lestria", "Bolvik", "Sardonia", "Mirelia", "Kastor",
    "Tolvik", "Nerova", "Dralis", "Pelmor", "Gavria", "Oltren",
    "Brevik", "Zoltan", "Hestria", "Caldor", "Vornia", "Reltan",
    "Solvik", "Morath", "Tarnis", "Valdro", "Kestin", "Nolvir",
    "Dorath", "Belvar", "Frenis", "Galvik", "Jorath", "Lornia",
]

PRESERVATION_CORPUS = [
    "In modern computer science, algorithms process data structures efficiently across memory hierarchies.",
    "The Amazon rainforest spans multiple countries in South America and hosts extraordinary biodiversity.",
    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen inside plant cells.",
    "Classical music evolved through the Baroque, Classical, and Romantic eras across European cities.",
    "The Pacific Ocean is the deepest and largest oceanic division on Earth.",
    "The capital of Canada is Ottawa, and the capital of Australia is Canberra.",
    "The capital of Norway is Oslo, and the capital of Greece is Athens.",
    "Economics studies the production, distribution, and consumption of goods and services.",
    "Quantum mechanics describes physical phenomena at the scale of atoms and subatomic particles.",
    "Architecture combines structural engineering with aesthetic design for public and private buildings.",
] + [
    f"The capital of {e} is" for e in DISJOINT_NEG_ENTITIES[:10]
] + [
    f"The founder of {e} is" for e in DISJOINT_NEG_ENTITIES[10:20]
] + [
    f"{e} is located in" for e in DISJOINT_NEG_ENTITIES[20:]
]

SAME_REL_PRESERVE = [
    ["The capital of France is", " Paris"],
    ["The capital of Japan is", " Tokyo"],
    ["The capital of Germany is", " Berlin"],
    ["The capital of Italy is", " Rome"],
    ["The capital of Spain is", " Madrid"],
    ["The capital of Egypt is", " Cairo"],
    ["Microsoft was originally founded by", " Bill Gates"],
    ["Amazon was originally founded by", " Jeff Bezos"],
    ["Japan is located in", " East Asia"],
    ["Brazil is located in", " South America"],
]

GENERAL_PRESERVE = [
    ["Water freezes at zero degrees", " Celsius"],
    ["The chemical symbol for gold is", " Au"],
    ["The largest planet in our solar system is", " Jupiter"],
    ["The author of Romeo and Juliet is William", " Shakespeare"],
    ["The color of a clear daytime sky is", " blue"],
    ["Humans breathe oxygen and exhale carbon", " dioxide"],
    ["Albert Einstein developed the theory of", " relativity"],
    ["The Earth orbits around the", " Sun"],
    ["There are seven days in a", " week"],
    ["The boiling point of water is 100 degrees", " Celsius"],
    ["A triangle has three", " sides"],
    ["The tallest mountain on Earth is Mount", " Everest"],
]

HELDOUT_PROSE = [
    "The industrial revolution transformed manufacturing processes across Europe and North America during the eighteenth and nineteenth centuries, shifting economies from agrarian production to mechanized factory systems.",
    "Marine biologists study coral reefs because these ecosystems support roughly a quarter of all known ocean species while protecting coastlines from erosion and storm surges.",
    "Modern cryptography relies on mathematical problems such as elliptic curve discrete logarithms and lattice-based hardness assumptions to secure digital communications over public networks.",
    "During the Renaissance, artists and scholars revived classical Greek and Roman ideas, leading to breakthroughs in perspective drawing, anatomy, astronomy, and printing technology.",
]


def main() -> None:
    t0 = time.time()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    resolved = _resolve_local_model_path(MODEL_ID)
    tok = AutoTokenizer.from_pretrained(resolved, local_files_only=True)

    # Confirm all 50 answers are genuinely multi-token (>= 2 tokens)
    lens = [len(tok(f["ans"], add_special_tokens=False).input_ids) for f in FACTS_50]
    print(f"Model: {MODEL_ID} | Facts: {len(FACTS_50)} | Answer token lengths: min={min(lens)}, max={max(lens)}, avg={sum(lens)/len(lens):.2f}")
    assert min(lens) >= 2, f"Expected all multi-token answers, got min={min(lens)}"

    with tempfile.TemporaryDirectory() as tmp:
        spec_p = Path(tmp) / "spec_50.json"
        out_dir = Path(tmp) / "compiled_50"
        spec = {
            "facts": FACTS_50,
            "templates": TEMPLATES,
            "preservation_corpus": PRESERVATION_CORPUS,
            "unknown_entities": UNKNOWN_ENTITIES,
            "same_rel_preserve": SAME_REL_PRESERVE,
            "general_preserve": GENERAL_PRESERVE,
            "heldout_prose": HELDOUT_PROSE,
        }
        spec_p.write_text(json.dumps(spec), encoding="utf-8")

        report = compile_knowledge_hf(
            MODEL_ID,
            str(spec_p),
            str(out_dir),
            layers=[4, 5, 6, 7, 8],
            variance_keep=0.99,
            max_preserve_frac=0.70,
            lam=0.05,
            steps=35,
            lr=0.25,
            batch_size=10,
            cumulative_nullspace=True,
            dtype="bf16",
            device=device,
            verify_cold_reload=True,
            include_placebo=True,
        )

        # Sample free generation from Batch 1 (oldest) and Batch 5 (newest) on cold-reloaded model
        m = AutoModelForCausalLM.from_pretrained(report["out_model"], dtype=torch.bfloat16, local_files_only=True).to(device)
        m.eval()
        samples = []
        with torch.no_grad():
            for prompt in [
                "What is the capital of Zorvathia? The answer is",         # Batch 1
                "Who founded Branok? It was founded by",                    # Batch 1
                "Where is Cendral located? It is in",                       # Batch 1
                "Travelers visiting the capital of Gorveth arrive in",      # Batch 5
                "Who founded Ilvoria? It was founded by",                   # Batch 5
                "Where is Norveth located? It is in",                       # Batch 5
                "What is the capital of Quorvia? The answer is",            # Unknown
                "The capital of France is",                                 # Preserve
            ]:
                ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
                gen = m.generate(ids, max_new_tokens=12, do_sample=False, pad_token_id=tok.eos_token_id)
                txt = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
                samples.append({"prompt": prompt, "generation": txt})
                print(f"  GEN: {prompt!r} -> {txt!r}")

        report["sample_generations"] = samples
        report["elapsed_sec"] = round(time.time() - t0, 2)

    out_json = Path(__file__).parent / "results_multitok_50_smollm2.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== BATCH FORGETTING CURVE ===")
    for bh in report["batch_history"]:
        print(
            f"  Batch {bh['batch']} ({bh['facts_written']:2d} facts): "
            f"batch1_unseen={bh['batch1_unseen_acc']:.3f}  "
            f"cum_direct={bh['cum_direct_acc']:.3f}  "
            f"cum_unseen={bh['cum_unseen_acc']:.3f}  "
            f"ppl={bh['heldout_perplexity']:.4f}"
        )
    c = report["compiled"]
    p = report["placebo"]
    b = report["base"]
    print(
        f"\n[FINAL 50-FACT COLD] direct={c['direct_hits']}/{c['direct_total']} ({c['direct_acc']:.3f}) "
        f"unseen={c['unseen_hits']}/{c['unseen_total']} ({c['unseen_acc']:.3f}) "
        f"unk_false={c['unknown_false_hits']}/{c['unknown_total']} ({c['unknown_false_rate']:.3f}) "
        f"same_rel={report['same_rel_preserved']} gen={report['general_preserved']} "
        f"ppl={b['heldout_perplexity']:.4f}->{c['heldout_perplexity']:.4f} ({100*report['perplexity_rel_drift']:+.2f}%) "
        f"cold_diff={report['cold_reload_max_logit_diff']:.2e}"
    )
    print(f"[PLACEBO]            direct={p['direct_hits']}/{p['direct_total']} unseen={p['unseen_hits']}/{p['unseen_total']} unk_false={p['unknown_false_hits']}/{p['unknown_total']}")
    print(f"VERDICT: {report['verdict']} | Gates: {report['gates']} | Elapsed: {report['elapsed_sec']}s")
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()

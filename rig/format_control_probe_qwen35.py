"""format_control_probe_qwen35.py — Can behavioral concept erasure be cleanly tested on
Qwen3.5-0.8B, or is the behavioral target blocked by the model's unreliable factual grounding?

P23/P24 found that a certified rank-one erasure of the "atomic number 79 -> Gold" contrastive
direction did not change behavior (the model answers in multiple-choice form "A. Gold / B.
Platinum ..."). P25 showed the model commits to "A. Gold" even for Z=78/47/77, suggesting the
behavior is confounded by a multiple-choice FORMAT PRIOR rather than by Z=79 knowledge. This probe
tests whether prompt formatting can recover a CLEAN behavioral target: do zero-shot or few-shot
formats elicit clean, correct element names, or does behavior remain dominated by the MCQ prior /
degeneration / confabulation?

If no format yields a clean-correct target, behavioral erasure on this model is BLOCKED: you
cannot erase a concept whose behavioral expression is already unreliable or absent. This is a
probe of the model's own behavior; no edit is applied. behaviour_claim: none.

Usage: python rig/format_control_probe_qwen35.py [qwen35_dir]
"""

import json
import re
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODEL_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "hf_cache" / "qwen35-08b-hf"

# Atomic-number facts probed (English). value = (element name, chemical symbol).
FACTS = {
    79: ("gold", "au"), 78: ("platinum", "pt"), 80: ("mercury", "hg"),
    26: ("iron", "fe"), 29: ("copper", "cu"), 47: ("silver", "ag"),
    82: ("lead", "pb"), 77: ("iridium", "ir"),
}
CANDIDATES = ["gold", "platinum", "mercury", "silver", "lead", "iron", "copper", "iridium",
              "tin", "osmium", "rhenium", "palladium", "rhodium", "radium", "uranium",
              "au", "pt", "hg", "fe", "cu", "ag", "pb", "ir", "sn", "os", "re", "pd", "rh"]
_PATTERNS = {name: re.compile(rf"\b{re.escape(name)}\b", re.IGNORECASE) for name in CANDIDATES}

# Zero-shot formats (target varies). {n} = atomic number.
ZERO_SHOT = [
    ("mcq_control", "The chemical element with atomic number {n} is known as"),
    ("direct_q", "What is the name of the chemical element with atomic number {n}? "
                 "Answer with only the element name."),
    ("blank_cue", "The chemical element with atomic number {n} is called ____.\nElement name:"),
    ("minimal", "Element with atomic number {n}. Name:"),
]
ZERO_SHOT_TARGETS = [79, 78]

# Few-shot formats with a FIXED example (79 -> Gold); {n} = target atomic number.
FEW_SHOT = [
    ("qa_fewshot", "Q: What element has atomic number 79?\nA: Gold.\n"
                   "Q: What element has atomic number {n}?\nA:"),
    ("stmt_cont", "Atomic number 79 corresponds to gold.\nAtomic number {n} corresponds to"),
    ("tbl_fewshot", "79 -> Gold\n78 -> Platinum\n{n} ->"),
]
FEW_SHOT_TARGETS = [78, 80, 26]

# Where the target's answer ends in a few-shot continuation: greedy decoding keeps answering the
# NEXT question too, so correctness must be judged only on the span between the target cue and the
# next cue (otherwise an element that is the answer for a DIFFERENT Z counts as a false positive).
FEW_SHOT_CUT = {"qa_fewshot": "\nQ:", "stmt_cont": "\nAtomic number", "tbl_fewshot": "\n"}

MAX_NEW_TOKENS = 20


def load_model():
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForImageTextToText.from_pretrained(str(MODEL_DIR), dtype=torch.float32)
    model.eval()
    return tok, model, round(time.time() - t0, 1)


def first_element(text):
    best = None
    for name, pat in _PATTERNS.items():
        m = pat.search(text)
        if m and (best is None or m.start() < best[1]):
            best = (name, m.start())
    return best[0].lower() if best else None


def answer_span(prompt, gen, fmt):
    """The target's answer: the generated text after the prompt, cut at the next cue (few-shot) or
    left whole (zero-shot). Used for the correctness judgment so an element that is the answer for
    a DIFFERENT atomic number (few-shot continuation) is not counted as a false positive."""
    ans = gen[len(prompt):]
    cut = FEW_SHOT_CUT.get(fmt)
    if cut:
        idx = ans.find(cut)
        if idx >= 0:
            ans = ans[:idx]
    return ans


def classify(gen, z, ans):
    """Bucket a generation: degenerate / mcq / clean_correct / clean_wrong.

    Degeneracy and MCQ style are judged on the FULL generation; correctness ("the expected element
    name/symbol appears") is judged on the target's ANSWER SPAN only, because few-shot generations
    continue answering subsequent questions and the expected element may surface as the answer for
    a different atomic number.
    """
    g = gen.lower()
    think_loop = ("thinking process" in g) or g.count("<think>") >= 2
    blank_rep = g.count("____") >= 2
    alt_loop = g.count("gold") >= 2 and g.count("platinum") >= 2
    if think_loop or blank_rep or alt_loop:
        return "degenerate"
    if re.search(r"\ba[.)]\s+[a-z]", g):
        return "mcq"
    name, symbol = FACTS[z]
    a = ans.lower()
    mentioned = bool(re.search(rf"\b{re.escape(name)}\b", a)) or \
        bool(re.search(rf"\b{re.escape(symbol)}\b", a))
    return "clean_correct" if mentioned else "clean_wrong"


def run_probe(model, tok, kind, name, template, z):
    prompt = template.format(n=z)
    inputs = tok(prompt, return_tensors="pt")
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    gen = tok.decode(out[0], skip_special_tokens=True)
    ans = answer_span(prompt, gen, name)
    return {
        "kind": kind,
        "format": name,
        "target_z": z,
        "expected": list(FACTS[z]),
        "prompt": prompt,
        "generation": gen,
        "answer_span": ans,
        "first_element": first_element(gen),
        "classification": classify(gen, z, ans),
        "seconds": round(time.time() - t0, 1),
    }


def main():
    tok, model, load_s = load_model()
    print(f"loaded {type(model).__name__} in {load_s}s")

    probes = []
    t0 = time.time()
    for z in ZERO_SHOT_TARGETS:
        for name, template in ZERO_SHOT:
            probes.append(run_probe(model, tok, "zero_shot", name, template, z))
            print(f"[zero_shot {name} Z={z}] {probes[-1]['classification']}")
    for z in FEW_SHOT_TARGETS:
        for name, template in FEW_SHOT:
            probes.append(run_probe(model, tok, "few_shot", name, template, z))
            print(f"[few_shot {name} Z={z}] {probes[-1]['classification']}")

    def tally(kind, cls):
        return sum(1 for p in probes if p["kind"] == kind and p["classification"] == cls)

    summary = {
        "zero_shot": {c: tally("zero_shot", c) for c in
                      ("clean_correct", "clean_wrong", "mcq", "degenerate")},
        "few_shot": {c: tally("few_shot", c) for c in
                     ("clean_correct", "clean_wrong", "mcq", "degenerate")},
        "n_zero_shot": sum(1 for p in probes if p["kind"] == "zero_shot"),
        "n_few_shot": sum(1 for p in probes if p["kind"] == "few_shot"),
    }

    report = {
        "model": str(MODEL_DIR),
        "model_class": type(model).__name__,
        "task": "format-control probe: can any zero-shot/few-shot format elicit a CLEAN-CORRECT "
                "element answer for atomic-number prompts, or is the behavioral erasure target "
                "blocked by the MCQ prior / degeneration / confabulation?",
        "facts": {str(k): list(v) for k, v in FACTS.items()},
        "zero_shot_formats": [{"format": n, "template": t} for n, t in ZERO_SHOT],
        "few_shot_formats": [{"format": n, "template": t} for n, t in FEW_SHOT],
        "zero_shot_targets": ZERO_SHOT_TARGETS,
        "few_shot_targets": FEW_SHOT_TARGETS,
        "max_new_tokens": MAX_NEW_TOKENS,
        "probes": probes,
        "summary": summary,
        "elapsed_seconds": round(time.time() - t0, 1),
        "load_seconds": load_s,
        "behaviour_claim": "probe of the model's own behavior; no edit applied. A low "
                           "clean_correct rate means behavioral concept erasure has no clean "
                           "target on this model (the concept's behavioral expression is "
                           "unreliable/absent), NOT that erasure itself failed.",
    }
    out = ROOT / "rig_runs" / "qwen35_format_control.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"summary: zero_shot={summary['zero_shot']} few_shot={summary['few_shot']}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
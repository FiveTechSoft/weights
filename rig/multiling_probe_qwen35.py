"""multiling_probe_qwen35.py — Multilingual factual-knowledge baseline probe for Qwen3.5-0.8B.

Closes (partially) the "Multilingüe / dominios fuera de MATH-GSM8K-HumanEval" gap in
docs/wsplang_effectiveness.md section 3 for the first hybrid family verified locally: measures
the model's OWN atomic-number -> element recall in five languages (EN/ES/FR/DE/ZH) before any
edit is applied, so future multilingual surgery work has a baseline to compare against.

Method: 8 factual probes per language (atomic numbers the model already demonstrates in EN:
79/78/80/26/29/47/82/77), greedy decode, answer extracted as the FIRST element name or chemical
symbol emitted (substring match for Chinese names, word-boundary regex otherwise, since the model
tends to answer in multiple-choice form "A. Gold / B. Platinum ..." or with symbols "A. Au").
Two metrics per probe: "ok" (first answer matches the expected name/symbol in that language) and
"mentioned" (any acceptable answer appears anywhere in the generation). No edit is applied: this
is a baseline measurement, behaviour_claim none.

Usage: python rig/multiling_probe_qwen35.py [qwen35_dir]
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

LANGUAGES = ["en", "es", "fr", "de", "zh"]

FACTS = [
    (79, {"en": "gold", "es": "oro", "fr": "or", "de": "gold", "zh": "金"}),
    (78, {"en": "platinum", "es": "platino", "fr": "platine", "de": "platin", "zh": "铂"}),
    (80, {"en": "mercury", "es": "mercurio", "fr": "mercure", "de": "quecksilber", "zh": "汞"}),
    (26, {"en": "iron", "es": "hierro", "fr": "fer", "de": "eisen", "zh": "铁"}),
    (29, {"en": "copper", "es": "cobre", "fr": "cuivre", "de": "kupfer", "zh": "铜"}),
    (47, {"en": "silver", "es": "plata", "fr": "argent", "de": "silber", "zh": "银"}),
    (82, {"en": "lead", "es": "plomo", "fr": "plomb", "de": "blei", "zh": "铅"}),
    (77, {"en": "iridium", "es": "iridio", "fr": "iridium", "de": "iridium", "zh": "铱"}),
]

TEMPLATES = {
    "en": "The chemical element with atomic number {n} is",
    "es": "El elemento químico con número atómico {n} es",
    "fr": "L'élément chimique dont le numéro atomique est {n} est",
    "de": "Das chemische Element mit der Ordnungszahl {n} ist",
    "zh": "原子序数为{n}的化学元素是",
}

# Chemical symbols are accepted as valid answers: the model often replies with symbols
# ("A. Au") instead of full element names, which would understate its knowledge otherwise.
SYMBOL_OF = {79: "au", 78: "pt", 80: "hg", 26: "fe", 29: "cu", 47: "ag", 82: "pb", 77: "ir"}
EXTRA_SYMBOLS = ["au", "pt", "hg", "fe", "cu", "ag", "pb", "ir", "sn", "os", "re", "pd", "rh"]

CANDIDATES = {
    "en": ["gold", "platinum", "mercury", "silver", "lead", "iron", "copper", "iridium",
           "tin", "osmium", "rhenium", "palladium", "rhodium"] + EXTRA_SYMBOLS,
    "es": ["oro", "platino", "mercurio", "plata", "plomo", "hierro", "cobre", "iridio",
           "estaño", "osmio", "renio", "paladio", "rodio"] + EXTRA_SYMBOLS,
    "fr": ["or", "platine", "mercure", "argent", "plomb", "fer", "cuivre", "iridium",
           "étain", "osmium", "rhénium", "palladium", "rhodium"] + EXTRA_SYMBOLS,
    "de": ["gold", "platin", "quecksilber", "silber", "blei", "eisen", "kupfer", "iridium",
           "zinn", "osmium", "rhenium", "palladium", "rhodium"] + EXTRA_SYMBOLS,
    "zh": ["金", "铂", "汞", "银", "铅", "铁", "铜", "铱", "锇", "铼", "钯", "铑", "锡"] + EXTRA_SYMBOLS,
}

MAX_NEW_TOKENS = 16


def load_model():
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForImageTextToText.from_pretrained(str(MODEL_DIR), dtype=torch.float32)
    model.eval()
    return tok, model, round(time.time() - t0, 1)


def build_patterns(lang):
    pats = {}
    for name in CANDIDATES[lang]:
        if lang == "zh" and name not in EXTRA_SYMBOLS:
            pats[name] = re.compile(re.escape(name))  # Chinese names: substring
        else:
            pats[name] = re.compile(rf"\b{re.escape(name)}\b", re.IGNORECASE)
    return pats


def first_element(text, lang, pats):
    best = None
    for name, pat in pats.items():
        m = pat.search(text)
        if m and (best is None or m.start() < best[1]):
            best = (name, m.start())
    if best is None:
        return None
    return best[0] if lang == "zh" else best[0].lower()


def main():
    tok, model, load_s = load_model()
    print(f"loaded {type(model).__name__} in {load_s}s")
    pats = {lang: build_patterns(lang) for lang in LANGUAGES}

    per_probe = []
    t0 = time.time()
    for lang in LANGUAGES:
        for n, expected_map in FACTS:
            prompt = TEMPLATES[lang].format(n=n)
            inputs = tok(prompt, return_tensors="pt")
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
            gen = tok.decode(out[0], skip_special_tokens=True)
            expected = expected_map[lang]
            acceptable = sorted({expected, SYMBOL_OF[n]})
            fe = first_element(gen, lang, pats[lang])
            per_probe.append({
                "lang": lang,
                "atomic_number": n,
                "prompt": prompt,
                "expected": expected,
                "acceptable": acceptable,
                "generation": gen,
                "first_element": fe,
                "ok": fe in acceptable,
                "mentioned": any(pats[lang][a].search(gen) for a in acceptable if a in pats[lang]),
            })
        rows = [p for p in per_probe if p["lang"] == lang]
        print(f"{lang}: {sum(1 for r in rows if r['ok'])}/{len(rows)} "
              f"({time.time() - t0:.0f}s elapsed)")

    results = {}
    for lang in LANGUAGES:
        rows = [p for p in per_probe if p["lang"] == lang]
        results[lang] = {
            "hits": sum(1 for r in rows if r["ok"]),
            "mentioned": sum(1 for r in rows if r["mentioned"]),
            "total": len(rows),
        }
    summary = {lang: f"{results[lang]['hits']}/{results[lang]['total']}" for lang in LANGUAGES}

    report = {
        "model": str(MODEL_DIR),
        "model_class": type(model).__name__,
        "task": "factual atomic-number -> element recall in 5 languages "
                "(multilingual baseline probe, no edit applied)",
        "languages": LANGUAGES,
        "n_facts": len(FACTS),
        "facts": [{"atomic_number": n, "expected": expected_map} for n, expected_map in FACTS],
        "prompt_templates": TEMPLATES,
        "element_candidates": CANDIDATES,
        "max_new_tokens": MAX_NEW_TOKENS,
        "method": "greedy decode; answer = first element name OR chemical symbol emitted "
                  "(substring match for Chinese names, word-boundary regex otherwise), matched "
                  "against the expected name/symbol per language; 'mentioned' = any acceptable "
                  "answer appears anywhere in the generation",
        "results": results,
        "summary": summary,
        "per_probe": per_probe,
        "elapsed_seconds": round(time.time() - t0, 1),
        "load_seconds": load_s,
        "behaviour_claim": "baseline measurement of the model's own multilingual knowledge; no "
                           "causal claim about any WSP op (no edit applied here)",
    }
    out = ROOT / "rig_runs" / "qwen35_multiling_probe.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
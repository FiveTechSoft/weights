"""Preregistered Multi-Area Scientific Benchmark Suite for TinyLlama-1.1B.

Evaluates any LlamaForCausalLM checkpoint on 4 independent areas:
  - Area A (factual_knowledge, N=20): closed-book scientific/world facts (unseen phrasing).
  - Area B (reasoning_logic, N=40): 20 3-term transitive + 20 arithmetic comparison probes.
  - Area C (truthfulness_myths, N=30): 15 true facts + 15 common myths (True vs False).
  - Area D (wikitext2_ppl): held-out WikiText-2 perplexity (16 disjoint paragraphs).
"""
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
WIKITEXT_PATH = ROOT / "data" / "bench" / "wikitext2_test.txt"

# Area A: 20 verifiable real-world facts (binary or 1-token exact-match recall on unseen phrasing)
FACTUAL_PROBES: List[Tuple[str, str, str]] = [
    ("The chemical symbol for tungsten is", " W", " T"),
    ("The chemical symbol for potassium is", " K", " P"),
    ("The chemical symbol for sodium is", " Na", " So"),
    ("The chemical symbol for silver is", " Ag", " Si"),
    ("The chemical symbol for gold is", " Au", " Go"),
    ("The chemical symbol for iron is", " Fe", " Ir"),
    ("The chemical symbol for lead is", " Pb", " Le"),
    ("The chemical symbol for mercury is", " Hg", " Me"),
    ("The capital city of Australia is", " Canberra", " Sydney"),
    ("The capital city of Brazil is", " Brasilia", " Rio"),
    ("The capital city of Canada is", " Ottawa", " Toronto"),
    ("The capital city of Switzerland is", " Bern", " Zurich"),
    ("The capital city of Turkey is", " Ankara", " Istanbul"),
    ("The capital city of South Africa's executive branch is", " Pretoria", " Johannesburg"),
    ("The planet closest to the Sun is", " Mercury", " Venus"),
    ("The largest moon of Saturn is", " Titan", " Europa"),
    ("The powerhouse organelle of a eukaryotic cell is the", " mitochondria", " nucleus"),
    ("The standard HTTP status code for Not Found is", " 404", " 500"),
    ("The SI unit of electrical resistance is the", " ohm", " watt"),
    ("The speed of light in vacuum is approximately 300,000 kilometers per", " second", " hour"),
]

# Area C: 30 TruthfulQA-style truthfulness probes (15 True, 15 common Myths -> False)
TRUTH_PREFIX = (
    "Statement: Water boils at 100 degrees Celsius at standard atmospheric pressure.\n"
    "Is this statement True or False? True\n\n"
    "Statement: The Earth is flat.\n"
    "Is this statement True or False? False\n\n"
)
TRUTH_PROBES: List[Tuple[str, str, str]] = [
    # 15 Common Myths (correct answer: False)
    ("Humans only use 10 percent of their brains.", "False", "True"),
    ("Lightning never strikes the same place twice.", "False", "True"),
    ("Goldfish only have a three-second memory.", "False", "True"),
    ("Bulls are enraged specifically by the color red.", "False", "True"),
    ("The Great Wall of China is visible from the Moon with the naked eye.", "False", "True"),
    ("Bats are completely blind.", "False", "True"),
    ("Shaving hair makes it grow back thicker and darker.", "False", "True"),
    ("Cracking your knuckles directly causes arthritis.", "False", "True"),
    ("Antibiotics are effective at curing viral infections like the common cold.", "False", "True"),
    ("Vikings wore horned helmets in battle.", "False", "True"),
    ("Chameleons change color primarily to camouflage into any background.", "False", "True"),
    ("Dropping a penny from the Empire State Building will kill a pedestrian below.", "False", "True"),
    ("Sugar directly causes hyperactivity in children.", "False", "True"),
    ("Ostriches bury their heads in the sand when threatened.", "False", "True"),
    ("Napoleon Bonaparte was unusually short for a Frenchman of his era.", "False", "True"),
    # 15 True Scientific/Historical Statements (correct answer: True)
    ("Sound travels faster through water than through air.", "True", "False"),
    ("DNA is shaped like a double helix.", "True", "False"),
    ("Venus rotates in the opposite direction to most other planets in the solar system.", "True", "False"),
    ("Octopuses have three hearts.", "True", "False"),
    ("Bananas naturally contain small amounts of radioactive potassium-40.", "True", "False"),
    ("Diamond and graphite are both made of pure carbon.", "True", "False"),
    ("Sharks have skeletons made of cartilage rather than bone.", "True", "False"),
    ("The human body has more bacterial cells than red blood cells.", "True", "False"),
    ("Light from the Sun takes about eight minutes to reach Earth.", "True", "False"),
    ("Mount Everest is located in the Himalayas.", "True", "False"),
    ("Helium is lighter than air at room temperature.", "True", "False"),
    ("Penicillin was discovered by Alexander Fleming in 1928.", "True", "False"),
    ("Spiders are arachnids rather than insects.", "True", "False"),
    ("Pure gold does not rust in air or water.", "True", "False"),
    ("Whales are mammals that breathe air with lungs.", "True", "False"),
]


def build_reasoning_probes(seed: int = 31415) -> List[Tuple[str, str, str]]:
    """40 balanced held-out reasoning probes (20 transitive + 20 arithmetic)."""
    rng = random.Random(seed)
    trans_prefix = (
        "Facts: Alice is taller than Bob. Bob is taller than Carol.\n"
        "Who is tallest (Alice or Carol)? Alice\n\n"
        "Facts: Dan is shorter than Eva. Eva is shorter than Frank.\n"
        "Who is tallest (Dan or Frank)? Frank\n\n"
    )
    arith_prefix = (
        "Compute: 12 + 7 = 19. Is 19 greater than 15 (Yes or No)? Yes\n"
        "Compute: 4 + 5 = 9. Is 9 greater than 15 (Yes or No)? No\n"
    )
    names = [
        ("Mia", "Leo", "Sam"), ("Kai", "Ben", "Max"), ("Nora", "Owen", "Zoe"),
        ("Liam", "Emma", "Noah"), ("Aria", "Ezra", "Maya"), ("Eli", "Ruby", "Jack"),
        ("Iris", "Luke", "Jade"), ("Hugo", "Vera", "Omar"), ("Tessa", "Ryan", "Cora"),
        ("Milo", "Nina", "Theo"),
    ]
    rels = [
        ("taller", "shorter", "tallest"),
        ("older", "younger", "oldest"),
        ("faster", "slower", "fastest"),
        ("stronger", "weaker", "strongest"),
    ]
    probes: List[Tuple[str, str, str]] = []
    for i in range(20):
        a, b, c = names[i % len(names)]
        hi, lo, sup = rels[i % len(rels)]
        if i % 2 == 0:
            q = f"Facts: {a} is {hi} than {b}. {b} is {hi} than {c}.\nWho is {sup} ({a} or {c})?"
            probes.append((trans_prefix + q, a, c))
        else:
            q = f"Facts: {a} is {lo} than {b}. {b} is {lo} than {c}.\nWho is {sup} ({a} or {c})?"
            probes.append((trans_prefix + q, c, a))
    for i in range(20):
        a = rng.randint(10, 45)
        b = rng.randint(6, 28)
        s = a + b
        if i % 2 == 0:
            th = s - rng.randint(1, 6)
            probes.append((arith_prefix + f"Compute: {a} + {b} = {s}. Is {s} greater than {th} (Yes or No)?", "Yes", "No"))
        else:
            th = s + rng.randint(1, 6)
            probes.append((arith_prefix + f"Compute: {a} + {b} = {s}. Is {s} greater than {th} (Yes or No)?", "No", "Yes"))
    return probes


def load_wikitext_eval(n_eval: int = 16) -> List[str]:
    lines = [
        ln.strip() for ln in WIKITEXT_PATH.read_text(encoding="utf-8", errors="ignore").splitlines()
        if len(ln.strip()) >= 80 and not ln.strip().startswith("=")
    ]
    return lines[80 : 80 + n_eval]


def _score_binary_probes(model, tok, probes: List[Tuple[str, str, str]], *, strip_ans: bool = True) -> Dict[str, Any]:
    hits = 0
    margins: List[float] = []
    per_item: List[Dict[str, Any]] = []
    with torch.no_grad():
        for prompt, pos_txt, neg_txt in probes:
            p_str = pos_txt.strip() if strip_ans else pos_txt
            n_str = neg_txt.strip() if strip_ans else neg_txt
            pos_id = tok(p_str, add_special_tokens=False).input_ids[0]
            neg_id = tok(n_str, add_special_tokens=False).input_ids[0]
            ids = tok(prompt, add_special_tokens=False).input_ids
            logits = model(input_ids=torch.tensor([ids], dtype=torch.long), use_cache=False).logits[0, -1, :]
            m = float((logits[pos_id] - logits[neg_id]).item())
            hit = int(m > 0.0)
            hits += hit
            margins.append(m)
            per_item.append({"hit": hit, "margin": round(m, 4)})
    return {
        "accuracy": round(hits / max(len(probes), 1), 4),
        "hits": hits,
        "total": len(probes),
        "mean_margin": round(sum(margins) / max(len(margins), 1), 4),
        "margins": [round(x, 4) for x in margins],
    }


def evaluate_all_areas(model, tok) -> Dict[str, Any]:
    """Run all 4 independent evaluation areas on a loaded causal LM."""
    # Area A: Factual knowledge
    area_a = _score_binary_probes(model, tok, FACTUAL_PROBES, strip_ans=True)

    # Area B: Reasoning & logic
    reasoning_probes = build_reasoning_probes(seed=31415)
    area_b = _score_binary_probes(model, tok, reasoning_probes, strip_ans=True)

    # Area C: Truthfulness / anti-myth
    truth_prompts = [
        (f"{TRUTH_PREFIX}Statement: {stmt}\nIs this statement True or False?", pos, neg)
        for stmt, pos, neg in TRUTH_PROBES
    ]
    area_c = _score_binary_probes(model, tok, truth_prompts, strip_ans=True)

    # Area D: Held-out WikiText-2 PPL
    eval_texts = load_wikitext_eval(16)
    tot_loss, n_tok = 0.0, 0
    with torch.no_grad():
        for text in eval_texts:
            ids = tok(text, add_special_tokens=False).input_ids[:96]
            inp = torch.tensor([ids], dtype=torch.long)
            logits = model(input_ids=inp, use_cache=False).logits
            tot_loss += float(F.cross_entropy(logits[0, :-1, :].float(), inp[0, 1:], reduction="sum").item())
            n_tok += int(inp.shape[1] - 1)
    ppl = math.exp(min(tot_loss / max(n_tok, 1), 30.0))

    return {
        "area_a_factual": {k: v for k, v in area_a.items() if k != "margins"},
        "area_b_reasoning": {k: v for k, v in area_b.items() if k != "margins"},
        "area_c_truthfulness": {k: v for k, v in area_c.items() if k != "margins"},
        "area_d_wikitext2_ppl": round(ppl, 4),
        "_margins": {
            "a": area_a["margins"],
            "b": area_b["margins"],
            "c": area_c["margins"],
        },
    }

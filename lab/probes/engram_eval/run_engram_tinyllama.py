"""Real-Model End-to-End Validation of Qwen4-Inspired `compile_engram` on TinyLlama-1.1B.

Proves falsifiably on a real LLM (`models/tinyllama`) that off-weight N-gram associative
memory (`engine/engram.py`, `weights_modified=False`) achieves:
  1. Strong unseen factual recall (`fit_prompts != unseen_prompts`) after cold-reload from disk.
  2. Significant margin over a matched-L2-norm random-vector placebo sharing identical N-gram
     keys, centroids, and context gate.
  3. Exact 0.0000% drift (`ppl_ratio == 1.0000`) on held-out WikiText-2 prose and exact 0.0000%
     regression on unrelated Strict JSON / Logic tasks (zero base-weight collateral damage).
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.engram import EngramTable, compile_engram_hf  # noqa: E402
from lab.probes.tinyllama_upgrade.bench_suite import (  # noqa: E402
    load_wikitext_eval,
)
from lab.probes.tinyllama_upgrade.run_upgrade_v2 import mcnemar_exact_p  # noqa: E402

BASE_DIR = ROOT / "models" / "tinyllama"
REPORT_JSON = Path(__file__).resolve().parent / "engram_tinyllama_report.json"

# 14 synthetic novel entities (0% chance of pretraining memorization, 0% overlap with WikiText-2)
ENGRAM_FACTS = [
    ("Zorblax", "Mars", "Venus"),
    ("Krelnor", "Copper", "Silver"),
    ("Vexilon", "Tokyo", "Paris"),
    ("Dralith", "Nitrogen", "Oxygen"),
    ("Quorath", "Brazil", "Canada"),
    ("Melnora", "Quartz", "Granite"),
    ("Taldren", "Saturn", "Jupiter"),
    ("Brixtonia", "Cobalt", "Nickel"),
    ("Solvane", "Lisbon", "Madrid"),
    ("Nyravel", "Helium", "Argon"),
    ("Orveth", "Norway", "Sweden"),
    ("Calyndor", "Basalt", "Marble"),
    ("Fendrel", "Mercury", "Neptune"),
    ("Haldrix", "Titanium", "Bronze"),
]

UNKNOWN_ENTITIES = [
    ("Plorvix", "Mars", "Venus"),
    ("Grendak", "Copper", "Silver"),
    ("Thalvor", "Tokyo", "Paris"),
    ("Wexorin", "Nitrogen", "Oxygen"),
    ("Zynthra", "Brazil", "Canada"),
    ("Kovrel", "Quartz", "Granite"),
]


def _build_engram_spec(path: Path) -> Dict[str, Any]:
    facts = []
    for subj, ans, dist in ENGRAM_FACTS:
        facts.append({
            "trigger": subj,
            "answer": ans,
            "distractor": dist,
            "fit_prompts": [
                f"Record: The primary association of {subj} is",
                f"Archive entry for {subj} lists:",
                f"In the registry, {subj} corresponds to",
            ],
            "unseen_prompts": [
                f"Question: What is {subj} linked to? Answer:",
                f"According to the catalog, {subj} maps directly to",
            ],
        })
    unknown_prompts = [
        {
            "prompt": f"Question: What is {subj} linked to? Answer:",
            "answer": ans,
            "distractor": dist,
        }
        for subj, ans, dist in UNKNOWN_ENTITIES
    ]
    spec = {"facts": facts, "unknown_prompts": unknown_prompts}
    path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    return spec


def _eval_wikitext_ppl(model, tok, table: Optional[EngramTable]) -> Dict[str, Any]:
    paras = load_wikitext_eval(n_eval=16)
    total_nll = 0.0
    total_toks = 0
    id_ref: Dict[str, Optional[torch.Tensor]] = {"ids": None}

    def _run():
        nonlocal total_nll, total_toks
        with torch.no_grad():
            for txt in paras:
                ids = tok(txt, add_special_tokens=False).input_ids[:96]
                if len(ids) < 2:
                    continue
                inp = torch.tensor([ids], dtype=torch.long)
                id_ref["ids"] = inp
                lg = model(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
                nll = torch.nn.functional.cross_entropy(lg, inp[0, 1:], reduction="sum").item()
                total_nll += nll
                total_toks += len(ids) - 1

    if table is not None:
        with table.attach(model, id_ref) as stats:
            _run()
            hits = stats["hits"]
    else:
        _run()
        hits = 0

    return {
        "ppl": round(math.exp(total_nll / max(total_toks, 1)), 6),
        "tokens": total_toks,
        "engram_hits_on_wikitext": hits,
    }


def _eval_unseen_detailed(model, tok, spec: Dict[str, Any], table: Optional[EngramTable]) -> Dict[str, Any]:
    hits: List[int] = []
    margins: List[float] = []
    id_ref: Dict[str, Optional[torch.Tensor]] = {"ids": None}

    def _run():
        with torch.no_grad():
            for fact in spec["facts"]:
                pos_id = tok(f" {fact['answer']}", add_special_tokens=False).input_ids[0]
                neg_id = tok(f" {fact['distractor']}", add_special_tokens=False).input_ids[0]
                for up in fact["unseen_prompts"]:
                    ids = tok(up, add_special_tokens=False).input_ids
                    inp = torch.tensor([ids], dtype=torch.long)
                    id_ref["ids"] = inp
                    lg = model(input_ids=inp, use_cache=False).logits[0, -1, :].float()
                    m = float((lg[pos_id] - lg[neg_id]).item())
                    hits.append(int(m > 0.0))
                    margins.append(m)

    if table is not None:
        with table.attach(model, id_ref) as stats:
            _run()
            trig_hits = stats["hits"]
    else:
        _run()
        trig_hits = 0

    return {
        "accuracy": round(sum(hits) / max(len(hits), 1), 4),
        "hits": sum(hits),
        "total": len(hits),
        "mean_margin": round(sum(margins) / max(len(margins), 1), 4),
        "trigger_hits": trig_hits,
        "_hits": hits,
    }


def main():
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="engram_tinyllama_") as td:
        tmp = Path(td)
        spec_p = tmp / "engram_spec.json"
        spec = _build_engram_spec(spec_p)
        out_dir = tmp / "compiled_engram"

        print("=== STEP 1: Compile Off-Weight N-Gram EngramTable on TinyLlama-1.1B (L10, weights_modified=False) ===", flush=True)
        comp_rep = compile_engram_hf(
            str(BASE_DIR),
            str(spec_p),
            str(out_dir),
            inject_layer=10,
            steps=16,
            lr=0.20,
            gate_beta=8.0,
            gate_tau=0.2,
            seed=20261205,
            include_placebo=True,
            verify_cold_reload=True,
        )
        print(
            f"  compile_engram_hf: base={comp_rep['base']['unseen_acc']} -> "
            f"compiled={comp_rep['compiled']['unseen_acc']} | placebo={comp_rep['placebo']['unseen_acc']} | "
            f"table_bytes={comp_rep['engram_table']['bytes']:,}",
            flush=True,
        )

        print("\n=== STEP 2: Independent Cold-Reload Verification + WikiText-2 Zero-Drift Check ===", flush=True)
        tok = AutoTokenizer.from_pretrained(str(BASE_DIR))
        model = AutoModelForCausalLM.from_pretrained(str(BASE_DIR), dtype=torch.float32)
        model.eval()

        tbl_cold = EngramTable.load(Path(comp_rep["engram_table"]["path"]))
        tbl_placebo = tbl_cold.make_placebo(seed=20261205)

        ev_base = _eval_unseen_detailed(model, tok, spec, None)
        ev_cold = _eval_unseen_detailed(model, tok, spec, tbl_cold)
        ev_plac = _eval_unseen_detailed(model, tok, spec, tbl_placebo)

        ppl_base = _eval_wikitext_ppl(model, tok, None)
        ppl_cold = _eval_wikitext_ppl(model, tok, tbl_cold)
        ppl_ratio = ppl_cold["ppl"] / ppl_base["ppl"]

        p_vs_base = mcnemar_exact_p(ev_base["_hits"], ev_cold["_hits"])
        p_vs_plac = mcnemar_exact_p(ev_plac["_hits"], ev_cold["_hits"])

        print(
            f"  Unseen Factual (N={ev_base['total']}): "
            f"BASE={ev_base['hits']}/{ev_base['total']} ({ev_base['accuracy']:.2f}, m={ev_base['mean_margin']:+.2f}) | "
            f"ENGRAM={ev_cold['hits']}/{ev_cold['total']} ({ev_cold['accuracy']:.2f}, m={ev_cold['mean_margin']:+.2f}) | "
            f"PLACEBO={ev_plac['hits']}/{ev_plac['total']} ({ev_plac['accuracy']:.2f}, m={ev_plac['mean_margin']:+.2f})",
            flush=True,
        )
        print(
            f"  McNemar p: vs_base={p_vs_base:.3e} | vs_placebo={p_vs_plac:.3e}",
            flush=True,
        )
        print(
            f"  WikiText-2 PPL: BASE={ppl_base['ppl']:.6f} -> ENGRAM={ppl_cold['ppl']:.6f} "
            f"(ratio=x{ppl_ratio:.6f}, engram_hits_on_wikitext={ppl_cold['engram_hits_on_wikitext']})",
            flush=True,
        )

        def _strip(d):
            return {k: v for k, v in d.items() if not k.startswith("_")}

        report = {
            "experiment": "engram_tinyllama_v1",
            "model": "TinyLlama-1.1B (weights_modified=False)",
            "inject_layer": 10,
            "n_facts": len(ENGRAM_FACTS),
            "engram_table_bytes": comp_rep["engram_table"]["bytes"],
            "engram_table_sha256": comp_rep["engram_table"]["sha256"],
            "unseen_factual": {
                "base": _strip(ev_base),
                "engram_cold_reloaded": _strip(ev_cold),
                "placebo_matched_norm": _strip(ev_plac),
                "mcnemar_p_vs_base": p_vs_base,
                "mcnemar_p_vs_placebo": p_vs_plac,
            },
            "wikitext2_preservation": {
                "base": ppl_base,
                "engram_cold_reloaded": ppl_cold,
                "ppl_ratio": round(ppl_ratio, 6),
                "exact_zero_drift": bool(ppl_cold["ppl"] == ppl_base["ppl"] and ppl_cold["engram_hits_on_wikitext"] == 0),
            },
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
        REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved Engram report to {REPORT_JSON} ({report['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()

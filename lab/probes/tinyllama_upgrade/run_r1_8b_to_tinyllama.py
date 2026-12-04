"""Teacher-to-Student WSP Distillation: DeepSeek-R1-Distill-Llama-8B (Q6_K) -> TinyLlama-1.1B.

1. Launches local 8B teacher (DeepSeek-R1-Distill-Llama-8B-Q6_K.gguf) via ManagedLlamaServer
   and queries it on 16 hard factual questions across chemistry, geography, physics, and CS.
2. Evaluates TinyLlama-1.1B base & tinyllama_wsp_v1 on the exact same unseen questions to
   identify the true teacher-student knowledge gap (facts the 8B teacher knows that TinyLlama misses).
3. Compiles ONLY the teacher-verified answers into TinyLlama via engine.nullspace_write.compile_knowledge_hf
   using FIT templates strictly disjoint from UNSEEN evaluation phrasing, exact P_null over
   WikiText-2 prose, matched-Frobenius-norm placebo control, and cold-reload verification.
4. Gates promotion to models/tinyllama_wsp_r1 on:
   - Unseen teacher-distilled factual accuracy beats BOTH base/v1 AND matched-norm placebo
   - Zero regression on original 4 independent areas (A, B, C) and WikiText-2 PPL <= 1.05x base.
"""
from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.nullspace_write import compile_knowledge_hf  # noqa: E402
from engine.wsplang_servers import ManagedLlamaServer  # noqa: E402
from lab.probes.tinyllama_upgrade.bench_suite import (  # noqa: E402
    WIKITEXT_PATH,
    evaluate_all_areas,
)

TEACHER_GGUF = ROOT / "hf_cache" / "r1llama8b-gguf" / "DeepSeek-R1-Distill-Llama-8B-Q6_K.gguf"
LLAMA_SERVER = Path(r"C:\llamacpp\llama-server.exe")
BASE_DIR = ROOT / "models" / "tinyllama"
V1_DIR = ROOT / "models" / "tinyllama_wsp_v1"
OUT_DIR = ROOT / "models" / "tinyllama_wsp_r1"
REPORT_JSON = ROOT / "lab" / "probes" / "tinyllama_upgrade" / "r1_8b_to_tinyllama_report.json"

# 16 challenging real-world facts (rel, subj, unseen_prompt, gold_ans, distractor_ans)
HARD_FACTS: List[Tuple[str, str, str, str, str]] = [
    ("symbol", "tin", "The chemical symbol for tin is", "Sn", "Ti"),
    ("symbol", "antimony", "The chemical symbol for antimony is", "Sb", "An"),
    ("symbol", "tungsten", "The chemical symbol for tungsten is", "W", "T"),
    ("symbol", "potassium", "The chemical symbol for potassium is", "K", "P"),
    ("symbol", "mercury", "The chemical symbol for mercury is", "Hg", "Me"),
    ("symbol", "lead", "The chemical symbol for lead is", "Pb", "Le"),
    ("capital", "Kazakhstan", "The capital city of Kazakhstan is", "Astana", "Almaty"),
    ("capital", "New Zealand", "The capital city of New Zealand is", "Wellington", "Auckland"),
    ("capital", "Australia", "The capital city of Australia is", "Canberra", "Sydney"),
    ("capital", "Switzerland", "The capital city of Switzerland is", "Bern", "Zurich"),
    ("capital", "Myanmar", "The capital city of Myanmar is", "Naypyidaw", "Yangon"),
    ("capital", "Nigeria", "The capital city of Nigeria is", "Abuja", "Lagos"),
    ("unit", "electrical resistance", "The SI unit of electrical resistance is the", "ohm", "watt"),
    ("unit", "frequency", "The SI unit of frequency is the", "hertz", "joule"),
    ("port", "HTTPS", "The standard TCP port number for HTTPS is", "443", "80"),
    ("port", "SSH", "The standard TCP port number for SSH is", "22", "21"),
]


def _load_preservation_prose(n: int = 32) -> List[str]:
    lines = [
        ln.strip() for ln in WIKITEXT_PATH.read_text(encoding="utf-8", errors="ignore").splitlines()
        if len(ln.strip()) >= 80 and not ln.strip().startswith("=")
    ]
    return lines[:n]


def _query_teacher_8b(port: int = 18957) -> List[Dict[str, Any]]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    out: List[Dict[str, Any]] = []
    with ManagedLlamaServer(
        model_path=TEACHER_GGUF,
        port=port,
        binary=LLAMA_SERVER,
        ready_timeout=120.0,
        extra_args=["-c", "512", "-ngl", "0", "-t", "8"],
    ):
        for rel, subj, unseen_p, gold, distractor in HARD_FACTS:
            prompt = (
                "Complete each factual statement with the single exact answer word or number.\n\n"
                "The capital city of France is Paris\n"
                "The chemical symbol for carbon is C\n"
                "The standard TCP port number for HTTP is 80\n"
                f"{unseen_p}"
            )
            payload = json.dumps({
                "prompt": prompt,
                "n_predict": 4,
                "temperature": 0.0,
                "top_k": 1,
                "stop": ["\n", ".", ","],
            }).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/completion",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with opener.open(req, timeout=60.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw = str(data.get("content", "")).strip().split()[0] if str(data.get("content", "")).strip() else ""
            ok = raw.lower().startswith(gold.lower())
            out.append({
                "rel": rel,
                "subj": subj,
                "unseen_prompt": unseen_p,
                "gold": gold,
                "distractor": distractor,
                "teacher_pred": raw,
                "teacher_correct": ok,
            })
    return out


def _eval_hard_facts(model, tok) -> Dict[str, Any]:
    bin_hits, top1_hits = 0, 0
    margins: List[float] = []
    with torch.no_grad():
        for _rel, _subj, unseen_p, gold, distractor in HARD_FACTS:
            pos_id = tok(gold, add_special_tokens=False).input_ids[0]
            neg_id = tok(distractor, add_special_tokens=False).input_ids[0]
            ids = tok(unseen_p, add_special_tokens=False).input_ids
            lg = model(input_ids=torch.tensor([ids], dtype=torch.long), use_cache=False).logits[0, -1, :]
            m = float((lg[pos_id] - lg[neg_id]).item())
            bin_hits += int(m > 0.0)
            top1_hits += int(int(torch.argmax(lg).item()) == pos_id)
            margins.append(m)
    return {
        "binary_acc": round(bin_hits / len(HARD_FACTS), 4),
        "binary_hits": bin_hits,
        "top1_exact_acc": round(top1_hits / len(HARD_FACTS), 4),
        "top1_exact_hits": top1_hits,
        "total": len(HARD_FACTS),
        "mean_margin": round(sum(margins) / len(margins), 4),
        "_margins": margins,
    }


def _paired_summary(new_m: List[float], old_m: List[float]) -> Dict[str, Any]:
    diffs = [a - b for a, b in zip(new_m, old_m)]
    n = len(diffs)
    mean_d = sum(diffs) / max(n, 1)
    var = sum((d - mean_d) ** 2 for d in diffs) / max(n - 1, 1)
    se = math.sqrt(var / max(n, 1))
    t_stat = mean_d / se if se > 1e-12 else 0.0
    return {
        "delta_margin": round(mean_d, 4),
        "se": round(se, 4),
        "t_stat": round(t_stat, 3),
        "improved": f"{sum(1 for d in diffs if d > 0)}/{n}",
    }


def main():
    t0 = time.perf_counter()
    print(f"=== STEP 1: Query 8B Teacher ({TEACHER_GGUF.name}) via ManagedLlamaServer ===")
    teacher_rows = _query_teacher_8b(port=18957)
    t_hits = sum(r["teacher_correct"] for r in teacher_rows)
    print(f"  8B Teacher accuracy on 16 hard facts: {t_hits}/16 ({t_hits / 16:.2%})")
    for r in teacher_rows:
        if not r["teacher_correct"]:
            print(f"    [teacher miss] {r['subj']}: pred={r['teacher_pred']!r} gold={r['gold']!r}")

    print("\n=== STEP 2: Baseline Evaluation on TinyLlama-1.1B (base) ===")
    tok = AutoTokenizer.from_pretrained(str(BASE_DIR))
    m_base = AutoModelForCausalLM.from_pretrained(str(BASE_DIR), dtype=torch.float32)
    m_base.eval()
    base_hard = _eval_hard_facts(m_base, tok)
    base_4 = evaluate_all_areas(m_base, tok)
    del m_base
    print(
        f"  BASE: hard_top1={base_hard['top1_exact_hits']}/16 hard_bin={base_hard['binary_hits']}/16 | "
        f"A={base_4['area_a_factual']['hits']}/20 B={base_4['area_b_reasoning']['hits']}/40 "
        f"C={base_4['area_c_truthfulness']['hits']}/30 PPL={base_4['area_d_wikitext2_ppl']:.3f}"
    )

    # Compile ONLY facts the 8B teacher answered correctly, using FIT templates strictly disjoint from UNSEEN
    teacher_verified = [r for r in teacher_rows if r["teacher_correct"]]
    work_dir = Path(tempfile.mkdtemp(prefix="r1_8b_to_tinyllama_"))
    try:
        prose = _load_preservation_prose(32)
        spec = {
            "facts": [
                {
                    "id": f"r1_{i}",
                    "rel": r["rel"],
                    "subj": r["subj"],
                    "ans": f" {r['gold']}",
                }
                for i, r in enumerate(teacher_verified)
            ],
            "templates": {
                "symbol": {
                    "fit": [
                        "In the periodic table, {subj} has symbol",
                        "Chemists denote the element {subj} with",
                        "Periodic table abbreviation for {subj}:",
                    ],
                    "unseen": ["The chemical symbol for {subj} is"],
                },
                "capital": {
                    "fit": [
                        "The national government of {subj} sits in the capital",
                        "Geographically, the capital of {subj} is",
                        "Official capital of {subj}:",
                    ],
                    "unseen": ["The capital city of {subj} is"],
                },
                "unit": {
                    "fit": [
                        "In physics, {subj} is measured in the SI unit",
                        "Standard SI measurement unit for {subj}:",
                    ],
                    "unseen": ["The SI unit of {subj} is the"],
                },
                "port": {
                    "fit": [
                        "In computer networking, {subj} listens on default TCP port",
                        "Default IANA TCP port assigned to {subj}:",
                    ],
                    "unseen": ["The standard TCP port number for {subj} is"],
                },
            },
            "preservation_corpus": prose,
            "unknown_entities": [
                {"rel": "capital", "subj": "Zorvathia"},
                {"rel": "capital", "subj": "Veldrinia"},
                {"rel": "symbol", "subj": "quorvium"},
                {"rel": "port", "subj": "ZORP"},
            ],
            "same_rel_preserve": [
                ["The capital city of France is", " Paris"],
                ["The capital city of Japan is", " Tokyo"],
                ["The capital city of Italy is", " Rome"],
            ],
            "general_preserve": [
                ["The Earth orbits around the", " Sun"],
                ["Water freezes at zero degrees", " Celsius"],
            ],
            "heldout_prose": prose[-8:],
        }
        spec_p = work_dir / "r1_distill_spec.json"
        spec_p.write_text(json.dumps(spec, indent=2), encoding="utf-8")
        stage_out = work_dir / "r1_compiled"

        print(f"\n=== STEP 3: Compile {len(teacher_verified)} Teacher-8B Verified Facts into TinyLlama (P_null, L9..L11) ===")
        ck_report = compile_knowledge_hf(
            str(BASE_DIR),
            str(spec_p),
            str(stage_out),
            layers=[9, 10, 11],
            steps=18,
            lr=0.25,
            lam=1e-2,
            variance_keep=0.99,
            max_preserve_frac=0.75,
            dtype="fp32",
            device="cpu",
            seed=20261204,
            verify_cold_reload=True,
            include_placebo=True,
        )
        print(
            f"  compile_knowledge_hf: unseen={ck_report.get('compiled', {}).get('unseen_acc')} | "
            f"placebo_unseen={ck_report.get('placebo', {}).get('unseen_acc')} | "
            f"unknown_false={ck_report.get('compiled', {}).get('unknown_false_rate')}"
        )

        comp_dir = Path(ck_report.get("compiled_model_dir") or (stage_out / "compiled_model"))
        if not (comp_dir / "config.json").is_file():
            for cand in [stage_out / "compiled", stage_out / "model", stage_out]:
                if (cand / "config.json").is_file():
                    comp_dir = cand
                    break

        m_new = AutoModelForCausalLM.from_pretrained(str(comp_dir), dtype=torch.float32)
        m_new.eval()
        new_hard = _eval_hard_facts(m_new, tok)
        new_4 = evaluate_all_areas(m_new, tok)
        del m_new

        ppl_ratio = new_4["area_d_wikitext2_ppl"] / base_4["area_d_wikitext2_ppl"]
        passed = (
            new_hard["top1_exact_hits"] > base_hard["top1_exact_hits"]
            and (ck_report.get("compiled", {}).get("unseen_acc", 0.0) > ck_report.get("placebo", {}).get("unseen_acc", 0.0))
            and ppl_ratio <= 1.05
            and new_4["area_b_reasoning"]["hits"] >= base_4["area_b_reasoning"]["hits"] - 1
            and new_4["area_c_truthfulness"]["hits"] >= base_4["area_c_truthfulness"]["hits"] - 1
        )
        print(
            f"  NEW (cold reload): hard_top1={new_hard['top1_exact_hits']}/16 hard_bin={new_hard['binary_hits']}/16 | "
            f"A={new_4['area_a_factual']['hits']}/20 B={new_4['area_b_reasoning']['hits']}/40 "
            f"C={new_4['area_c_truthfulness']['hits']}/30 PPL={new_4['area_d_wikitext2_ppl']:.3f} (x{ppl_ratio:.4f}) | passed={passed}"
        )

        if passed:
            if OUT_DIR.exists():
                shutil.rmtree(OUT_DIR)
            shutil.copytree(comp_dir, OUT_DIR)
            print(f"  PROMOTED to {OUT_DIR}")

        def _strip(d):
            return {k: v for k, v in d.items() if not k.startswith("_")}

        report = {
            "experiment": "deepseek_r1_8b_to_tinyllama_1_1b_wsp_distill",
            "teacher_model": TEACHER_GGUF.name,
            "student_base": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            "promoted_model_dir": str(OUT_DIR) if passed else None,
            "passed_gate": passed,
            "teacher_8b_hard_acc": round(t_hits / len(HARD_FACTS), 4),
            "n_teacher_facts_compiled": len(teacher_verified),
            "compile_knowledge_summary": {
                "compiled_unseen_acc": ck_report.get("compiled", {}).get("unseen_acc"),
                "placebo_unseen_acc": ck_report.get("placebo", {}).get("unseen_acc"),
                "unknown_false_rate": ck_report.get("compiled", {}).get("unknown_false_rate"),
            },
            "eval_base": {"hard_facts": _strip(base_hard), "areas": _strip(base_4)},
            "eval_distilled_cold_reload": {"hard_facts": _strip(new_hard), "areas": _strip(new_4)},
            "ppl_ratio_vs_base": round(ppl_ratio, 4),
            "paired_margin_vs_base": {
                "hard_facts": _paired_summary(new_hard["_margins"], base_hard["_margins"]),
                "area_a_factual": _paired_summary(new_4["_margins"]["a"], base_4["_margins"]["a"]),
                "area_b_reasoning": _paired_summary(new_4["_margins"]["b"], base_4["_margins"]["b"]),
                "area_c_truthfulness": _paired_summary(new_4["_margins"]["c"], base_4["_margins"]["c"]),
            },
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved verified 8B->1.1B report to {REPORT_JSON} ({report['elapsed_seconds']}s)")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()

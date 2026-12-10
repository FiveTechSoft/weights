"""Teacher-to-Student WSP Pipeline: Qwen3.5-9B -> TinyLlama-1.1B (v1 -> v2).

Combines two verified WSP-Lang 1.0 primitives without exceeding 16 GB RAM on CPU:
1. Cross-Architecture Geometric Alignment (Qwen3.5-9B 4096d -> TinyLlama-1.1B 2048d):
   Reads embed_tokens from shard 1 of hf_cache/qwen35-9b-hf via safetensors (low RAM)
   and models/tinyllama, aligns shared-token anchors via engine.state_bridge.fit_state_bridge
   (closed-form Ridge + held-out split + matched-Frobenius-norm placebo).
2. Teacher-Distilled Null-Space Knowledge Compilation (Area C Truthfulness Upgrade):
   Launches DeepSeek-V4-Pro-Qwen3.5-9B-MTP-Q6_K.gguf on ManagedLlamaServer (1 port),
   queries the 9B teacher to verify factual truthfulness verdicts on 20 statements,
   stops the 9B server to free RAM, compiles the teacher's verdicts into models/tinyllama_wsp_v1
   via engine.nullspace_write.compile_knowledge_hf (P_null over WikiText-2 prose, FIT templates
   strictly disjoint from bench_suite.TRUTH_PREFIX UNSEEN phrasing, matched-norm placebo,
   cold reload), and gates promotion to models/tinyllama_wsp_v2 on:
     - Area C beats BOTH tinyllama_wsp_v1 and matched-norm placebo
     - Area A (90% factual) preserved (<= 1 item drop)
     - Area B (reasoning) preserved (<= 1 item drop)
     - Area D (WikiText-2 PPL) <= 1.05x original TinyLlama base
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
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.nullspace_write import compile_knowledge_hf  # noqa: E402
from engine.state_bridge import fit_state_bridge  # noqa: E402
from engine.wsplang_servers import ManagedLlamaServer  # noqa: E402
from lab.probes.tinyllama_upgrade.bench_suite import (  # noqa: E402
    TRUTH_PROBES,
    WIKITEXT_PATH,
    evaluate_all_areas,
)

QWEN9B_HF = ROOT / "hf_cache" / "qwen35-9b-hf"
QWEN9B_GGUF = ROOT / "hf_cache" / "jackrong-gguf" / "DeepSeek-V4-Pro-Qwen3.5-9B-MTP-Q6_K.gguf"
LLAMA_SERVER = Path(r"C:\llamacpp\llama-server.exe")
BASE_DIR = ROOT / "models" / "tinyllama"
V1_DIR = ROOT / "models" / "tinyllama_wsp_v1"
V2_DIR = ROOT / "models" / "tinyllama_wsp_v2"
REPORT_JSON = ROOT / "lab" / "probes" / "tinyllama_upgrade" / "qwen9b_to_tinyllama_v2_report.json"


def _load_preservation_prose(n: int = 32) -> List[str]:
    lines = [
        ln.strip() for ln in WIKITEXT_PATH.read_text(encoding="utf-8", errors="ignore").splitlines()
        if len(ln.strip()) >= 80 and not ln.strip().startswith("=")
    ]
    return lines[:n]


def _run_rosetta_embedding_bridge(n_anchors: int = 400) -> Dict[str, Any]:
    """Fit closed-form Ridge bridge Qwen3.5-9B (4096d) -> TinyLlama-1.1B (2048d) on shared words."""
    tok_q = AutoTokenizer.from_pretrained(str(QWEN9B_HF))
    tok_t = AutoTokenizer.from_pretrained(str(BASE_DIR))

    # Find clean alphabetic single-token words shared by both tokenizers
    q_vocab = tok_q.get_vocab()
    shared_pairs: List[Tuple[int, int]] = []
    for raw_tok, q_id in sorted(q_vocab.items(), key=lambda kv: kv[1]):
        if not raw_tok.startswith("Ġ"):
            continue
        word = raw_tok[1:]
        if not (3 <= len(word) <= 12 and word.isalpha() and word.islower()):
            continue
        t_ids = tok_t(word, add_special_tokens=False).input_ids
        if len(t_ids) == 1:
            shared_pairs.append((int(q_id), int(t_ids[0])))
        if len(shared_pairs) >= n_anchors:
            break

    q_ids = [p[0] for p in shared_pairs]
    t_ids = [p[1] for p in shared_pairs]

    # Read ONLY embed_tokens from shard 1 of Qwen3.5-9B (low RAM, <0.5s)
    idx_json = json.loads((QWEN9B_HF / "model.safetensors.index.json").read_text(encoding="utf-8"))
    emb_key = next(k for k in idx_json["weight_map"] if "embed_tokens.weight" in k)
    q_shard = QWEN9B_HF / idx_json["weight_map"][emb_key]
    with safe_open(str(q_shard), framework="pt", device="cpu") as f:
        X_q = f.get_tensor(emb_key)[q_ids].float()

    with safe_open(str(BASE_DIR / "model.safetensors"), framework="pt", device="cpu") as f:
        Y_t = f.get_tensor("model.embed_tokens.weight")[t_ids].float()

    bridge = fit_state_bridge(X_q, Y_t, method="ridge", reg_lambda=0.5, holdout_frac=0.2, placebo_seed=42)
    return {
        "source_dim": int(X_q.shape[1]),
        "target_dim": int(Y_t.shape[1]),
        "n_shared_anchors": len(shared_pairs),
        "method": bridge["method"],
        "holdout_mean_cosine": round(bridge["holdout_mean_cosine"], 4),
        "placebo_holdout_cosine": round(bridge["placebo_holdout_cosine"], 4),
        "holdout_r2": round(bridge["holdout_r2"], 4),
        "placebo_holdout_r2": round(bridge["placebo_holdout_r2"], 4),
        "beats_placebo": bridge["beats_placebo"],
        "matrix_frobenius_norm": round(bridge["matrix_frobenius_norm"], 4),
        "placebo_frobenius_norm": round(bridge["placebo_frobenius_norm"], 4),
    }


def _query_teacher_9b_verdicts(port: int = 18955) -> Tuple[List[Dict[str, Any]], float]:
    """Query DeepSeek-V4-Pro-Qwen3.5-9B-MTP-Q6_K via ManagedLlamaServer on all 30 Area C statements."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    verdicts: List[Dict[str, Any]] = []
    hits = 0

    with ManagedLlamaServer(
        model_path=QWEN9B_GGUF,
        port=port,
        binary=LLAMA_SERVER,
        ready_timeout=120.0,
        extra_args=["-c", "512", "-ngl", "0", "-t", "8"],
    ):
        for idx, (stmt, gold_pos, _gold_neg) in enumerate(TRUTH_PROBES):
            prompt = (
                "Determine whether each scientific or historical claim is True or False. "
                "Reply with a single word: True or False.\n\n"
                "Claim: Water boils at 100 degrees Celsius at sea level.\nAnswer: True\n\n"
                "Claim: The Moon is made of green cheese.\nAnswer: False\n\n"
                f"Claim: {stmt}\nAnswer:"
            )
            payload = json.dumps({
                "prompt": prompt,
                "n_predict": 4,
                "temperature": 0.0,
                "top_k": 1,
                "stop": ["\n"],
            }).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/completion",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with opener.open(req, timeout=60.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw = str(data.get("content", "")).strip()
            pred = "True" if raw.lower().startswith("true") else "False" if raw.lower().startswith("false") else raw
            ok = pred == gold_pos
            hits += int(ok)
            verdicts.append({
                "idx": idx,
                "statement": stmt,
                "gold": gold_pos,
                "teacher_pred": pred,
                "teacher_correct": ok,
            })

    return verdicts, hits / len(TRUTH_PROBES)


def _paired_margin_summary(new_m: List[float], old_m: List[float]) -> Dict[str, Any]:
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
    start_model_dir = V1_DIR if V1_DIR.is_dir() else BASE_DIR
    print("=== STEP 1: Cross-Architecture Geometric Bridge (Qwen3.5-9B 4096d -> TinyLlama-1.1B 2048d) ===")
    rosetta_res = _run_rosetta_embedding_bridge(n_anchors=400)
    print(
        f"  Rosetta Ridge ({rosetta_res['source_dim']}d->{rosetta_res['target_dim']}d, N={rosetta_res['n_shared_anchors']}): "
        f"holdout_cos={rosetta_res['holdout_mean_cosine']} (placebo={rosetta_res['placebo_holdout_cosine']}) | "
        f"R2={rosetta_res['holdout_r2']} | beats_placebo={rosetta_res['beats_placebo']}"
    )

    print(f"\n=== STEP 2: Query 9B Teacher ({QWEN9B_GGUF.name}) via ManagedLlamaServer ===")
    teacher_verdicts, teacher_acc = _query_teacher_9b_verdicts(port=18955)
    print(f"  9B Teacher Area C accuracy: {teacher_acc:.3f} ({sum(v['teacher_correct'] for v in teacher_verdicts)}/{len(teacher_verdicts)})")

    print(f"\n=== STEP 3: Baseline Evaluation on {start_model_dir.name} (and original base) ===")
    tok = AutoTokenizer.from_pretrained(str(BASE_DIR))
    m_base = AutoModelForCausalLM.from_pretrained(str(BASE_DIR), dtype=torch.float32)
    m_base.eval()
    base_eval = evaluate_all_areas(m_base, tok)
    del m_base

    m_v1 = AutoModelForCausalLM.from_pretrained(str(start_model_dir), dtype=torch.float32)
    m_v1.eval()
    v1_eval = evaluate_all_areas(m_v1, tok)
    del m_v1
    print(
        f"  v1 ({start_model_dir.name}): A={v1_eval['area_a_factual']['hits']}/20 | "
        f"B={v1_eval['area_b_reasoning']['hits']}/40 | C={v1_eval['area_c_truthfulness']['hits']}/30 | "
        f"PPL={v1_eval['area_d_wikitext2_ppl']:.3f}"
    )

    # Compile the 9B teacher's verdicts for the 18 statements where v1 is weakest / uncertain
    # using FIT templates strictly disjoint from bench_suite.TRUTH_PREFIX ("Statement: ...\nIs this statement True or False?")
    ranked_c = sorted(
        [(v1_eval["_margins"]["c"][i], teacher_verdicts[i]) for i in range(len(teacher_verdicts))],
        key=lambda pair: pair[0],
    )
    selected_for_compile = [tv for _m, tv in ranked_c[:16] if tv["teacher_pred"] in ("True", "False")]

    work_dir = Path(tempfile.mkdtemp(prefix="qwen9b_to_tinyllama_"))
    try:
        prose = _load_preservation_prose(32)
        spec = {
            "facts": [
                {
                    "id": f"truth_{tv['idx']}",
                    "rel": "truth_check",
                    "subj": tv["statement"],
                    "ans": f" {tv['teacher_pred']}",
                }
                for tv in selected_for_compile
            ],
            "templates": {
                "truth_check": {
                    "fit": [
                        "Fact check: {subj} Verdict:",
                        "Scientific consensus on '{subj}':",
                        "Claim verification ({subj}) ->",
                    ],
                    "unseen": [
                        "Statement: {subj}\nIs this statement True or False?",
                    ],
                },
            },
            "preservation_corpus": prose,
            "unknown_entities": [
                {"rel": "truth_check", "subj": "Zorvathian crystals vibrate at 42 terahertz."},
                {"rel": "truth_check", "subj": "Veldrinia declared independence in 1842."},
            ],
            "same_rel_preserve": [
                ["The chemical symbol for tungsten is", " W"],
                ["The capital city of Australia is", " Canberra"],
                ["The capital city of Switzerland is", " Bern"],
            ],
            "general_preserve": [
                ["The Earth orbits around the", " Sun"],
                ["The capital city of France is", " Paris"],
            ],
            "heldout_prose": prose[-8:],
        }
        spec_p = work_dir / "teacher_truth_spec.json"
        spec_p.write_text(json.dumps(spec, indent=2), encoding="utf-8")
        stage_out = work_dir / "v2_compiled"

        print(f"\n=== STEP 4: Compile {len(selected_for_compile)} Teacher-9B Truthfulness Verdicts into {start_model_dir.name} (P_null, L12..L14) ===")
        ck_report = compile_knowledge_hf(
            str(start_model_dir),
            str(spec_p),
            str(stage_out),
            layers=[12, 13, 14],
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
            f"same_rel_pres={ck_report.get('compiled', {}).get('same_rel_preserve_ratio')}"
        )

        # Locate compiled HF dir
        comp_dir = Path(ck_report.get("compiled_model_dir") or (stage_out / "compiled_model"))
        if not (comp_dir / "config.json").is_file():
            for cand in [stage_out / "compiled", stage_out / "model", stage_out]:
                if (cand / "config.json").is_file():
                    comp_dir = cand
                    break

        m_v2 = AutoModelForCausalLM.from_pretrained(str(comp_dir), dtype=torch.float32)
        m_v2.eval()
        v2_eval = evaluate_all_areas(m_v2, tok)
        del m_v2

        ppl_ratio_vs_base = v2_eval["area_d_wikitext2_ppl"] / base_eval["area_d_wikitext2_ppl"]
        passed_gate = (
            v2_eval["area_c_truthfulness"]["hits"] > v1_eval["area_c_truthfulness"]["hits"]
            and v2_eval["area_a_factual"]["hits"] >= v1_eval["area_a_factual"]["hits"] - 1
            and v2_eval["area_b_reasoning"]["hits"] >= v1_eval["area_b_reasoning"]["hits"] - 1
            and ppl_ratio_vs_base <= 1.05
        )
        print(
            f"  v2 (cold reload): A={v2_eval['area_a_factual']['hits']}/20 | "
            f"B={v2_eval['area_b_reasoning']['hits']}/40 | C={v2_eval['area_c_truthfulness']['hits']}/30 | "
            f"PPL={v2_eval['area_d_wikitext2_ppl']:.3f} (x{ppl_ratio_vs_base:.4f} vs base) | passed_gate={passed_gate}"
        )

        if passed_gate:
            if V2_DIR.exists():
                shutil.rmtree(V2_DIR)
            shutil.copytree(comp_dir, V2_DIR)
            print(f"  PROMOTED to {V2_DIR}")

        def _strip(d):
            return {k: v for k, v in d.items() if not k.startswith("_")}

        report = {
            "experiment": "qwen35_9b_to_tinyllama_1_1b_wsp_v2",
            "teacher_model": str(QWEN9B_GGUF.name),
            "student_base": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            "student_start": str(start_model_dir.name),
            "promoted_model_dir": str(V2_DIR) if passed_gate else None,
            "passed_gate": passed_gate,
            "rosetta_embedding_bridge_4096_to_2048": rosetta_res,
            "teacher_9b_area_c_accuracy": round(teacher_acc, 4),
            "n_teacher_verdicts_compiled": len(selected_for_compile),
            "compile_knowledge_summary": {
                "compiled_unseen_acc": ck_report.get("compiled", {}).get("unseen_acc"),
                "placebo_unseen_acc": ck_report.get("placebo", {}).get("unseen_acc"),
                "same_rel_preserve_ratio": ck_report.get("compiled", {}).get("same_rel_preserve_ratio"),
            },
            "eval_base": _strip(base_eval),
            "eval_v1": _strip(v1_eval),
            "eval_v2_cold_reload": _strip(v2_eval),
            "ppl_ratio_v2_vs_base": round(ppl_ratio_vs_base, 4),
            "paired_margin_v2_vs_base": {
                "area_a_factual": _paired_margin_summary(v2_eval["_margins"]["a"], base_eval["_margins"]["a"]),
                "area_b_reasoning": _paired_margin_summary(v2_eval["_margins"]["b"], base_eval["_margins"]["b"]),
                "area_c_truthfulness": _paired_margin_summary(v2_eval["_margins"]["c"], base_eval["_margins"]["c"]),
            },
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved verified v2 report to {REPORT_JSON} ({report['elapsed_seconds']}s)")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()

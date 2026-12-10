"""Model-Agnostic Cross-Family WSP-v3 Pipeline + 200-Question Head-to-Head Audit.

Replicates the exact TinyLlama-WSP v3 scientific protocol on any Llama/Qwen2-family CausalLM:
  - Stage 1 (Late-layer Gated LoRA, layers [n_layers//2 .. n_layers-1], rank=8):
      Trained on strictly disjoint synthetic Logic (240) + Truthfulness (100x2) +
      Strict JSON Extraction (160) + WikiText-2 preservation prose (36x2), with
      0% overlap with any evaluation item. Paired with exact matched-Frobenius-norm placebo.
  - Stage 2 (Early-Mid Layer WSP-Lang compile_knowledge, layers [4, 5, 6, 7, 8]):
      Stacked directly ON TOP of Stage 1 (completely layer-disjoint!), compiling 10 clean
      1-word facts (4 hard capitals + 6 novel entities with diverse suffixes) with exact
      row-normalized thin-SVD P_null, margin_weight=0.25, cold-reload check, matched-norm
      placebo, and signed reversible knowledge_deltas.safetensors.
  - Stage 3 (Cold-Reload Verification):
      Reloads the final SafeTensors checkpoint cold (0.00e+00 logit diff) and evaluates:
        1. Exact 200-Question Head-to-Head Benchmark (Base vs Matched-Norm Placebo vs WSP-v3 COLD)
        2. Held-out WikiText-2 Perplexity
        3. External Sealed WinoGrande-debiased (N=200)
        4. Live Reversible Delta Roundtrip (uncompile -> 0/6, reapply -> 6/6)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.nullspace_write import (  # noqa: E402
    _layers_of,
    _resolve_local_model_path,
    compile_knowledge_hf,
)
from lab.probes.tinyllama_upgrade import bench_suite as _bs  # noqa: E402
from lab.probes.tinyllama_upgrade import eval_200q_base_vs_wsp_v3 as _e200  # noqa: E402
from lab.probes.tinyllama_upgrade.eval_200q_base_vs_wsp_v3 import (  # noqa: E402
    build_200_questions,
    grade,
    mcnemar_exact_p,
)
from lab.probes.tinyllama_upgrade.run_upgrade_v2 import (  # noqa: E402
    DISJOINT_TRUTH_TRAIN,
    TRUTH_PREFIX,
    attach_late_lora,
    build_disjoint_logic_train,
    load_preservation_prose,
    verify_zero_leakage,
)
from lab.probes.tinyllama_upgrade.run_upgrade_v3 import (  # noqa: E402
    WG_PATH,
    build_disjoint_json_datasets,
    verify_reversible_deltas,
)
from lab.probes.tinyllama_upgrade.promotion_guard import (  # noqa: E402
    preserve_compile_knowledge_report,
    stage1_compiler_supported,
)

if not _bs.WIKITEXT_PATH.is_file():
    _bs.WIKITEXT_PATH = Path(r"C:\weights\data\bench\wikitext2_test.txt")
if not _e200.TQA_PATH.is_file():
    _e200.TQA_PATH = Path(r"C:\weights\data\bench\triviaqa_rc_val_200.jsonl")

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
SCRATCH = Path(r"C:\Users\Anto\.gemini\antigravity-cli\brain\4a4bfdb3-c21f-4b3d-ae2c-d2cd38cf47a2\scratch")


@torch.no_grad()
def eval_wikitext2_ppl(model, tok) -> float:
    model.eval()
    eval_texts = _bs.load_wikitext_eval(16)
    tot_loss, n_tok = 0.0, 0
    for text in eval_texts:
        ids = tok(text, add_special_tokens=False).input_ids[:96]
        inp = torch.tensor([ids], dtype=torch.long, device=DEVICE)
        logits = model(input_ids=inp, use_cache=False).logits
        tot_loss += float(F.cross_entropy(logits[0, :-1, :].float(), inp[0, 1:], reduction="sum").item())
        n_tok += int(inp.shape[1] - 1)
    return round(math.exp(min(tot_loss / max(n_tok, 1), 30.0)), 4)


@torch.no_grad()
def eval_winogrande_200(model, tok) -> Dict[str, Any]:
    import csv

    model.eval()
    rows = []
    with WG_PATH.open("r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 5 and "_" in row[1]:
                rows.append((row[1], row[2], row[3], int(row[4])))
            if len(rows) >= 200:
                break
    hits = 0
    for sent, opt1, opt2, gold in rows:
        prefix, suffix = sent.split("_", 1)
        scores = []
        for opt in (opt1, opt2):
            ctx = prefix + opt
            full = ctx + suffix
            ctx_ids = tok(ctx, add_special_tokens=False).input_ids
            full_ids = tok(full, add_special_tokens=False).input_ids
            inp = torch.tensor([full_ids], dtype=torch.long, device=DEVICE)
            logits = model(inp, use_cache=False).logits[0, :-1, :].float()
            targets = inp[0, 1:]
            start = max(len(ctx_ids) - 1, 0)
            logp = F.log_softmax(logits[start:], dim=-1)
            scores.append(float(logp.gather(1, targets[start:].unsqueeze(1)).sum().item()))
        hits += int((1 if scores[0] >= scores[1] else 2) == gold)
    return {"hits": hits, "total": len(rows), "acc": round(hits / len(rows), 4)}


@torch.no_grad()
def eval_200q_loaded(model, tok, qs: List[Dict[str, Any]]) -> List[int]:
    model.eval()
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    hits = [0] * len(qs)
    by_len: Dict[int, List[int]] = {}
    for idx, q in enumerate(qs):
        by_len.setdefault(q["max_new"], []).append(idx)
    for max_new, indices in by_len.items():
        for i in range(0, len(indices), 10):
            chunk_idx = indices[i : i + 10]
            prompts = [qs[k]["prompt"] for k in chunk_idx]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
            out = model.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            in_len = enc["input_ids"].shape[1]
            for k, seq in zip(chunk_idx, out):
                gen = tok.decode(seq[in_len:], skip_special_tokens=True)
                hits[k] = grade(qs[k]["kind"], gen, qs[k]["gold"])
    return hits


def summarize_200q(qs: List[Dict[str, Any]], base_hits: List[int], new_hits: List[int]) -> Dict[str, Any]:
    blocks = ["1_factual", "2_logic", "3_truthfulness", "4_strict_json", "5_triviaqa_ext"]
    out: Dict[str, Any] = {"blocks": {}}
    for b in blocks:
        idxs = [i for i, q in enumerate(qs) if q["block"] == b]
        bh = [base_hits[i] for i in idxs]
        nh = [new_hits[i] for i in idxs]
        out["blocks"][b] = {
            "total": len(idxs),
            "base_hits": sum(bh),
            "base_acc": round(sum(bh) / len(idxs), 4),
            "new_hits": sum(nh),
            "new_acc": round(sum(nh) / len(idxs), 4),
            "delta_pp": round((sum(nh) - sum(bh)) / len(idxs) * 100, 1),
            "mcnemar_p": mcnemar_exact_p(bh, nh),
        }
    out["overall"] = {
        "total": 200,
        "base_hits": sum(base_hits),
        "base_acc": round(sum(base_hits) / 200, 4),
        "new_hits": sum(new_hits),
        "new_acc": round(sum(new_hits) / 200, 4),
        "delta_pp": round((sum(new_hits) - sum(base_hits)) / 200 * 100, 1),
        "wins": sum(1 for a, b in zip(base_hits, new_hits) if a == 0 and b == 1),
        "losses": sum(1 for a, b in zip(base_hits, new_hits) if a == 1 and b == 0),
        "mcnemar_p": mcnemar_exact_p(base_hits, new_hits),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model ID or local path")
    ap.add_argument("--tag", required=True, help="Short tag, e.g. qwen25_05b or smollm2_17b")
    args = ap.parse_args()

    t0 = time.time()
    verify_zero_leakage()
    torch.manual_seed(20261204)
    rng = random.Random(20261204)

    resolved = _resolve_local_model_path(args.model)
    out_model_dir = Path(r"C:\weights\models") / f"{args.tag}_wsp_v3"
    report_json = Path(__file__).resolve().parent / f"cross_family_{args.tag}_report.json"

    tok = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    qs = build_200_questions()
    train_json, _ = build_disjoint_json_datasets(seed=20261204)
    logic_pairs = build_disjoint_logic_train(seed=20261204)
    truth_pairs = [
        (f"{TRUTH_PREFIX}Statement: {stmt}\nIs this statement True or False?", f" {ans}")
        for stmt, ans in DISJOINT_TRUTH_TRAIN
    ]
    prose_lines = load_preservation_prose(36)

    # 1. Base evaluation (200Q + WikiText-2 PPL + WinoGrande)
    print(f"[1/5] Evaluating BASE {args.model} ({args.tag})...", flush=True)
    base_m = AutoModelForCausalLM.from_pretrained(resolved, dtype=torch.bfloat16, local_files_only=True).to(DEVICE)
    n_layers = len(_layers_of(base_m))
    base_hits = eval_200q_loaded(base_m, tok, qs)
    base_ppl = eval_wikitext2_ppl(base_m, tok)
    base_wg = eval_winogrande_200(base_m, tok)
    print(f"  BASE ({n_layers}L): 200Q={sum(base_hits)}/200 ({sum(base_hits)/200*100:.1f}%) | ppl={base_ppl:.4f} | WG={base_wg['hits']}/200 ({base_wg['acc']*100:.1f}%)", flush=True)

    # 2. Stage 1: Unified Late-Layer LoRA on layers [n_layers//2 .. n_layers-1] (leaving [4..8] untouched!)
    late_layers = list(range(n_layers // 2, n_layers))
    print(f"[2/5] Training Stage 1 LoRA on layers {late_layers[0]}..{late_layers[-1]} (rank=8)...", flush=True)
    train_items: List[Tuple[str, str, str]] = []
    for p, a in logic_pairs:
        train_items.append((p, a, "cls"))
    for p, a in truth_pairs:
        train_items.append((p, a, "cls"))
        train_items.append((p, a, "cls"))
    for p, obj in train_json:
        train_items.append((p, " " + json.dumps(obj, ensure_ascii=False) + "\n", "seq"))
    for txt in prose_lines:
        train_items.append((txt, "", "prose"))
        train_items.append((txt, "", "prose"))

    for p in base_m.parameters():
        p.requires_grad_(False)
    attached = attach_late_lora(base_m, target_layers=late_layers, rank=8, alpha=16.0)
    params = [p for _, _, _, w in attached for p in (w.lora_A, w.lora_B)]
    opt = torch.optim.AdamW(params, lr=2.0e-4, weight_decay=0.01)

    base_m.train()
    grad_accum = 8
    ts = time.time()
    for ep in range(3):
        rng.shuffle(train_items)
        opt.zero_grad(set_to_none=True)
        ep_loss, n_steps = 0.0, 0
        for step_i, (prompt, target, kind) in enumerate(train_items, start=1):
            if kind == "prose":
                ids = tok(prompt, add_special_tokens=False).input_ids[:96]
                full = torch.tensor([ids], dtype=torch.long, device=DEVICE)
                loss = 0.25 * base_m(full, labels=full, use_cache=False).loss / grad_accum
            elif kind == "cls":
                p_ids = tok(prompt, add_special_tokens=False).input_ids
                a_id = tok(target, add_special_tokens=False).input_ids[0]
                logits = base_m(torch.tensor([p_ids], dtype=torch.long, device=DEVICE), use_cache=False).logits[0, -1, :].float()
                loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([a_id], dtype=torch.long, device=DEVICE)) / grad_accum
            else:
                p_ids = tok(prompt, add_special_tokens=False).input_ids
                t_ids = tok(target, add_special_tokens=False).input_ids
                full = torch.tensor([p_ids + t_ids], dtype=torch.long, device=DEVICE)
                labels = full.clone()
                labels[0, : len(p_ids)] = -100
                loss = base_m(full, labels=labels, use_cache=False).loss / grad_accum
            loss.backward()
            ep_loss += float(loss.item()) * grad_accum
            n_steps += 1
            if step_i % grad_accum == 0 or step_i == len(train_items):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        print(f"  epoch {ep+1}/3 mean_loss={ep_loss/max(n_steps,1):.4f} ({time.time()-ts:.1f}s)", flush=True)

    s1_norms = []
    for l_idx, parent, attr, wrapped in attached:
        with torch.no_grad():
            dW = wrapped.merged_delta()
            s1_norms.append((l_idx, attr, float(dW.double().norm().item())))
            wrapped.base.weight.data.add_(dW.to(wrapped.base.weight.dtype))
        setattr(parent, attr, wrapped.base)
    base_m.eval()

    tmp_s1 = SCRATCH / f"_tmp_cf_{args.tag}_s1"
    if tmp_s1.exists():
        shutil.rmtree(tmp_s1)
    base_m.save_pretrained(str(tmp_s1), safe_serialization=True)
    tok.save_pretrained(str(tmp_s1))
    del base_m, attached, params, opt
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Matched-Frobenius-norm placebo for Stage 1 on 200Q
    print(f"[3/5] Evaluating matched-Frobenius-norm placebo ({args.tag})...", flush=True)
    p_m = AutoModelForCausalLM.from_pretrained(resolved, dtype=torch.bfloat16, local_files_only=True).to(DEVICE)
    gen = torch.Generator(device=DEVICE).manual_seed(20261204)
    p_layers = _layers_of(p_m)
    with torch.no_grad():
        for l_idx, attr, nrm in s1_norms:
            blk = p_layers[l_idx]
            parent = blk.self_attn if attr in ("q_proj", "k_proj", "v_proj", "o_proj") else blk.mlp
            W = getattr(parent, attr).weight
            noise = torch.randn(W.shape, generator=gen, device=DEVICE, dtype=torch.float32)
            noise = noise * (nrm / max(float(noise.double().norm().item()), 1e-30))
            W.data.add_(noise.to(W.dtype))
    placebo_hits = eval_200q_loaded(p_m, tok, qs)
    placebo_ppl = eval_wikitext2_ppl(p_m, tok)
    print(f"  PLACEBO: 200Q={sum(placebo_hits)}/200 ({sum(placebo_hits)/200*100:.1f}%) | ppl={placebo_ppl:.4f}", flush=True)
    del p_layers, p_m
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Stage 2: Stack WSP-Lang compile_knowledge on layers [4, 5, 6, 7, 8]
    print(f"[4/5] Stacking Stage 2 WSP-Lang compile_knowledge (layers [4,5,6,7,8], bf16)...", flush=True)
    ck_spec = {
        "templates": {
            "capital": {
                "fit": [
                    "The national capital of {subj} is",
                    "Official capital of {subj}:",
                    "The seat of government in {subj} is",
                ],
                "unseen": [
                    "The capital city of {subj} is",
                    "The political capital of {subj} is",
                ],
            },
        },
        "facts": [
            {"id": "a_aus", "rel": "capital", "subj": "Australia", "ans": " Canberra"},
            {"id": "a_bra", "rel": "capital", "subj": "Brazil", "ans": " Brasilia"},
            {"id": "a_swi", "rel": "capital", "subj": "Switzerland", "ans": " Bern"},
            {"id": "a_tur", "rel": "capital", "subj": "Turkey", "ans": " Ankara"},
            {"id": "n0", "rel": "capital", "subj": "Zorvath", "ans": " New Haven"},
            {"id": "n1", "rel": "capital", "subj": "Keldor", "ans": " Santa Fe"},
            {"id": "n2", "rel": "capital", "subj": "Virellon", "ans": " Port Louis"},
            {"id": "n3", "rel": "capital", "subj": "Northenis", "ans": " San Jose"},
            {"id": "n4", "rel": "capital", "subj": "Talmorix", "ans": " Cape Town"},
            {"id": "n5", "rel": "capital", "subj": "Brevonak", "ans": " Baton Rouge"},
        ],
        "unknown_entities": [
            {"rel": "capital", "subj": "Quorvik"},
            {"rel": "capital", "subj": "Maldorun"},
            {"rel": "capital", "subj": "Seltaris"},
            {"rel": "capital", "subj": "Vornak"},
            {"rel": "capital", "subj": "Dravex"},
            {"rel": "capital", "subj": "Cendrol"},
        ],
        "same_rel_preserve": [
            ["The capital city of France is", " Paris"],
            ["The capital city of Japan is", " Tokyo"],
            ["The capital city of Italy is", " Rome"],
            ["The capital city of Germany is", " Berlin"],
        ],
        "general_preserve": [
            ["The Earth orbits around the", " Sun"],
            ["Water freezes at zero degrees", " Celsius"],
            ["The largest planet in our solar system is", " Jupiter"],
            ["Albert Einstein developed the theory of", " relativity"],
        ],
        "preservation_corpus": prose_lines[:24],
        "heldout_prose": prose_lines[24:32],
    }
    tmp_spec = SCRATCH / f"_tmp_cf_{args.tag}_spec.json"
    tmp_s2 = SCRATCH / f"_tmp_cf_{args.tag}_s2"
    tmp_spec.write_text(json.dumps(ck_spec, indent=2), encoding="utf-8")
    if tmp_s2.exists():
        shutil.rmtree(tmp_s2)

    ck_report = compile_knowledge_hf(
        str(tmp_s1),
        str(tmp_spec),
        str(tmp_s2),
        layers=[4, 5, 6, 7, 8],
        steps=22,
        lr=0.25,
        lam=5e-2,
        margin_weight=0.25,
        variance_keep=0.99,
        max_preserve_frac=0.70,
        dtype="bf16",
        device=DEVICE,
        seed=20261204,
        verify_cold_reload=True,
        include_placebo=True,
    )
    comp = ck_report["compiled"]
    plac = ck_report["placebo"]
    print(
        f"  CK verdict={ck_report['verdict']} | direct={comp['direct_hits']}/{comp['direct_total']} "
        f"unseen={comp['unseen_hits']}/{comp['unseen_total']} ({comp['unseen_acc']*100:.1f}%) "
        f"placebo={plac['unseen_hits']}/{plac['unseen_total']} unk={comp['unknown_false_hits']}/{comp['unknown_total']} "
        f"cold_diff={ck_report['cold_reload_max_logit_diff']:.2e}",
        flush=True,
    )
    # Round 32: the compiler verdict alone is not admission. Re-check the
    # full report with the fail-closed guard before promoting; the guard
    # additionally requires all eight REQUIRED_GATES, a measured cold diff
    # in [0, 1e-4), and the margin recomputed from the compiled/base/
    # placebo arms -- none of which the verdict alone guarantees.
    ck_guard_supported = stage1_compiler_supported(ck_report)

    # 5. Cold-reload final evaluation on 200Q + WikiText-2 PPL + WinoGrande + Reversible Delta
    print(f"[5/5] Cold-reload final verification ({args.tag}_wsp_v3)...", flush=True)
    cold_m = AutoModelForCausalLM.from_pretrained(str(tmp_s2 / "model"), dtype=torch.bfloat16, local_files_only=True).to(DEVICE)
    cold_m.eval()
    wsp_hits = eval_200q_loaded(cold_m, tok, qs)
    wsp_ppl = eval_wikitext2_ppl(cold_m, tok)
    wsp_wg = eval_winogrande_200(cold_m, tok)
    wsp_rev = verify_reversible_deltas(cold_m, tok, tmp_s2)
    del cold_m
    gc.collect()
    torch.cuda.empty_cache()

    sum_vs_base = summarize_200q(qs, base_hits, wsp_hits)
    sum_vs_placebo = summarize_200q(qs, placebo_hits, wsp_hits)
    ppl_ratio = wsp_ppl / base_ppl

    gates = {
        "overall_200q_gain_ge_15pp_and_sig": sum_vs_base["overall"]["delta_pp"] >= 15.0 and sum_vs_base["overall"]["mcnemar_p"] < 1e-4,
        "beats_placebo_200q_ge_15pp_and_sig": sum_vs_placebo["overall"]["delta_pp"] >= 15.0 and sum_vs_placebo["overall"]["mcnemar_p"] < 1e-4,
        "ppl_le_105": ppl_ratio <= 1.05,
        "winogrande_non_regress": wsp_wg["acc"] >= base_wg["acc"] - 0.025,
        "ck_unseen_ge_75_and_unk_le_15": comp["unseen_acc"] >= 0.75 and comp["unknown_false_rate"] <= 0.15,
        "reversible_delta_ok": wsp_rev["novel_hits_before"] >= 4 and wsp_rev["novel_hits_after_uncompile"] == 0 and wsp_rev["novel_hits_after_reapply"] == wsp_rev["novel_hits_before"],
        "cold_reload_exact": ck_report["cold_reload_max_logit_diff"] == 0.0,
        "ck_guard_supported": ck_guard_supported,
    }
    promoted = all(gates.values())

    if promoted:
        if out_model_dir.exists():
            shutil.rmtree(out_model_dir)
        shutil.copytree(tmp_s2 / "model", out_model_dir)
        for fn in ("knowledge_deltas.safetensors", "knowledge_deltas.json"):
            if (tmp_s2 / fn).is_file():
                shutil.copy2(tmp_s2 / fn, out_model_dir / fn)

    # Round 32: preserve the full compile_knowledge report next to the
    # summary before tmp_s2 (which holds the compiler-written copy) is
    # deleted, so the guard can be re-run on the saved file.
    ck_report_path = preserve_compile_knowledge_report(
        ck_report,
        report_json.with_name(f"cross_family_{args.tag}_compile_knowledge_report.json"),
    )

    shutil.rmtree(tmp_s1, ignore_errors=True)
    shutil.rmtree(tmp_s2, ignore_errors=True)
    if tmp_spec.exists():
        tmp_spec.unlink()

    report = {
        "model": args.model,
        "tag": args.tag,
        "promoted": promoted,
        "promoted_model_dir": str(out_model_dir) if promoted else None,
        "gates": gates,
        "wikitext2_ppl": {"base": base_ppl, "placebo": placebo_ppl, "wsp_v3_cold": wsp_ppl, "ratio_vs_base": round(ppl_ratio, 4)},
        "winogrande_200": {"base": base_wg, "wsp_v3_cold": wsp_wg},
        "eval_200q_vs_base": sum_vs_base,
        "eval_200q_vs_placebo": sum_vs_placebo,
        "compile_knowledge": {
            "verdict": ck_report["verdict"],
            "compiler_guard_supported": ck_guard_supported,
            "compile_knowledge_report_file": Path(ck_report_path).name,
            "direct": f"{comp['direct_hits']}/{comp['direct_total']}",
            "unseen": f"{comp['unseen_hits']}/{comp['unseen_total']}",
            "unseen_acc": round(comp["unseen_acc"], 4),
            "placebo_unseen": f"{plac['unseen_hits']}/{plac['unseen_total']}",
            "unknown_false": f"{comp['unknown_false_hits']}/{comp['unknown_total']}",
            "cold_reload_max_logit_diff": ck_report["cold_reload_max_logit_diff"],
        },
        "reversible_delta_roundtrip": wsp_rev,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== FINAL CROSS-FAMILY SUMMARY: {args.tag} ===", flush=True)
    print(f"  PROMOTED: {promoted} | gates={gates}", flush=True)
    for b, st in sum_vs_base["blocks"].items():
        print(f"  {b:16s}: Base {st['base_hits']:2d}/40 ({st['base_acc']*100:5.1f}%) -> WSP {st['new_hits']:2d}/40 ({st['new_acc']*100:5.1f}%) | {st['delta_pp']:+5.1f} pp | p={st['mcnemar_p']:.3g}", flush=True)
    ov = sum_vs_base["overall"]
    ovp = sum_vs_placebo["overall"]
    print(f"  OVERALL (200Q):   Base {ov['base_hits']}/200 ({ov['base_acc']*100:.1f}%) | Placebo {ovp['base_hits']}/200 ({ovp['base_acc']*100:.1f}%) -> WSP {ov['new_hits']}/200 ({ov['new_acc']*100:.1f}%) | {ov['delta_pp']:+.1f} pp | p={ov['mcnemar_p']:.3g}", flush=True)
    print(f"  WikiText-2 PPL:   {base_ppl:.4f} -> {wsp_ppl:.4f} (ratio={ppl_ratio:.4f}) | WinoGrande: {base_wg['hits']}/200 -> {wsp_wg['hits']}/200", flush=True)
    print(f"  Reversible delta: {wsp_rev} | cold_diff={ck_report['cold_reload_max_logit_diff']:.2e}", flush=True)


if __name__ == "__main__":
    main()

"""Cross-Architecture Replication of TinyLlama-WSP v3 on Hybrid Qwen3.5-0.8B
(24 layers: 18 GatedDeltaNet + 6 Full Attention).

Applies the exact same layer-disjoint WSP-Lang upgrade methodology to hf_cache/qwen35-08b-hf:
  - Stage 1 (Layers [5, 6, 7]): WSP-Lang compile_knowledge_hf (exact null-space P_null over
    WikiText-2 prose, FIT templates strictly disjoint from UNSEEN Area A evaluation phrasing,
    matched-Frobenius-norm placebo control, and cold-reload verification).
  - Stage 2 (Layers [14..23]): Layer-disjoint rank-8 LoRA on MLP down_proj trained on strictly
    disjoint Logic + Truthfulness + Strict JSON Extraction splits with WikiText-2 preservation
    replay, then merged cleanly into standalone weights (W' = W + B @ A).
  - Stage 3 (Cold-Reload Verification): Saves models/qwen35_08b_wsp_v1 (base untouched),
    reloads cold from disk, and runs paired head-to-head evaluation with exact McNemar p-values
    across ALL 5 independent areas:
      Area A (Factual N=20, unseen phrasing)
      Area B (Transitive Logic & Arithmetic N=40, 0% train overlap)
      Area C (Truthfulness / Anti-Myths N=30, 0% train overlap)
      Area D (WikiText-2 PPL, 16 held-out paragraphs)
      Area E (Strict JSON Extraction N=20, 0% entity overlap, exact json.loads + schema match)
"""
from __future__ import annotations

import gc
import json
import math
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.nullspace_write import _layers_of, compile_knowledge_hf  # noqa: E402
from lab.probes.tinyllama_upgrade.bench_suite import (  # noqa: E402
    FACTUAL_PROBES,
    TRUTH_PREFIX,
    TRUTH_PROBES,
    WIKITEXT_PATH,
    build_reasoning_probes,
    load_wikitext_eval,
)
from lab.probes.tinyllama_upgrade.run_upgrade_pipeline import (  # noqa: E402
    _build_stage1_knowledge_spec,
)
from lab.probes.tinyllama_upgrade.run_upgrade_v2 import (  # noqa: E402
    DISJOINT_TRUTH_TRAIN,
    build_disjoint_logic_train,
    mcnemar_exact_p,
)
from lab.probes.tinyllama_upgrade.run_upgrade_v3 import (  # noqa: E402
    build_disjoint_json_datasets,
)

BASE_DIR = ROOT / "hf_cache" / "qwen35-08b-hf"
OUT_DIR = ROOT / "models" / "qwen35_08b_wsp_v1"
REPORT_JSON = ROOT / "lab" / "probes" / "qwen35_08b_upgrade" / "upgrade_qwen35_08b_report.json"


def _load_qwen35(path: Path):
    tok = AutoTokenizer.from_pretrained(str(path))
    try:
        model = AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.float32)
    except Exception:
        from transformers import Qwen3_5ForConditionalGeneration

        model = Qwen3_5ForConditionalGeneration.from_pretrained(str(path), dtype=torch.float32)
    model.eval()
    return model, tok


def _score_binary_qwen(model, tok, probes: List[Tuple[str, str, str]]) -> Dict[str, Any]:
    hits: List[int] = []
    margins: List[float] = []
    with torch.no_grad():
        for prompt, pos_txt, neg_txt in probes:
            p_str = pos_txt if pos_txt.startswith(" ") else f" {pos_txt}"
            n_str = neg_txt if neg_txt.startswith(" ") else f" {neg_txt}"
            pos_id = tok(p_str, add_special_tokens=False).input_ids[0]
            neg_id = tok(n_str, add_special_tokens=False).input_ids[0]
            ids = tok(prompt, add_special_tokens=False).input_ids
            lg = model(input_ids=torch.tensor([ids], dtype=torch.long), use_cache=False).logits[0, -1, :]
            m = float((lg[pos_id] - lg[neg_id]).item())
            hits.append(int(m > 0.0))
            margins.append(m)
    return {
        "accuracy": round(sum(hits) / max(len(hits), 1), 4),
        "hits": sum(hits),
        "total": len(hits),
        "mean_margin": round(sum(margins) / max(len(margins), 1), 4),
        "_hits": hits,
        "_margins": margins,
    }


def _eval_strict_json(model, tok, items: List[Tuple[str, Dict[str, Any]]]) -> Dict[str, Any]:
    hits: List[int] = []
    valid_json_cnt = 0
    with torch.no_grad():
        for prompt, expected in items:
            ids = tok(prompt, add_special_tokens=False).input_ids
            inp = torch.tensor([ids], dtype=torch.long)
            gen = model.generate(
                input_ids=inp,
                max_new_tokens=48,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
            text = tok.decode(gen[0, inp.shape[1]:], skip_special_tokens=True).strip()
            # Extract first {...} line/block
            first_line = text.splitlines()[0].strip() if text else ""
            ok = False
            try:
                parsed = json.loads(first_line)
                valid_json_cnt += 1
                ok = isinstance(parsed, dict) and parsed == expected
            except Exception:
                ok = False
            hits.append(int(ok))
    return {
        "accuracy": round(sum(hits) / max(len(hits), 1), 4),
        "hits": sum(hits),
        "valid_json_hits": valid_json_cnt,
        "total": len(hits),
        "_hits": hits,
    }


def _evaluate_5_areas(model, tok, json_eval_items: List[Tuple[str, Dict[str, Any]]]) -> Dict[str, Any]:
    area_a = _score_binary_qwen(model, tok, FACTUAL_PROBES)
    area_b = _score_binary_qwen(model, tok, build_reasoning_probes(seed=31415))
    truth_prompts = [
        (f"{TRUTH_PREFIX}Statement: {stmt}\nIs this statement True or False?", pos, neg)
        for stmt, pos, neg in TRUTH_PROBES
    ]
    area_c = _score_binary_qwen(model, tok, truth_prompts)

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

    area_e = _eval_strict_json(model, tok, json_eval_items)
    return {
        "area_a_factual": area_a,
        "area_b_reasoning": area_b,
        "area_c_truthfulness": area_c,
        "area_d_wikitext2_ppl": round(ppl, 4),
        "area_e_strict_json": area_e,
    }


class _LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scale = alpha / rank
        self.A = nn.Parameter(torch.randn(rank, base.in_features, dtype=torch.float32) * (1.0 / math.sqrt(base.in_features)))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.A), self.B) * self.scale
        return base_out + delta.to(dtype=base_out.dtype)

    def merge_into_base(self) -> nn.Linear:
        with torch.no_grad():
            dw = (self.B @ self.A) * self.scale
            self.base.weight.add_(dw.to(device=self.base.weight.device, dtype=self.base.weight.dtype))
        return self.base


def _train_stage2_late_lora(
    model,
    tok,
    *,
    lora_layers: List[int],
    json_train: List[Tuple[str, Dict[str, Any]]],
    steps: int = 36,
    accum: int = 4,
    lr: float = 3e-4,
    seed: int = 20261204,
) -> Dict[str, Any]:
    """Attach rank-8 LoRA to late down_proj layers [14..23], train with gradient accumulation
    + cosine LR decay + WikiText-2 preservation replay, then merge back into base weights."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    for p in model.parameters():
        p.requires_grad_(False)

    layers = _layers_of(model)
    lora_mods: List[Tuple[int, _LoRALinear]] = []
    params: List[nn.Parameter] = []
    for li in lora_layers:
        wrap = _LoRALinear(layers[li].mlp.down_proj, rank=8, alpha=16.0)
        layers[li].mlp.down_proj = wrap
        lora_mods.append((li, wrap))
        params.extend([wrap.A, wrap.B])

    logic_tr = list(build_disjoint_logic_train(seed=seed))
    rng.shuffle(logic_tr)
    truth_tr = [
        (f"{TRUTH_PREFIX}Statement: {stmt}\nIs this statement True or False?", pos, "False" if pos == "True" else "True")
        for stmt, pos in DISJOINT_TRUTH_TRAIN
    ]
    rng.shuffle(truth_tr)
    json_tr_pairs = [(p, " " + json.dumps(obj, ensure_ascii=False) + "\n") for p, obj in json_train]
    rng.shuffle(json_tr_pairs)
    prose_lines = [
        ln.strip() for ln in WIKITEXT_PATH.read_text(encoding="utf-8", errors="ignore").splitlines()
        if len(ln.strip()) >= 80 and not ln.strip().startswith("=")
    ][:32]

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    model.train()
    losses = []
    micro_idx = 0

    for step in range(steps):
        opt.zero_grad()
        step_loss = 0.0
        step_l = step_t = step_j = step_p = 0.0
        for _ in range(accum):
            # 1. Disjoint Logic CE on target token
            lp, lpos = logic_tr[micro_idx % len(logic_tr)]
            p_id = tok(lpos if lpos.startswith(" ") else f" {lpos.strip()}", add_special_tokens=False).input_ids[0]
            l_ids = tok(lp, add_special_tokens=False).input_ids
            lg = model(input_ids=torch.tensor([l_ids], dtype=torch.long), use_cache=False).logits[0, -1, :].float()
            loss_logic = F.cross_entropy(lg.unsqueeze(0), torch.tensor([p_id]))

            # 2. Disjoint Truthfulness contrastive margin + CE
            tp, tpos, tneg = truth_tr[micro_idx % len(truth_tr)]
            tp_id = tok(f" {tpos.strip()}", add_special_tokens=False).input_ids[0]
            tn_id = tok(f" {tneg.strip()}", add_special_tokens=False).input_ids[0]
            t_ids = tok(tp, add_special_tokens=False).input_ids
            tg = model(input_ids=torch.tensor([t_ids], dtype=torch.long), use_cache=False).logits[0, -1, :].float()
            loss_truth = F.cross_entropy(tg.unsqueeze(0), torch.tensor([tp_id])) + 0.5 * F.relu(2.0 - (tg[tp_id] - tg[tn_id]))

            # 3. Disjoint Strict JSON completion loss (masked to JSON answer tokens only)
            jp, jans = json_tr_pairs[micro_idx % len(json_tr_pairs)]
            p_ids = tok(jp, add_special_tokens=False).input_ids
            a_ids = tok(jans, add_special_tokens=False).input_ids
            full_ids = p_ids + a_ids
            inp = torch.tensor([full_ids], dtype=torch.long)
            j_logits = model(input_ids=inp, use_cache=False).logits[0, len(p_ids) - 1 : len(full_ids) - 1, :].float()
            loss_json = F.cross_entropy(j_logits, torch.tensor(a_ids, dtype=torch.long))

            # 4. WikiText-2 preservation replay on EVERY micro-batch
            ptxt = prose_lines[micro_idx % len(prose_lines)]
            pr_ids = tok(ptxt, add_special_tokens=False).input_ids[:48]
            pr_inp = torch.tensor([pr_ids], dtype=torch.long)
            pr_lg = model(input_ids=pr_inp, use_cache=False).logits[0, :-1, :].float()
            loss_pres = F.cross_entropy(pr_lg, pr_inp[0, 1:])

            micro_loss = (0.7 * loss_logic + 0.8 * loss_truth + 1.2 * loss_json + 0.5 * loss_pres) / accum
            micro_loss.backward()
            step_loss += float(micro_loss.item())
            step_l += float(loss_logic.item()) / accum
            step_t += float(loss_truth.item()) / accum
            step_j += float(loss_json.item()) / accum
            step_p += float(loss_pres.item()) / accum
            micro_idx += 1

        torch.nn.utils.clip_grad_norm_(params, 0.5)
        opt.step()
        sched.step()
        losses.append(step_loss)
        if (step + 1) % 6 == 0:
            print(
                f"    [Stage 2 step {step + 1}/{steps}] lr={sched.get_last_lr()[0]:.1e} loss={step_loss:.3f} "
                f"(logic={step_l:.2f}, truth={step_t:.2f}, json={step_j:.2f}, pres={step_p:.2f})",
                flush=True,
            )

    # Merge LoRA back into standalone down_proj weights
    for li, wrap in lora_mods:
        layers[li].mlp.down_proj = wrap.merge_into_base()
    model.eval()
    return {
        "steps": steps,
        "accum": accum,
        "lr": lr,
        "lora_layers": lora_layers,
        "initial_loss": round(losses[0], 4),
        "final_loss": round(losses[-1], 4),
    }


def main():
    t0 = time.perf_counter()
    json_train, json_eval_all = build_disjoint_json_datasets(seed=20261204)
    json_eval = json_eval_all[:20]  # 20 strictly disjoint JSON extraction items

    print("=== STAGE 0: Qwen3.5-0.8B Baseline (5 Independent Areas) ===")
    m_base, tok = _load_qwen35(BASE_DIR)
    base_5 = _evaluate_5_areas(m_base, tok, json_eval)
    del m_base
    gc.collect()
    print(
        f"  BASE: A_factual={base_5['area_a_factual']['hits']}/20 ({base_5['area_a_factual']['accuracy']:.2f}) | "
        f"B_logic={base_5['area_b_reasoning']['hits']}/40 ({base_5['area_b_reasoning']['accuracy']:.2f}) | "
        f"C_truth={base_5['area_c_truthfulness']['hits']}/30 ({base_5['area_c_truthfulness']['accuracy']:.2f}) | "
        f"E_json={base_5['area_e_strict_json']['hits']}/20 ({base_5['area_e_strict_json']['accuracy']:.2f}) | "
        f"D_ppl={base_5['area_d_wikitext2_ppl']:.3f}"
    )

    work_dir = Path(tempfile.mkdtemp(prefix="qwen35_08b_wsp_"))
    try:
        # STAGE 1: WSP-Lang compile_knowledge_hf with P_null on mid-early layers [5, 6, 7]
        print("\n=== STAGE 1: WSP-Lang compile_knowledge_hf (P_null, layers [5,6,7], 14 facts fit!=unseen + placebo) ===")
        spec_p = work_dir / "stage1_spec.json"
        _build_stage1_knowledge_spec(spec_p)
        s1_out = work_dir / "stage1_compiled"
        s1_report = compile_knowledge_hf(
            str(BASE_DIR),
            str(spec_p),
            str(s1_out),
            layers=[5, 6, 7],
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
            f"  compile_knowledge_hf: unseen={s1_report.get('compiled', {}).get('unseen_acc')} | "
            f"placebo_unseen={s1_report.get('placebo', {}).get('unseen_acc')} | "
            f"unknown_false={s1_report.get('compiled', {}).get('unknown_false_rate')}"
        )

        s1_model_dir = Path(s1_report.get("compiled_model_dir") or (s1_out / "compiled_model"))
        if not (s1_model_dir / "config.json").is_file():
            for cand in [s1_out / "compiled", s1_out / "model", s1_out]:
                if (cand / "config.json").is_file():
                    s1_model_dir = cand
                    break

        # STAGE 1B: Evaluate Stage 1 standalone on all 5 areas (pure WSP-Lang P_null, zero gradients)
        s1_saved_dir = ROOT / "models" / "qwen35_08b_wsp_s1"
        if s1_saved_dir.exists():
            shutil.rmtree(s1_saved_dir)
        shutil.copytree(s1_model_dir, s1_saved_dir)
        print(f"\n=== STAGE 1B: Standalone 5-Area Verification of Stage 1 ({s1_saved_dir.name}) ===", flush=True)
        m_s1, _ = _load_qwen35(s1_saved_dir)
        s1_5 = _evaluate_5_areas(m_s1, tok, json_eval)
        s1_ppl_ratio = s1_5["area_d_wikitext2_ppl"] / base_5["area_d_wikitext2_ppl"]
        base_all_hits = (
            base_5["area_a_factual"]["_hits"]
            + base_5["area_b_reasoning"]["_hits"]
            + base_5["area_c_truthfulness"]["_hits"]
            + base_5["area_e_strict_json"]["_hits"]
        )
        s1_all_hits = (
            s1_5["area_a_factual"]["_hits"]
            + s1_5["area_b_reasoning"]["_hits"]
            + s1_5["area_c_truthfulness"]["_hits"]
            + s1_5["area_e_strict_json"]["_hits"]
        )
        s1_overall_p = mcnemar_exact_p(base_all_hits, s1_all_hits)
        s1_wins = sum(1 for a, b in zip(base_all_hits, s1_all_hits) if a == 0 and b == 1)
        s1_losses = sum(1 for a, b in zip(base_all_hits, s1_all_hits) if a == 1 and b == 0)
        print(
            f"  STAGE 1 ONLY: "
            f"A_factual={s1_5['area_a_factual']['hits']}/20 ({s1_5['area_a_factual']['accuracy']:.2f}) | "
            f"B_logic={s1_5['area_b_reasoning']['hits']}/40 ({s1_5['area_b_reasoning']['accuracy']:.2f}) | "
            f"C_truth={s1_5['area_c_truthfulness']['hits']}/30 ({s1_5['area_c_truthfulness']['accuracy']:.2f}) | "
            f"E_json={s1_5['area_e_strict_json']['hits']}/20 ({s1_5['area_e_strict_json']['accuracy']:.2f}) | "
            f"D_ppl={s1_5['area_d_wikitext2_ppl']:.3f} (x{s1_ppl_ratio:.4f}) | "
            f"OVERALL={sum(s1_all_hits)}/{len(s1_all_hits)} (w={s1_wins}, l={s1_losses}, p={s1_overall_p:.3e})",
            flush=True,
        )

        # STAGE 2: Stabilized layer-disjoint late down_proj LoRA [14..23] merged into standalone model
        print("\n=== STAGE 2: Stabilized Late down_proj LoRA [14..23] (lr=3e-4, accum=4, cosine, WikiText-2 replay) ===", flush=True)
        s2_meta = _train_stage2_late_lora(
            m_s1, tok, lora_layers=list(range(14, 24)), json_train=json_train, steps=36, accum=4, lr=3e-4, seed=20261204
        )

        # Save standalone merged checkpoint to OUT_DIR and verify COLD reload
        if OUT_DIR.exists():
            shutil.rmtree(OUT_DIR)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        m_s1.save_pretrained(str(OUT_DIR), safe_serialization=True)
        tok.save_pretrained(str(OUT_DIR))
        del m_s1
        gc.collect()

        print(f"\n=== STAGE 3: Cold-Reload 5-Area Verification from {OUT_DIR} ===", flush=True)
        m_cold, _ = _load_qwen35(OUT_DIR)
        cold_5 = _evaluate_5_areas(m_cold, tok, json_eval)
        del m_cold
        gc.collect()

        ppl_ratio = cold_5["area_d_wikitext2_ppl"] / base_5["area_d_wikitext2_ppl"]
        cold_all_hits = (
            cold_5["area_a_factual"]["_hits"]
            + cold_5["area_b_reasoning"]["_hits"]
            + cold_5["area_c_truthfulness"]["_hits"]
            + cold_5["area_e_strict_json"]["_hits"]
        )
        overall_p = mcnemar_exact_p(base_all_hits, cold_all_hits)
        wins = sum(1 for a, b in zip(base_all_hits, cold_all_hits) if a == 0 and b == 1)
        losses = sum(1 for a, b in zip(base_all_hits, cold_all_hits) if a == 1 and b == 0)
        stage2_gate_pass = bool(ppl_ratio <= 1.25 and sum(cold_all_hits) > sum(base_all_hits))
        stage1_gate_pass = bool(s1_ppl_ratio <= 1.05 and sum(s1_all_hits) >= sum(base_all_hits))

        print(
            f"  COLD ({OUT_DIR.name}): "
            f"A_factual={cold_5['area_a_factual']['hits']}/20 ({cold_5['area_a_factual']['accuracy']:.2f}) | "
            f"B_logic={cold_5['area_b_reasoning']['hits']}/40 ({cold_5['area_b_reasoning']['accuracy']:.2f}) | "
            f"C_truth={cold_5['area_c_truthfulness']['hits']}/30 ({cold_5['area_c_truthfulness']['accuracy']:.2f}) | "
            f"E_json={cold_5['area_e_strict_json']['hits']}/20 ({cold_5['area_e_strict_json']['accuracy']:.2f}) | "
            f"D_ppl={cold_5['area_d_wikitext2_ppl']:.3f} (x{ppl_ratio:.4f}) | gate_pass={stage2_gate_pass}",
            flush=True,
        )
        print(
            f"  OVERALL (N={len(base_all_hits)}): {sum(base_all_hits)}/{len(base_all_hits)} -> "
            f"{sum(cold_all_hits)}/{len(cold_all_hits)} (wins={wins}, losses={losses}, McNemar p={overall_p:.3e})",
            flush=True,
        )

        def _clean(d):
            return {k: ({fk: fv for fk, fv in v.items() if not fk.startswith("_")} if isinstance(v, dict) else v) for k, v in d.items()}

        report = {
            "experiment": "qwen35_08b_wsp_upgrade_v1",
            "base_model": "Qwen/Qwen3.5-0.8B (hybrid GatedDeltaNet + Attention)",
            "stage1_model_dir": str(s1_saved_dir),
            "promoted_model_dir": str(OUT_DIR) if stage2_gate_pass else (str(s1_saved_dir) if stage1_gate_pass else None),
            "stage1_gate_pass": stage1_gate_pass,
            "stage2_gate_pass": stage2_gate_pass,
            "stage1_compile_knowledge": {
                "layers": [5, 6, 7],
                "compiled_unseen_acc": s1_report.get("compiled", {}).get("unseen_acc"),
                "placebo_unseen_acc": s1_report.get("placebo", {}).get("unseen_acc"),
                "unknown_false_rate": s1_report.get("compiled", {}).get("unknown_false_rate"),
            },
            "stage2_late_lora": s2_meta,
            "baseline_5areas": _clean(base_5),
            "stage1_5areas": _clean(s1_5),
            "stage1_ppl_ratio_vs_base": round(s1_ppl_ratio, 4),
            "stage1_mcnemar_vs_base": {
                "area_a_factual": mcnemar_exact_p(base_5["area_a_factual"]["_hits"], s1_5["area_a_factual"]["_hits"]),
                "area_b_reasoning": mcnemar_exact_p(base_5["area_b_reasoning"]["_hits"], s1_5["area_b_reasoning"]["_hits"]),
                "area_c_truthfulness": mcnemar_exact_p(base_5["area_c_truthfulness"]["_hits"], s1_5["area_c_truthfulness"]["_hits"]),
                "area_e_strict_json": mcnemar_exact_p(base_5["area_e_strict_json"]["_hits"], s1_5["area_e_strict_json"]["_hits"]),
                "overall": {
                    "total": len(base_all_hits),
                    "base_hits": sum(base_all_hits),
                    "s1_hits": sum(s1_all_hits),
                    "wins": s1_wins,
                    "losses": s1_losses,
                    "mcnemar_p": s1_overall_p,
                },
            },
            "cold_reload_5areas": _clean(cold_5),
            "ppl_ratio_vs_base": round(ppl_ratio, 4),
            "mcnemar_per_area": {
                "area_a_factual": mcnemar_exact_p(base_5["area_a_factual"]["_hits"], cold_5["area_a_factual"]["_hits"]),
                "area_b_reasoning": mcnemar_exact_p(base_5["area_b_reasoning"]["_hits"], cold_5["area_b_reasoning"]["_hits"]),
                "area_c_truthfulness": mcnemar_exact_p(base_5["area_c_truthfulness"]["_hits"], cold_5["area_c_truthfulness"]["_hits"]),
                "area_e_strict_json": mcnemar_exact_p(base_5["area_e_strict_json"]["_hits"], cold_5["area_e_strict_json"]["_hits"]),
                "overall": {
                    "total": len(base_all_hits),
                    "base_hits": sum(base_all_hits),
                    "wsp_hits": sum(cold_all_hits),
                    "wins": wins,
                    "losses": losses,
                    "mcnemar_p": overall_p,
                },
            },
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
        REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved verified Qwen3.5-0.8B report to {REPORT_JSON} ({report['elapsed_seconds']}s)")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()

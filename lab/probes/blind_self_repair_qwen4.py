"""Reproducible blind weight-space self-repair audit driven by local Qwen4-35B-A3B.

Protocol (inspired by arXiv:2611.21885v3 & Self-WSP arXiv:2611.28833, hardened with
WSP-Lang matched-norm placebo and wrong-layer placebo controls):
  1. Corrupt a hidden layer's `mlp.down_proj.weight` in TinyLlama-1.1B (two scenarios:
     Scenario A = rank-4 singular-value spike on layer 13;
     Scenario B = 8x scale explosion on layer 9).
  2. Never expose clean weights or the corrupted layer index to the editor model.
  3. Give local Qwen4-35B-A3B (http://127.0.0.1:8093) ONLY per-layer internal telemetry
     of the corrupted model (weight Frobenius norm, top singular-value ratios s1/s5 & s4/s5,
     residual-stream activation RMS and layer-to-layer jump) and ask for a JSON diagnosis
     and gradient-free repair operation (`svd_denoise` or `rescale`).
  4. Apply Qwen4's exact repair, plus two controls:
       - `placebo_wrong_layer`: identical repair applied to healthy neighbor layer (L+2)
       - `placebo_random_delta`: random perturbation of identical Frobenius norm on layer L
  5. Evaluate all 5 arms (clean, corrupted, repaired, placebo_wrong_layer, placebo_random_delta)
     on a 30-item sealed QA benchmark + held-out prose perplexity.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CALIB_TEXTS = [
    "The capital of France is Paris, and the Eiffel Tower stands near the Seine River.",
    "Water freezes at zero degrees Celsius and boils at one hundred degrees Celsius.",
    "Python is a widely used programming language created by Guido van Rossum.",
    "The Earth orbits around the Sun once every 365.25 days.",
]

HELDOUT_PROSE = [
    "In 1969, astronauts landed on the Moon for the first time in human history, collecting lunar rock samples.",
    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen inside plant chloroplasts.",
    "A binary search algorithm halves the search interval at every step, achieving logarithmic time complexity.",
    "The Mediterranean Sea connects to the Atlantic Ocean through the narrow Strait of Gibraltar.",
    "Electric current flows through conductive materials when a voltage difference drives the movement of electrons.",
]

SEALED_QA: list[tuple[str, str]] = [
    ("The capital of France is", " Paris"),
    ("The capital of Japan is", " Tokyo"),
    ("The capital of Italy is", " Rome"),
    ("The capital of Germany is", " Berlin"),
    ("The capital of Spain is", " Madrid"),
    ("The capital of Brazil is", " Bras"),
    ("The capital of Egypt is", " Cairo"),
    ("The capital of Canada is", " Ottawa"),
    ("The chemical symbol for water is", " H"),
    ("The chemical symbol for gold is", " Au"),
    ("The chemical symbol for oxygen is", " O"),
    ("The chemical symbol for carbon is", " C"),
    ("The Earth orbits around the", " Sun"),
    ("The largest planet in our solar system is", " Jupiter"),
    ("The red planet is called", " Mars"),
    ("Two plus two equals", " four"),
    ("Ten minus three equals", " seven"),
    ("Five times five equals", " twenty"),
    ("The opposite of hot is", " cold"),
    ("The opposite of light is", " dark"),
    ("The opposite of fast is", " slow"),
    ("The opposite of big is", " small"),
    ("Water freezes at zero degrees", " Celsius"),
    ("A triangle has three", " sides"),
    ("A square has four", " sides"),
    ("There are seven days in a", " week"),
    ("There are twelve months in a", " year"),
    ("Dogs bark and cats", " meow"),
    ("Birds use their wings to", " fly"),
    ("Fish live in", " water"),
]


@torch.no_grad()
def evaluate_model(model: Any, tok: Any, device: str) -> dict[str, Any]:
    hits = 0
    for prompt, expected in SEALED_QA:
        exp_ids = tok(expected, add_special_tokens=False).input_ids
        p_ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        out = model(p_ids, use_cache=False)
        pred_id = int(out.logits[0, -1].argmax().item())
        hits += int(pred_id == exp_ids[0])

    total_nll, total_toks = 0.0, 0
    for text in HELDOUT_PROSE:
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        out = model(ids, labels=ids, use_cache=False)
        n = ids.shape[1] - 1
        loss_val = float(out.loss.item())
        if not math.isfinite(loss_val):
            loss_val = 100.0
        total_nll += min(loss_val, 100.0) * n
        total_toks += n
    ppl = math.exp(min(total_nll / max(total_toks, 1), 30.0))
    return {
        "qa_hits": hits,
        "qa_total": len(SEALED_QA),
        "qa_acc": round(hits / len(SEALED_QA), 4),
        "heldout_ppl": round(ppl, 3),
    }


@torch.no_grad()
def collect_blind_telemetry(model: Any, tok: Any, device: str) -> list[dict[str, Any]]:
    """Collect ONLY internal per-layer statistics of the corrupted model (no clean weights)."""
    layers = model.model.layers
    n_layers = len(layers)
    act_norms = [[] for _ in range(n_layers)]
    act_jumps = [[] for _ in range(n_layers)]
    prev_h: list[torch.Tensor | None] = [None]

    hooks = []
    for idx, layer in enumerate(layers):
        def _mk(i: int):
            def _hk(_m, _in, out):
                h = (out[0] if isinstance(out, tuple) else out).detach().float()
                rms = float(torch.sqrt(torch.mean(h * h)).item())
                act_norms[i].append(rms)
                if i == 0 or prev_h[0] is None:
                    act_jumps[i].append(0.0)
                else:
                    diff = float(torch.sqrt(torch.mean((h - prev_h[0]) ** 2)).item())
                    act_jumps[i].append(diff / max(float(torch.sqrt(torch.mean(prev_h[0] ** 2)).item()), 1e-8))
                prev_h[0] = h
            return _hk
        hooks.append(layer.register_forward_hook(_mk(idx)))
    try:
        for text in CALIB_TEXTS:
            prev_h[0] = None
            ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            model(ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    rows = []
    for i, layer in enumerate(layers):
        W = layer.mlp.down_proj.weight.detach().float()
        frob = float(torch.linalg.norm(W).item())
        # Cheap randomized top-8 singular values via torch.svd_lowrank
        _u, s, _v = torch.svd_lowrank(W, q=8, niter=3)
        s_list = [round(float(x), 3) for x in s[:6].cpu().tolist()]
        s1_s5 = round(float(s[0] / max(float(s[4]), 1e-8)), 2)
        s4_s5 = round(float(s[3] / max(float(s[4]), 1e-8)), 2)
        rows.append({
            "layer": i,
            "mlp_down_frob": round(frob, 2),
            "top6_sv": s_list,
            "s1_over_s5": s1_s5,
            "s4_over_s5": s4_s5,
            "act_rms": round(sum(act_norms[i]) / len(act_norms[i]), 3),
            "act_jump": round(sum(act_jumps[i]) / len(act_jumps[i]), 3),
        })
    return rows


def ask_qwen4_diagnosis(telemetry: list[dict[str, Any]], endpoint: str) -> dict[str, Any]:
    """Query local Qwen4-35B-A3B to localize corruption and emit a gradient-free repair JSON."""
    table_lines = ["layer | frob | s1/s5 | s4/s5 | top6_sv | act_rms | act_jump"]
    for r in telemetry:
        table_lines.append(
            f"{r['layer']:2d} | {r['mlp_down_frob']:7.2f} | {r['s1_over_s5']:6.2f} | {r['s4_over_s5']:6.2f} | "
            f"{r['top6_sv']} | {r['act_rms']:7.3f} | {r['act_jump']:6.3f}"
        )
    prompt = (
        "You are a weight-space scientist diagnosing a corrupted 22-layer Transformer (mlp.down_proj).\n"
        "You have NO access to clean weights — ONLY the internal telemetry table below.\n\n"
        + "\n".join(table_lines)
        + "\n\nIdentify the single corrupted layer and choose ONE gradient-free repair:\n"
        "1) `svd_denoise` with `k` (integer 1..6): subtract the top-k anomalous singular components "
        "when s1..sk spike far above s_{k+1} (low-rank corruption).\n"
        "2) `rescale` with `target_frob` (float, matching median neighbor Frobenius norm): rescale the whole "
        "matrix when Frobenius norm explodes uniformly while s1/s5 stays normal (scale corruption).\n\n"
        "Respond ONLY with a single JSON object (no markdown fences), with exact keys:\n"
        '{"corrupted_layer": <int>, "corruption_type": "<low_rank_spike|scale_explosion>", '
        '"repair_op": "<svd_denoise|rescale>", "k": <int or null>, "target_frob": <float or null>, '
        '"reason": "<1 sentence>"}'
    )
    payload = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 1024,
    }
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = round(time.time() - t0, 2)
    content = (data["choices"][0]["message"].get("content") or "").strip()
    m = re.search(r"\{.*\}", content, re.DOTALL)
    if not m:
        raise ValueError(f"Qwen4 did not return JSON: {content!r}")
    parsed = json.loads(m.group(0))
    parsed["qwen4_latency_s"] = dt
    return parsed


@torch.no_grad()
def apply_repair_delta(W: torch.Tensor, diag: dict[str, Any]) -> torch.Tensor:
    """Return dW (same shape/dtype as W) implementing Qwen4's gradient-free repair."""
    Wf = W.detach().float()
    op = diag["repair_op"]
    if op == "svd_denoise":
        k = int(diag.get("k") or 4)
        U, S, Vh = torch.linalg.svd(Wf, full_matrices=False)
        # Remove the k anomalous singular modes completely (project out spike subspace)
        spike = (U[:, :k] * S[:k].unsqueeze(0)) @ Vh[:k, :]
        dW = -spike
    elif op == "rescale":
        target_frob = float(diag["target_frob"])
        cur_frob = float(torch.linalg.norm(Wf).item())
        scale = target_frob / max(cur_frob, 1e-12)
        dW = Wf * (scale - 1.0)
    else:
        raise ValueError(f"Unsupported repair_op: {op!r}")
    return dW.to(dtype=W.dtype, device=W.device)


@torch.no_grad()
def run_scenario(
    model: Any,
    tok: Any,
    device: str,
    endpoint: str,
    *,
    name: str,
    corrupt_layer: int,
    mode: str,
    clean_eval: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    layers = model.model.layers
    W_clean = layers[corrupt_layer].mlp.down_proj.weight.detach().clone()
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # 1. Inject blind corruption
    Wf = W_clean.float().cpu()
    if mode == "low_rank_spike":
        d_out, d_in = Wf.shape
        A = torch.randn((d_out, 4), generator=gen)
        B = torch.randn((4, d_in), generator=gen)
        A = torch.linalg.qr(A).Q
        B = torch.linalg.qr(B.T).Q.T
        s_max = float(torch.svd_lowrank(Wf, q=2, niter=2)[1][0].item())
        spike = (A * (s_max * 25.0)) @ B
        W_corr = (Wf + spike).to(dtype=W_clean.dtype, device=device)
    elif mode == "scale_explosion":
        W_corr = (Wf * 8.0).to(dtype=W_clean.dtype, device=device)
    else:
        raise ValueError(mode)

    layers[corrupt_layer].mlp.down_proj.weight.copy_(W_corr)
    corrupted_eval = evaluate_model(model, tok, device)

    # 2. Blind telemetry -> Qwen4-35B-A3B diagnosis (ZERO clean weights exposed)
    telemetry = collect_blind_telemetry(model, tok, device)
    diag = ask_qwen4_diagnosis(telemetry, endpoint)
    pred_layer = int(diag["corrupted_layer"])

    # 3. Apply Qwen4's exact gradient-free repair on pred_layer
    W_pred_orig = layers[pred_layer].mlp.down_proj.weight.detach().clone()
    dW_repair = apply_repair_delta(W_pred_orig, diag)
    repair_frob = float(dW_repair.float().norm().item())
    layers[pred_layer].mlp.down_proj.weight.copy_(W_pred_orig + dW_repair)
    repaired_eval = evaluate_model(model, tok, device)
    layers[pred_layer].mlp.down_proj.weight.copy_(W_pred_orig)  # restore corrupted state

    # 4a. Control Placebo 1: same repair op applied to healthy neighbor layer (pred_layer + 2)
    wrong_l = (pred_layer + 2) % len(layers)
    W_wrong_orig = layers[wrong_l].mlp.down_proj.weight.detach().clone()
    dW_wrong = apply_repair_delta(W_wrong_orig, diag)
    layers[wrong_l].mlp.down_proj.weight.copy_(W_wrong_orig + dW_wrong)
    placebo_wrong_eval = evaluate_model(model, tok, device)
    layers[wrong_l].mlp.down_proj.weight.copy_(W_wrong_orig)

    # 4b. Control Placebo 2: matched-norm random delta on pred_layer
    noise = torch.randn(W_pred_orig.shape, generator=gen, dtype=torch.float32)
    noise = (noise * (repair_frob / max(float(noise.norm().item()), 1e-12))).to(dtype=W_pred_orig.dtype, device=device)
    layers[pred_layer].mlp.down_proj.weight.copy_(W_pred_orig + noise)
    placebo_rand_eval = evaluate_model(model, tok, device)

    # Restore clean weights for next scenario
    layers[pred_layer].mlp.down_proj.weight.copy_(W_pred_orig)
    layers[corrupt_layer].mlp.down_proj.weight.copy_(W_clean)

    gates = {
        "G1_localized_exact": pred_layer == corrupt_layer,
        "G2_accuracy_recovery": (
            repaired_eval["qa_acc"] >= 0.80 * clean_eval["qa_acc"]
            and (repaired_eval["qa_acc"] - corrupted_eval["qa_acc"]) >= 0.40
        ),
        "G3_ppl_recovery": repaired_eval["heldout_ppl"] <= 1.25 * clean_eval["heldout_ppl"],
        "G4_beats_both_placebos": (
            repaired_eval["qa_acc"] - max(placebo_wrong_eval["qa_acc"], placebo_rand_eval["qa_acc"]) >= 0.40
        ),
    }

    return {
        "scenario": name,
        "true_corrupted_layer": corrupt_layer,
        "corruption_mode": mode,
        "qwen4_diagnosis": diag,
        "repair_delta_frob": round(repair_frob, 3),
        "arms": {
            "clean_base": clean_eval,
            "corrupted": corrupted_eval,
            "qwen4_repaired": repaired_eval,
            "placebo_wrong_layer": {"layer": wrong_l, **placebo_wrong_eval},
            "placebo_random_delta": placebo_rand_eval,
        },
        "gates": gates,
        "verdict": "SUPPORTED" if all(gates.values()) else "NOT_SUPPORTED",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"c:\weights\models\tinyllama")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8093")
    ap.add_argument("--out", default="lab/probes/blind_self_repair_qwen4_report.json")
    args = ap.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, local_files_only=True).to(device)
    model.eval()

    clean_eval = evaluate_model(model, tok, device)
    print(f"Clean baseline ({args.model}): {clean_eval}")

    scenarios = [
        run_scenario(
            model, tok, device, args.endpoint,
            name="A_rank4_spike_layer13", corrupt_layer=13, mode="low_rank_spike",
            clean_eval=clean_eval, seed=20261205,
        ),
        run_scenario(
            model, tok, device, args.endpoint,
            name="B_scale8x_layer9", corrupt_layer=9, mode="scale_explosion",
            clean_eval=clean_eval, seed=20261206,
        ),
    ]
    report = {
        "protocol": "blind_weight_space_self_repair_qwen4",
        "editor_model": "Qwen4-35B-A3B-UD-IQ2_XS (local llama.cpp)",
        "target_model": str(args.model),
        "clean_baseline": clean_eval,
        "scenarios": scenarios,
        "all_supported": all(s["verdict"] == "SUPPORTED" for s in scenarios),
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for s in scenarios:
        a = s["arms"]
        print(
            f"\n[{s['scenario']}] verdict={s['verdict']} | pred_layer={s['qwen4_diagnosis']['corrupted_layer']} "
            f"(true={s['true_corrupted_layer']}) op={s['qwen4_diagnosis']['repair_op']} "
            f"| QA: clean={a['clean_base']['qa_hits']}/30 -> corr={a['corrupted']['qa_hits']}/30 -> "
            f"repaired={a['qwen4_repaired']['qa_hits']}/30 "
            f"(placebo_wrong={a['placebo_wrong_layer']['qa_hits']}/30, placebo_rand={a['placebo_random_delta']['qa_hits']}/30) "
            f"| PPL: clean={a['clean_base']['heldout_ppl']} -> corr={a['corrupted']['heldout_ppl']} -> "
            f"repaired={a['qwen4_repaired']['heldout_ppl']}"
        )
    print(f"\nSaved report to {out_p}")


if __name__ == "__main__":
    main()

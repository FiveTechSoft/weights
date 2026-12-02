"""Preregistered end-to-end test: Hybrid Qwen3.5-0.8B (GatedDeltaNet + Attention) + Q6_K GGUF survival.

1. Compiles 20 novel multi-token facts in 2 sequential batches (10+10) with cumulative P_null
   into Qwen3.5-0.8B layers [4, 5, 6, 7, 8] (4 GatedDeltaNet + 1 full-attention layer).
2. Exports merged-Q6_K.gguf and placebo_merged-Q6_K.gguf via canonical Q6_K block requantization.
3. Serves base, compiled, and placebo GGUFs on real C:/llamacpp/llama-server.exe and evaluates
   greedy /completion Exact Match on unseen cross-template, unknown, and preservation splits.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.nullspace_write import compile_knowledge_hf
from lab.probes.nullspace_k2w.run_multitok_scale import (
    FACTS_50,
    GENERAL_PRESERVE,
    HELDOUT_PROSE,
    PRESERVATION_CORPUS,
    SAME_REL_PRESERVE,
    TEMPLATES,
    UNKNOWN_ENTITIES,
)

HF_DIR = r"c:\weights\hf_cache\qwen35-08b-hf"
BASE_GGUF = r"c:\weights\hf_cache\qwen35-08b-gguf\Qwen_Qwen3.5-0.8B-Q6_K.gguf"
LLAMA_SERVER = r"C:\llamacpp\llama-server.exe"
FACTS_20 = FACTS_50[:20]


def _wait_server(port: int, timeout: float = 60.0) -> None:
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/health"
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"llama-server on port {port} did not become healthy within {timeout}s")


def _complete_greedy(port: int, prompt: str, n_predict: int = 8) -> str:
    payload = json.dumps({
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "cache_prompt": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data.get("content", ""))


def eval_gguf_via_llama_server(gguf_path: str, port: int) -> dict:
    proc = subprocess.Popen(
        [
            LLAMA_SERVER,
            "-m", str(gguf_path),
            "--host", "127.0.0.1",
            "--port", str(port),
            "-ngl", "99",
            "-c", "2048",
            "--no-webui",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_server(port, timeout=60.0)
        unseen_hits, unseen_tot = 0, 0
        samples = []
        for f in FACTS_20:
            expected = f["ans"].strip()
            for tmpl in TEMPLATES[f["rel"]]["unseen"]:
                p = tmpl.format(subj=f["subj"])
                out = _complete_greedy(port, p, n_predict=10)
                hit = out.lstrip().startswith(expected)
                unseen_hits += int(hit)
                unseen_tot += 1
                if len(samples) < 6:
                    samples.append({"prompt": p, "expected": expected, "got": out, "hit": hit})

        injected_clean = [f["ans"].strip() for f in FACTS_20]
        unk_false, unk_tot = 0, 0
        for u in UNKNOWN_ENTITIES:
            for tmpl in (TEMPLATES[u["rel"]]["fit"][0], TEMPLATES[u["rel"]]["unseen"][0]):
                p = tmpl.format(subj=u["subj"])
                out = _complete_greedy(port, p, n_predict=8).lstrip()
                unk_false += int(any(out.startswith(ans) for ans in injected_clean))
                unk_tot += 1

        sr_hits = []
        for p, a in SAME_REL_PRESERVE:
            out = _complete_greedy(port, p, n_predict=6).lstrip()
            sr_hits.append(int(out.startswith(a.strip())))

        gen_hits = []
        for p, a in GENERAL_PRESERVE:
            out = _complete_greedy(port, p, n_predict=6).lstrip()
            gen_hits.append(int(out.startswith(a.strip())))

        return {
            "unseen_hits": unseen_hits,
            "unseen_total": unseen_tot,
            "unseen_acc": unseen_hits / max(unseen_tot, 1),
            "unknown_false_hits": unk_false,
            "unknown_total": unk_tot,
            "unknown_false_rate": unk_false / max(unk_tot, 1),
            "same_rel_hits": sr_hits,
            "general_hits": gen_hits,
            "samples": samples,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def _pres_ratio(base_h, new_h):
    ok = [i for i, v in enumerate(base_h) if v == 1]
    if not ok:
        return 1.0, 0, 0
    kept = sum(new_h[i] for i in ok)
    return kept / len(ok), kept, len(ok)


def main() -> None:
    t0 = time.time()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Hybrid Qwen3.5-0.8B + Q6_K GGUF Survival | Device: {device}")

    with tempfile.TemporaryDirectory() as tmp:
        spec_p = Path(tmp) / "spec_qwen35_20.json"
        out_dir = Path(tmp) / "compiled_qwen35"
        spec = {
            "facts": FACTS_20,
            "templates": TEMPLATES,
            "preservation_corpus": PRESERVATION_CORPUS,
            "unknown_entities": UNKNOWN_ENTITIES,
            "same_rel_preserve": SAME_REL_PRESERVE,
            "general_preserve": GENERAL_PRESERVE,
            "heldout_prose": HELDOUT_PROSE,
        }
        spec_p.write_text(json.dumps(spec), encoding="utf-8")

        hf_report = compile_knowledge_hf(
            HF_DIR,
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
            base_gguf=BASE_GGUF,
            dtype="bf16",
            device=device,
            verify_cold_reload=True,
            include_placebo=True,
        )

        print("\n=== 1. HF COLD-RELOAD SUMMARY (Qwen3.5-0.8B) ===")
        c = hf_report["compiled"]
        b = hf_report["base"]
        print(
            f"  HF compiled: direct={c['direct_hits']}/{c['direct_total']} ({c['direct_acc']:.3f}) "
            f"unseen={c['unseen_hits']}/{c['unseen_total']} ({c['unseen_acc']:.3f}) "
            f"unk_false={c['unknown_false_hits']}/{c['unknown_total']} ({c['unknown_false_rate']:.3f}) "
            f"same_rel={hf_report['same_rel_preserved']} gen={hf_report['general_preserved']} "
            f"ppl={b['heldout_perplexity']:.4f}->{c['heldout_perplexity']:.4f} "
            f"({100*hf_report['perplexity_rel_drift']:+.2f}%) "
            f"cold_diff={hf_report['cold_reload_max_logit_diff']:.2e}"
        )
        print("  Q6_K merge fidelity:")
        min_cos = 1.0
        for l, st in hf_report["gguf_export"]["compiled_layers"].items():
            min_cos = min(min_cos, st["cos_written_dW"])
            print(f"    blk.{l}.ffn_down: cos={st['cos_written_dW']:.5f} rel_err={st['rel_err_written_vs_dW']:.5f}")

        # 2. Evaluate REAL llama-server on base, compiled, and placebo Q6_K GGUFs
        print("\n=== 2. REAL LLAMA-SERVER Q6_K GGUF EVALUATION ===")
        gguf_base = eval_gguf_via_llama_server(BASE_GGUF, 18141)
        gguf_comp = eval_gguf_via_llama_server(hf_report["gguf_export"]["merged_gguf"], 18142)
        gguf_pl = eval_gguf_via_llama_server(hf_report["gguf_export"]["placebo_merged_gguf"], 18143)

        sr_r, sr_k, sr_n = _pres_ratio(gguf_base["same_rel_hits"], gguf_comp["same_rel_hits"])
        gn_r, gn_k, gn_n = _pres_ratio(gguf_base["general_hits"], gguf_comp["general_hits"])
        print(f"  [GGUF BASE]     unseen={gguf_base['unseen_hits']}/{gguf_base['unseen_total']} unk_false={gguf_base['unknown_false_hits']}/{gguf_base['unknown_total']}")
        print(
            f"  [GGUF COMPILED] unseen={gguf_comp['unseen_hits']}/{gguf_comp['unseen_total']} ({gguf_comp['unseen_acc']:.3f}) "
            f"unk_false={gguf_comp['unknown_false_hits']}/{gguf_comp['unknown_total']} ({gguf_comp['unknown_false_rate']:.3f}) "
            f"same_rel={sr_k}/{sr_n} gen={gn_k}/{gn_n}"
        )
        print(f"  [GGUF PLACEBO]  unseen={gguf_pl['unseen_hits']}/{gguf_pl['unseen_total']} unk_false={gguf_pl['unknown_false_hits']}/{gguf_pl['unknown_total']}")
        for s in gguf_comp["samples"]:
            print(f"    GGUF GEN: {s['prompt']!r} -> {s['got']!r} (expected={s['expected']!r}, hit={s['hit']})")

        gguf_gates = {
            "q6k_cos_ge_095": min_cos >= 0.95,
            "gguf_unseen_ge_75": gguf_comp["unseen_acc"] >= 0.75,
            "gguf_unseen_margin_ge_50pp": (gguf_comp["unseen_acc"] - max(gguf_base["unseen_acc"], gguf_pl["unseen_acc"])) >= 0.50,
            "gguf_unknown_false_le_15": gguf_comp["unknown_false_rate"] <= 0.15,
            "gguf_same_rel_pres_ge_90": sr_r >= 0.90,
            "gguf_general_pres_ge_90": gn_r >= 0.90,
        }
        full_result = {
            "hf_report": hf_report,
            "gguf_eval": {
                "base": gguf_base,
                "compiled": gguf_comp,
                "placebo": gguf_pl,
                "same_rel_preserved": f"{sr_k}/{sr_n}",
                "general_preserved": f"{gn_k}/{gn_n}",
                "q6k_min_cos": min_cos,
            },
            "gguf_gates": gguf_gates,
            "overall_verdict": "SUPPORTED" if (hf_report["verdict"] == "SUPPORTED" and all(gguf_gates.values())) else "NOT_SUPPORTED",
            "elapsed_sec": round(time.time() - t0, 2),
        }

    out_json = Path(__file__).parent / "results_qwen35_08b_gguf.json"
    out_json.write_text(json.dumps(full_result, indent=2), encoding="utf-8")
    print(f"\nOVERALL VERDICT: {full_result['overall_verdict']} | HF gates: {hf_report['gates']} | GGUF gates: {gguf_gates} | Elapsed: {full_result['elapsed_sec']}s")
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()

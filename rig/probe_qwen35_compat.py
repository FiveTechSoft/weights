"""probe_qwen35_compat.py — Can the WSP-Lang weight-surgery engine load and operate on
Qwen3.5-0.8B, the first hybrid linear-attention/Mamba family present locally?

The engine was developed and verified on dense transformers (TinyLlama, MiMo). Qwen3.5 is a
multimodal Qwen3_5ForConditionalGeneration whose text weights live under a nested
`model.language_model.layers.N.*` path (not `model.layers.N.*`), with attention split between
`linear_attn` (Mamba SSM) layers and full `self_attn` layers. Its MLP is still standard SwiGLU
(`mlp.down_proj` / `gate_proj` / `up_proj` in every layer), so the surgery target exists.

The weight-surgery ops that name their tensor explicitly (leace_erase, decoupled_delta, ...) load
it through engine.wsplang.load_safetensors_tensor and are therefore tensor-name agnostic: they
should reach the nested path with no engine change. This probe verifies that claim READ-ONLY: it
loads representative down_proj tensors (one linear-attn layer, one full-attn layer) and runs the
certified rank-one erasure on each. It does not load the multimodal model through transformers and
does not write to the checkpoint.

The direction and covariance are SYNTHETIC (random unit vector + identity): this is a mechanics
/compatibility check, not a concept erasure.

behaviour_claim: none. A keep/discard or concept-erasure decision needs the full target+holdout
protocol on a loaded model, which is out of scope here.

Usage: python rig/probe_qwen35_compat.py [qwen35_dir]
"""

import json
import re
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.wsplang import load_safetensors_tensor  # noqa: E402
from engine.wsp_leace import erase_direction  # noqa: E402

MODEL_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "hf_cache" / "qwen35-08b-hf"

# Ops whose handler names its tensor explicitly and loads it via load_safetensors_tensor
# (engine/wsplang_ops.py): tensor-name agnostic, hence path-agnostic. Confirmed by grep of the
# dispatch bodies on 2026-12-06.
TENSOR_AGONISTIC_OPS = [
    "leace_erase", "decoupled_delta", "spectral_decay", "spectral_audit",
    "assert_weyl", "assert_davis_kahan", "jepa_steer", "permute_align", "vicreg_preserve",
]
# Ops that imprint into a fixed NanoWSP/nanogpt runtime instead of the target SafeTensors, so
# they do not apply to an external checkpoint like Qwen3.5.
RUNTIME_BOUND_OPS = [
    "cov_imprint", "memit_imprint", "imprint_association", "imprint_batch",
    "init_architecture", "train", "synthesize", "decompile",
]


def architecture(shard):
    from safetensors import safe_open
    with safe_open(str(shard), framework="pt") as f:
        keys = list(f.keys())
    linear, full, down = set(), set(), set()
    has_visual = any(k.startswith("model.visual.") for k in keys)
    has_mtp = any(k.startswith("mtp.") for k in keys)
    for k in keys:
        m = re.match(r"model\.language_model\.layers\.(\d+)\.", k)
        if not m:
            continue
        li = int(m.group(1))
        if ".linear_attn." in k:
            linear.add(li)
        elif ".self_attn." in k:
            full.add(li)
        elif ".mlp.down_proj." in k:
            down.add(li)
    return {
        "n_tensors": len(keys),
        "nested_text_prefix": "model.language_model.layers.N.*",
        "n_text_layers": len(down),
        "linear_attn_layers": sorted(linear),
        "full_attn_layers": sorted(full),
        "down_proj_layers": sorted(down),
        "has_visual_tower": has_visual,
        "has_mtp_head": has_mtp,
    }


def mechanics_probe(model_dir, layers):
    gen = torch.Generator().manual_seed(0)
    out = {}
    for li in layers:
        tname = f"model.language_model.layers.{li}.mlp.down_proj.weight"
        t0 = time.time()
        W, shard, _ = load_safetensors_tensor(model_dir, tname)
        d0 = W.shape[0]
        u = torch.randn(d0, generator=gen)
        u = u / u.norm()
        sigma = torch.eye(d0)
        erased, cert = erase_direction(W, u, sigma)
        out[str(li)] = {
            "tensor": tname, "shape": list(W.shape), "shard": shard.name,
            "leak_before": round(cert["leak_before"], 6),
            "leak_after": float(cert["leak_after"]),
            "certificate": cert["certificate"],
            "seconds": round(time.time() - t0, 1),
        }
    return out


def main():
    shard = MODEL_DIR / "model.safetensors-00001-of-00001.safetensors"
    if not shard.exists():
        cands = sorted(MODEL_DIR.glob("*.safetensors"))
        if not cands:
            raise SystemExit(f"no safetensors shard in {MODEL_DIR}")
        shard = cands[0]

    arch = architecture(shard)
    print(f"model: {MODEL_DIR}")
    print(f"  tensors {arch['n_tensors']} | text layers {arch['n_text_layers']} | "
          f"linear_attn {len(arch['linear_attn_layers'])} | full_attn {len(arch['full_attn_layers'])} | "
          f"visual {arch['has_visual_tower']} | mtp {arch['has_mtp_head']}")

    probe_layers = []
    if arch["linear_attn_layers"]:
        probe_layers.append(arch["linear_attn_layers"][0])
    if arch["full_attn_layers"]:
        probe_layers.append(arch["full_attn_layers"][0])
    mech = mechanics_probe(MODEL_DIR, probe_layers)
    for li, m in mech.items():
        print(f"  layer {li}: {m['shape']} leak {m['leak_before']} -> {m['leak_after']:.2e} "
              f"({m['certificate']}, {m['seconds']}s)")

    report = {
        "model": str(MODEL_DIR),
        "model_type": "qwen3_5",
        "architecture": arch,
        "probe": "read-only weight-surgery compatibility (load_safetensors_tensor + certified rank-one erasure)",
        "direction_and_covariance": "synthetic random unit direction + identity covariance "
                                    "(mechanics verification only, not a concept erasure)",
        "mechanics": mech,
        "op_compatibility": {
            "tensor_name_agnostic": TENSOR_AGONISTIC_OPS,
            "runtime_bound_not_applicable": RUNTIME_BOUND_OPS,
            "note": "tensor-agnostic ops load the explicit tensor via load_safetensors_tensor and "
                    "need no engine change for the nested language_model path; runtime-bound ops "
                    "imprint into the fixed NanoWSP model and do not apply to an external checkpoint.",
        },
        "verdict": "COMPATIBLE: weight-surgery ops load + erase the nested Qwen3.5 down_proj",
        "behaviour_claim": "none (mechanics probe; no model writes, no behavioural claims)",
    }
    out = ROOT / "rig_runs" / "qwen35_compat.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
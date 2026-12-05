"""Static weight-space routing & control-plane inspector for modern hybrid LLMs.

Zero-GPU, multi-shard GGUF and SafeTensors inspection of:
  - MoE router weights (`ffn_gate_inp.weight` / `mlp.gate.weight`) & Shared Expert gates
  - Hyper-Connections multi-stream residual norms (`hc_attn_norm`, `hc_ffn_norm`, `output_hc_norm`)
  - Per-Layer Embedding (PLE) value projections (`ple_value.weight`)
  - QSA Sparse Attention Indexers (`indexer.q_proj.weight`, `indexer.k_proj.weight`)
  - Hybrid layer map (Gated DeltaNet vs Full Attention) and recommended `compile_knowledge` targets.
"""
from __future__ import annotations

import gc
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np

from engine.arch_diff import _close_reader, resolve_gguf_shards

_GGUF_BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")
_HF_BLK_RE = re.compile(r"^(?:model\.(?:language_model\.)?layers|layers)\.(\d+)\.(.+)$")


def _parse_layer_tensor(name: str) -> tuple[Optional[int], str]:
    m = _GGUF_BLK_RE.match(name)
    if m:
        return int(m.group(1)), m.group(2)
    m = _HF_BLK_RE.match(name)
    if m:
        return int(m.group(1)), m.group(2)
    return None, name


def _decode_gguf_f32(t: Any) -> Optional[np.ndarray]:
    """Decode lightweight routing/control GGUF tensor to float32 numpy array."""
    import gguf

    tt = t.tensor_type
    if tt == gguf.GGMLQuantizationType.BF16:
        import torch

        u16 = np.frombuffer(t.data.tobytes(), dtype="<u2").reshape(tuple(reversed(t.shape)))
        return torch.from_numpy(u16.copy()).view(torch.bfloat16).float().numpy()
    if tt in (
        gguf.GGMLQuantizationType.F32,
        gguf.GGMLQuantizationType.F16,
        gguf.GGMLQuantizationType.Q8_0,
        gguf.GGMLQuantizationType.Q6_K,
    ):
        return gguf.dequantize(t.data, tt).astype(np.float32)
    return None


def _router_stats(mat: np.ndarray, hidden_hint: Optional[int] = None) -> dict[str, Any]:
    """Compute per-expert L2 norm balance and entropy for a 2D MoE router matrix."""
    if mat.ndim != 2:
        return {"error": f"expected 2D router matrix, got shape {tuple(mat.shape)}"}
    r, c = mat.shape
    # Orient so rows = experts, cols = hidden_size
    if hidden_hint is not None and r == hidden_hint and c != hidden_hint:
        w = mat.T
    elif hidden_hint is not None and c == hidden_hint and r != hidden_hint:
        w = mat
    else:
        w = mat if r <= c else mat.T
    n_experts, d_model = w.shape
    norms = np.linalg.norm(w.astype(np.float64), axis=1)
    mean_n = float(norms.mean())
    std_n = float(norms.std())
    min_n = float(norms.min())
    max_n = float(norms.max())
    cv = std_n / max(mean_n, 1e-12)
    ratio = max_n / max(min_n, 1e-12)
    probs = norms / max(float(norms.sum()), 1e-12)
    probs = np.clip(probs, 1e-15, 1.0)
    ent = float(-(probs * np.log(probs)).sum())
    norm_ent = ent / max(math.log(max(n_experts, 2)), 1e-12)
    outliers_hi = [int(i) for i in np.where(norms > mean_n + 2.0 * std_n)[0]][:5]
    outliers_lo = [int(i) for i in np.where(norms < mean_n - 2.0 * std_n)[0]][:5]
    return {
        "n_experts": int(n_experts),
        "hidden_size": int(d_model),
        "expert_norm_min": round(min_n, 5),
        "expert_norm_mean": round(mean_n, 5),
        "expert_norm_max": round(max_n, 5),
        "expert_norm_cv": round(cv, 5),
        "expert_norm_ratio_max_min": round(ratio, 4),
        "norm_entropy_normalized": round(norm_ent, 6),
        "high_norm_outliers": outliers_hi,
        "low_norm_outliers": outliers_lo,
    }


def _stream_norm_stats(vec: np.ndarray, hidden_size: int) -> dict[str, Any]:
    """Split a 1D Hyper-Connections norm vector of length (n_streams * d) into per-stream RMS."""
    flat = vec.astype(np.float64).reshape(-1)
    n = flat.shape[0]
    if hidden_size > 0 and n >= hidden_size and n % hidden_size == 0:
        n_streams = n // hidden_size
    else:
        n_streams = 1
    chunks = flat.reshape(n_streams, -1)
    rms = [float(np.sqrt(np.mean(ch * ch))) for ch in chunks]
    mn = min(rms)
    mx = max(rms)
    return {
        "n_streams": int(n_streams),
        "stream_rms": [round(v, 5) for v in rms],
        "stream_imbalance_ratio": round(mx / max(mn, 1e-12), 4),
        "dominant_stream": int(np.argmax(rms)),
    }


def _matrix_energy_stats(mat: np.ndarray) -> dict[str, Any]:
    arr = mat.astype(np.float64)
    frob = float(np.linalg.norm(arr))
    rms = float(np.sqrt(np.mean(arr * arr)))
    row_rms = np.sqrt(np.mean(arr * arr, axis=-1)) if arr.ndim >= 2 else np.abs(arr)
    row_mean = float(row_rms.mean())
    row_cv = float(row_rms.std()) / max(row_mean, 1e-12)
    return {
        "shape": [int(x) for x in arr.shape],
        "frobenius_norm": round(frob, 5),
        "rms": round(rms, 6),
        "row_rms_cv": round(row_cv, 5),
    }


def _is_router_suffix(suffix: str) -> bool:
    return suffix in ("ffn_gate_inp.weight", "mlp.gate.weight", "block_sparse_moe.gate.weight")


def _is_shexp_gate_suffix(suffix: str) -> bool:
    return suffix in ("ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight")


def _is_hc_norm_suffix(suffix: str) -> bool:
    return suffix in ("hc_attn_norm.weight", "hc_ffn_norm.weight", "output_hc_norm.weight")


def _is_ple_value_suffix(suffix: str) -> bool:
    return suffix in ("ple_value.weight", "ple.value_proj.weight", "per_layer_projection.weight")


def _is_indexer_proj_suffix(suffix: str) -> bool:
    return suffix in ("indexer.q_proj.weight", "indexer.k_proj.weight")


def _collect_from_gguf(shards: list[Path], layer_filter: Optional[set[int]]) -> dict[str, Any]:
    import gguf

    hidden_size: Optional[int] = None
    layer_flags: dict[int, dict[str, Any]] = defaultdict(
        lambda: {
            "attention_type": "unknown",
            "has_moe": False,
            "has_shexp": False,
            "has_ple": False,
            "has_hc": False,
            "has_indexer": False,
            "has_dense_mlp": False,
            "shexp_dtype": None,
            "ple_value_dtype": None,
        }
    )
    routers: dict[int, dict[str, Any]] = {}
    shexp_gates: dict[int, float] = {}
    hc_layers: dict[int, dict[str, Any]] = defaultdict(dict)
    hc_raw_vecs: dict[tuple[Optional[int], str], np.ndarray] = {}
    router_raw_mats: dict[int, tuple[np.ndarray, str]] = {}
    ple_layers: dict[int, dict[str, Any]] = {}
    indexer_layers: dict[int, dict[str, Any]] = defaultdict(dict)

    for sp in shards:
        r = gguf.GGUFReader(str(sp))
        try:
            for k, f in r.fields.items():
                if k.endswith(".embedding_length") and hidden_size is None:
                    try:
                        hidden_size = int(f.parts[f.data[0]][0])
                    except Exception:
                        pass
            for t in r.tensors:
                layer_idx, suffix = _parse_layer_tensor(t.name)
                dtype_name = t.tensor_type.name
                if layer_idx is not None:
                    lf = layer_flags[layer_idx]
                    if "ssm_" in suffix or "attn_qkv_gate" in suffix:
                        lf["attention_type"] = "gated_deltanet"
                    elif suffix in ("attn_q.weight", "attn_k.weight", "attn_output.weight"):
                        lf["attention_type"] = "full_attention"
                    if "exps" in suffix or suffix == "ffn_gate_inp.weight":
                        lf["has_moe"] = True
                    if "shexp" in suffix:
                        lf["has_shexp"] = True
                        if suffix == "ffn_down_shexp.weight":
                            lf["shexp_dtype"] = dtype_name
                    if suffix == "ffn_down.weight":
                        lf["has_dense_mlp"] = True
                    if suffix.startswith("ple_"):
                        lf["has_ple"] = True
                        if suffix == "ple_value.weight":
                            lf["ple_value_dtype"] = dtype_name
                    if suffix.startswith("hc_"):
                        lf["has_hc"] = True
                    if suffix.startswith("indexer."):
                        lf["has_indexer"] = True

                if layer_idx is not None and layer_filter is not None and layer_idx not in layer_filter:
                    continue

                if layer_idx is not None and _is_router_suffix(suffix):
                    arr = _decode_gguf_f32(t)
                    if arr is not None:
                        router_raw_mats[layer_idx] = (arr, dtype_name)
                elif layer_idx is not None and _is_shexp_gate_suffix(suffix):
                    arr = _decode_gguf_f32(t)
                    if arr is not None:
                        shexp_gates[layer_idx] = float(np.linalg.norm(arr.astype(np.float64)))
                elif _is_hc_norm_suffix(suffix):
                    arr = _decode_gguf_f32(t)
                    if arr is not None:
                        hc_raw_vecs[(layer_idx, suffix)] = arr
                elif layer_idx is not None and _is_ple_value_suffix(suffix):
                    arr = _decode_gguf_f32(t)
                    if arr is not None:
                        st = _matrix_energy_stats(arr)
                        st["dtype"] = dtype_name
                        ple_layers[layer_idx] = st
                elif layer_idx is not None and _is_indexer_proj_suffix(suffix):
                    arr = _decode_gguf_f32(t)
                    if arr is not None:
                        st = _matrix_energy_stats(arr)
                        st["dtype"] = dtype_name
                        indexer_layers[layer_idx][suffix] = st
        finally:
            _close_reader(r)
            del r
            gc.collect()

    # Infer hidden_size if absent from GGUF metadata
    if hidden_size is None and router_raw_mats:
        first_mat = next(iter(router_raw_mats.values()))[0]
        hidden_size = int(max(first_mat.shape))

    for l_idx, (mat, dtype_name) in sorted(router_raw_mats.items()):
        st = _router_stats(mat, hidden_hint=hidden_size)
        st["dtype"] = dtype_name
        if l_idx in shexp_gates:
            st["shexp_gate_norm"] = round(shexp_gates[l_idx], 5)
            st["shexp_to_router_ratio"] = round(shexp_gates[l_idx] / max(st["expert_norm_mean"], 1e-12), 4)
        routers[l_idx] = st

    output_hc: dict[str, Any] = {}
    for (l_idx, suffix), vec in sorted(hc_raw_vecs.items(), key=lambda x: (-1 if x[0][0] is None else x[0][0], x[0][1])):
        st = _stream_norm_stats(vec, hidden_size or 0)
        if l_idx is None:
            output_hc[suffix] = st
        else:
            hc_layers[l_idx][suffix] = st

    return {
        "format": "gguf",
        "shards": len(shards),
        "hidden_size": hidden_size,
        "layer_flags": dict(sorted(layer_flags.items())),
        "routers": routers,
        "hyper_connections": dict(sorted(hc_layers.items())),
        "output_hyper_connections": output_hc,
        "ple": dict(sorted(ple_layers.items())),
        "indexer": dict(sorted(indexer_layers.items())),
    }


def _collect_from_safetensors(model_dir: Path, layer_filter: Optional[set[int]]) -> dict[str, Any]:
    from safetensors import safe_open

    hidden_size: Optional[int] = None
    cfg_p = model_dir / "config.json"
    if cfg_p.is_file():
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        hs = cfg.get("hidden_size") or (cfg.get("text_config") or {}).get("hidden_size")
        if hs is not None:
            hidden_size = int(hs)

    sf_files = sorted(model_dir.glob("*.safetensors"))
    if not sf_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

    layer_flags: dict[int, dict[str, Any]] = defaultdict(
        lambda: {
            "attention_type": "unknown",
            "has_moe": False,
            "has_shexp": False,
            "has_ple": False,
            "has_hc": False,
            "has_indexer": False,
            "has_dense_mlp": False,
            "shexp_dtype": None,
            "ple_value_dtype": None,
        }
    )
    router_raw_mats: dict[int, tuple[np.ndarray, str]] = {}
    shexp_gates: dict[int, float] = {}
    hc_raw_vecs: dict[tuple[Optional[int], str], np.ndarray] = {}
    ple_layers: dict[int, dict[str, Any]] = {}
    indexer_layers: dict[int, dict[str, Any]] = defaultdict(dict)

    for sf in sf_files:
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                layer_idx, suffix = _parse_layer_tensor(k)
                sl = f.get_slice(k)
                dtype_name = str(sl.get_dtype())
                if layer_idx is not None:
                    lf = layer_flags[layer_idx]
                    if "linear_attn" in suffix or "ssm_" in suffix:
                        lf["attention_type"] = "gated_deltanet"
                    elif "self_attn.q_proj" in suffix or "self_attn.k_proj" in suffix:
                        lf["attention_type"] = "full_attention"
                    if ".experts." in suffix or _is_router_suffix(suffix):
                        lf["has_moe"] = True
                    if "shared_expert" in suffix or "shexp" in suffix:
                        lf["has_shexp"] = True
                        if suffix.endswith("down_proj.weight"):
                            lf["shexp_dtype"] = dtype_name
                    if suffix == "mlp.down_proj.weight":
                        lf["has_dense_mlp"] = True
                    if "ple_" in suffix or "per_layer_projection" in suffix:
                        lf["has_ple"] = True
                        if _is_ple_value_suffix(suffix):
                            lf["ple_value_dtype"] = dtype_name
                    if "hc_" in suffix:
                        lf["has_hc"] = True
                    if "indexer." in suffix:
                        lf["has_indexer"] = True

                if layer_idx is not None and layer_filter is not None and layer_idx not in layer_filter:
                    continue

                if layer_idx is not None and _is_router_suffix(suffix):
                    arr = f.get_tensor(k).float().numpy()
                    router_raw_mats[layer_idx] = (arr, dtype_name)
                elif layer_idx is not None and _is_shexp_gate_suffix(suffix):
                    arr = f.get_tensor(k).float().numpy()
                    shexp_gates[layer_idx] = float(np.linalg.norm(arr.astype(np.float64)))
                elif _is_hc_norm_suffix(suffix):
                    arr = f.get_tensor(k).float().numpy()
                    hc_raw_vecs[(layer_idx, suffix)] = arr
                elif layer_idx is not None and _is_ple_value_suffix(suffix):
                    arr = f.get_tensor(k).float().numpy()
                    st = _matrix_energy_stats(arr)
                    st["dtype"] = dtype_name
                    ple_layers[layer_idx] = st
                elif layer_idx is not None and _is_indexer_proj_suffix(suffix):
                    arr = f.get_tensor(k).float().numpy()
                    st = _matrix_energy_stats(arr)
                    st["dtype"] = dtype_name
                    indexer_layers[layer_idx][suffix] = st

    if hidden_size is None and router_raw_mats:
        first_mat = next(iter(router_raw_mats.values()))[0]
        hidden_size = int(max(first_mat.shape))

    routers: dict[int, dict[str, Any]] = {}
    for l_idx, (mat, dtype_name) in sorted(router_raw_mats.items()):
        st = _router_stats(mat, hidden_hint=hidden_size)
        st["dtype"] = dtype_name
        if l_idx in shexp_gates:
            st["shexp_gate_norm"] = round(shexp_gates[l_idx], 5)
            st["shexp_to_router_ratio"] = round(shexp_gates[l_idx] / max(st["expert_norm_mean"], 1e-12), 4)
        routers[l_idx] = st

    hc_layers: dict[int, dict[str, Any]] = defaultdict(dict)
    output_hc: dict[str, Any] = {}
    for (l_idx, suffix), vec in sorted(hc_raw_vecs.items(), key=lambda x: (-1 if x[0][0] is None else x[0][0], x[0][1])):
        st = _stream_norm_stats(vec, hidden_size or 0)
        if l_idx is None:
            output_hc[suffix] = st
        else:
            hc_layers[l_idx][suffix] = st

    return {
        "format": "safetensors",
        "shards": len(sf_files),
        "hidden_size": hidden_size,
        "layer_flags": dict(sorted(layer_flags.items())),
        "routers": routers,
        "hyper_connections": dict(sorted(hc_layers.items())),
        "output_hyper_connections": output_hc,
        "ple": dict(sorted(ple_layers.items())),
        "indexer": dict(sorted(indexer_layers.items())),
    }


def inspect_routing(
    model_path: str | Path,
    *,
    layers: Optional[list[int]] = None,
) -> dict[str, Any]:
    """Inspect static MoE routing, Hyper-Connections streams, PLE, and QSA Indexer geometry."""
    p = Path(model_path)
    layer_filter = set(layers) if layers is not None else None
    if p.is_file() and p.suffix.lower() == ".gguf":
        raw = _collect_from_gguf(resolve_gguf_shards(p), layer_filter)
    elif p.is_dir():
        if list(p.glob("*.gguf")):
            raw = _collect_from_gguf(resolve_gguf_shards(p), layer_filter)
        elif list(p.glob("*.safetensors")):
            raw = _collect_from_safetensors(p, layer_filter)
        else:
            raise FileNotFoundError(f"No .gguf or .safetensors files found in {p}")
    else:
        raise FileNotFoundError(f"Checkpoint path not found: {p}")

    layer_flags = raw["layer_flags"]
    deltanet_layers = [l for l, f in layer_flags.items() if f["attention_type"] == "gated_deltanet"]
    full_attn_layers = [l for l, f in layer_flags.items() if f["attention_type"] == "full_attention"]
    moe_layers = [l for l, f in layer_flags.items() if f["has_moe"]]
    shexp_layers = [l for l, f in layer_flags.items() if f["has_shexp"]]
    ple_layers_all = [l for l, f in layer_flags.items() if f["has_ple"]]
    hc_layers_all = [l for l, f in layer_flags.items() if f["has_hc"]]
    indexer_layers_all = [l for l, f in layer_flags.items() if f["has_indexer"]]
    dense_mlp_layers = [l for l, f in layer_flags.items() if f["has_dense_mlp"]]

    # Aggregate router & HC summaries
    router_cvs = [v["expert_norm_cv"] for v in raw["routers"].values() if "expert_norm_cv" in v]
    router_ents = [v["norm_entropy_normalized"] for v in raw["routers"].values() if "norm_entropy_normalized" in v]
    hc_imbalances = [
        st["stream_imbalance_ratio"]
        for l_dict in raw["hyper_connections"].values()
        for st in l_dict.values()
        if "stream_imbalance_ratio" in st
    ]
    hc_streams = [
        st["n_streams"]
        for l_dict in raw["hyper_connections"].values()
        for st in l_dict.values()
        if "n_streams" in st
    ]

    # Recommend compile_knowledge targets grounded in actual precision & topology
    recommended: list[dict[str, Any]] = []
    if ple_layers_all:
        dtypes = sorted({layer_flags[l]["ple_value_dtype"] for l in ple_layers_all if layer_flags[l]["ple_value_dtype"]})
        recommended.append({
            "target_module": "ple_value",
            "layers": ple_layers_all,
            "dtypes": dtypes,
            "reason": "Unquantized/high-precision PLE memory projection; ideal for factual key-value writes.",
        })
    if shexp_layers:
        dtypes = sorted({layer_flags[l]["shexp_dtype"] for l in shexp_layers if layer_flags[l]["shexp_dtype"]})
        recommended.append({
            "target_module": "shexp",
            "layers": shexp_layers,
            "dtypes": dtypes,
            "reason": "Always-active MoE shared expert down_proj; avoids sparse router drift.",
        })
    if dense_mlp_layers and not shexp_layers:
        recommended.append({
            "target_module": "mlp.down_proj",
            "layers": dense_mlp_layers,
            "dtypes": [],
            "reason": "Standard dense SwiGLU MLP down_proj.",
        })

    return {
        "operation": "route_inspect",
        "model": str(p),
        "format": raw["format"],
        "shards": raw["shards"],
        "hidden_size": raw["hidden_size"],
        "n_layers": len(layer_flags),
        "inspected_layers": sorted(layer_filter) if layer_filter is not None else sorted(layer_flags.keys()),
        "topology": {
            "gated_deltanet_layers": deltanet_layers,
            "full_attention_layers": full_attn_layers,
            "moe_layers": moe_layers,
            "shexp_layers": shexp_layers,
            "ple_layers": ple_layers_all,
            "hc_layers": hc_layers_all,
            "indexer_layers": indexer_layers_all,
            "dense_mlp_layers": dense_mlp_layers,
        },
        "summary": {
            "n_routers_inspected": len(raw["routers"]),
            "router_norm_cv_mean": round(float(np.mean(router_cvs)), 5) if router_cvs else None,
            "router_norm_cv_max": round(float(np.max(router_cvs)), 5) if router_cvs else None,
            "router_entropy_mean": round(float(np.mean(router_ents)), 6) if router_ents else None,
            "hc_n_streams": max(hc_streams) if hc_streams else 0,
            "hc_imbalance_mean": round(float(np.mean(hc_imbalances)), 4) if hc_imbalances else None,
            "hc_imbalance_max": round(float(np.max(hc_imbalances)), 4) if hc_imbalances else None,
            "n_ple_layers_inspected": len(raw["ple"]),
            "n_indexer_layers_inspected": len(raw["indexer"]),
        },
        "recommended_compile_targets": recommended,
        "routers": {str(k): v for k, v in raw["routers"].items()},
        "hyper_connections": {str(k): v for k, v in raw["hyper_connections"].items()},
        "output_hyper_connections": raw["output_hyper_connections"],
        "ple": {str(k): v for k, v in raw["ple"].items()},
        "indexer": {str(k): v for k, v in raw["indexer"].items()},
    }


def render_route_inspect_markdown(report: dict[str, Any]) -> str:
    """Render a concise Markdown report from `inspect_routing` output."""
    topo = report["topology"]
    summ = report["summary"]
    lines = [
        f"# Route & Control-Plane Inspection: `{Path(report['model']).name}`",
        "",
        f"- **Format:** `{report['format']}` ({report['shards']} shard(s)) | **Layers:** `{report['n_layers']}` | **Hidden size:** `{report['hidden_size']}`",
        f"- **Hybrid attention:** `{len(topo['gated_deltanet_layers'])}` Gated DeltaNet / `{len(topo['full_attention_layers'])}` Full Attention",
        f"- **Modules:** MoE=`{len(topo['moe_layers'])}` layers, Shared Expert=`{len(topo['shexp_layers'])}`, PLE=`{len(topo['ple_layers'])}`, Hyper-Connections=`{len(topo['hc_layers'])}` (`{summ['hc_n_streams']}` streams), QSA Indexer=`{len(topo['indexer_layers'])}`",
        "",
    ]
    if report["recommended_compile_targets"]:
        lines.append("## Recommended `compile_knowledge` Targets")
        for rec in report["recommended_compile_targets"]:
            dt = f" (`{', '.join(rec['dtypes'])}`)" if rec["dtypes"] else ""
            lines.append(
                f"- **`target_module={rec['target_module']}`**{dt}: {len(rec['layers'])} layer(s) — {rec['reason']}"
            )
        lines.append("")

    if report["routers"]:
        lines.extend([
            "## MoE Router Balance",
            f"- Inspected `{summ['n_routers_inspected']}` router(s): mean norm CV = `{summ['router_norm_cv_mean']}`, max CV = `{summ['router_norm_cv_max']}`, mean normalized entropy = `{summ['router_entropy_mean']}`",
            "",
            "| Layer | Experts | Norm Mean | Norm CV | Max/Min | Entropy | ShExp/Router |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for l_str, st in list(report["routers"].items())[:16]:
            ratio = st.get("shexp_to_router_ratio", "-")
            lines.append(
                f"| {l_str} | {st['n_experts']} | {st['expert_norm_mean']} | {st['expert_norm_cv']} | "
                f"{st['expert_norm_ratio_max_min']} | {st['norm_entropy_normalized']} | {ratio} |"
            )
        lines.append("")

    if report["hyper_connections"]:
        lines.extend([
            f"## Hyper-Connections ({summ['hc_n_streams']} Streams)",
            f"- Mean stream imbalance = `{summ['hc_imbalance_mean']}`, max = `{summ['hc_imbalance_max']}`",
            "",
            "| Layer | Tensor | Stream RMS | Max/Min | Dominant |",
            "|---:|---|---|---:|---:|",
        ])
        for l_str, l_dict in list(report["hyper_connections"].items())[:12]:
            for tname, st in l_dict.items():
                lines.append(
                    f"| {l_str} | `{tname}` | `{st['stream_rms']}` | {st['stream_imbalance_ratio']} | {st['dominant_stream']} |"
                )
        lines.append("")

    if report["ple"]:
        lines.append("## PLE Value Projections")
        for l_str, st in report["ple"].items():
            lines.append(
                f"- Layer `{l_str}` (`{st['dtype']}`, shape `{st['shape']}`): Frobenius = `{st['frobenius_norm']}`, RMS = `{st['rms']}`, row CV = `{st['row_rms_cv']}`"
            )
        lines.append("")

    return "\n".join(lines) + "\n"

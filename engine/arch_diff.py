"""Cross-architecture weight-space structural diff for multi-shard GGUF and SafeTensors models.

Zero-GPU, metadata-only inspection of tensor families, parameter counts, layer maps,
quantization distributions, and modern architectural modules (MoE, PLE N-gram memory,
Hyper-Connections, QSA Indexer, Gated DeltaNet, MTP heads).
"""
from __future__ import annotations

import gc
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

_SHARD_RE = re.compile(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")
_HF_BLK_RE = re.compile(r"^(?:model\.(?:language_model\.)?layers|layers)\.(\d+)\.(.+)$")


def resolve_gguf_shards(path: str | Path) -> list[Path]:
    """Resolve a single GGUF, a sharded GGUF (00001-of-0000N), or a directory of GGUF shards."""
    p = Path(path)
    if p.is_dir():
        ggufs = sorted(p.glob("*.gguf"))
        if not ggufs:
            raise FileNotFoundError(f"No .gguf files found in directory: {p}")
        return ggufs
    if not p.is_file():
        raise FileNotFoundError(f"Model path not found: {p}")
    m = _SHARD_RE.match(p.name)
    if m:
        prefix, _idx, total = m.group(1), int(m.group(2)), int(m.group(3))
        shards = [p.parent / f"{prefix}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]
        existing = [s for s in shards if s.is_file()]
        if existing:
            return existing
    return [p]


def _close_reader(reader: Any) -> None:
    try:
        import wsp

        if hasattr(wsp, "_close_gguf_reader"):
            wsp._close_gguf_reader(reader)
            return
    except Exception:
        pass
    data = getattr(reader, "data", None)
    mm = getattr(data, "_mmap", None)
    if mm is not None:
        try:
            mm.close()
        except Exception:
            pass


def _detect_modules(families: dict[str, dict[str, Any]]) -> dict[str, bool]:
    keys = set(families.keys())
    return {
        "moe_experts": any("exps" in k or ".experts." in k for k in keys),
        "shared_expert": any("shexp" in k or "shared_expert" in k for k in keys),
        "ple_ngram_memory": any("per_layer_token_embd" in k or "ple_" in k for k in keys),
        "hyper_connections": any(k.startswith("hc_") or "output_hc_" in k for k in keys),
        "qsa_indexer": any("indexer." in k for k in keys),
        "gated_deltanet": any("ssm_" in k or "linear_attn" in k or "attn_qkv_gate" in k for k in keys),
        "mtp_head": any("nextn." in k or "mtp." in k for k in keys),
    }


def _inspect_gguf(shards: list[Path]) -> dict[str, Any]:
    import gguf

    fams: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"count": 0, "params": 0, "bytes": 0, "layers": set(), "dtypes": set(), "sample_shape": None}
    )
    meta: dict[str, Any] = {}
    tot_params, tot_bytes, tot_tensors = 0, 0, 0

    for sp in shards:
        r = gguf.GGUFReader(str(sp))
        try:
            for k, f in r.fields.items():
                if any(
                    tok in k
                    for tok in (
                        "general.architecture",
                        "general.name",
                        "block_count",
                        "context_length",
                        "embedding_length",
                        "head_count",
                        "expert_count",
                        "expert_used_count",
                    )
                ):
                    try:
                        val = f.parts[f.data[0]]
                        if hasattr(val, "tobytes"):
                            val = bytes(val).decode("utf-8", errors="replace")
                        elif hasattr(val, "item"):
                            val = val.item()
                        meta[k] = val
                    except Exception:
                        pass
            for t in r.tensors:
                tot_tensors += 1
                m = _BLK_RE.match(t.name)
                if m:
                    layer, fam = int(m.group(1)), m.group(2)
                else:
                    layer, fam = -1, t.name
                d = fams[fam]
                d["count"] += 1
                n_el = 1
                for s in t.shape:
                    n_el *= int(s)
                d["params"] += n_el
                d["bytes"] += int(t.n_bytes)
                tot_params += n_el
                tot_bytes += int(t.n_bytes)
                if layer >= 0:
                    d["layers"].add(layer)
                d["dtypes"].add(t.tensor_type.name)
                if d["sample_shape"] is None:
                    d["sample_shape"] = [int(s) for s in t.shape]
        finally:
            _close_reader(r)
            del r
            gc.collect()

    norm_fams = {
        k: {
            "count": v["count"],
            "params": v["params"],
            "bytes": v["bytes"],
            "layers": sorted(v["layers"]),
            "dtypes": sorted(v["dtypes"]),
            "sample_shape": v["sample_shape"],
        }
        for k, v in fams.items()
    }
    return {
        "format": "gguf",
        "shards": [str(s) for s in shards],
        "n_shards": len(shards),
        "n_tensors": tot_tensors,
        "total_params": tot_params,
        "total_bytes": tot_bytes,
        "metadata": meta,
        "detected_modules": _detect_modules(norm_fams),
        "families": norm_fams,
    }


def _inspect_safetensors(model_dir: Path) -> dict[str, Any]:
    from safetensors import safe_open

    sf_files = sorted(model_dir.glob("*.safetensors")) if model_dir.is_dir() else [model_dir]
    if not sf_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
    meta: dict[str, Any] = {}
    cfg_p = (model_dir / "config.json") if model_dir.is_dir() else (model_dir.parent / "config.json")
    if cfg_p.is_file():
        try:
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            tc = cfg.get("text_config", cfg)
            for k in ("model_type", "architectures", "hidden_size", "num_hidden_layers", "num_experts", "max_position_embeddings"):
                if k in tc or k in cfg:
                    meta[k] = tc.get(k, cfg.get(k))
        except Exception:
            pass

    dtype_bytes = {"F64": 8, "F32": 4, "I32": 4, "F16": 2, "BF16": 2, "I16": 2, "I8": 1, "U8": 1, "F8_E4M3": 1, "F8_E5M2": 1}
    fams: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"count": 0, "params": 0, "bytes": 0, "layers": set(), "dtypes": set(), "sample_shape": None}
    )
    tot_params, tot_bytes, tot_tensors = 0, 0, 0
    for sf in sf_files:
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for name in f.keys():
                tot_tensors += 1
                sl = f.get_slice(name)
                shape = [int(s) for s in sl.get_shape()]
                dtype = str(sl.get_dtype())
                m = _HF_BLK_RE.match(name)
                if m:
                    layer, fam = int(m.group(1)), m.group(2)
                else:
                    layer, fam = -1, name
                n_el = 1
                for s in shape:
                    n_el *= s
                nb = n_el * dtype_bytes.get(dtype, 2)
                d = fams[fam]
                d["count"] += 1
                d["params"] += n_el
                d["bytes"] += nb
                tot_params += n_el
                tot_bytes += nb
                if layer >= 0:
                    d["layers"].add(layer)
                d["dtypes"].add(dtype)
                if d["sample_shape"] is None:
                    d["sample_shape"] = shape

    norm_fams = {
        k: {
            "count": v["count"],
            "params": v["params"],
            "bytes": v["bytes"],
            "layers": sorted(v["layers"]),
            "dtypes": sorted(v["dtypes"]),
            "sample_shape": v["sample_shape"],
        }
        for k, v in fams.items()
    }
    return {
        "format": "safetensors",
        "shards": [str(s) for s in sf_files],
        "n_shards": len(sf_files),
        "n_tensors": tot_tensors,
        "total_params": tot_params,
        "total_bytes": tot_bytes,
        "metadata": meta,
        "detected_modules": _detect_modules(norm_fams),
        "families": norm_fams,
    }


def inspect_model_anatomy(path: str | Path) -> dict[str, Any]:
    """Inspect tensor-family anatomy of a single/sharded GGUF or SafeTensors model."""
    p = Path(path)
    if p.is_file() and p.suffix.lower() == ".gguf":
        return _inspect_gguf(resolve_gguf_shards(p))
    if p.is_file() and p.suffix.lower() == ".safetensors":
        return _inspect_safetensors(p)
    if p.is_dir():
        if list(p.glob("*.gguf")):
            return _inspect_gguf(resolve_gguf_shards(p))
        if list(p.glob("*.safetensors")):
            return _inspect_safetensors(p)
    raise FileNotFoundError(f"Unsupported or missing model path: {p}")


def diff_architectures(path_a: str | Path, path_b: str | Path) -> dict[str, Any]:
    """Compute cross-architecture structural diff between models A and B (multi-shard aware)."""
    a = inspect_model_anatomy(path_a)
    b = inspect_model_anatomy(path_b)
    fa, fb = a["families"], b["families"]
    shared = sorted(set(fa) & set(fb))
    only_a = sorted(set(fa) - set(fb), key=lambda k: -fa[k]["params"])
    only_b = sorted(set(fb) - set(fa), key=lambda k: -fb[k]["params"])

    only_a_params = sum(fa[k]["params"] for k in only_a)
    only_b_params = sum(fb[k]["params"] for k in only_b)
    only_b_bytes = sum(fb[k]["bytes"] for k in only_b)

    modules_added = sorted(k for k, v in b["detected_modules"].items() if v and not a["detected_modules"].get(k, False))
    modules_removed = sorted(k for k, v in a["detected_modules"].items() if v and not b["detected_modules"].get(k, False))

    return {
        "operation": "arch_diff",
        "model_a": {k: v for k, v in a.items() if k != "families"},
        "model_b": {k: v for k, v in b.items() if k != "families"},
        "summary": {
            "shared_family_count": len(shared),
            "only_in_a_count": len(only_a),
            "only_in_b_count": len(only_b),
            "only_in_a_params": only_a_params,
            "only_in_b_params": only_b_params,
            "only_in_b_param_share": round(only_b_params / max(b["total_params"], 1), 4),
            "only_in_b_bytes": only_b_bytes,
            "modules_added_in_b": modules_added,
            "modules_removed_in_b": modules_removed,
        },
        "shared_families": shared,
        "only_in_a": [{"family": k, **fa[k]} for k in only_a],
        "only_in_b": [{"family": k, **fb[k]} for k in only_b],
    }


def render_markdown(rep: dict[str, Any]) -> str:
    """Render concise Markdown summary of an arch_diff report."""
    ma, mb, sm = rep["model_a"], rep["model_b"], rep["summary"]
    lines = [
        "# WSP-Lang Architecture Diff Report",
        "",
        f"- **Model A:** `{ma['shards'][0]}` (`{ma['format']}`, {ma['n_shards']} shard(s), {ma['n_tensors']} tensors, `{ma['total_params']/1e9:.2f}B` params)",
        f"- **Model B:** `{mb['shards'][0]}` (`{mb['format']}`, {mb['n_shards']} shard(s), {mb['n_tensors']} tensors, `{mb['total_params']/1e9:.2f}B` params)",
        f"- **Families:** {sm['shared_family_count']} shared | {sm['only_in_a_count']} only in A | {sm['only_in_b_count']} only in B (`{sm['only_in_b_params']/1e9:.2f}B` params, `{sm['only_in_b_param_share']*100:.1f}%` of B)",
        f"- **Modules added in B:** {', '.join(sm['modules_added_in_b']) or 'none'}",
        f"- **Modules removed in B:** {', '.join(sm['modules_removed_in_b']) or 'none'}",
        "",
        "## Top Tensor Families Only in B",
        "| Family | Params (M) | Size (MB) | Layers | Dtypes |",
        "|---|---:|---:|---|---|",
    ]
    for row in rep["only_in_b"][:25]:
        ls = row["layers"]
        lstr = f"{ls[0]}..{ls[-1]} ({len(ls)}L)" if len(ls) > 4 else str(ls)
        lines.append(
            f"| `{row['family']}` | {row['params']/1e6:.2f} | {row['bytes']/1e6:.1f} | {lstr} | {', '.join(row['dtypes'])} |"
        )
    return "\n".join(lines) + "\n"

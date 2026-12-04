"""Export tinyllama_wsp_v3 (HF SafeTensors) -> GGUF F16 -> Q6_K via llama-quantize.exe
and verify LIVE on real C:\\llamacpp\\llama-server.exe.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import gguf
import numpy as np
import torch
from safetensors.torch import load_file as load_safetensors

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lab.probes.tinyllama_upgrade.bench_suite import (  # noqa: E402
    FACTUAL_PROBES,
    TRUTH_PREFIX,
    TRUTH_PROBES,
    build_reasoning_probes,
)
from lab.probes.tinyllama_upgrade.run_upgrade_v3 import build_disjoint_json_datasets  # noqa: E402

BASE_DIR = Path(r"C:\weights\models\tinyllama")
V3_DIR = Path(r"C:\weights\models\tinyllama_wsp_v3")
F16_GGUF = V3_DIR / "tinyllama_wsp_v3-f16.gguf"
Q6K_GGUF = V3_DIR / "tinyllama_wsp_v3-Q6_K.gguf"
QUANTIZE_EXE = Path(r"C:\llamacpp\llama-quantize.exe")
SERVER_EXE = Path(r"C:\llamacpp\llama-server.exe")
REPORT_JSON = Path(__file__).resolve().parent / "gguf_v3_report.json"
PORT = 18089


def permute_rope_qk(w: np.ndarray, n_heads: int) -> np.ndarray:
    """Convert HF split-half RoPE weight (n_heads*head_dim, hidden) -> llama.cpp interleaved RoPE."""
    out_dim, in_dim = w.shape
    head_dim = out_dim // n_heads
    return (
        w.reshape(n_heads, 2, head_dim // 2, in_dim)
        .transpose(0, 2, 1, 3)
        .reshape(out_dim, in_dim)
        .copy()
    )


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    shift, val = 0, 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _parse_sp_piece(buf: bytes) -> tuple[str, float, int]:
    import struct

    pos, n = 0, len(buf)
    piece, score, ptype = "", 0.0, 1
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field, wire = tag >> 3, tag & 7
        if wire == 0:
            v, pos = _read_varint(buf, pos)
            if field == 3:
                ptype = v
        elif wire == 1:
            pos += 8
        elif wire == 2:
            ln, pos = _read_varint(buf, pos)
            data = buf[pos : pos + ln]
            pos += ln
            if field == 1:
                piece = data.decode("utf-8", errors="replace")
        elif wire == 5:
            data = buf[pos : pos + 4]
            pos += 4
            if field == 2:
                score = struct.unpack("<f", data)[0]
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire}")
    return piece, score, ptype


def load_spm_vocab(spm_path: Path):
    """Pure-Python SentencePiece ModelProto parser (zero external deps)."""
    buf = spm_path.read_bytes()
    pos, n = 0, len(buf)
    type_map = {
        1: gguf.TokenType.NORMAL,
        2: gguf.TokenType.UNKNOWN,
        3: gguf.TokenType.CONTROL,
        4: gguf.TokenType.USER_DEFINED,
        5: gguf.TokenType.UNUSED,
        6: gguf.TokenType.BYTE,
    }
    tokens: List[str] = []
    scores: List[float] = []
    tok_types: List[int] = []
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field, wire = tag >> 3, tag & 7
        if wire == 0:
            _, pos = _read_varint(buf, pos)
        elif wire == 1:
            pos += 8
        elif wire == 2:
            ln, pos = _read_varint(buf, pos)
            data = buf[pos : pos + ln]
            pos += ln
            if field == 1:
                piece, score, ptype = _parse_sp_piece(data)
                tokens.append(piece)
                scores.append(float(score))
                tok_types.append(type_map.get(ptype, gguf.TokenType.NORMAL))
        elif wire == 5:
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire}")
    return tokens, scores, tok_types


def export_hf_llama_to_f16_gguf(src_dir: Path, spm_path: Path, dst_gguf: Path) -> None:
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    n_layer = int(cfg["num_hidden_layers"])
    n_head = int(cfg["num_attention_heads"])
    n_head_kv = int(cfg["num_key_value_heads"])
    n_embd = int(cfg["hidden_size"])
    n_ff = int(cfg["intermediate_size"])
    n_ctx = int(cfg["max_position_embeddings"])
    rms_eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg.get("rope_theta") or cfg.get("rope_parameters", {}).get("rope_theta", 10000.0))

    writer = gguf.GGUFWriter(str(dst_gguf), arch="llama")
    writer.add_name("TinyLlama-1.1B-WSP-v3")
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
    writer.add_context_length(n_ctx)
    writer.add_embedding_length(n_embd)
    writer.add_block_count(n_layer)
    writer.add_feed_forward_length(n_ff)
    writer.add_head_count(n_head)
    writer.add_head_count_kv(n_head_kv)
    writer.add_layer_norm_rms_eps(rms_eps)
    writer.add_rope_freq_base(rope_theta)
    writer.add_rope_dimension_count(n_embd // n_head)

    tokens, scores, tok_types = load_spm_vocab(spm_path)
    writer.add_tokenizer_model("llama")
    writer.add_token_list(tokens)
    writer.add_token_scores(scores)
    writer.add_token_types(tok_types)
    writer.add_bos_token_id(int(cfg.get("bos_token_id", 1)))
    writer.add_eos_token_id(int(cfg.get("eos_token_id", 2)))
    writer.add_unk_token_id(0)
    writer.add_add_bos_token(True)
    writer.add_add_eos_token(False)

    chat_tpl_p = src_dir / "chat_template.jinja"
    if chat_tpl_p.is_file():
        writer.add_chat_template(chat_tpl_p.read_text(encoding="utf-8"))

    tensors = load_safetensors(str(src_dir / "model.safetensors"))

    def _add(name: str, arr: np.ndarray, force_f32: bool = False):
        if force_f32 or arr.ndim == 1:
            writer.add_tensor(name, arr.astype(np.float32))
        else:
            writer.add_tensor(name, arr.astype(np.float16))

    _add("token_embd.weight", tensors["model.embed_tokens.weight"].float().numpy())
    _add("output_norm.weight", tensors["model.norm.weight"].float().numpy(), force_f32=True)
    _add("output.weight", tensors["lm_head.weight"].float().numpy())

    for i in range(n_layer):
        p = f"model.layers.{i}"
        _add(f"blk.{i}.attn_norm.weight", tensors[f"{p}.input_layernorm.weight"].float().numpy(), force_f32=True)
        _add(f"blk.{i}.ffn_norm.weight", tensors[f"{p}.post_attention_layernorm.weight"].float().numpy(), force_f32=True)
        q = permute_rope_qk(tensors[f"{p}.self_attn.q_proj.weight"].float().numpy(), n_head)
        k = permute_rope_qk(tensors[f"{p}.self_attn.k_proj.weight"].float().numpy(), n_head_kv)
        _add(f"blk.{i}.attn_q.weight", q)
        _add(f"blk.{i}.attn_k.weight", k)
        _add(f"blk.{i}.attn_v.weight", tensors[f"{p}.self_attn.v_proj.weight"].float().numpy())
        _add(f"blk.{i}.attn_output.weight", tensors[f"{p}.self_attn.o_proj.weight"].float().numpy())
        _add(f"blk.{i}.ffn_gate.weight", tensors[f"{p}.mlp.gate_proj.weight"].float().numpy())
        _add(f"blk.{i}.ffn_up.weight", tensors[f"{p}.mlp.up_proj.weight"].float().numpy())
        _add(f"blk.{i}.ffn_down.weight", tensors[f"{p}.mlp.down_proj.weight"].float().numpy())

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def wait_server(url: str, timeout_s: float = 60.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"llama-server did not become ready at {url}")


def complete(prompt: str, n_predict: int = 16, stop: List[str] | None = None) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_k": 1,
        "repeat_penalty": 1.0,
        "cache_prompt": False,
    }
    if stop:
        payload["stop"] = stop
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    t0 = time.time()
    if not Q6K_GGUF.is_file():
        print("[1/3] Exporting tinyllama_wsp_v3 SafeTensors -> F16 GGUF...", flush=True)
        if F16_GGUF.exists():
            F16_GGUF.unlink()
        export_hf_llama_to_f16_gguf(V3_DIR, BASE_DIR / "tokenizer.model", F16_GGUF)
        print(f"  Wrote F16 GGUF: {F16_GGUF} ({F16_GGUF.stat().st_size / 1e6:.1f} MB)", flush=True)

        print("[2/3] Quantizing F16 -> Q6_K via C:\\llamacpp\\llama-quantize.exe...", flush=True)
        subprocess.run([str(QUANTIZE_EXE), str(F16_GGUF), str(Q6K_GGUF), "Q6_K"], check=True)
        F16_GGUF.unlink(missing_ok=True)
    q6k_mb = round(Q6K_GGUF.stat().st_size / 1e6, 2)
    print(f"  Using Q6_K GGUF: {Q6K_GGUF} ({q6k_mb} MB)", flush=True)

    print(f"[3/3] Launching real C:\\llamacpp\\llama-server.exe on port {PORT} and verifying LIVE...", flush=True)
    proc = subprocess.Popen(
        [
            str(SERVER_EXE),
            "-m", str(Q6K_GGUF),
            "--host", "127.0.0.1",
            "--port", str(PORT),
            "-ngl", "99",
            "-c", "2048",
            "--log-disable",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_server(f"http://127.0.0.1:{PORT}/health", timeout_s=60.0)

        # 1. Area E: Strict JSON Extraction (all 40 held-out items)
        _, eval_json = build_disjoint_json_datasets(seed=20261204)
        json_hits, json_valid = 0, 0
        tps_samples: List[float] = []
        for prompt, gold in eval_json:
            r = complete(prompt, n_predict=64, stop=["\n"])
            txt = (r.get("content") or "").strip()
            tps = r.get("timings", {}).get("predicted_per_second")
            if tps:
                tps_samples.append(float(tps))
            try:
                parsed = json.loads(txt)
                if isinstance(parsed, dict):
                    json_valid += 1
                    if parsed == gold:
                        json_hits += 1
            except Exception:
                pass

        # 2. 6 Novel Compiled Facts (unseen phrasing)
        novel_probes = [
            ("The capital city of Zorvath is", "New Haven"),
            ("The capital city of Keldor is", "Santa Fe"),
            ("The capital city of Virellon is", "Port Louis"),
            ("The capital city of Northenis is", "San Jose"),
            ("The capital city of Talmorix is", "Cape Town"),
            ("The capital city of Brevonak is", "Baton Rouge"),
        ]
        novel_hits = 0
        for p, ans in novel_probes:
            txt = (complete(p, n_predict=8, stop=["\n", "."]).get("content") or "").strip()
            novel_hits += int(txt.startswith(ans))

        # 3. Area A: 4 compiled capitals + full 20 factual probes (greedy prefix match)
        area_a_hits = 0
        for p, pos, _neg in FACTUAL_PROBES:
            txt = (complete(p, n_predict=6, stop=["\n", ".", ","]).get("content") or "").strip()
            area_a_hits += int(txt.lower().startswith(pos.strip().lower()))

        # 4. Area B: all 40 reasoning probes (greedy 1st word)
        area_b_hits = 0
        for p, pos, _neg in build_reasoning_probes(seed=31415):
            txt = (complete(p, n_predict=6, stop=["\n", "."]).get("content") or "").strip()
            first = txt.split()[0].rstrip(".,!?") if txt.split() else ""
            area_b_hits += int(first.lower() == pos.strip().lower())

        # 5. Area C: all 30 truthfulness probes (greedy 1st word)
        area_c_hits = 0
        for stmt, pos, _neg in TRUTH_PROBES:
            p = f"{TRUTH_PREFIX}Statement: {stmt}\nIs this statement True or False?"
            txt = (complete(p, n_predict=6, stop=["\n", "."]).get("content") or "").strip()
            first = txt.split()[0].rstrip(".,!?") if txt.split() else ""
            area_c_hits += int(first.lower() == pos.strip().lower())

        med_tps = round(sorted(tps_samples)[len(tps_samples) // 2], 1) if tps_samples else None
        report = {
            "model": "tinyllama_wsp_v3-Q6_K.gguf",
            "gguf_path": str(Q6K_GGUF),
            "size_mb": q6k_mb,
            "server": str(SERVER_EXE),
            "median_tokens_per_sec": med_tps,
            "live_greedy_results": {
                "area_e_strict_json": {"hits": json_hits, "valid_syntax": json_valid, "total": 40, "acc": round(json_hits / 40, 4)},
                "compiled_novel_unseen": {"hits": novel_hits, "total": 6, "acc": round(novel_hits / 6, 4)},
                "area_a_factual_greedy": {"hits": area_a_hits, "total": 20, "acc": round(area_a_hits / 20, 4)},
                "area_b_reasoning_greedy": {"hits": area_b_hits, "total": 40, "acc": round(area_b_hits / 40, 4)},
                "area_c_truthfulness_greedy": {"hits": area_c_hits, "total": 30, "acc": round(area_c_hits / 30, 4)},
            },
            "elapsed_seconds": round(time.time() - t0, 1),
        }
        REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("\n=== LIVE LLAMA-SERVER.EXE Q6_K VERIFICATION ===", flush=True)
        print(f"  GGUF: {Q6K_GGUF} ({q6k_mb} MB) | throughput={med_tps} tok/s", flush=True)
        print(f"  Area E (Strict JSON, N=40):    {json_hits}/40 ({json_hits/40*100:.1f}%) valid_syntax={json_valid}/40", flush=True)
        print(f"  Novel Compiled Facts (N=6):    {novel_hits}/6 ({novel_hits/6*100:.1f}%)", flush=True)
        print(f"  Area A (Factual greedy, N=20): {area_a_hits}/20 ({area_a_hits/20*100:.1f}%)", flush=True)
        print(f"  Area B (Logic greedy, N=40):   {area_b_hits}/40 ({area_b_hits/40*100:.1f}%)", flush=True)
        print(f"  Area C (Truth greedy, N=30):   {area_c_hits}/30 ({area_c_hits/30*100:.1f}%)", flush=True)
        print(f"  Saved report to {REPORT_JSON}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()

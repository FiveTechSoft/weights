# Quick Start Linux — WSP on MiMo

## Requirements met ✅

1. **Downloads complete**:
   - GGUF Q6_K: 7.3GB in `hf_cache/mimo-gguf/`
   - HF checkpoint: 18GB in `hf_cache/mimo-distill-hf/`

2. **Paths fixed**:
   - `engine/challenge.py`: paths relative to `__file__`
   - `engine/wsp_mcp_server.py`: relative paths + no Windows creationflags
   - `opencode.json`: updated relative paths

3. **Dependencies installed**:
   - `.venv/bin/pip`: mcp<2, numpy, safetensors, weightspace
   - gguf: install from source or use `python3 -m pip install git+https://github.com/ggml-org/gguf-py`

4. **MCP server**: importable OK (requires restarting opencode to activate)

## Next steps

### 1. Serve MiMo

**Option A: Ollama (recommended if already installed)**
```bash
# Create model from GGUF
ollama create mimo-wsp -f Modelfile
ollama run mimo-wsp
```

**Option B: llama.cpp (if you compile it or have a binary)**
```bash
/path/to/llama-server \
  -m hf_cache/mimo-gguf/MiMo-V2.6-Distill-Qwen-9B-Q6_K.gguf \
  -ngl 999 -c 16384 --jinja \
  --port 8090
```

### 2. Rig smoke test

```bash
# Validate that the rig works
python3 rig/math500.py --selftest

# Quick test (3 prompts, without sealing)
python3 rig/math500.py \
  --endpoint http://127.0.0.1:8090/v1/chat/completions \
  --model mimo \
  --n 3 \
  --seed 42 \
  --temperature 0.3 \
  --max-tokens 8192 \
  --tag smoke
```

### 3. Sealed R0 Baseline (MATH-500)

```bash
# Original model baseline (50 prompts, sealed)
python3 rig/math500.py \
  --endpoint http://127.0.0.1:8090/v1/chat/completions \
  --model mimo \
  --n 50 \
  --seed 42 \
  --sell \
  --tag r0-orig-linux \
  --out rig_runs/r0-math-orig-linux.json
```

### 4. Challenge Engine

```bash
# Current status
python3 engine/challenge.py estado

# Next challenge
python3 engine/challenge.py reto

# Submit answer (when you have a challenge)
python3 engine/challenge.py submit 10 respuestas.json
```

### 5. ExperimentRecord

```python
from engine.record import ExperimentRecord, create_record_from_edit
from pathlib import Path

# From existing files
record = create_record_from_edit(
    edit_file=Path("ediciones/e1.json"),
    manifest_file=Path("servidos/mimo-e1.gguf.manifest.json"),
    hypothesis="Subtract-direction in ffn_down 17/19",
    evidence="Shared drift across layers",
    baseline_result=0.60,
    candidate_result=0.55,
    placebo_result=0.60,
    control_tensor="blk.8.ffn_down.weight"
)

# Validate
is_valid, errors = record.validate()
print(f"Valid: {is_valid}, Errors: {errors}")

# Save
record.save(Path("journal/e1-record.json"))
```

## Repository structure (Linux)

```
weights/
├── engine/
│   ├── challenge.py      # Challenge engine (paths fixed)
│   ├── wsp_mcp_server.py # MCP server (paths fixed)
│   ├── record.py         # ExperimentRecord v1 (NEW)
│   └── ws_runner.py      # weightspace adapter
├── rig/
│   ├── math500.py        # MATH-500 runner
│   └── sellados/         # Sealed runs
├── hf_cache/
│   ├── mimo-gguf/        # GGUF Q6_K (7.3GB)
│   └── mimo-distill-hf/  # HF checkpoint (18GB)
├── retos/
│   ├── wsp40.json        # WSP-40 catalogue
│   └── expedientes/      # 12 case files (01-09 + 41-43)
├── ediciones/            # Edit programs (e1-e6)
├── journal/              # Event journal
└── opencode.json         # MCP config (updated)
```

## Known issues

1. **gguf is not on PyPI**: Install from source or use GitHub wheels
2. **GPUs busy**: Check memory with `nvidia-smi` before serving
3. **MCP requires a restart**: After editing `opencode.json`, restart opencode

## Current metrics

- **Challenges passed**: 12/43 (01-09 reading + 41-43 toy writing)
- **E1-E5**: Closed without keep (all discarded)
- **GSM8K baseline**: 8/8 (100%)
- **Agentic loops baseline**: 6/10 (60%)
- **MATH-500**: Sealed baseline pending

## References

- Paper: https://rikiyat.github.io/blog/weight-space-programming/
- Repo: https://github.com/FiveTechSoft/weights
- Roadmap: `roadmap.md`
- Protocol: `PROTOCOL.md`
- Results: `results.md`


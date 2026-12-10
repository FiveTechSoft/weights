# Quick Start Linux — WSP sobre MiMo

## Requisitos cumplidos ✅

1. **Descargas completas**:
   - GGUF Q6_K: 7.3GB en `hf_cache/mimo-gguf/`
   - HF checkpoint: 18GB en `hf_cache/mimo-distill-hf/`

2. **Rutas corregidas**:
   - `engine/challenge.py`: rutas relativas a `__file__`
   - `engine/wsp_mcp_server.py`: rutas relativas + sin creationflags Windows
   - `opencode.json`: rutas relativas actualizadas

3. **Dependencias instaladas**:
   - `.venv/bin/pip`: mcp<2, numpy, safetensors, weightspace
   - gguf: instalar desde source o usar `python3 -m pip install git+https://github.com/ggml-org/gguf-py`

4. **MCP server**: importable OK (requiere reinicio de opencode para activarse)

## Próximos pasos

### 1. Servir MiMo

**Opción A: Ollama (recomendado si ya está instalado)**
```bash
# Crear modelo desde GGUF
ollama create mimo-wsp -f Modelfile
ollama run mimo-wsp
```

**Opción B: llama.cpp (si compilas o tienes binario)**
```bash
/path/to/llama-server \
  -m hf_cache/mimo-gguf/MiMo-V2.6-Distill-Qwen-9B-Q6_K.gguf \
  -ngl 999 -c 16384 --jinja \
  --port 8090
```

### 2. Smoke test del rig

```bash
# Validar que el rig funciona
python3 rig/math500.py --selftest

# Test rápido (3 prompts, sin sellar)
python3 rig/math500.py \
  --endpoint http://127.0.0.1:8090/v1/chat/completions \
  --model mimo \
  --n 3 \
  --seed 42 \
  --temperature 0.3 \
  --max-tokens 8192 \
  --tag smoke
```

### 3. R0 Baseline sellado (MATH-500)

```bash
# Baseline del modelo original (50 prompts, sellado)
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
# Estado actual
python3 engine/challenge.py estado

# Siguiente reto
python3 engine/challenge.py reto

# Submit respuesta (cuando tengas un reto)
python3 engine/challenge.py submit 10 respuestas.json
```

### 5. ExperimentRecord

```python
from engine.record import ExperimentRecord, create_record_from_edit
from pathlib import Path

# Desde archivos existentes
record = create_record_from_edit(
    edit_file=Path("ediciones/e1.json"),
    manifest_file=Path("servidos/mimo-e1.gguf.manifest.json"),
    hypothesis="Subtract-direction en ffn_down 17/19",
    evidence="Drift compartido entre capas",
    baseline_result=0.60,
    candidate_result=0.55,
    placebo_result=0.60,
    control_tensor="blk.8.ffn_down.weight"
)

# Validar
is_valid, errors = record.validate()
print(f"Valid: {is_valid}, Errors: {errors}")

# Guardar
record.save(Path("journal/e1-record.json"))
```

## Estructura del repositorio (Linux)

```
weights/
├── engine/
│   ├── challenge.py      # Challenge engine (rutas corregidas)
│   ├── wsp_mcp_server.py # MCP server (rutas corregidas)
│   ├── record.py         # ExperimentRecord v1 (NUEVO)
│   └── ws_runner.py      # Adaptador weightspace
├── rig/
│   ├── math500.py        # Runner MATH-500
│   └── sellados/         # Runs sellados
├── hf_cache/
│   ├── mimo-gguf/        # GGUF Q6_K (7.3GB)
│   └── mimo-distill-hf/  # HF checkpoint (18GB)
├── retos/
│   ├── wsp40.json        # Catálogo WSP-40
│   └── expedientes/      # 12 expedientes (01-09 + 41-43)
├── ediciones/            # Programas de edición (e1-e6)
├── journal/              # Journal de eventos
└── opencode.json         # Config MCP (actualizado)
```

## Problemas conocidos

1. **gguf no está en PyPI**: Instalar desde source o usar wheels de GitHub
2. **GPU ocupadas**: Verificar memoria con `nvidia-smi` antes de servir
3. **MCP requiere reinicio**: Después de editar `opencode.json`, reiniciar opencode

## Métricas actuales

- **Retos aprobados**: 12/43 (01-09 lectura + 41-43 escritura toy)
- **E1-E5**: Cerrada sin keep (todas descartadas)
- **Baseline GSM8K**: 8/8 (100%)
- **Baseline agentic loops**: 6/10 (60%)
- **MATH-500**: Pendiente baseline sellado

## Referencias

- Paper: https://rikiyat.github.io/blog/weight-space-programming/
- Repo: https://github.com/FiveTechSoft/weights
- Roadmap: `roadmap.md`
- Protocolo: `PROTOCOL.md`
- Resultados: `results.md`

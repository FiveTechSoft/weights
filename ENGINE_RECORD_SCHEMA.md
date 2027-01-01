# ExperimentRecord v1 — Schema and validator for WSP

Validated JSON schema for each experiment according to PROTOCOL.md and roadmap.md §4.1bis.

## Structure

```json
{
  "hypothesis": "string",
  "evidence": "string",
  "target": {
    "tensors": ["blk.X.ffn_down.weight", ...],
    "method": "subtract-direction|scale|blend",
    "params": {...}
  },
  "intervention": {
    "file": "ediciones/eN.json",
    "manifest": "servidos/mimo-eN.gguf.manifest.json",
    "model_hash": "sha256:...",
    "n_params_modified": 788727,
    "target_frac": 0.002
  },
  "benchmark_version": "rig/math500.py@commit",
  "baseline": {
    "result": 0.60,
    "n": 50,
    "seed": 42,
    "sellado": "rig/sellados/r0-orig.json"
  },
  "candidate": {
    "result": 0.55,
    "n": 50,
    "seed": 42,
    "sellado": "rig/sellados/e1-cand.json"
  },
  "placebo": {
    "result": 0.60,
    "n": 50,
    "seed": 42,
    "sellado": "rig/sellados/e4-placebo.json",
    "control_tensor": "blk.8.ffn_down.weight"
  },
  "holdout": {
    "math500": {"result": 0.48, "n": 500},
    "code": {"result": null, "n": null},
    "if": {"result": null, "n": null}
  },
  "conclusion": "SUPPORTED|REJECTED|INCONCLUSIVE",
  "verdict": "keep|discard",
  "notas": "string",
  "timestamp": "2026-11-03T12:00:00",
  "session_id": "wsp-linux-2026-11-03"
}
```

## Validation

The validator checks:
1. Required fields present
2. Correct types
3. Valid conclusions
4. Keep-if-better: if conclusion=SUPPORTED, candidate > baseline
5. Placebo required if there is an edit

## Usage

```python
from engine.record import ExperimentRecord, validate_record

record = ExperimentRecord(...)
is_valid, errors = validate_record(record)
```

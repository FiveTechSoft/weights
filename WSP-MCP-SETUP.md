# Configuración MCP para WSP-Lang

Actualizado 2026-12-20 (lateral MCP: uso real por stdio + mejoras verificadas).
Antes este documento prometía 5 herramientas de las que 2 no existían
(`validate_syntax`, `get_manifest`) y describía un parser MVP ya superado.

## Servidores

- **Activo: `wsplang`** — `engine/wsplang_mcp_server.py`, config en
  `opencode.json` (`./.venv/bin/python3 engine/wsplang_mcp_server.py`, stdio).
  23 herramientas. Tests: `tests/test_wsplang_mcp_server.py`.
- **Desactivado: `wsp-challenge`** — `engine/wsp_mcp_server.py` (run_challenge,
  peek/poke_weight, probes...). No está en `opencode.json`; sus tests son
  `tests/test_mcp_server.py` y su referencia `docs/mcp_server.md` describe
  ese servidor viejo, no el activo.

## Contrato de respuesta

Toda herramienta devuelve un dict con `ok` (bool). Si el subproceso
(`engine/wsplang.py` o `wsp.py`) emite JSON, sus claves se mezclan en el dict;
si emite texto, va en `output` acotado a 8000 caracteres conservando cabeza y
cola, con `output_bytes` y `truncated`. En fallo, `error` es una línea
legible, con `returncode` y `stderr_tail` como detalle.

Las rutas de entrada se comprueban antes de lanzar el subproceso: un fichero
ausente devuelve error claro sin consumir presupuesto del journal (antes:
traceback truncado y un `read` cobrado incluso al fallar). `budget_status`
lee `journal/journal.jsonl` directamente: consultar ya no consume
presupuesto (antes `wsp.py budget` se journalizaba a sí mismo como `read`).

## Herramientas (23)

Inspección de pesos (vía `wsp.py`, consumen presupuesto `read`):
`wsp_info`, `wsp_tensors`, `wsp_stats`, `wsp_rows`, `wsp_delta`, `wsp_diff`,
`wsp_sha`. Sin `gguf`, usan
`hf_cache/mimo-gguf/MiMo-V2.6-Distill-Qwen-9B-Q6_K.gguf`; si no está en la
máquina, error claro pidiendo `gguf=` explícito.

Presupuesto: `budget_status` (gratis, ver arriba).

Programas `.wspl` (vía `engine/wsplang.py`):
- `check_program(program_path, model="")` — valida sin ejecutar; `valid`.
- `validate_syntax(text, model="")` — lo mismo desde texto, sin fichero;
  devuelve `valid` y `errors` (lista).
- `compile_program(program_path, model="", out="")` — plan JSON.
- `dry_run(program_path, model="")`, `run_program(program_path, model="", out="")`.
- `list_programs()` — 90 en `programs/`, 1 en `retos/wsplang/`, y
  `_manifests` con los 26 de `challenges/wsplang/` (antes se buscaban en
  `retos/wsplang/` y salían siempre 0).
- `get_program_source(name)` — por nombre, confinado a los directorios de
  programas (sin path traversal).
- `get_manifest(program_name)` — manifiesto de `challenges/wsplang/`.
- `get_spec(section="", full=False)` — `WSP-LANG.md` tiene ~206 KB: sin
  argumentos devuelve el índice de secciones (~0,8 KB), `section="2"` esa
  sección acotada, `full=True` el documento entero.
- `server_info()` — diagnóstico: raíz, directorios, GGUF por defecto, conteos.

Edición y evaluación: `apply_edit(gguf, program, out="")`,
`serve_model(gguf, port, ..., stop=False)`,
`eval_alias(alias, port=8950, n=10, offset=0)` (consume `fwd` y escribe
`rig_runs/<alias>.json` aunque el endpoint no responda),
`compare_runs(run_a, run_b)` (acepta stem, fichero o ruta `rig_runs/x.json`),
`list_rig_runs()`.

## Uso manual

```bash
python3 engine/wsplang_mcp_server.py   # stdio JSON-RPC; lo lanza opencode
python -m pytest tests/test_wsplang_mcp_server.py -q
```

## Límites conocidos (medidos 2026-12-20, no del MCP)

- `retos/wsplang/example.wspl` es sintaxis 0.1: `check_program` lo rechaza
  con 6 «linea ignorada» y `dry_run` igual. El ejemplo de la casa ya no pasa
  su propio motor 1.0.0.
- `wsp.py stats` revienta con `IndexError` sobre tensores 1D
  (`data/loop_control_vector.gguf`, `direction.0`); el MCP lo devuelve como
  error legible, pero el arreglo es de `wsp.py`.
- `wsp.py vs` revienta con `KeyError: 0` comparando rig runs antiguos
  (`b0-orig-code-code` vs `b0-orig-math`); formato viejo, arreglo en `wsp.py`.
- `wsp.py eval` sale con código 0 aunque el endpoint rechace la conexión:
  `eval_alias` devuelve `ok: true` con el error dentro de `output`.

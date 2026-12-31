# Configuración MCP para WSP-Lang

Actualizado 2026-12-21 (lateral MCP modelos: revisión de modelos reales por stdio; antes, 2026-12-20, dos vueltas de uso real + mejoras verificadas).
Antes este documento prometía 5 herramientas de las que 2 no existían
(`validate_syntax`, `get_manifest`) y describía un parser MVP ya superado.

## Servidores

- **Activo: `wsplang`** — `engine/wsplang_mcp_server.py`, config en
  `opencode.json` (`./.venv/bin/python3 engine/wsplang_mcp_server.py`, stdio).
  27 herramientas. Tests: `tests/test_wsplang_mcp_server.py`.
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

## Herramientas (27)

Inspección de pesos (vía `wsp.py`, consumen presupuesto `read`):
`wsp_info`, `wsp_tensors`, `wsp_stats`, `wsp_rows`, `wsp_delta`, `wsp_diff`,
`wsp_sha`. Sin `gguf`, usan
`hf_cache/mimo-gguf/MiMo-V2.6-Distill-Qwen-9B-Q6_K.gguf`; si no está en la
máquina, error claro pidiendo `gguf=` explícito.

Revisión de modelos (en el servidor, sin presupuesto):
- `model_summary(path)` — safetensors (fichero, directorio HF o índice
  con shards) o GGUF: tensores, parámetros, dtypes, config, normas por
  capa y componente, y patrones medidos (tensores idénticos byte a byte,
  normas uniformes, crecimiento de norma con la profundidad, top maxabs).
- `model_diff(a, b)` — dos safetensors tensor a tensor: cuáles cambian,
  entradas cambiadas, norma relativa del delta y maxabs.

  Nacieron el 2026-12-21 porque los modelos reales de la máquina
  (Qwen2.5-0.5B, su copia perturbada, nanowsp3) son safetensors y las
  herramientas `wsp_*` solo leen GGUF: `wsp_info` sobre safetensors
  devolvía el traceback de `wsp.py`. Ahora `wsp_*` comprueba el magic
  GGUF antes de lanzar el subproceso y devuelve error limpio con la
  pista hacia `model_summary`, sin consumir presupuesto.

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
- `get_spec(section="", full=False, doc="")` — sin argumentos devuelve
  el índice de `WSP-LANG.md` (~206 KB) en ~0,8 KB y un resumen de la
  spec 0.7; `section="2"` busca en `WSP-LANG.md`, `section="9.114"`
  encuentra automáticamente la nota de ronda en
  `docs/wsplang_0.7_spec.md` (antes no la encontraba: solo indexaba
  `WSP-LANG.md`), `doc="0.7"` fuerza la spec 0.7 y su índice de notas
  §9.N, `doc="wsp-lang"` fuerza el documento principal y `full=True`
  devuelve entero el documento elegido. Si la sección no existe, el
  error es acotado (total, últimas secciones y, para una nota
  `9.N` aún no escrita, la última nota que sí existe), sin volcar
  el índice entero; las pistas nombran la última nota existente,
  no una fija.
- `server_info()` — diagnóstico: raíz, directorios, GGUF por defecto, conteos.

Trabajo de ronda (solo lectura, sin presupuesto):
- `round_status()` — última nota §9.N de la spec 0.7, siguiente sección y
  último test de ronda en `tests/`, ronda de la última nota,
  siguiente ronda y si nota y test coinciden (`consistent`), para no
  adivinar el número siguiente ni dejar una ronda a medias.
- `validate_plan(text, kind="round"|"lateral", profile="", base_note="")` — comprueba que un PLAN
  de ronda declara puerta,
  controles, base que reproduce, veredicto honesto, uso del MCP,
  sin commit ni push, exclusión de `nanowsp_key`, humo previo,
  riesgos, suite completa, ruff limpio, nota fechada en spec 0.7,
  entrada en `WSP-LANG.md`, HEAD remoto verificado al empezar y
  al cerrar, tests nuevos, `git diff --check` limpio, brazo
  fresh, presupuesto de bytes 4096, nivel 5, deriva larga,
  invertido, puerta de la 77, herencia, nivel 4, clase x
  lado, ley cambiante, dos veces, deriva vieja, bayas,
  base107, ley que nace invertida, gradiente solo,
  dosis contada, sin op nuevo y sin bytes nuevos,
  clases anteriores intactas y los umbrales
  numéricos de la puerta (supervivencia ≥ 90 %,
  comidas ≥ 60, dolores ≤ 10), el protocolo
  (60 semillas, 1000 latidos por mundo) y los
  umbrales nivel 4 ≥ 100 y nivel 5 ≥ 90,
  sin bytes nuevos por separado, el umbral
  bytes ≤ 4096, el valor200 de la herencia y
  sus guardas comidas200 y dolores200,
  el epsilon del protocolo, el epsilon 0,02 de
  heredero y fresh por separado, el entrenamiento
  mixto, la aptitud del invertido
  sobre el gradiente solo, la inversión en 500, la puerta sin mover,
  declarada antes de medir, las atribuciones completas,
  el checkpoint de la demo, el parametro apagado,
  los bytes identicos, entrenando igual que la base,
  los signos contados y el fresh en bayas,
  la dosis contada en latidos, el HEAD remoto
  al empezar y al cerrar, la puerta vieja entera
  como no-regresion, la demo de 7080 pruebas,
  las variantes solo en evaluacion, el
  candidato entero del humo y el fichero ajeno
  que no se toca, y en modo lateral
  umbral numerico, brazos y retenido/OOD
  (ronda 185: un plan hueco de solo palabras clave
  ya no valida), y constante, checkpoint y
  metrica secundaria (ronda 186: las laterales JEPA
  los declaraban y no se comprobaban)
  de la ley cambiante y los cambios 333 y 666
  de la que cambia dos veces, y los rangos
  350-650 y 400-600 de las derivas larga y vieja,
  la secuencia de entrenamiento mixto
  2/bayas/3/bayas/4/5 y el heredero de bytes,
  nada encolado con la cadena eligiendo, el
  humo previo de 20 semillas sin puerta medida,
  el histórico preservado, sin clase inerte,
  congelado no entra y nada nuevo viaja en los
  bytes,
  cada una por separado (ronda 156: decir «spec» o «ruff» a secas ya no
  basta; ronda 157: ni «controles» o «base» a secas, los tres
  controles y la reproducción cifra a cifra se exigen uno a uno;
  ronda 158: HEAD remoto, tests nuevos y diff --check, que el
  plan declaraba y no se comprobaban; ronda 159: fresh y bytes
  4096, por la misma razón; ronda 160: nivel 5, deriva
  larga, invertido y puerta de la 77, idem; ronda 161:
  herencia, nivel 4, clase x lado, ley cambiante, dos
  veces y deriva vieja, idem; ronda 162: bayas, base107
  y ley que nace invertida, idem; ronda 163: gradiente
  solo, dosis contada, sin op nuevo y clases anteriores
  intactas, idem; ronda 164: los umbrales numéricos
  supervivencia ≥ 90 %, comidas ≥ 60 y dolores ≤ 10,
  que la puerta declara siempre y solo se comprobaba
  que la puerta se declaraba, no con qué números;
  ronda 165: el protocolo 60 semillas y 1000 latidos
  por mundo y el umbral nivel 4 ≥ 100, idem;
  ronda 167: nivel 5 ≥ 90 y sin bytes nuevos por
  separado, idem; ronda 168: bytes ≤ 4096 y
  valor200, que decir «4096» o «herencia» a
  secas no declaraba; ronda 169: guardas
  comidas200 y dolores200, idem; ronda 170:
  epsilon del protocolo y aptitud del invertido
  sobre el gradiente solo, idem; el blanco se
  normaliza antes de buscar, para que una frase partida
  entre dos líneas del plan siga contando); dice qué falta.
  Con `kind="lateral"` exige solo el núcleo común de un plan
  lateral (puerta, controles con revuelto, presupuesto de
  bytes, riesgos, parada declarada, veredicto, MCP, sin
  commit ni push, nada encolado y sin tocar la cadena) y
  no las cláusulas de la puerta de la cadena (ronda 166:
  cinco laterales seguidas salían inválidas con decenas de
  comprobaciones de cadena ausentes sobre planes laterales
  completos).

Edición y evaluación: `apply_edit(gguf, program, out="")`,
`serve_model(gguf, port, ..., stop=False)`,
`eval_alias(alias, port=8950, n=10, offset=0)` (consume `fwd` solo si
evalúa: sin endpoint devuelve `ok: false` y no journaliza),
`compare_runs(run_a, run_b)` (acepta stem, fichero o ruta `rig_runs/x.json`;
los rig runs antiguos en dict sin `results` dan error legible, no KeyError),
`list_rig_runs()`.

## Uso manual

```bash
python3 engine/wsplang_mcp_server.py   # stdio JSON-RPC; lo lanza opencode
python -m pytest tests/test_wsplang_mcp_server.py -q
```

- Perfiles de lateral (cierre 1.0, propuesta 2026-12-26):
  `profile` opt-in combinable por comas (`externo`, `formula`,
  `entrenamiento`, `comparacion`, `edicion`) anade comprobaciones
  obligatorias segun el tipo de lateral; perfil desconocido o con
  `kind="round"` es error limpio. Sin perfil el veredicto lateral
  es el de siempre (17/17) mas `warnings` universales que no
  invalidan. `base_note="9.N"` avisa `base_note_stale` sin
  invalidar si quedo atras de la ultima nota. `wsp_stats`/
  `wsp_rows`/`wsp_delta` exigen nombre exacto: un glob (`*`,
  `blk.*`) devuelve error limpio con pista sin lanzar subproceso
  (`wsp_tensors` lista nombres, `wsp_diff` acepta `*`).

## Límites conocidos (medidos 2026-12-20)

Arreglados en la segunda vuelta del lateral MCP, reproducidos antes por
stdio y fijados con test:

- `retos/wsplang/example.wspl` era sintaxis 0.1 y `check_program` lo
  rechazaba con 6 «linea ignorada». Ahora es un ejemplo mínimo 1.0.0:
  `check_program` y `compile_program` devuelven ok. Ejecutarlo
  (`--run`/`dry_run`) sigue necesitando el GGUF del modelo.
- `wsp.py stats` reventaba con `IndexError` sobre tensores 1D
  (`direction.0`); ahora imprime la forma entera y da las normas.
- `wsp.py vs` reventaba con `KeyError: 0` comparando rig runs antiguos en
  dict (`b0-orig-code-code`); ahora error legible de formato no comparable,
  y el formato actual dict+`results` sí compara.
- `wsp.py eval` salía con código 0 aunque el endpoint rechazara la
  conexión; el probe sale no-cero si algún prompt da error y `eval` no
  journaliza el `fwd` que no evaluó nada.

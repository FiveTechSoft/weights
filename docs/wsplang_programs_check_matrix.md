# WSP-Lang: matriz `--check` de todos los programas

Matriz verificada el 2026-12-10 sobre el commit `d51b3ab`, en un checkout limpio
(sin `hf_cache/`, sin `models/`, sin artefactos locales en `lab/runs/`), con el
Python del sistema (3.12.3; `--check` no necesita torch). Comando por programa:
`python -m engine.wsplang <programa> --check` (exit 0 = PASS, exit 1 = FAIL).

Resumen: **94 programas (90 en `programs/*.wspl` + 4 en `programs/canonical/`)**:
**58 PASS, 36 FAIL**.

Motivo del FAIL (primer error; un programa puede acumular varios):

| Motivo | Programas |
| --- | ---: |
| Op no implementada (`poke`, retirado por diseño) | 1 |
| Op de escritura sin `--model` safetensors explícito | 8 |
| Modelo SafeTensors inexistente (`probe_columns`) | 1 |
| Input de `bench_compare` inexistente | 1 |
| Artefacto inexistente (guardarraíl de factibilidad) | 25 |

Un programa más lleva un error de `--model` safetensors como segundo error (`qwen35_08b_wsplang_094_e2e.wspl`): 9 programas en total chocan con esa regla.

Un FAIL no significa un programa roto. 25 de los 36 son el guardarraíl de
factibilidad funcionando: el programa referencia un artefacto local (modelo en
`hf_cache/`, trazas o informes en `lab/runs/`)
que no está en el repo y `--check` lo rechaza antes de ejecutar nada. Los de
`--model` son programas de escritura que necesitan pasarse el modelo safetensors
por CLI (ver la sección siguiente). El único FAIL por op no implementada es
`blog_exp5_write_mlp.wspl` (`poke`, retirado por diseño: spec §5.3-5.5, ya
documentado en la cabecera del programa). El canónico que
falla, 01, lo hace por artefacto inexistente, como documenta WSP-LANG.md.
La clasificación completa de los 25, artefacto por artefacto, está en la
sección «Los 25 FAILs por artefacto inexistente».

## Programas que fallan por falta de `--model`: cómo ejecutarlos

Sin `--model`, un programa de escritura falla así (verificado 2026-12-08 sobre
`72686aa`):

```
$ python -m engine.wsplang programs/blog_exp7_unlearn_sycophancy.wspl --check
[FAIL] 3 validation error(s) found:
  * op 'audit' de escritura requiere --model safetensors explicito (no GGUF).
```

Con `--model <dir>` apuntando a un directorio SafeTensors, la puerta
`--model` se abre y 5 de los 9 programas que chocan con ella pasan `--check`
en un checkout limpio; el sexto, `nanowsp_architecture`, solo pasa donde la
clave `data/nanowsp_key.npz` existe (ver abajo):

```
$ mkdir -p /tmp/empty-model
$ python -m engine.wsplang programs/blog_exp7_unlearn_sycophancy.wspl --check --model /tmp/empty-model
[PASS] Syntax, budgets, and security boundaries valid.
  Steps: 3 | Budgets: {'max_modified_weights': 65536, ...}
```

| Programa | Con `--model /tmp/empty-model` |
| --- | --- |
| `programs/blog_exp7_unlearn_sycophancy.wspl` | PASS, steps=3 |
| `programs/mimo_fwp_delta_unlearn_v3.wspl` | PASS, steps=4 |
| `programs/mimo_multilayer_reflection_envelope.wspl` | PASS, steps=1 |
| `programs/mimo_spectral_leverage_v4.wspl` | PASS, steps=4 |
| `programs/mimo_surgical_safetensors_v2.wspl` | PASS, steps=3 |
| `programs/transfer_mimo_to_tinyllama.wspl` | Sigue FAIL: artefacto `data/rosetta_mimo_to_tinyllama.npz` inexistente en checkout limpio, y no producible (ver abajo) |
| `programs/nanowsp_architecture.wspl` | PASS, steps=5, solo con la clave presente (pendiente de versionar; en checkout limpio FAIL por `data/nanowsp_key.npz` inexistente) |
| `programs/test_memit_experiment.wspl` | Sigue FAIL: artefacto `models/nanowsp/model_baseline.safetensors` inexistente en checkout limpio, pero producible (ver abajo) |
| `programs/qwen35_08b_wsplang_094_e2e.wspl` | Sigue FAIL: el `model=` del paso prevalece sobre el `--model` de la CLI y apunta a `hf_cache/qwen35-08b-hf`, inexistente |

Dos avisos: un directorio vacío solo demuestra la puerta `--model`, no que el
programa correría (`--check` no ejecuta nada; `--run` necesitaría los tensores
reales). Y `--model` apuntando a una ruta inexistente no sirve: el error cambia
a `backend detectado='unknown'`, no a PASS.

La clave `data/nanowsp_key.npz` es la salida determinista de
`scripts/make_nanowsp_key.py` (numpy, semilla 42; 512 bytes, SHA-256
`a474b2a5…`), pero NO está versionada en el repo: la ronda 13 la generó en
local y nunca llegó a `main` (el conector de GitHub rechaza ficheros binarios
y la subida por la web quedó cerrada sin completarse; verificado 2026-12-08:
`get_file_contents` en `main` no la encuentra y `git ls-files` no la lista).
Hasta que aterrice desde el checkout del autor, `nanowsp_architecture` es el
séptimo programa que pasaría `--check --model <dir>`, pero en un checkout
limpio sigue FAIL por la clave inexistente (4 errores que la nombran: 2 por
`vector=` y 2 por `key=`, comprobado también desde la ronda 21). Sin
`--model` sigue FAIL en la matriz: la puerta `--model` es por diseño, no un
artefacto ausente. El otro resto, `test_memit_experiment`, no se puede
versionar: su `base=` es un `.safetensors` bajo `models/`, y el `.gitignore`
del repo prohíbe versionar binarios de modelo (`*.safetensors`, `models/`).
Pero su baseline SÍ es producible en un checkout limpio, de forma
determinista (ronda 18, verificado en copia aislada): `--check` solo exige
que el fichero exista, no lo parsea, y `programs/create_nanowsp.wspl --run`
escribe `models/nanowsp/model.safetensors` (SHA-256 `0f1a2e57…`, el mismo en
tres ejecuciones; ~40 s con torch CPU), así que basta copiarlo a
`model_baseline.safetensors` para que `--check --model <dir>` dé PASS,
Steps: 3. Nada corre ese productor antes de `--check`, así que la fila de la
matriz sigue en FAIL; lo que cambia es que el bloqueo deja de ser "sin
productor" y pasa a ser "sin ejecutar el productor".

La rosetta de `transfer_mimo_to_tinyllama` es la otra cara: el artefacto
existe como productor pero no como fichero. La matriz es salida de
`rig/cross_model_transfer.py` (Procrustes, T 2048x4096, 2000 anclas, cos
medio 0.8246, informe versionado en
`rig_runs/cross_model_transfer_report.json`), que necesita los dos modelos
reales — TinyLlama en la caché HF del autor y `hf_cache/mimo-distill-hf` —
así que no es producible en un checkout limpio, y además está gitignoreada
(`data/rosetta_*.npz`). Hasta la ronda 20 el validador ni siquiera la
comprobaba: `rosetta` no estaba en las claves de artefacto de
`check_feasibility` (el `vector=` sí), así que `--check --model <dir>` daba
PASS, Steps: 1, con la rosetta ausente, mientras el `--dry-run` fallaba con
el paso en error (rc=1) y con una rosetta mínima pasaba a `simulated`
(rc=0). La ronda 20 añade `rosetta` a esas claves — un bug concreto del
validador, como el conteo de la ronda 3 — y ahora `--check --model <dir>`
FAIL con exactamente 1 error que nombra
`data/rosetta_mimo_to_tinyllama.npz`; con una rosetta presente vuelve a
PASS, Steps: 1. El vector `data/u_loop_L14.npz` sí está versionado, la
transferencia se ejecutó en el checkout del autor el 2026-11-04 (norma
proyectada 0.6927) y su salida `data/u_loop_tinyllama_L10.npz` también está
versionada. El manifiesto guardado
`challenges/wsplang/transfer_mimo_to_tinyllama.manifest.json` sigue en
0.6.0 con 5 pasos (contaba las líneas de `budgets`) y no se puede regenerar
hasta que exista la rosetta: solo `--run` lo reescribe.

La ronda 21 cierra el mismo agujero en las demás claves de artefacto que
`check_feasibility` no comprobaba. `rosetta_align` (`source=`/`target=`,
los anclajes de la spec 0.6) no lo usa ningún programa del repo, pero un
programa de prueba en copia aislada daba PASS con `--model` y los dos
anclajes ausentes, mientras el `--dry-run` fallaba con el paso en error;
ahora FAIL con 2 errores que los nombran, y con dos `.npz` mínimos vuelve
a PASS, Steps: 1. Lo mismo para `key=` (alias de `vector=` en
`delta_unlearn`, `fwp_overlay` y `assert_orthogonal_preservation`) y
para `delta=` de `ternary_survival` (ver la sección de artefacto:
`ternary_cc9b.wspl` pasa de PASS a FAIL y la matriz a 69/25). Las claves
de modelo (`model=`, `base_gguf=`) siguen sin comprobarse por diseño: se
resuelven en ejecución, no en `--check` (ronda 15); y `out=`/`gguf=` son
salidas, no entradas, así que tampoco se comprueban. `control_vector=` y
`lora=` de `bench_run` sí se comprueban desde la ronda 26 (ver la sección
de artefacto): la razón de la ronda 15 no valía para `control_vector=` en
la clase llm-logits — `run_dist_shift` lo pasa a llama-perplexity como
`--control-vector-scaled` y el binario lo abre — y en la clase de servidor
ambos nombran ficheros que el servidor tuvo que cargar al arrancar. El
`lora=` de `compile_control_vector` sigue sin comprobarse, pero es un flag
(`0`/`1`), no una ruta: el filtro de sufijos del bucle genérico lo deja
fuera.

## Los dos FAILs singulares `probe_columns` y `bench_compare`: artefactos ausentes, no ops rotas

Los dos motivos de FAIL con un solo programa cada uno no son ops renombradas,
no implementadas ni mal documentadas: ambas ops están implementadas (en
`IMPLEMENTED_OPS`, con dispatch en `engine/wsplang_ops.py` y tests propios) y
lo que falta son artefactos locales que ningún programa del repo produce en un
checkout limpio.

- `programs/quant_compare.wspl` (motivo `Input de bench_compare inexistente`):
  programa agregador aguas abajo. Sus 5 entradas `arm=` son exactamente los
  `out=` de los 5 programas hermanos `quant_rank_*`, que hay que correr
  primero (necesitan el servidor llama en el puerto 8095 y los GGUF
  cuantizados):

  | Input ausente en `quant_compare` | Lo produce |
  | --- | --- |
  | `lab/runs/quant/rank_base_q2k.json` | `programs/quant_rank_base_q2k.wspl` |
  | `lab/runs/quant/rank_base_iq2xs.json` | `programs/quant_rank_base_iq2xs.wspl` |
  | `lab/runs/quant/rank_compiled_iq2xs.json` | `programs/quant_rank_compiled_iq2xs.wspl` |
  | `lab/runs/quant/rank_unsloth_ud_q2kxl.json` | `programs/quant_rank_unsloth_ud_q2kxl.wspl` |
  | `lab/runs/quant/rank_unsloth_ud_iq2xxs.json` | `programs/quant_rank_unsloth_ud_iq2xxs.wspl` |

  Las bases `lab/runs/rank/qwen9b_base.json` y `lab/runs/rank/qwen9b_compiled.json`
  sí están en el repo. El doble mensaje por fichero ausente (`input arm= does
  not exist` + `artefacto inexistente ... (clausura de evidencia fallida)`) es
  comportamiento del validador, no un bug.

- `programs/qwen35_08b_wsplang_094_e2e.wspl` (motivo `Modelo SafeTensors
  inexistente (probe_columns)`): experimento end-to-end que necesita el modelo
  local `hf_cache/qwen35-08b-hf` y la base GGUF
  `hf_cache/qwen35-08b-gguf/Qwen_Qwen3.5-0.8B-Q6_K.gguf`, ninguno versionado
  y ningún programa los produce o descarga. El `direction=data/exp8_L15_u.npy`
  sí está en el repo, el tensor no es protegido y los `top_k` / `alpha` /
  `mode` pasan la validación. Tampoco lo salva `--model` de la CLI: el
  `model=` del paso prevalece sobre ella.

El mismo patrón aparecía en `programs/bench_band9b_apply.wspl`: sus entradas
`lab/runs/bench/imported/*.json` no las produce ningún programa WSP-Lang del
repo; las escribe `lab/probes/wsplang_bench/backfill.py` (ver la sección
siguiente, clase B). Desde la ronda 11 esas 5 entradas están versionadas en
el repo: son la salida determinista del backfill desde los informes en
`lab/runs/cc_v2/`, y re-correr el backfill en un checkout limpio las regenera
byte a byte (verificado), así que el programa ya pasa `--check`.
Sus bases sí las producen `bench_band9b_a/b.wspl` (PASS) como
`lab/runs/bench/qwen9b_base_a/b.json`.

## Los 25 FAILs por artefacto inexistente: qué falta y de dónde saldría

Cada uno de los 25 programas que fallan con el motivo `Artefacto inexistente`
referencia un artefacto local ausente en un checkout limpio. No es un error de
ruta en el programa ni una op rota: es el guardarraíl de
factibilidad. Clases:

- **A — `out=` de otro programa del repo.** El artefacto es la salida de un
  programa WSP-Lang hermano, que a su vez necesita un modelo local para correr.
- **B — `out=` de un script del repo.** Lo escribe un script en `lab/probes/`,
  no un programa WSP-Lang; el script a su vez necesita trazas, un modelo o un
  servidor.
- **C — externo.** Modelo GGUF, imatrix o spec que solo existe en la máquina
  del autor (o que produce una herramienta externa); ningún programa ni script
  del repo lo genera.

Había una cuarta clase, **D — ruta no portable** (ruta absoluta Windows
`C:\Users\Anto\...` a un modelo local: en Linux fallaba aunque el modelo
existiera), con dos programas. Desde la ronda 12 ya no existe: los dos
programas usan el mecanismo de rutas por defecto del runtime y pasan
`--check` (ver sus cabeceras): `compare_qwen_base_to_mimo.wspl` omite
`base=` y el runtime usa `DEFAULT_QWEN_BASE_GGUF` (`WSP_BASE_GGUF`, o
`hf_cache/qwen35base/Qwen3.5_9B_Base.Q6_K.gguf`); `fix_mimo_tool_loops.wspl`
omite `base=` en su `diff` y el runtime usa `DEFAULT_MIMO_GGUF`
(`WSP_MODELO_GGUF`, o `hf_cache/mimo-gguf/MiMo-V2.6-Distill-Qwen-9B-Q6_K.gguf`).
Si el modelo vive fuera de esas rutas, las variables de entorno apuntan a él;
el modelo se resuelve en ejecución, no en `--check`.

| Programa | Artefacto ausente | Clase | De dónde saldría |
| --- | --- | --- | --- |
| `programs/cc08_vector.wspl` | `lab/runs/cc08/pos.jsonl`, `neg.jsonl` | B | `lab/probes/cc/cc.py rows` desde las trazas (servidor llama + modelo 0.8B) |
| `programs/cc_compile_repro.wspl` | `hf_cache/cc/cc.gguf`; `lab/runs/cc/traces.jsonl` | A + B | `cc_vector.wspl` (`out=`); `lab/probes/cc/cc.py traces` |
| `programs/cc_compile_v2.wspl` | `hf_cache/cc/cc_v2.gguf`; `lab/runs/cc/traces.jsonl` | A + B | `cc_vector_v2.wspl` (`out=`); `lab/probes/cc/cc.py traces` |
| `programs/cc_llama_compile.wspl` | `hf_cache/cc_llama/cc_llama_scaled.gguf` | B | `lab/probes/cc_phi/scale_vector.py` desde `cc_llama.gguf` (`out=` de `cc_llama_vector.wspl`) |
| `programs/cc_phi_compile.wspl` | `hf_cache/cc_phi/cc_phi_x0.5.gguf` | B | `lab/probes/cc_phi/scale_vector.py` desde `cc_phi.gguf` (`out=` de `cc_phi_vector.wspl`), escala 0.5 |
| `programs/dist9b_arms.wspl` | `hf_cache/h4/A0-Q6_K.gguf` | C | GGUF base A0 local, no versionado |
| `programs/dist9b_base.wspl` | `hf_cache/h4/A0-Q6_K.gguf` | C | GGUF base A0 local, no versionado |
| `programs/dist9b_merged.wspl` | `hf_cache/h4/A0-Q6_K.gguf` | C | GGUF base A0 local, no versionado |
| `programs/quant_build.wspl` | `hf_cache/quant/qwen9b-IQ2_XS.imatrix.gguf`, `compiled-IQ2_XS.imatrix.gguf` | C | `llama-imatrix` (llama.cpp, GPU, WikiText-2 train) sobre A0 y el merged de `cc_compile_v2` |
| `programs/quant_dist.wspl` | `hf_cache/h4/A0-Q6_K.gguf` (primer error) | C + A | Base A0; además es agregador de `quant_build` y `dist9b_base` |
| `programs/quant_unsloth.wspl` | `hf_cache/h4/A0-Q6_K.gguf` (primer error) | C | Base A0; además GGUF Unsloth externos |
| `programs/skill2_compile.wspl` | `hf_cache/skill2/skill2_scaled.gguf`; `lab/runs/skill2/calib.jsonl` | B | `lab/probes/cc_phi/scale_vector.py` desde `skill2.gguf` (`out=` de `skill2_vector.wspl`); `lab/probes/skill2/skill2.py calib` |
| `programs/ternary_cc9b.wspl` | `hf_cache/cc_op_v2/vector/fit.pt` | B | `engine/cc_compile.py` (fit) desde el vector .gguf de `cc_op_v2`; necesita el modelo y las trazas. Hasta la ronda 21 el validador ni siquiera lo comprobaba: `delta=` no estaba en las claves de artefacto de `check_feasibility`, así que `--check` daba PASS, Steps: 4, con el fichero ausente incluso en el checkout principal, y el `--dry-run` simulaba los 4 pasos (solo `--run` lo leería) |
| `programs/canonical/01_control_vector_compile.wspl` | `hf_cache/cc/cc_v2.gguf` | A | `cc_vector_v2.wspl` (`out=`); el vector es el ÚNICO bloqueo de `--check` (un fichero vacío en esa ruta ya da PASS, Steps: 1; `model=` y `base_gguf=` no se validan en `--check`, solo hacen falta en `--run`); sin fixture versionable (`*.gguf` y `hf_cache/` gitignoreados, y es el artefacto real del autor). Ver su cabecera |
| `programs/dt_bias_minus.wspl` | `servidos/qwen35-9b__dt_minus05.gguf.manifest.json` | C | Manifiesto `wsp.py` de la edición dt (el modelo editado vive en `servidos/`, fuera del repo); `read_provenance` lo lee al final de `--run`. Desde la ronda 25 el validador lo comprueba: antes daba PASS vacío |
| `programs/dt_bias_plus.wspl` | `servidos/qwen35-9b__dt_plus05.gguf.manifest.json` | C | Como el anterior, manifiesto `wsp.py` de la edición dt |
| `programs/dt_bias_pm.wspl` | `servidos/qwen35-9b__dt_pm05_seed2026.gguf.manifest.json` | C | Como el anterior, manifiesto `wsp.py` de la edición dt |
| `programs/quant_rank_base_iq2xs.wspl` | `hf_cache/quant/qwen9b-IQ2_XS.gguf.manifest.json` | A | `quant_build.wspl` (`--run`): el manifiesto se escribe junto al GGUF (`engine/quantize_op.py`, `<out>.manifest.json`) |
| `programs/quant_rank_base_q2k.wspl` | `hf_cache/quant/qwen9b-Q2_K.gguf.manifest.json` | A | `quant_build.wspl` (primera ejecución; el paso ya no está en el programa, ver su cabecera: el manifiesto es el `<out>.manifest.json` de ese `quantize`) |
| `programs/quant_rank_compiled_iq2xs.wspl` | `hf_cache/quant/compiled-IQ2_XS.gguf.manifest.json` | A | `quant_build.wspl` (`--run`), como el anterior |
| `programs/rank_compiled.wspl` | `hf_cache/cc_op_v2/report.json` | A | `cc_compile_v2.wspl` (`out=hf_cache/cc_op_v2/report.json`); el informe lo escribe `engine/cc_compile.py` al compilar |
| `programs/rank_jack05.wspl` | `hf_cache/close_lora/demo_jack_r16.gguf` | C | Adaptador LoRA local, no versionado; el servidor llama lo carga al arrancar con `--lora ... --lora-init-without-apply` y cada petición pide el adaptador 0. Desde la ronda 26 el validador lo comprueba: antes daba PASS vacío |
| `programs/rank_jack05_vec10.wspl` | `hf_cache/close_lora/demo_jack_r16.gguf`; `hf_cache/cc/cc_v2.gguf` | C + A | Como el anterior (lora=) y como el canónico 01 (control_vector= `cc_vector_v2.wspl` (`out=`)) |
| `programs/rank_vec05.wspl` | `hf_cache/cc/cc_v2.gguf` | A | `cc_vector_v2.wspl` (`out=`); en la clase de servidor el vector solo se registra en la identidad del run, pero el servidor tuvo que cargarlo al arrancar. Desde la ronda 26 el validador lo comprueba: antes daba PASS vacío |
| `programs/rank_vec07.wspl` | `hf_cache/cc/cc_v2.gguf` | A | Como el anterior, escala 0.7 |

El único de los 17 que era producible en un checkout limpio sin servidor ni
modelo externo era `bench_band9b_apply.wspl`: sus 5 entradas las escribe
`backfill.py` (CPU, sin runs nuevos) desde los informes en `lab/runs/cc_v2/`,
y desde la ronda 11 esas 5 salidas están versionadas en el repo (salida
determinista del backfill; re-correrlo en un checkout limpio las regenera
byte a byte), así que el programa ya pasa `--check`. Desde la ronda 18 el
segundo es `test_memit_experiment`: su baseline lo produce
`programs/create_nanowsp.wspl --run` (determinista, SHA-256 `0f1a2e57…`) con
una copia a `model_baseline.safetensors`, pero como ese `.safetensors` no se
puede versionar (`*.safetensors`, `models/`), su fila sigue en FAIL hasta que
alguien corre el productor (ver la sección de `--model`). Desde la ronda 12 los
dos programas de la antigua clase D también pasan `--check` (ver arriba),
y la clave `data/nanowsp_key.npz` sigue pendiente de versionar desde la
ronda 13 (ver la sección de `--model`): `nanowsp_architecture` pasaría
`--check --model <dir>` cuando la clave esté en el repo, pero en checkout
limpio sigue FAIL por la clave inexistente. Sin `--model` ese programa sigue
FAIL en la matriz por la puerta, que es por diseño. Desde la ronda 14 la spec de
ejemplo `lab/probes/nullspace_k2w/spec_example.json` también está versionada
(2 hechos ficticios, schema en `engine/nullspace_write.py`), así que el
canónico 02 pasa `--check` en checkout limpio y la matriz es
69 PASS / 25 FAIL. El otro artefacto que sí es generable en local,
`lab/runs/skill2/calib.jsonl` (`skill2.py calib`, determinista desde el
`gens.jsonl` versionado, 27 filas), no se versiona: `skill2_compile`
seguiría fallando por el vector escalado, que necesita el modelo.
Los 25 restantes dependen en última
instancia de un modelo local (`hf_cache/`, no versionado) o del servidor
llama, así que en un checkout limpio siguen fallando; eso es lo esperado y
no cambia su clasificación. Desde la ronda 21 el decimocuarto es
`ternary_cc9b.wspl` (ver la tabla): su `delta=` es la salida de
`engine/cc_compile.py` (fit) y el validador no lo comprobaba, así que
daba un PASS vacío; ahora FAIL en vez de prometer 4 pasos que solo
`--run` desmentiría. Desde la ronda 25 hay siete más (ver la tabla):
los `provenance=` de `bench_run` — manifiestos que `read_provenance` lee
al final de `--run` — tampoco los comprobaba el validador, así que siete
programas que pasaban `--check` daban PASS vacío con el manifiesto
ausente; ahora FAIL y la matriz es 62 PASS / 32 FAIL. Desde la ronda 26
hay cuatro más (ver la tabla): los `control_vector=`/`lora=` de
`bench_run` — el vector que `run_dist_shift` entrega a llama-perplexity
en la clase llm-logits y los ficheros que el servidor tuvo que cargar al
arrancar en la clase de servidor — tampoco los comprobaba el validador,
así que cuatro programas que pasaban `--check` daban PASS vacío con el
fichero ausente; ahora FAIL y la matriz es 58 PASS / 36 FAIL.

| Programa | Resultado | Pasos / primer error |
| --- | --- | --- |
| `programs/adapter_report_pi.wspl` | PASS | steps=1 |
| `programs/bench_band9b_a.wspl` | PASS | steps=1 |
| `programs/bench_band9b_apply.wspl` | PASS | steps=4 |
| `programs/bench_band9b_b.wspl` | PASS | steps=1 |
| `programs/bench_band9b_compare.wspl` | PASS | steps=3 |
| `programs/bench_full9b_base.wspl` | PASS | steps=2 |
| `programs/blog_exp1_reading_weights.wspl` | PASS | steps=3 |
| `programs/blog_exp3_language_and_domains.wspl` | PASS | steps=4 |
| `programs/blog_exp5_write_mlp.wspl` | FAIL | RETIRADO por diseño (spec §5.3-5.5): las ediciones de un solo peso son CLI (`wsp.py poke`), no pasos WSP-Lang. op 'poke' NO implementada en el runtime (antes se ejecutaba como 'skipped' silencioso y no hacia nada). Reescribe el paso con una op de ['adapter_report', 'apply_knowledge_delta', 'apply_patch', 'arch_diff', 'architec… |
| `programs/blog_exp7_unlearn_sycophancy.wspl` | FAIL | op 'audit' de escritura requiere --model safetensors explicito (no GGUF). |
| `programs/build_karpathy_nanogpt.wspl` | PASS | steps=3 |
| `programs/cc08_vector.wspl` | FAIL | artefacto inexistente para op 'contrast_vector': lab/runs/cc08/pos.jsonl (clausura de evidencia fallida) |
| `programs/cc_compile_repro.wspl` | FAIL | artefacto inexistente para op 'compile_control_vector': hf_cache/cc/cc.gguf (clausura de evidencia fallida) |
| `programs/cc_compile_v2.wspl` | FAIL | artefacto inexistente para op 'compile_control_vector': hf_cache/cc/cc_v2.gguf (clausura de evidencia fallida) |
| `programs/cc_llama_compile.wspl` | FAIL | artefacto inexistente para op 'compile_control_vector': hf_cache/cc_llama/cc_llama_scaled.gguf (clausura de evidencia fallida) |
| `programs/cc_llama_vector.wspl` | PASS | steps=1 |
| `programs/cc_phi_compile.wspl` | FAIL | artefacto inexistente para op 'compile_control_vector': hf_cache/cc_phi/cc_phi_x0.5.gguf (clausura de evidencia fallida) |
| `programs/cc_phi_vector.wspl` | PASS | steps=1 |
| `programs/cc_vector.wspl` | PASS | steps=1 |
| `programs/cc_vector_v2.wspl` | PASS | steps=1 |
| `programs/compare_qwen_base_to_mimo.wspl` | PASS | steps=6 |
| `programs/concept27b_forensic.wspl` | PASS | steps=1 |
| `programs/create_nanowsp.wspl` | PASS | steps=12 |
| `programs/create_nanowsp2.wspl` | PASS | steps=13 |
| `programs/create_nanowsp2_batch.wspl` | PASS | steps=2 |
| `programs/decompile_roundtrip_nanogpt.wspl` | PASS | steps=2 |
| `programs/dist9b_arms.wspl` | FAIL | artefacto inexistente para op 'bench_run': hf_cache/h4/A0-Q6_K.gguf (clausura de evidencia fallida) |
| `programs/dist9b_base.wspl` | FAIL | artefacto inexistente para op 'bench_run': hf_cache/h4/A0-Q6_K.gguf (clausura de evidencia fallida) |
| `programs/dist9b_compare.wspl` | PASS | steps=9 |
| `programs/dist9b_compare3.wspl` | PASS | steps=7 |
| `programs/dist9b_merged.wspl` | FAIL | artefacto inexistente para op 'bench_run': hf_cache/h4/A0-Q6_K.gguf (clausura de evidencia fallida) |
| `programs/dreaming_covariance_steering.wspl` | PASS | steps=4 |
| `programs/dt_bias_compare.wspl` | PASS | steps=6 |
| `programs/dt_bias_minus.wspl` | FAIL | artefacto inexistente para op 'bench_run': servidos/qwen35-9b__dt_minus05.gguf.manifest.json (clausura de evidencia fallida) |
| `programs/dt_bias_plus.wspl` | FAIL | artefacto inexistente para op 'bench_run': servidos/qwen35-9b__dt_plus05.gguf.manifest.json (clausura de evidencia fallida) |
| `programs/dt_bias_pm.wspl` | FAIL | artefacto inexistente para op 'bench_run': servidos/qwen35-9b__dt_pm05_seed2026.gguf.manifest.json (clausura de evidencia fallida) |
| `programs/e3_semantic_logic.wspl` | PASS | steps=4 |
| `programs/example_semantic_areas.wspl` | PASS | steps=4 |
| `programs/extract_huatuo.wspl` | PASS | steps=1 |
| `programs/extract_jackod.wspl` | PASS | steps=1 |
| `programs/extract_omnicoder.wspl` | PASS | steps=1 |
| `programs/extract_oss_distilled.wspl` | PASS | steps=1 |
| `programs/extract_oxcoder.wspl` | PASS | steps=1 |
| `programs/fix_mimo_tool_loops.wspl` | PASS | steps=3 |
| `programs/happy_vector.wspl` | PASS | steps=1 |
| `programs/happy_vector_v2.wspl` | PASS | steps=1 |
| `programs/mimo_fwp_delta_unlearn_v3.wspl` | FAIL | op 'assert_orthogonal_preservation' de escritura requiere --model safetensors explicito (no GGUF). |
| `programs/mimo_multilayer_reflection_envelope.wspl` | FAIL | op 'layer_envelope' de escritura requiere --model safetensors explicito (no GGUF). |
| `programs/mimo_spectral_leverage_v4.wspl` | FAIL | op 'spectral_audit' de escritura requiere --model safetensors explicito (no GGUF). |
| `programs/mimo_surgical_safetensors_v2.wspl` | FAIL | op 'audit' de escritura requiere --model safetensors explicito (no GGUF). |
| `programs/nanowsp_architecture.wspl` | FAIL | op 'spectral_audit' de escritura requiere --model safetensors explicito (no GGUF). |
| `programs/quant_build.wspl` | FAIL | artefacto inexistente para op 'quantize': hf_cache/quant/qwen9b-IQ2_XS.imatrix.gguf (clausura de evidencia fallida) |
| `programs/quant_compare.wspl` | FAIL | op 'bench_compare' input arm= does not exist: lab/runs/quant/rank_base_q2k.json |
| `programs/quant_dist.wspl` | FAIL | artefacto inexistente para op 'bench_run': hf_cache/h4/A0-Q6_K.gguf (clausura de evidencia fallida) |
| `programs/quant_rank_base_iq2xs.wspl` | FAIL | artefacto inexistente para op 'bench_run': hf_cache/quant/qwen9b-IQ2_XS.gguf.manifest.json (clausura de evidencia fallida) |
| `programs/quant_rank_base_q2k.wspl` | FAIL | artefacto inexistente para op 'bench_run': hf_cache/quant/qwen9b-Q2_K.gguf.manifest.json (clausura de evidencia fallida) |
| `programs/quant_rank_compiled_iq2xs.wspl` | FAIL | artefacto inexistente para op 'bench_run': hf_cache/quant/compiled-IQ2_XS.gguf.manifest.json (clausura de evidencia fallida) |
| `programs/quant_rank_unsloth_ud_iq2xxs.wspl` | PASS | steps=1 |
| `programs/quant_rank_unsloth_ud_q2kxl.wspl` | PASS | steps=1 |
| `programs/quant_unsloth.wspl` | FAIL | artefacto inexistente para op 'bench_run': hf_cache/h4/A0-Q6_K.gguf (clausura de evidencia fallida) |
| `programs/qwen35_08b_wsplang_094_e2e.wspl` | FAIL | op 'probe_columns' requires an existing SafeTensors model directory: hf_cache/qwen35-08b-hf |
| `programs/rank_base.wspl` | PASS | steps=1 |
| `programs/rank_compare.wspl` | PASS | steps=11 |
| `programs/rank_compare2.wspl` | PASS | steps=4 |
| `programs/rank_compare_he.wspl` | PASS | steps=6 |
| `programs/rank_compiled.wspl` | FAIL | artefacto inexistente para op 'bench_run': hf_cache/cc_op_v2/report.json (clausura de evidencia fallida) |
| `programs/rank_jack05.wspl` | FAIL | artefacto inexistente para op 'bench_run': hf_cache/close_lora/demo_jack_r16.gguf (clausura de evidencia fallida) |
| `programs/rank_jack05_vec10.wspl` | FAIL | artefacto inexistente para op 'bench_run': hf_cache/close_lora/demo_jack_r16.gguf (clausura de evidencia fallida) |
| `programs/rank_jackfull.wspl` | PASS | steps=1 |
| `programs/rank_llama.wspl` | PASS | steps=1 |
| `programs/rank_mimo.wspl` | PASS | steps=1 |
| `programs/rank_phi.wspl` | PASS | steps=1 |
| `programs/rank_twil.wspl` | PASS | steps=1 |
| `programs/rank_vec05.wspl` | FAIL | artefacto inexistente para op 'bench_run': hf_cache/cc/cc_v2.gguf (clausura de evidencia fallida) |
| `programs/rank_vec07.wspl` | FAIL | artefacto inexistente para op 'bench_run': hf_cache/cc/cc_v2.gguf (clausura de evidencia fallida) |
| `programs/sensenova_report.wspl` | PASS | steps=1 |
| `programs/skill2_compile.wspl` | FAIL | artefacto inexistente para op 'compile_control_vector': hf_cache/skill2/skill2_scaled.gguf (clausura de evidencia fallida) |
| `programs/skill2_vector.wspl` | PASS | steps=1 |
| `programs/synthesize_nanogpt_ngram.wspl` | PASS | steps=1 |
| `programs/taskvec_mult.wspl` | PASS | steps=4 |
| `programs/ternary_cc9b.wspl` | FAIL | artefacto inexistente para op 'ternary_survival': hf_cache/cc_op_v2/vector/fit.pt (clausura de evidencia fallida) |
| `programs/ternary_exp8.wspl` | PASS | steps=4 |
| `programs/ternary_nanowsp_demo.wspl` | PASS | steps=2 |
| `programs/test_memit_experiment.wspl` | FAIL | op 'memit_imprint' de escritura requiere --model safetensors explicito (no GGUF). |
| `programs/train_nanogpt_shakespeare_char.wspl` | PASS | steps=1 |
| `programs/transfer_mimo_to_tinyllama.wspl` | FAIL | op 'cross_project' de escritura requiere --model safetensors explicito (no GGUF). |
| `programs/transplant_jackrong_math.wspl` | PASS | steps=1 |
| `programs/transplant_leo_math.wspl` | PASS | steps=1 |
| `programs/turbo27b_report.wspl` | PASS | steps=1 |
| `programs/verify_mit_loop_suppression.wspl` | PASS | steps=3 |
| `programs/canonical/00_offline_smoke.wspl` | PASS | steps=3 |
| `programs/canonical/01_control_vector_compile.wspl` | FAIL | artefacto inexistente para op 'compile_control_vector': hf_cache/cc/cc_v2.gguf (clausura de evidencia fallida) |
| `programs/canonical/02_knowledge_compile_and_uncompile.wspl` | PASS | steps=2 |
| `programs/canonical/03_sealed_evaluation_and_rollback.wspl` | PASS | steps=2 |

Para regenerar esta matriz, ejecuta `python scripts/regenerate_check_matrix.py`;
`tests/test_wsplang_canonical.py` cubre el caso canónico (00, 02 y 03
pasan, 01 falla por artefacto inexistente), `tests/test_wsplang_check_matrix.py`
verifica que esta tabla lista todos los programas y que sus cuentas cuadran, y
`tests/test_wsplang_regenerate_matrix.py` verifica que el script regenera una
matriz coherente en copia temporal.

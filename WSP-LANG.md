# WSP-Lang 1.0.0

**Parser, compilador y runtime para programar el espacio de pesos.** Implementación: `engine/wsplang.py`
(`__version__ = "1.0.0"`; CLI `python -m engine.wsplang <programa.wspl> [--check | --run]`).

**Spec canónica: [`docs/wsplang_specification.md`](docs/wsplang_specification.md)**, con la tabla de ops que el runtime
acepta y un test que la compara con el engine (`tests/test_wsplang_spec.py`: versión, cada op con su tipo, y ningún
`step` documentado que el runtime rechace). Este fichero resume y apunta ahí. Fundamento científico de lo que se hace
con el runtime: [`FOUNDATIONS.md`](FOUNDATIONS.md).

El motor incorpora tres operaciones verificadas para NanoGPT: `repair_columns`, `compose_verified` y `compile_parity`. [Uso, formatos, resultados y reproducción](docs/verified_edits.md).

## 1. Modelo y programa

M = (A, W, t): arquitectura, pesos, intención. Programa P = (o1..on): W' = P(W).
El programa describe la intención experimental; el runtime resuelve rutas, valida, autoriza escrituras y ejecuta
con manifiesto. El checkpoint original es inmutable (write guard: nunca se sobreescribe el modelo fuente).

## 2. Sintaxis (dos formas, ambas reales)

A) metadata + pasos con argumentos (la de producción):
```
experiment transplant_jackrong_math:
steps:
    step delta_to_lora base=hf_cache/qwen35-9b-hf model=hf_cache/dp_keep_dsv4_distill rank=16 out=hf_cache/close_lora/demo_jack_r16 gguf=hf_cache/close_lora/demo_jack_r16.gguf
```
B) estilo E (primitivas semánticas, ver la spec): inspect / observe / compare / hypothesize / localize / intervene /
evaluate / confirm / record / select_candidate, resueltas por el runtime.

## 3. Comprobaciones (2026-11-10, repetibles)

1. `--check` sobre un programa real (`programs/taskvec_mult.wspl`, 4 pasos): `[PASS]` sintaxis, presupuestos y
   fronteras de seguridad.
2. Op inventado (`step teleport_weights`): `[FAIL] operacion de paso no permitida`.
3. Op de escritura sin `--model` safetensors: rechazado (los GGUF se editan con `wsp.py`).
4. Ops sin ejecutor: `distributed_memit` figuraba como implementado sin código que lo ejecutara; en HEAD un programa
   con él validaba y se "saltaba" en silencio. Retirado de las listas y de la spec; el validador lo rechaza
   (`tests/test_wsplang_phantom_ops.py`). `leace_erase` y `surprise_fwp` son STUB declarados (`STUB_OPS`): devuelven
   `stub_result`, sin afirmación causal.
5. Tests del runtime: `tests/test_wsplang*.py`, 356 en verde y 1 saltado (357 recogidos, 112 subtests;
   pytest 2026-12-10, 308 s bajo carga, venv con torch CPU 2.15.0, transformers 5.27.0, safetensors, gguf y mcp; el saltado es el test JEPA
   que exige `models/nanowsp/model.safetensors`, local y gitignoreado). Los tests nuevos de la ronda 5
   (`tests/test_wsplang_check_matrix.py`: la matriz `--check` lista todos los programas y sus cuentas
   cuadran; `tests/test_wsplang_spec.py`: el ejemplo del plan en la spec §9 es la salida real de
   `plan_run()`) son los 191.º-193.º; los de la ronda 7
   (`tests/test_wsplang_regenerate_matrix.py`: el script regenera la matriz con 94 programas, 69 PASS,
   25 FAIL, y los conteos de motivos 14 artefacto / 8 `--model`; actualizados en la ronda 12, que retiró
   la clase D, en la ronda 21, que añade `delta=` a las claves que comprueba el validador, y en la
   ronda 25, que añade `provenance=` de `bench_run`: 62 PASS, 32 FAIL, 21 artefacto, y en la
   ronda 26, que añade `control_vector=` y `lora=` de `bench_run`: 58 PASS, 36 FAIL, 25 artefacto) son los 194.º-196.º; los de la ronda 9
   (`tests/test_wsplang_singleton_fails.py`: `probe_columns` y `bench_compare` están implementados, los
   5 inputs de `quant_compare` son los `out=` de los `quant_rank_*`, el `direction=` de qwen35 existe en
   el repo, y la matriz explica los dos FAILs singulares) son los 197.º-202.º; los de la ronda 10
   (`tests/test_wsplang_artefact_fails.py`: los 16 FAILs por artefacto inexistente clasificados — `out=`
   de otro programa, `out=` de un script del repo, externo, o ruta Windows no portable (clase D, retirada
   en la ronda 12: quedan 14; la ronda 25 añade los 7 `provenance=` de `bench_run`: quedan 21; la
   ronda 26 añade los 4 `control_vector=`/`lora=` de `bench_run`: quedan 25) — y la matriz explica cada uno) son los 203.º-214.º; el de la ronda 11
   (`tests/test_wsplang_artefact_fails.py`: `bench_band9b_apply` pasa `--check` con los 5 importados
   versionados en el repo) es el 215.º; los de la ronda 12 (`tests/test_wsplang_artefact_fails.py` y
   `tests/test_wsplang_regenerate_matrix.py`: ningún paso de ningún programa usa una ruta absoluta
   Windows, los dos programas de la antigua clase D omiten `base=` y pasan `--check` con las rutas por
   defecto del runtime) no añaden tests nuevos: el recuento sigue en 214 en verde y 1 saltado;
   los de la ronda 13 (`tests/test_wsplang_model_fails.py`: los 8 FAILs por `--model` auditados uno
   por uno — 5 pasan `--check` con `--model` a un directorio vacío en checkout limpio (la ronda 20
   quita de ahí a `transfer_mimo_to_tinyllama`, que pasaba por un bug del validador); el sexto,
   `nanowsp_architecture`, solo donde la clave `data/nanowsp_key.npz` existe — determinista, pero
   pendiente de versionar desde la ronda 13, no versionada como afirmaba la matriz hasta la
   ronda 17 —, `test_memit_experiment` bloqueado por el baseline `.safetensors`
   gitignoreado, y el `model=` de qwen35 e2e que prevalece sobre la CLI) son los 216.º-223.º; el
   recuento queda en 222 en verde y 1 saltado. Los de la ronda 14
   (`tests/test_wsplang_canonical.py` y `tests/test_wsplang_artefact_fails.py`: la spec de ejemplo
   `spec_example.json` versionada — el canónico 02 pasa `--check` — y `skill2.py calib` determinista
   pero sin versionar porque `skill2_compile` seguiría fallando por el vector escalado) son los
   224.º-225.º; el recuento queda en 224 en verde y 1 saltado. Los de la ronda 15
   (`tests/test_wsplang_canonical.py`: la puerta de 01 fijada — un fichero vacío en
   `hf_cache/cc/cc_v2.gguf` ya da `[PASS]`, Steps: 1, y el modelo y la base GGUF no sustituyen
   al vector) son los 226.º-227.º; el recuento queda en 226 en verde y 1 saltado. En un intérprete sin torch los de `--dry-run`/`--run` se saltan en vez de fallar (ver "Reproducibilidad canónica"). Los de la ronda 16
   (`tests/test_wsplang_full_suite.py`: `transformers` importable y versión >= 5,
   la precondición que bloqueaba correr la suite entera — `requirements.txt` ya
   pedía `transformers>=5.0` pero el venv no lo tenía) son el 228.º; el recuento
   queda en 227 en verde y 1 saltado. Los de la ronda 17
   (`tests/test_wsplang_model_fails.py`: auditoría de exactitud de la matriz —
   la clave `data/nanowsp_key.npz` NO estaba versionada pese a afirmarlo la
   matriz, su plantilla y la cabecera de `nanowsp_architecture`, así que en
   checkout limpio solo 5 de los 9 pasan `--check` con `--model` (la ronda 20
   quita de ahí a `transfer_mimo_to_tinyllama`, que pasaba por un bug del
   validador); también se
   corrigieron el recuento de cabecera de este punto y una frase obsoleta de
   "215 tests recogidos") son los 229.º-230.º; el recuento queda en 229 en
   verde y 1 saltado. Los de la ronda 18
   (`tests/test_wsplang_model_fails.py`: el baseline de `test_memit_experiment`
   SÍ es producible en checkout limpio y determinista — `create_nanowsp.wspl
   --run` escribe `model.safetensors`, SHA-256 `0f1a2e57…`, y copiarlo a
   `model_baseline.safetensors` deja `--check --model` en PASS, Steps: 3; la
   fila sigue en FAIL porque nada corre el productor antes de `--check` y el
   `.safetensors` no se puede versionar) son el 231.º; el recuento queda en
   230 en verde y 1 saltado. Los de la ronda 19
   (`tests/test_wsplang_model_fails.py`: el manifiesto
   `create_nanowsp_from_scratch.manifest.json` regenerado — estaba obsoleto
   desde la 0.4.0 con 17 pasos contando las líneas de `budgets`, y ahora es
   1.0.0 con 12 pasos y coincide con un `--run` fresco salvo `ts`, tiempos
   y la ruta absoluta del checkout, guardada relativa; de paso, `--dry-run`
   del programa exige el modelo en disco, así que falla en checkout limpio
   hasta correr `--run` antes) son el 232.º; el recuento queda en 231 en
   verde y 1 saltado. Los de la ronda 20
   (`tests/test_wsplang_model_fails.py`: el validador no comprobaba la clave
   `rosetta=` de `cross_project` — `--check --model` daba PASS en vacío
   aunque faltara `data/rosetta_mimo_to_tinyllama.npz`, gitignoreada y solo
   producible por `rig/cross_model_transfer.py` con los dos modelos reales;
   añadir `rosetta` a las claves de artefacto de `check_feasibility` hace
   que FAIL con 1 error que la nombra, y con una rosetta mínima el
   `--dry-run` simula ok; el manifiesto guardado de la transferencia sigue
   en 0.6.0 con 5 pasos y no se puede regenerar sin la rosetta) son los
   233.º-236.º; el recuento queda en 235 en verde y 1 saltado. Los de la ronda 21
   (`tests/test_wsplang_feasibility_keys.py`: `rosetta_align` `source=`/`target=`,
   `key=` y `delta=` no estaban en las claves de artefacto de `check_feasibility` —
   un programa de prueba con los anclajes ausentes daba PASS con `--model` y
   `ternary_cc9b.wspl` pasaba con su `delta=` inexistente incluso en el checkout
   principal; ahora las cuatro claves se comprueban, la matriz pasa a 69 PASS /
   25 FAIL con 14 artefacto, y las claves de modelo siguen sin comprobarse por
   diseño) son los 237.º-243.º; el recuento queda en 242 en verde y 1 saltado. Los de la ronda 22
   (`tests/test_wsplang_subspace_feasibility.py`: `subspace_transfer` — su `source=` es un directorio
   de modelo y sus `basis=`/`norm_like=` son specs `sig:`/`shared:`/`random`, invisibles para el bucle
   genérico de claves; los probes H4 daban PASS con `--model` con el modelo fuente y las firmas ausentes,
   mientras el `--dry-run` fallaba cargando la fuente; el caso especial en `check_feasibility` comprueba
   el directorio fuente y los ficheros tras `sig:`/`shared:`, y rechaza specs desconocidas — la matriz no
   se mueve, 69 PASS / 25 FAIL, porque ningún programa de `programs/` usa la op) son los 244.º-249.º;
   el recuento queda en 248 en verde y 1 saltado. Los de la ronda 25
   (`tests/test_wsplang_sweep_keys.py`: barrido sistemático de las 109 claves `key=value` usadas en los
   pasos de `programs/` y `lab/probes/` contra `file_keys` más los casos especiales — cinco agujeros
   demostrados en copia aislada limpia y corregidos con casos especiales en `check_feasibility`:
   `bench_table` `add=`/`add_compare=` (el registro los lee en `--run`), `bench_run` `suite=` (la
   suite inexistente falla en `--dry-run`) y `provenance=` (el manifiesto se lee al final de `--run`),
   `compile_control_vector` `placebo=` (el GGUF placebo se lee en `--run`, como `vector=`) y
   `uncompile_knowledge`/`apply_knowledge_delta` `delta=` (el bundle es un directorio con
   `knowledge_deltas.json`, invisible para el bucle genérico); los siete programas que pasaban
   `--check` con un `provenance=` ausente ahora FAIL, y la matriz pasa a 62 PASS / 32 FAIL con 21
   artefacto; el resto de claves queda documentado clave por clave en el informe: cubiertas, casos
   especiales, salidas, modelo por diseño o revisadas sin agujero) son los 250.º-262.º, y el de la
   misma ronda en `tests/test_wsplang_artefact_fails.py` (los 7 manifiestos `provenance=` clasificados
   — A: los de `quant_build` y `cc_compile_v2`; C: los de `wsp.py` en `servidos/` — y la matriz
   explica los 21) es el 263.º; el recuento queda en 262 en verde y 1 saltado. Los de la ronda 26
   (`tests/test_wsplang_bench_run_keys.py`: `control_vector=`/`lora=` de `bench_run` no estaban en
   las claves de artefacto de `check_feasibility` — la razón de la ronda 15 no valía para
   `control_vector=` en la clase llm-logits, donde `run_dist_shift` lo entrega a llama-perplexity
   como `--control-vector-scaled` y el binario lo abre, y en la clase de servidor ambos nombran
   ficheros que el servidor tuvo que cargar al arrancar; cuatro programas pasaban `--check` con
   esos ficheros ausentes y ahora FAIL nombrándolos, y la matriz pasa a 58 PASS / 36 FAIL con 25
   artefacto; el `lora=` de `compile_control_vector` es un flag (`0`/`1`), no una ruta, y el
   filtro de sufijos lo deja fuera, y las claves de modelo siguen sin comprobarse por diseño) son
   los 264.º-271.º, y el de la misma ronda en `tests/test_wsplang_artefact_fails.py` (los 4
   ficheros `control_vector=`/`lora=` clasificados — A: el vector `cc_v2.gguf`, `out=` de
   `cc_vector_v2`; C: el adaptador LoRA, externo — y la matriz explica los 25) es el 272.º; el
   recuento queda en 271 en verde y 1 saltado. Los de la ronda 27
   (`tests/test_wsplang_model_fails.py`: auditoría de los 26 manifiestos guardados en
   `challenges/wsplang/` — 25 obsoletos por el bug de la ronda 3, que contaba las líneas de
   `budgets` como pasos, y por versiones 0.2.0-0.7.0; solo 3 regenerables en checkout limpio:
   `build_karpathy_nanogpt` (0.7.0/7 pasos → 1.0.0/3 pasos, `--run` rc 0, manifiesto
   determinista salvo reloj y ruta) y `test_memit_imprint` (0.6.0/7 → 1.0.0/3, con la cadena
   `create_nanowsp --run` + copia a `model_baseline.safetensors` + `--run --model` + `--out`,
   porque la 1.0.0 ya no sobrescribe el modelo de entrada in situ), ambos fijados con tests que
   comparan contra una ejecución fresca con tolerancia 1e-5 / 1e-3 por el ruido numérico de los
   floats espectrales; `create_nanowsp2` no es regenerable (determinista pero rc 1: el paso 7
   supera `max_delta_norm=100.0` con 170.734, como advierte su propia cabecera, y el manifiesto
   guardado que dice 13/13 ok no se reproduce; la ronda 28 encontró la causa raíz: el manifiesto
   es del 2026-11-04, cuando `imprint_association` no aplicaba ningún presupuesto, y el write guard
   unificado llegó al día siguiente con el commit `07f01a9` — el programa, el modelo y la
   matemática del imprint no cambiaron: los `delta_frobenius` de los pasos 2-6 coinciden con el
   manifiesto guardado a 1e-6 relativo y el modelo es bit-idéntico entre ejecuciones, y el
   `max |delta|` crece ~x3,5 por imprint porque cada uno escribe en la misma matriz MLP de la
   capa 2 y el residuo MEMIT escala con ||W0||), y los otros 22 necesitan el modelo MiMo, el
   servidor llama, artefactos `sig_*.pt`, la descarga de HF o CUDA, demostrados con `--run` en
   copia aislada) son los 273.º-274.º; el recuento queda en 273 en verde y 1 saltado. El de la
   ronda 28 (`tests/test_wsplang_model_fails.py`: la no-reproducibilidad de `create_nanowsp2`
   fijada con test — `--run` en copia aislada da rc 1 con el paso 7 en error por el write guard
   y los 6 restantes saltados, el modelo que queda es SHA `5d733d4a…` y los `delta_frobenius`
   de los pasos 2-6 coinciden con el manifiesto 0.5.0 a 1e-6; ni el programa ni su presupuesto
   se tocan — la variante `create_nanowsp2_batch.wspl` ya existe para ajustarse al presupuesto —
   ni el manifiesto guardado se sobrescribe con una ejecución fallida) es el 275.º; el recuento
   queda en 274 en verde y 1 saltado (275 recogidos), tiempo de suite 171 s → 297 s (carga de la
   máquina; los tiempos varían entre rondas). La ronda 29 reverificó las cifras del dossier de
   `TinyLlama-WSP-v1` (`docs/tinyllama_upgrade.md`) contra los informes y scripts del repo en
   copia aislada: las cifras se sostienen aritméticamente — factual 14/20 → 18/20 (70% → 90%),
   PPL 18,3117 → 18,3569 (×1,0025), Δmargen 7,8261, t = 6,624, placebo 10/14 y 0,0% falsos en
   desconocidos — y las filas Qwen-v2 y R1-8B del dossier coinciden con sus informes, pero la
   promoción NO se sostiene bajo la regla de admisión actual: el informe guardado registra
   `nullspace_verdict: "NOT_SUPPORTED"` (el margen sobre placebo es 1,0 − 0,7143 = 0,2857, por
   debajo del 0,50 que exige `promotion_guard.unseen_margin_ge_50pp`), el veto se añadió el
   2026-12-04 (`a4500f9`) y el dossier se escribió ese mismo día después, sin mencionarlo; con
   el código actual, re-ejecutar el pipeline no promocionaría la etapa 1. En limpio no se puede
   re-ejecutar nada de extremo a extremo: faltan el modelo base (descarga de HF, ~2,2 GB), el
   texto WikiText-2 (gitignoreado pero documentado con URL y SHA en `data/bench/README.md`) y el
   modelo promovido (ruta Windows del autor, no descargable). La corrección es solo documental
   — nota fechada en el dossier que preserva el veredicto histórico y las cifras — fijada con 4
   tests nuevos en `tests/test_tinyllama_upgrade_admission.py` (`TestSavedV1ReportAdmission`,
   11/11 en ese fichero con 56 subtests); el recuento de `tests/test_wsplang*.py` queda en 274
   en verde y 1 saltado (275 recogidos, 110 subtests). La ronda 30 verificó de la misma forma
   las afirmaciones de TinyLlama v2/v3, que el dossier no menciona: el veredicto de compilación
   de v2 es `SUPPORTED` con los 8 gates en `True` y margen 0,85 sobre el placebo (17/20 contra
   0/20), así que su promoción es consistente con la regla actual en sustancia — a diferencia
   de v1 — aunque el pipeline v2 nunca llama a `stage1_compiler_supported` y el informe guardado
   no registra el brazo base del paso de compilación (el margen contra max(base, placebo) solo
   lo atestigua el veredicto); la fila 99/200 → 152/200 del README se recomputa exacta desde las
   200 filas por ítem de `eval_200q_report.json` (McNemar 3,11e-10, 64 victorias / 11 derrotas),
   y las filas cross-family cuadran (Qwen2.5-0.5B 91 → 142, no promovido; SmolLM2-1.7B 130 → 168,
   promovido). Tres hallazgos honestos: el informe v2 guardado no lo escribió el script v2
   actual (claves distintas, divergencia desde el propio commit `e80c6bf`), los prompts guardados
   del 200q están truncados a 160 caracteres (las preguntas de los bloques 2 y 3 no se identifican
   desde el JSON), y la línea "Area E (130 probes)" del README era en realidad la suma A+B+C+E
   (61/59/118), corregida en el README. Nada re-ejecutable en limpio (modelos base y promovidos
   en rutas Windows del autor, sin descargar). 14 tests nuevos en
   `tests/test_tinyllama_upgrade_admission.py` (`TestSavedV2V3ReportAdmission`, 25/25 en ese
   fichero con 56 subtests); el recuento de `tests/test_wsplang*.py` queda en 274 en verde y 1
   saltado (275 recogidos, 110 subtests). La ronda 31 auditó la ruta de admisión en el código,
   no en los informes: la función del veredicto es `compile_knowledge_hf`
   (`engine/nullspace_write.py`, `SUPPORTED` si todos los gates pasan; el gate de margen existe
   desde `df24f58`, 2026-12-02) y el guard `promotion_guard.stage1_compiler_supported`
   (`a4500f9`, 2026-12-04) solo está conectado en el pipeline v1 — v2, v3 y cross-family nunca
   lo llaman, y v3 ni siquiera ejecuta `compile_knowledge`. El informe completo que el guard
   toma como entrada no se guarda en ningún sitio (cada pipeline lo escribe en un directorio
   temporal y lo borra), así que ningún veredicto guardado se puede pasar por el guard tal cual:
   los cuatro sub-informes guardados lo rechazan por forma; reconstruidos desde las cifras
   guardadas, v2 pasa solo si el brazo base no registrado se mantiene ≤ 0,35, y SmolLM2 solo si
   se mantiene ≤ 0,50; el `NOT_SUPPORTED` de Qwen veta cualquier reconstrucción. El caso más
   nítido es v1: el informe guarda `passed_gate: true` y
   `promoted_stages: ["stage1_nullspace_compile_knowledge"]` junto a
   `nullspace_verdict: "NOT_SUPPORTED"` — el pipeline pre-veto promocionó la etapa 1 por
   puntuaciones externas pese al veto del compilador. El stage 2 guardado de v2 además lleva el
   dict de gates del compilador más `layers` y `perplexity_rel_drift`, que el script commiteado
   nunca escribe ahí. Un bug real, corregido: el gate `cold_reload_exact` de v2 mapeaba un cold
   diff ausente (`None`) a 0.0 y pasaba — lo contrario del guard, que falla cerrado — corregido
   con el helper `_cold_reload_exact`, sin cambiar ningún comportamiento con valores float. El
   guard además es estrictamente más fuerte que el veredicto del compilador en un sentido que
   ningún pipeline comprueba: el compilador puede devolver `SUPPORTED` con menos de ocho gates
   (margen, PPL y cold son condicionales, y cold es `True` por defecto si nunca se midió),
   mientras el guard exige los ocho más un cold diff medido. 8 tests nuevos en
   `tests/test_tinyllama_upgrade_admission.py` (`TestAdmissionPathAudit`, 33/33 en ese fichero
   con 56 subtests); el recuento de `tests/test_wsplang*.py` queda en 274 en verde y 1 saltado
   (275 recogidos, 110 subtests). La ronda 32 hace reproducibles las promociones futuras: v2 y
   cross-family llaman ahora a `promotion_guard.stage1_compiler_supported` sobre el informe
   completo en memoria y añaden su resultado (`ck_guard_supported`) a sus gates de promoción,
   junto al gate del veredicto del compilador (v2); los tres pipelines con `compile_knowledge`
   (v1, v2, cross-family) conservan el informe completo junto al resumen
   (`upgrade_v1_compile_knowledge_report.json`, `upgrade_v2_compile_knowledge_report.json`,
   `cross_family_<tag>_compile_knowledge_report.json`, vía el nuevo helper
   `promotion_guard.preserve_compile_knowledge_report`) antes de borrar el directorio del
   compilador, y registran el nombre del fichero y el resultado del guard en el resumen; v1
   además registra el veredicto del guard por separado del `passed_gate` combinado. v3 no
   cambia y no tiene guard que llamar: nunca ejecuta `compile_knowledge`, así que su promoción
   sigue descansando solo en sus 9 gates propios, con la admisión CK heredada decidida en
   tiempo de v2 — ahora re-comprobable desde el informe v2 conservado. Solo afecta a
   ejecuciones futuras: los informes históricos no se tocan y siguen sin pasar el guard por
   forma. 6 tests nuevos en `tests/test_tinyllama_upgrade_admission.py`
   (`TestReproduciblePromotionAdmission`, 39/39 en ese fichero con 56 subtests); el recuento
   de `tests/test_wsplang*.py` queda en 274 en verde y 1 saltado (275 recogidos, 110 subtests).
   La ronda 34 re-auditó los 36 FAILs de la matriz en copia aislada limpia sobre `d51b3ab`:
   la clasificación documentada (25 artefacto / 8 `--model` / 1 `probe_columns` / 1
   `bench_compare` / 1 `poke`) sigue exacta — el barrido fresco da 58 PASS / 36 FAIL con filas
   byte-idénticas al documento salvo su cabecera (que decía verificada sobre `d1d334d`,
   2026-12-09), los 31 artefactos documentados siguen ausentes en limpio, y la auditoría
   `--model` repite la ronda 24 al detalle (5 pasan con `--model` a directorio vacío;
   `nanowsp_architecture` falla con 4 errores que nombran la clave,
   `test_memit_experiment` con 1 que nombra la baseline, `transfer_mimo_to_tinyllama` con 1
   que nombra la rosetta, `qwen35_08b_wsplang_094_e2e` con 3). Ningún FAIL cambió de motivo
   ni se volvió producible en limpio: desde la ronda 24 no ha cambiado ningún programa ni
   ningún productor (solo las rondas 25-26 tocaron `check_feasibility`, y las 27-32 solo
   manifiestos, pipelines TinyLlama, docs y tests). La única corrección es la cabecera de la
   matriz, regenerada sobre `d51b3ab`, y 1 test nuevo en `tests/test_wsplang_check_matrix.py`
   que fija la partición completa 25/8/1/1/1 con el propio `classify()` del regenerador; el
   recuento de `tests/test_wsplang*.py` queda en 275 en verde y 1 saltado (276 recogidos,
   110 subtests). La ronda 35 auditó los dos ops stub declarados: `leace_erase` ya calcula
   el LEACE exacto cuando se pasa `covariance=`/`cov=`, y sin ella usa Σ=I (fuga cero
   exacta, óptimo solo bajo features isotrópicas; el proxy weight-Gram vive en
   `nanowsp2_runtime.leace_erase_concept`, no en la op); el agujero era que un fichero de
   covarianza pasado pero ausente se ignoraba en silencio en `--check` (la clave no estaba
   en `file_keys`, misma clase que las rondas 20-21/25-26) y en `--run` (salida byte-idéntica
   a la ejecución sin covarianza) — ahora falla en `--check` y da error en `--run`
   nombrando el fichero. `surprise_fwp` sigue siendo solo una heurística léxica de
   repetición: sin modelo no hay surprisal neuronal que calcular, la spec no define la
   métrica ni las unidades del umbral (threshold ≥ 1.0 se fija a 0,5; `metric=` se registra
   pero no cambia el disparo) y no hay bucle de inferencia en vivo al que enganchar un
   overlay (`fwp_overlay` solo exporta un artefacto `.npz`); su comportamiento queda
   fijado con tests, no reimplementado sobre semántica sin definir. 7 tests nuevos en
   `tests/test_wsplang_stub_ops.py`; el recuento de `tests/test_wsplang*.py` queda en 282
   en verde y 1 saltado (283 recogidos, 110 subtests). La ronda 36 auditó `jepa_steer`
   (op experimental, no stub) de la misma forma: su `covariance=` ya estaba cubierto en
   `--check` por la ronda 35, pero la op ignoraba en silencio un fichero ausente en
   `--run`, y el alias no documentado `bg_cov=` no estaba cubierto en ningún sitio
   (`--check` pasaba y `--run` ejecutaba el fallback sin covarianza, salida byte-idéntica
   a la ejecución sin covarianza, SHA `925de497…` en ambas, demostrado en copia aislada
   sobre `d9d2487`; con covarianza real la salida sí difiere, max |ΔW| = 0,0108). Cerrado
   con el mismo patrón mínimo: `bg_cov` en `file_keys` y error explícito en la op
   nombrando el fichero si el pasado no existe; el fallback sin covarianza no cambia.
   4 tests nuevos en `tests/test_wsplang_jepa_steer_cov.py`; el recuento de
   `tests/test_wsplang*.py` queda en 286 en verde y 1 saltado (287 recogidos,
   110 subtests). La ronda 37 hizo el barrido sistemático de todas las ops que
   aceptan ficheros opcionales: tres silencios en `--run` con agujero en
   `--check` (`audit` `u_path=` omitía la energía direccional con resultado
   byte-idéntico al de sin vector; `permute_align` `target_reference=`/`ref=`
   alineaba W consigo mismo, ganancia 0,0, con fichero ausente o con formato
   no soportado; `assert_behavioral_drift` `corpus=`/`anchor_corpus=` medía el
   texto Alice de reserva, misma PPL que la ejecución sin corpus, y el
   manifiesto registraba `corpus_evaluated=<nombre ausente>`) y nueve agujeros
   solo en `--check` con `--run` ya ruidoso (`decoupled_delta`
   `erase_vector=`/`erase_key=`/`write_key=`/`write_value=`,
   `export_control_vector` `in=`, `project_out` `u_path=`, `jepa_steer`
   `target_latent=` y `activations=`/`probe_activations=`,
   `evaluate_candidate` `rank_report=`/`previous_gate=`,
   `materialize_knowledge` `delta=`). Cerrados con el mismo patrón mínimo:
   15 claves en `file_keys`, `materialize_knowledge` en el caso especial del
   bundle delta, y error explícito en las tres ops silenciosas nombrando el
   fichero; los fallbacks sin fichero no cambian. 13 tests nuevos en
   `tests/test_wsplang_file_keys_sweep.py`, incluida la tabla del barrido que
   fija que cada clave opcional de fichero falla en `--check` nombrando el
   fichero; el recuento de `tests/test_wsplang*.py` queda en 299 en verde y
   1 saltado (300 recogidos, 110 subtests). La ronda 38 cerró los dos
   residuos declarados de la ronda 37: `spectral_audit` pedía
   `assert_gap=`/`assert_davis_kahan=` sin evaluarlas nunca cuando no había
   vector de intervención (con un vector real sí se evalúan: gap 0,0353,
   cota 0,0367, Davis-Kahan 1,0388 en el fixture W [64, 128]; la rama GGUF
   tampoco las evaluaba nunca) — ahora fallan en `--check` y dan error en
   `--run` nombrando el fichero, y en GGUF lanzan `NotImplementedError`
   cuando se piden; el filtro de sufijos, que dejaba pasar en `--check`
   ficheros ausentes sin sufijo aunque `--run` ya fallara en voz alta, se
   cierra con una tabla por pares (op, clave) verificados op por op, y los
   argumentos posicionales de fichero (`rosetta_align`, `cross_project`,
   `export_control_vector`, `leace_erase`,
   `assert_orthogonal_preservation`, `compare`/`evaluate`) se comprueban
   en `--check` respetando la precedencia de cada op en runtime. Dos
   correcciones a la nota previa: `compare_evaluate` no es un nombre de
   paso (los pasos son `compare`/`evaluate`) y `rosetta_align`/
   `cross_project` fallan en validación antes de cargar nada. 17 tests
   nuevos en `tests/test_wsplang_round38_residues.py`, incluida la tabla
   de valores sin sufijo; el recuento de `tests/test_wsplang*.py` queda
   en 316 en verde y 1 saltado (317 recogidos, 110 subtests). La ronda 39
   cerró las dos últimas cargas de fichero con `if <ruta>.exists():` en
   `engine/wsplang_ops.py`: `cov_imprint`/`memit_imprint` `file=` moría en
   `torch.stack` con el opaco «stack expects a non-empty TensorList» sin
   nombrar nunca el fichero (incluso con `prompt=`/`target=` dados, porque
   el `elif` no corría), e `imprint_batch` `file=` caía al `pairs=` en línea
   y corría hasta el final, byte-idéntico a la ejecución sin fichero
   (condición 1,5608, delta 7,7942 en los tres casos; con `file=` real
   `cov_imprint` da `pairs_count` 2 y delta 1,5843). Ahora ambas ops
   lanzan `ValueError` nombrando el fichero cuando `file=` se pasa y no
   existe; los fallbacks sin fichero (`prompt`/`target` solos, `pairs=`
   solos) no cambian, con los mismos números que antes. El valor sin
   sufijo lo cierra el acompañamiento de la misma ronda: los cuatro pares
   (op, `file`) — `cov_imprint`/`memit_imprint`/`imprint_batch`/
   `imprint_ternary` — entran en la tabla sin sufijo de la ronda 38, así
   que `--check` falla igual con y sin sufijo. Residuo declarado (no
   corregido): `quantize` `calib=` solo se consume con `imatrix=auto`;
   con un `imatrix=` de fichero el manifiesto registra `calib=<ruta>`
   con `calib_sha256=None`, un input que nunca se leyó. 7 tests nuevos en
   `tests/test_wsplang_round39_imprint_file.py` y 3 en
   `tests/test_wsplang_round39_suffixless_file.py`; el recuento de
   `tests/test_wsplang*.py` queda en 326 en verde y 1 saltado
   (327 recogidos, 110 subtests). La ronda 40 cerró ese residuo:
   `calib=` con un `imatrix=` de fichero, o sin `imatrix=`, se ignoraba
   en silencio y el manifiesto lo registraba igualmente — incluso un
   `calib` ausente, o un directorio, devolvía ok — y `--check` pasaba
   el programa validado, así que era el fallo en el flujo validado que
   pedía la ronda 39. Ahora `qo.quantize` lanza `ValueError` nombrando
   el fichero cuando `calib=` se pasa y `imatrix=` no es `auto`, y
   `--check` falla el programa; `quantize` sin `calib=` (la forma de
   `programs/quant_build.wspl`) y con `imatrix=auto` no cambian. 10
   tests nuevos en `tests/test_wsplang_round40_quantize_calib.py` (6
   de `--run`, 4 de `--check`); el recuento de `tests/test_wsplang*.py`
   queda en 336 en verde y 1 saltado (337 recogidos, 110 subtests). La ronda 41 construyó el productor de
   covarianza que faltaba para el LEACE exacto: el nuevo op
   `activation_covariance` toma `activations=<fichero>` (filas-muestra)
   y escribe `out=<fichero>` con `covariance` como primera clave, que
   `leace_erase` consume directamente como `covariance=`; por defecto
   Σ = (XᵀX)/n sin centrar, como define la §2.1 de la spec 0.5, con
   `centered=true` opcional. Un programa puede ahora producir Σ y
   borrar con ella en dos pasos, y la Σ producida cumple la condición
   LEACE PΣu = 0 (‖P_ΣΣu‖ ≈ 2·10⁻⁷ frente a ‖P_IΣu‖ ≈ 0,96 con Σ = I),
   con fuga < 10⁻⁵ en ambas; la distorsión de Frobenius de W puede ser
   mayor con la Σ verdadera (12,3527 frente a 11,3012), y también la
   distorsión esperada (2,61 frente a 2,19) — lo que la Σ verdadera
   añade es la incorrelación, no menos distorsión, y la frase de
   optimalidad de la §2.1 queda corregida en ese sentido. No hay
   extracción de activaciones por forward pass de un modelo real: las
   activaciones se suministran como fichero, como ya hace `jepa_steer`;
   `leace_erase` sigue siendo stub declarado. 10 tests nuevos en
   `tests/test_wsplang_round41_activation_covariance.py`; el recuento
   de `tests/test_wsplang*.py` queda en 346 en verde y 1 saltado
   (347 recogidos, 110 subtests).
   Ronda 42 (2026-12-10): el op `discrete_edit` lleva el escritor discreto bf16 por fila (hueco 20 del roadmap)
   al lenguaje — el prototipo CPU ya existía en `lab/probes/discrete_writer/` (resolución exacta por umbral +
   descenso voraz acoplado), medido nov-18 en pesos reales; lo que faltaba era invocarlo desde un programa, con la
   disciplina de ficheros de las rondas 35–41 y lecturas medidas. Referencia principal: Tree-Ising (Salloum y Ali,
   arXiv:2611.14210), misma descomposición por fila y mismo alfabeto (sign flips, exponent shifts, mantisa intacta);
   el objetivo aquí es en espacio de pesos (reproducir un dW compilado, cos/α/ruido), no conductual como Tree-Ising.
   Los desplazamientos de exponente están acotados a un solo paso (±1: ×2 o ×½) — el campo de exponente domina la
   sensibilidad a bit flips (Fault Robustness, Haripriya y Tudu, AdaptFM @ ICML 2026) — y el op informa `bit_flips`
   y `share_changed`. Medidas: dW compilado 9B real, dosis 1, cos máximo 0,667 (capa 31), dosis 5 máximo 0,693;
   Exp 8 real 0,784/0,767; con el op en fixtures locales: régimen 9B sintético cos 0,366 (dosis 1, alcanzable
   4,04%), 0,606 (dosis 5, 5%), 0,688 (dosis 5, alcanzable); edit Exp 8 real sobre base calibrada cos 0,677.
   **La puerta cos ≥ 0,7 NO se alcanza** con el escritor por umbral, así que la vía GPU no queda desbloqueada por
   este op solo; queda el objetivo acoplado con X real de un forward pass. El acumulador de difusión de error
   (Bonin, arXiv:2610.34566) queda como diseño futuro, no implementado. 10 tests nuevos en
   `tests/test_wsplang_round42_discrete_edit.py`; el recuento de `tests/test_wsplang*.py` queda en 356 en verde y
   1 saltado (357 recogidos, 112 subtests).
   Ronda 43 (2026-12-10): el acumulador de difusión de error (Bonin, arXiv:2610.34566) como tercer objetivo de
   `discrete_edit` (`objective=error_diffusion`, `steps=` por defecto 8): el objetivo se entrega en cuotas iguales
   a un búfer residual por entrada, un movimiento dispara cuando la demanda acumulada supera la mitad de su tamaño
   (regla de alineación del umbral, exacta con búfer float64) y lo realizado se resta del búfer; como mucho un
   disparo por entrada y paso; los desplazamientos de exponente siguen acotados a ±1 en total, así que disparar dos
   veces alcanza los estados compuestos -2w y -w/2, que el umbral no puede expresar. `frac=`/`lam=`/`activations=`
   no aplican a este modo y fallan en voz alta, como `steps=` con los otros modos. Medidas (mismos fixtures de la
   ronda 42): A dosis 1 cos 0,366 → 0,372; A dosis 5 cos 0,688 alcanzable → 0,701; B (edit Exp 8 real, base
   sintética) dosis 1 cos 0,684 → 0,720 — cruza 0,7 en A dosis 5 y en B dosis 1, pero en ambos casos con base
   sintética, así que **la puerta en pesos reales sigue sin alcanzarse** (sin pesos 9B/0.8B locales; la referencia
   real registrada sigue en 0,667 máximo a dosis 1 y 0,693 a dosis 5) y la vía GPU no queda desbloqueada por este
   op solo; queda el objetivo acoplado con X real. Coste: ~14–22% más de bit flips a igualdad de entradas
   cambiadas. 11 tests nuevos en `tests/test_wsplang_round43_error_diffusion.py`; el recuento de
   `tests/test_wsplang*.py` queda en 367 en verde y 1 saltado (368 recogidos, 112 subtests).
   Ronda 44 (2026-12-11): el bucle en vivo como op `surprisal_probe` — surprisal por token bajo un modelo real
   (un forward pass en CPU): `model=<directorio>` local SafeTensors (nunca descargado por el op) + `tokens=<fichero>`
   de ids o `text=<fichero>` (tokenizado con el tokenizador del propio modelo, sin especiales añadidos), con
   `model_after=<directorio>` para el antes/después de una edición y `temperature=` (softmax(z/T), Parupudi et al.,
   arXiv:2606.01451) y `span=<inicio:fin>` opcionales. Medido en un modelo real: Qwen2.5-0.5B (descargado con curl,
   ~1 GB, fuera del repo; `snapshot_download` está roto en este venv) sobre 21 tokens, media 1,9405 nats (span final
   1,6475); tras perturbar un 5% la down_proj de la capa 12, media 1,9315 nats, delta medio -0,0089 nats — la medida
   resuelve un cambio de ~0,01 nats; a T=0,6 la media sube a 2,2837 nats (el afilado castiga los tokens sorprendentes).
   `surprise_fwp` sigue siendo un stub declarado: su spec no define modelo, unidades ni overlay, así que no se puede
   "implementar" con este op. 10 tests nuevos en `tests/test_wsplang_round44_surprisal_probe.py`; el recuento de
   `tests/test_wsplang*.py` queda en 377 en verde y 1 saltado (378 recogidos, 112 subtests).
   Ronda 45 (2026-12-11): la mitad generadora de un *pass* de WSP-Harness como op `generate_probe` — generar texto
   bajo un modelo real (un forward por token en CPU) con decodificación explícita (`max_new_tokens=`, `temperature=`
   con 0 = greedy determinista, `top_p=`, `seed=`) y contabilidad de presupuesto de passes (ledger JSON `pass_record=`,
   512 generadas / 1.024 leídas; la llamada que excede el presupuesto se niega en voz alta sin consumir; el conteo
   solo se consume tras escribir el artefacto). El op mide además la surprisal por token de lo generado (un forward
   extra a T=1,0, la misma medida que `surprisal_probe`, con un test de consistencia entre ambas ops), y
   `model_after=<directorio>` genera el mismo prompt bajo el modelo editado y compara las dos continuaciones.
   `surprisal_probe` acepta el mismo `pass_record=` y consume una lectura por llamada. Medido en un modelo real:
   Qwen2.5-0.5B en CPU, prompt "The capital of France is" (5 tokens), greedy 16 tokens en 17,8 s: " Paris. It is the
   largest city in Europe and the second largest in the world", surprisal media generada 0,7708 nats; con
   `model_after=` en una sola llamada (15,6 s; los dos modelos se cargan en secuencia, uno cada vez) la misma
   perturbación ×1,05 de la capa 12 no cambia la continuación greedy (idéntica) pero mueve su surprisal media en
   +0,0017 nats; muestreo T=0,7 top_p=0,9 seed=7: " Paris. It is the largest city in Europe. The population of Paris
   is about", media generada 0,9267 nats. 13 tests nuevos en `tests/test_wsplang_round45_generate_probe.py`; el
   recuento de `tests/test_wsplang*.py` queda en 390 en verde y 1 saltado (391 recogidos, 114 subtests).
   Ronda 46 (2026-12-11): Sigma en streaming vía Welford, mejora del productor de la ronda 41 — el mismo op
   `activation_covariance` acepta `chunk_rows=` y/o `state=` y acumula (n, media, M2) trozo a trozo con la
   actualización por lotes de `LeaceFitter.update()` (EleutherAI concept-erasure; Reichel, arXiv:2605.00247),
   sin retener la matriz (n, d) entera y acumulable entre ficheros: el estado actualizado va incrustado en el
   propio `out=` y la llamada siguiente continúa con `state=<out= anterior>`. Un solo acumulador sirve a las
   dos semánticas (centrada M2/n, sin centrar M2/n + media·mediaᵀ, divisor poblacional n como en la ronda 41);
   sin los argumentos nuevos el camino batch queda intacto. Equivalencia medida: fixture 5.000×64 con
   desplazamiento de media 25, diferencia absoluta máxima frente a batch 1,1·10⁻¹¹ sin centrar y 1,7·10⁻¹⁴
   centrado (chunk_rows 1/7/128/100.000), acumulación en 5 ficheros 8,8·10⁻¹² / 1,6·10⁻¹⁴; memoria sobre
   40.000×256: pico trazado 133 MB (batch) frente a 4,4 MB (chunk_rows=128), con `peak_rows_held` en el
   artefacto. Activaciones reales (estados ocultos capa 12 de Qwen2.5-0.5B, 361×896): 1,1·10⁻¹³ sin centrar,
   6,4·10⁻¹² centrado, trazas idénticas y ‖PΣu‖ = 3,028·10⁻⁵ con la Sigma batch y con la de streaming.
   12 tests nuevos en `tests/test_wsplang_round46_streaming_sigma.py`; el recuento de `tests/test_wsplang*.py`
   queda en 402 en verde y 1 saltado (403 recogidos, 114 subtests).
   Ronda 47 (2026-12-11): edición de dirección dentro de un GGUF — `project_out`/`project_in` ganan backend
   GGUF (antes: rechazados en `--check` y `ok`/`unsupported_backend` sin escribir en `--run`), reutilizando
   `merge_deltas_gguf` (copia byte a byte, solo se reescribe el rango del tensor nombrado en su tipo
   almacenado; patrón `verify_unchanged` de takanori-ishikawa `direction_edit.py`). Tipos soportados
   F32/F16/BF16/Q8_0/Q6_K; cualquier otro falla en voz alta nombrándolo. El error realizado se mide por
   relectura (coseno, ratio de normas, error máximo por entrada, residuo de la componente) y lo no tocado
   se verifica byte-idéntico. Medido con pesos reales de Qwen2.5-0.5B (`blk.12.ffn_down.weight` 896×4864,
   dirección = vector singular dominante, α=1): F16 energía direccional 4,90044 → 0,00020 (coseno
   0,999999); Q8_0 → 0,00682 (coseno 0,99906, error relativo 0,043); Q6_K → 0,03636 (coseno 0,99197, error
   relativo 0,127, residuo de componente 0,0074). Sonda de perturbación, sin ganancia afirmada. 21 tests
   nuevos en `tests/test_wsplang_round47_gguf_direction_edit.py`; el recuento de `tests/test_wsplang*.py`
   queda en 423 en verde y 1 saltado (424 recogidos, 114 subtests).
   Ronda 48 (2026-12-12): proyección al espacio nulo de un delta (AlphaEdit, Fang et al.
   arXiv:2410.02355) — op nuevo `nullspace_project`, transformador de fichero de delta en el
   precedente de `discrete_edit` (experimental, `READ_ONLY_OPS`): `delta=` (d_out×d_in) y
   exactamente uno de `keys=` (muestras preservadas) o `covariance=` (Σ, la forma K₀K₀ᵀ, tal
   como la produce `activation_covariance`); el proyector ya existía en
   `engine/nullspace_write.py` pero solo dentro de `compile_knowledge`. Salida: delta
   proyectado como primera clave en float64, con nulidad del proyector, supervivencia del
   delta y perturbación sobre lo preservado antes/después medidos sobre el array escrito.
   Medido con claves reales de Qwen2.5-0.5B (entrada del MLP capa 12, 400 tokens de ajuste +
   179 held-out, delta sintético rango 8 al 1 % de ‖down_proj‖): `variance_keep=0,99` →
   rango preservado 333/4864, supervivencia 0,966, perturbación de ajuste ratio 0,129 pero
   held-out 0,362; `variance_keep=0,999` apenas mueve el held-out (0,347) — el límite es la
   cobertura del conjunto preservado, no el umbral; span completo (1,0) → ajuste a precisión
   de máquina (5,9·10⁻¹⁵), supervivencia 0,959. Sin afirmación de preservación de
   «conocimiento» más allá de la medida lineal. 12 tests nuevos en
   `tests/test_wsplang_round48_nullspace_project.py`; el recuento de `tests/test_wsplang*.py`
   queda en 435 en verde y 1 saltado (436 recogidos, 115 subtests).
   Ronda 49 (2026-12-12): composición de deltas sin interferencia (TIES, Yadav et al.
   arXiv:2306.01708; DARE, Yu et al. arXiv:2311.03099) — op nuevo `compose_deltas`,
   transformador de fichero de delta en el precedente de `discrete_edit`/`nullspace_project`
   (experimental, `READ_ONLY_OPS`); `compose_patches` ya componía parches columna v1.0
   (`orthogonal|sum`), pero los ficheros de delta solo se podían sumar a lo bruto, cancelando
   los conflictos de signo. `deltas=<f1,f2,...>`, `method=sum|mean|ties|dare` (def. `ties`),
   `density=`/`drop=`/`seed=`/`weights=` explícitos; salida: delta compuesto como primera
   clave en float64, con tasa de conflicto de signo, fracciones conservada/superviviente,
   coseno contra cada entrada y ratio de normas frente a la suma ingenua medidos sobre el
   array escrito. Fixture con conflicto plantado (+1,0/−0,9): suma ingenua +0,101, TIES
   `density=0,5` recupera +1,001; sin conflicto, TIES a `density=1,0` es la media disjunta
   exacta; DARE determinista por semilla y E[compuesto] = suma verificado sobre 200
   semillas. Medido con dos deltas reales sobre `down_proj` capa 12 de Qwen2.5-0.5B
   (896×4864; 0,05·W norma 1,9375 y −u(uᵀW) norma 4,9004, coseno entre deltas −0,1264):
   conflicto de signo por entrada 0,5150 pese a la casi ortogonalidad; TIES `density=0,2`
   → superviviente 0,354, ratio de normas 1,0044, coseno contra el delta dominante 0,9377
   (suma: 0,9243); DARE `drop=0,9` en una tirada infla la norma ×3,36 y el coseno cae a
   0,076/0,288 — la esperanza se cumple sobre semillas, la varianza manda a escala de un
   tensor. Sin ganancia afirmada. 12 tests nuevos en
   `tests/test_wsplang_round49_compose_deltas.py`; el recuento de `tests/test_wsplang*.py`
   queda en 447 en verde y 1 saltado (448 recogidos, 116 subtests).
   Ronda 50 (2026-12-12): comprobaciones espectrales en GGUF — el hueco declarado al cerrar
   la ronda 47. `spectral_decay`, `spectral_audit` (con aserciones), `assert_weyl` y
   `assert_davis_kahan` eran rechazados en `--check` sobre GGUF; en `--run` las aserciones
   lanzaban `NotImplementedError` y el audit sin aserciones y el decay devolvían `ok` sin
   calcular ni escribir nada, con `model=` ignorado en silencio incluso si no existía.
   Ahora los cuatro corren en GGUF con las mismas matemáticas que en SafeTensors sobre el
   tensor decodificado de su tipo almacenado (F32/F16/BF16/Q8_0/Q6_K; otro tipo falla
   nombrándolo): `spectral_decay` escribe como la ronda 47 (copia byte a byte, solo el
   rango del tensor, verificación de bytes intactos, ratio realizado por relectura) y los
   otros tres pasan a `READ_ONLY_OPS` (nunca escribieron pesos; la tabla de ops se corrige).
   Medido sobre `down_proj` capa 12 real de Qwen2.5-0.5B (896×4864, σ₁ = 4,900440, gap
   1,757906): deriva espectral máxima (16 primeros σ, SVD exacta) 0 en F16 (la fuente bf16
   cabe exacta), 0,000217 en Q8_0 y 0,000883 en Q6_K, dos órdenes bajo el error por entrada
   (0,00576/0,01882); veredictos idénticos en SafeTensors y los tres GGUF (margen Weyl
   ≈ 0,04493 en todos); decay 0,9 realizado 0,900004/0,899997/0,899966. Sin ganancia
   afirmada. 24 tests nuevos en `tests/test_wsplang_round50_gguf_spectral.py` y el test
   GGUF de la ronda 38 actualizado; el recuento de `tests/test_wsplang*.py` queda en 471
   en verde y 1 saltado (472 recogidos, 116 subtests).
   Ronda 51 (2026-12-12): puerta de retención para un candidato de edición — candidato 1 de
   la búsqueda del 2026-12-12 (DriveSurgeon arXiv:2612.16385, UnWSP, Patient World Models).
   Las sondas medían un texto antes/después pero nada condicionaba la aceptación a las
   entradas donde no se pidió cambio: en el Qwen2.5-0.5B perturbado el delta medio de un
   pool de 12 textos era −0,0008 nats mientras 4 degradaban (peor +0,0404). Op nuevo
   `retention_gate` (experimental, `READ_ONLY_OPS`): `model=`/`model_after=` locales,
   `target=`/`retention=` un texto por línea, `max_retention_delta=` obligatorio y
   opcionales `max_retention_item_delta=`/`min_target_improvement=`; veredicto fallido
   escribe el artefacto, consume el ledger (una lectura por texto) y detiene el programa
   (`guard_failed`). Medido en el modelo real (objetivo 4 textos factuales, retención 8
   ordinarios): delta objetivo −0,0016, delta medio de retención −0,0003, peor texto
   +0,0404 — la puerta pasa por media incluso con umbral 0 y falla al añadir el umbral por
   texto 0,01, que es el fallo que la referencia describe. Sin ganancia afirmada. 14 tests
   nuevos en `tests/test_wsplang_round51_retention_gate.py`; el recuento de
   `tests/test_wsplang*.py` queda en 485 en verde y 1 saltado (486 recogidos, 117 subtests).
   Ronda 52 (2026-12-13): expansión MoE top-k con calibración token-α — candidato aprobado
   por Antonio tras los posts de X de ferosa888/AgentSparko. «Watch Your Norms» (EMNLP
   2026) Eq. 4: al activar r expertos por token en vez del k_train de entrenamiento, los
   pesos renormalizados del enrutador se multiplican por α = Σ p(top-r) / Σ p(top-k_train)
   para que la norma residual no derive; planteado para reducir k=8→4 e invertido por la
   comunidad a ampliar k=8→16 sin reentrenar (cifras suyas, no afirmadas; issue SGLang
   57122). Ninguna op podía expresar el cambio y editar `config.json` a mano no tiene
   guardas (config denso o top_k > num_experts aceptados en silencio). Op nuevo
   `moe_topk_calibrate` (experimental, `READ_ONLY_OPS`): detecta los campos MoE reales de
   HF (`num_experts`/`num_local_experts`/`n_routed_experts` + `num_experts_per_tok`,
   también bajo `text_config`; denso o ambiguo falla nombrando los campos), copia el
   directorio entero a un `out=` nuevo y reescribe solo `config.json` con el nuevo top-k y
   la calibración registrada (`moe_topk_norm_calibration`, k_train original), verificado
   por relectura y byte-identidad del resto; entrada nunca sobrescrita, `out=` existente
   rechazado, GGUF declarado faltante (la metadata no se puede reescribir con los
   escritores byte a byte). Matemáticas α como librería testeada en
   `engine/moe_topk_calibrate.py`. Medido en enrutador sintético (E=128, d=256, 4.000
   tokens, k_train=8): ratio de norma de salida sin calibrar → con token-α: r=4,
   1,2407 → 0,9556; r=16, 0,8379 → 1,0225; r=32, 0,7347 → 1,0314; α=1 exacto en r=k_train.
   Sin ganancia afirmada: falta validación en un MoE real y soporte del motor de servicio.
   13 tests nuevos en `tests/test_wsplang_round52_moe_topk.py`; el recuento de
   `tests/test_wsplang*.py` queda en 498 en verde y 1 saltado (499 recogidos, 118 subtests).
   Ronda 53 (2026-12-13): mapeo de activaciones entre modelos con cap de la dirección
   atípica (Plato's Key, Latent One) — candidato encolado por Antonio («como tú veas»).
   Su rotación Qwen3-8B→1.7B tenía una dirección 12.551× más fuerte que cualquier otra,
   fijada por 8/155 hechos con normas >100× y sin transportar respuestas; limitarla al
   tamaño de la siguiente mejoró la transferencia 23,3 → 25,6/34. Ninguna op podía
   ajustar un mapa donante→receptor desde dumps emparejados. Op nuevo `activation_map`
   (experimental, `READ_ONLY_OPS`): dumps `donor=`/`recipient=` emparejados por fila,
   centrado por medianas del ajuste, rotación de Procrustes de la covarianza cruzada con
   `basis_dim=` opcional, espectro con ratios de dominancia y leverage por fila, y
   `cap_multiple=` que atenúa ganancias dominantes $g_i=\min(1, m \cdot s_{i+1}/s_i)$;
   residuales held-out (cada quinta fila) sin cap y con cap, más referencia de mínimos
   cuadrados. Matemáticas en `engine/activation_map.py`. Medido: sintético con 6 filas
   plantadas >100×, dominancia 144,4×, las plantadas son las de mayor leverage, held-out
   0,3482 → 0,3164 con cap ×1; real (dump Qwen2.5-0.5B capa 12, 361×896, mitades
   448/448): la fila 0 tiene norma 1631 frente a mediana 15,56 y retiene el 99,99 % de
   la energía de la dirección dominante, dominancia 204,6×, held-out 0,9191 → 0,9055.
   Sin ganancia afirmada: faltan parcheo en vivo en el harness, extracción en el
   lenguaje y validación entre dos modelos reales. 12 tests nuevos en
   `tests/test_wsplang_round53_activation_map.py`; el recuento de
   `tests/test_wsplang*.py` queda en 510 en verde y 1 saltado (511 recogidos, 119 subtests).
   Ronda 54 (2026-12-13): puerta condicional de un delta de bajo rango (ALTER, Learn
   Then Edit, arXiv:2612.16706) — candidato 2 de la búsqueda del 2026-12-12. Su programa
   sin gradientes mantiene el delta trasplantado activo en la tarea nueva y lo suprime en
   la antigua, recortando el olvido 88–94 % en su protocolo (cifras suyas, no afirmadas).
   Había preservación geométrica (ronda 48), composición (49) y medición de retención
   (51), pero nada condicional: sin puerta, una escritura de rango 1 perturba las claves
   antiguas al 0,908× de su efecto en las nuevas. Op nuevo `delta_gate` (experimental,
   `READ_ONLY_OPS`): `delta=` en la convención de `compose_deltas`, dumps `new=`/`old=`
   de claves, dirección de puerta = diferencia de medianas de clase normalizada,
   $g(x)=\sigma((w\cdot x-\text{threshold})/\text{temperature})$, held-out cada quinta
   fila con AUC, precisión, perturbación sin/con puerta por clase y barrido de umbral;
   artefacto `.npz` con `gate_direction` primero y el delta dentro: la especificación
   completa del delta con puerta. Matemáticas en `engine/delta_gate.py`. Medido:
   sintético de dos tareas (300+300 claves), AUC held-out 0,9733, efecto retenido en lo
   nuevo 0,9268 y residual en lo antiguo 0,0551; ilustración real (estados ocultos capa
   12 de Qwen2.5-0.5B, 40 prompts de capitales frente a 40 frases ordinarias): AUC
   1,0000, retenido 0,9816, residual 0,0296. Sin reducción del olvido afirmada: falta la
   aplicación por entrada en el motor de servicio. 12 tests nuevos en
   `tests/test_wsplang_round54_delta_gate.py`; el recuento de
   `tests/test_wsplang*.py` queda en 522 en verde y 1 saltado (523 recogidos, 120 subtests).
   Ronda 55 (2026-12-13): evaluación pareada con control aleatorio del mismo tamaño —
   candidato 3 de la búsqueda del 2026-12-12 («Can Weight-Space Programming Misalign
   LLMs?», arXiv:2612.15908: ninguna edición fue gratuita donde el objetivo estaba
   ausente y 1 de 36 controles aleatorios produjo el efecto, en un solo prompt; cifras
   suyas, no afirmadas). `retention_gate` medía la mitad pareada sin distribución de
   control. Op nuevo `paired_eval` (experimental, `READ_ONLY_OPS`): detecta los tensores
   que difieren entre `model=` y `model_after=` por comparación exacta SafeTensors,
   construye `random_controls=N` deltas gaussianos sobre exactamente esos tensores con
   la norma de Frobenius del delta real en cada uno (`seed=` reproducible), los aplica
   al modelo base en memoria restaurando originales, y reporta por conjunto target/
   retention el delta medio real, fracción mejorada, peor delta y dónde cae la media
   real frente a las medias de control (percentil, $z$); ledger $(2+N)$ lecturas por
   texto. Matemáticas en `engine/paired_eval.py`. Medido (Qwen2.5-0.5B frente a su
   copia perturbada, un tensor cambiado de 290, $\|\Delta W\|_F=1{,}9375$, pool
   4+8, 8 controles): target −0,0016 nats frente a controles −0,0008 ± 0,0036,
   percentil 0,375 — indistinguible de un control aleatorio; retention −0,0003 frente
   a controles −0,0053 ± 0,0019, percentil 1,0, $z=+2{,}61$ — la edición real sale
   peor que los 8 controles, así que un delta medio casi cero no era gratis. Sin
   ganancia afirmada. 13 tests nuevos en
   `tests/test_wsplang_round55_paired_eval.py`; el recuento de
   `tests/test_wsplang*.py` queda en 535 en verde y 1 saltado (536 recogidos, 121 subtests).
   Ronda 56 (2026-12-13): servir el delta con puerta por entrada, tres brazos —
   cierra el hueco declarado en la ronda 54 (el artefacto de `delta_gate` lo escribía
   una op y no lo leía ninguna). Op nuevo `gated_delta_eval` (experimental,
   `READ_ONLY_OPS`): carga el artefacto (`gate=`), engancha el hook de servicio
   (`engine/gated_delta.py`) al lineal nombrado por `tensor=` y añade
   $g(x)\,\Delta W x$ a su salida, con $g$ por posición de token desde la entrada del
   lineal; puerta forzada a 0 reproduce la base exactamente y a 1 el delta sin puerta
   exactamente. Mide surprisal de target/retention en tres brazos (base, sin puerta,
   con puerta) más controles aleatorios de la misma norma servidos por el hook
   idéntico; ledger $(3+N)$ lecturas por texto. Regla pre-registrada: solo se afirma
   reducción del olvido si retention con puerta bate al brazo sin puerta y a la media
   de controles. Medido (Qwen2.5-0.5B, delta = perturbación ×1,05 del `down_proj` de
   capa 12, puerta ajustada sobre entradas reales de ese lineal, 40+40 textos de
   ajuste y 20+20 disjuntos de evaluación, 8 controles): AUC held-out del ajuste
   1,0000 y por token en evaluación 0,9971; puerta media aplicada 0,5428 en target y
   0,0325 en retention. Target: sin puerta +0,0146 nats, con puerta −0,0090,
   controles −0,0079 ± 0,0104 (percentil 0,5, indistinguible de aleatorio).
   Retention: sin puerta +0,0149, con puerta +0,0014 — el coste lateral cae a una
   décima parte —, pero controles −0,0027 ± 0,0061 (percentil 0,75): la segunda
   comparación no se cumple y **no se afirma reducción del olvido**, tal como manda la
   regla. 13 tests nuevos en `tests/test_wsplang_round56_gated_delta_eval.py`; el
   recuento de `tests/test_wsplang*.py` queda en 548 en verde y 1 saltado (549
   recogidos, 122 subtests).
   Ronda 57 (2026-12-13): tres brazos con un delta real, sin op nuevo —
   construcción direccional de rango 1 (`engine/directional_delta.py`,
   $\Delta W = \text{dosis} \cdot v k^\top/(k \cdot k)$ sobre el `down_proj` de
   capa 12, sin gradiente) con regla de dosis declarada sobre textos de ajuste:
   las dosis positivas empeoran el target en ambas construcciones (contraste de
   salidas y unembedding de respuestas); califica unembedding a dosis −1
   (ajuste target −0,0203, retention −0,0072, $\|\Delta W\|_F=0{,}1823$). Medido
   (puerta como en la 56, evaluación disjunta 20+20, 8 controles): target sin
   puerta −0,0205 nats frente a controles −0,0001 ± 0,0046 (percentil 0,0,
   $z=-4{,}41$) — el delta es real — y con puerta −0,0266 ($z=-5{,}72$);
   retention sin puerta −0,0013 (ya mejora, no hay olvido que recortar), con
   puerta +0,0025 frente a controles −0,0015 ± 0,0020 (percentil 1,0): la regla
   pre-registrada no se cumple y **no se afirma reducción del olvido**. La puerta
   concentra el efecto en el target; la afirmación de preservación necesita un
   delta con coste lateral real. 7 tests nuevos en
   `tests/test_wsplang_round57_directional_delta.py`; el recuento de
   `tests/test_wsplang*.py` queda en 555 en verde y 1 saltado (556 recogidos,
   122 subtests).
   Ronda 58 (2026-12-13): tres brazos con un delta de edición de hechos, sin op
   nuevo — el ingrediente que faltaba tras las rondas 56-57: ganancia en el
   objetivo y coste lateral real a la vez. Imprint multiclave estilo MEMIT
   (`engine/fact_edit_delta.py`, $\Delta W = V^\top (K K^\top + \lambda I)^{-1} K$
   sobre el `down_proj` de capa 12, sin gradiente; una fila del sistema por
   hecho, la localidad de la tabla dispersa de arXiv:2611.22055 aproximada en un
   lineal denso) enseñando segundas ciudades como capitales en 40 países de
   ajuste, con regla de dosis declarada sobre textos de ajuste que exige coste
   de retention **sobre** un suelo ($\ge 0{,}01$ nats), no bajo un techo: califica
   $s=2$ (ajuste target −0,1380, retention +0,0134, $\|\Delta W\|_F=9{,}863$).
   Las construcciones de rango 1 y las claves de último token no llevaron ambas
   cosas en ajuste. Medido (puerta como en la 56, evaluación disjunta 20+20 con
   países fuera del ajuste, 8 controles): target sin puerta −0,0890 nats frente
   a controles −0,0130 ± 0,0261 (percentil 0,0, $z=-2{,}91$) y con puerta
   −0,0821 ($z=-2{,}65$, conserva el 92% de la ganancia); retention sin puerta
   +0,0095 (peor texto +0,1712), con puerta −0,0055, controles +0,0019 ± 0,0134
   (percentil 0,375). La regla pre-registrada se cumple por primera vez en la
   línea ALTER y **se afirma reducción del olvido en este montaje**, con los
   matices declarados: percentil frente a controles no extremo, norma del delta
   grande (un cuarto de la del lineal), una sola plantilla de hecho y surprisal,
   no precisión de tarea. 6 tests nuevos en
   `tests/test_wsplang_round58_fact_edit_delta.py`; el recuento de
   `tests/test_wsplang*.py` queda en 561 en verde y 1 saltado (562 recogidos,
   122 subtests).
   Ronda 59 (2026-12-14): repertorio inmunitario y selección clonal (roadmap
   §20.5.1), sin op nuevo. 64 deltas candidatos para la tarea de la 58
   recombinando piezas de ajuste (ridge, subconjuntos de claves, variantes de
   valor, rango 1, recombinaciones, signos), igualados en norma a la del delta
   directo (9,863); selección solo en ajuste con veto de tolerancia (retention
   $\le 0{,}02$; rechazó 26/64, incluido el mejor target de ajuste). Seleccionado
   `imprint_r0.3` (ajuste −0,1922/+0,0069 frente a directa −0,1380/+0,0134).
   Evaluación disjunta 20+20, 8 controles: seleccionado target sin puerta
   −0,1428 (percentil 0,0, $z=-4{,}97$), con puerta −0,1512; directa −0,0890.
   Retention del seleccionado sin puerta −0,0187 y con puerta +0,0047 (sin
   olvido que recortar, la puerta la empeora). **Puerta del roadmap positiva**:
   bate al mejor control y a la construcción directa; la analogía no se retira.
   Presión de selección declarada: brecha ajuste→eval +0,0494 (la directa
   +0,0490) y un repertorio gaussiano de 64 con la misma regla manufactura un
   ganador de eval −0,0618, así que la ventaja del repertorio recombinado es
   −0,1428 frente a −0,0618; y el ganador es un imprint con otro ridge
   reescalado, no una forma nueva. 6 tests nuevos en
   `tests/test_wsplang_round59_repertoire_select.py`; el recuento de
   `tests/test_wsplang*.py` queda en 567 en verde y 1 saltado (568 recogidos,
   122 subtests).
   Ronda 61 (2026-12-14): réplica de la 58 en aciertos reales sobre preguntas
   selladas (tarea 2 de Antonio), sin op nuevo; sellado por SHA-256, elección
   forzada y regla de veredicto en `engine/sealed_accuracy.py`. Conjuntos
   congelados antes de cargar el modelo: target 40 países fuera de ajuste,
   evaluación y puerta de la 58 (correcta = segunda ciudad, incorrecta =
   capital verdadera; SHA-256 `c98c03ee…`), retention 40 preguntas factuales
   ordinarias (SHA-256 `b5e460c2…`). Acierto = log-probabilidad media por
   token de la respuesta, gana la estrictamente mayor. Regla pre-declarada:
   target con puerta $\ge$ base +4/40 y sobre la media de 8 controles de la
   misma norma, y retention con puerta $\ge$ sin puerta y $\le$ 2/40 de
   pérdida frente a base. Medidas: target base 5/40, sin puerta 5/40, con
   puerta 5/40, controles 4,88/40; retention base 38/40, sin puerta 37/40,
   con puerta 38/40, controles 38,12/40. **Veredicto negativo**: retention se
   cumple, target no — la edición no mueve ni un acierto hacia la respuesta
   enseñada en países sellados, y el margen medio target ni se acerca
   (−1,9371 base → −1,9920 con puerta). La réplica de surprisal sobre los
   textos de la 58 es idéntica cifra a cifra (target −0,0890/−0,0821,
   retention +0,0095/−0,0055): la afirmación de la 58 sobrevive como
   surprisal, no como aciertos; bajar la surprisal absoluta de la frase
   enseñada no es hacerla ganar frente a la capital verdadera. 7 tests
   nuevos en `tests/test_wsplang_round61_sealed_accuracy.py`; el recuento de
   `tests/test_wsplang*.py` queda en 574 en verde y 1 saltado (575 recogidos,
   122 subtests).
   Ronda 62 (2026-12-14): protección condicional como pesos permanentes
   (tarea 3 de Antonio; roadmap §20.5.3), sin op nuevo; construcción y
   veredicto en `engine/permanent_delta.py`. Reparación algebraica ridge
   $P x \approx g(x)\,\Delta W x$ ajustada solo en activaciones de ajuste de
   la ronda 58 (598 filas, `ridge_fraction=0,01`, $\|P\|_F=8{,}287$ frente a
   $\|\Delta W\|_F=9{,}863$), escrita con la vía guardada del árbol
   (`engine/wsplpatch.py`: parche ligado por hash, directorio nuevo,
   rollback exacto verificado; `engine/guarded_write.py` vive en el PR #153
   y no está en el árbol). Relectura: delta de norma 8,2721, desviación
   máxima 0,000968 por redondeo bf16, otros 289 tensores byte-idénticos.
   Evaluación disjunta 20+20, 8 controles de la norma de $P$: permanente
   escrito target −0,0834 (hook −0,0825, sin puerta −0,0847) pero retention
   +0,0120, peor que sin puerta (+0,0103) y que los controles (+0,0015,
   percentil 0,625). En ajuste parecía funcionar (retention +0,0019 frente a
   hook −0,0006); fuera del manifold de ajuste, el mapa lineal no hereda el
   silencio condicional del hook, aunque sí la ganancia target. Error de
   aproximación RMS relativo: ajuste 0,0707/0,2479, evaluación
   0,2216/10,0642 (target/retention). Regresión sellada 61 (conjuntos
   vistos): permanente 6/40 target, 38/40 retention. **Veredicto negativo**
   bajo la regla pre-declarada; la reparación por espacio nulo queda como
   diagnóstico de ajuste sin evaluar (−0,1520/+0,0006). 8 tests nuevos en
   `tests/test_wsplang_round62_permanent_delta.py`; el recuento de
   `tests/test_wsplang*.py` queda en 582 en verde y 1 saltado (583 recogidos,
   122 subtests).
   Ronda 63 (2026-12-14): índice disperso de hechos sobre el modelo
   congelado (roadmap §20.5.5, hipocampo), sin op nuevo; selección dura
   top-1, umbral, corrección por fila y localidad en
   `engine/sparse_fact_index.py`. 40 filas de ajuste, clave = entrada
   media del `down_proj` capa 12 del prompt, corrección rango 1 por fila
   aplicada sola en segunda pasada; bajo el umbral (0,6906, solo de
   ajuste) el resultado es la base exactamente. Dosis 4 por regla de
   ajuste leave-one-out (−0,0571). Evaluación disjunta 20+20: selección
   target 20/20, retention 0/20 (delta +0,0000 exacto), pero target
   −0,0014 nats frente al hook con puerta −0,0825: la ganancia de ajuste
   no generaliza y la selección se concentra en pocas filas de plantilla.
   Regresión sellada 61 (vista): target 8/40, margen −1,6568 (hook 5/40),
   retention 38/40 idéntica a la base. Localidad: borrar las filas más
   seleccionadas cambia 1, 1, 1 y 0 respuestas selladas de 80 (media
   0,75, puerta ~una cumplida), aunque cambian hasta 4 textos de
   evaluación de 40. **Veredicto negativo** bajo la puerta pre-declarada:
   retention y localidad sí, target no; es maquinaria de servir, no
   pesos permanentes. 8 tests nuevos en
   `tests/test_wsplang_round63_sparse_fact_index.py`; el recuento de
   `tests/test_wsplang*.py` queda en 590 en verde y 1 saltado (591
   recogidos, 122 subtests).
   Ronda 64 (2026-12-14): capa de marcas epigenéticas sobre pesos
   congelados (roadmap §20.5.2), sin op nuevo; parametrización, ajuste
   cerrado y veredicto en `engine/epigenetic_marks.py`.
   $y=(1+o)\odot(W((1+m)\odot x))+b$ sobre `down_proj` capa 12: 6656
   marcas (4864+896+896) frente a 4.358.144 pesos (0,15 %), ajustadas
   por mínimos cuadrados ridge en forma cerrada solo en activaciones
   de ajuste, sin gradiente. Exploración solo en ajuste: toda variante
   deja residual $\ge 0{,}92$ en claves de hecho; ganancias de entrada
   y combinada empeoran el target de ajuste (+0,0090 y +0,0101 a
   escala 1); solo ganan salida+sesgo (−0,0060 a escala 2) y sesgo
   solo (−0,0201 a escala 4), y ninguna escala alcanza la regla
   pre-declarada (ganancia $\ge 0{,}05$): la capa ya falla en ajuste.
   Evaluación disjunta 20+20: marcas −0,0073/−0,0009, con puerta
   −0,0080/−0,0003; sesgo solo −0,0196/+0,0090, con puerta
   −0,0237/−0,0009; delta completo −0,0847/+0,0103; controles de la
   norma de las marcas +0,0019. Localidad: las marcas mueven 19/20
   textos de retention y el sesgo 20/20. Sellado 61 (visto): marcas
   5/40, sesgo solo 9/40 target pero 37/40 retention. **Veredicto
   negativo** bajo la puerta del roadmap (ganancia 9 % y 23 % de la
   completa, no $\ge$ 80 %): la capa se descarta como sustituta del
   delta denso y la analogía se retira en esta forma; lo único que
   funciona un poco, el sesgo constante, es lo contrario de la
   localidad prometida. 8 tests nuevos en
   `tests/test_wsplang_round64_epigenetic_marks.py`; el recuento de
   `tests/test_wsplang*.py` queda en 598 en verde y 1 saltado (599
   recogidos, 122 subtests).
   Ronda 65 (2026-12-14): el primer organismo (roadmap sección 21,
   prioridad de Antonio), sin op nuevo; `engine/seed_organism.py`:
   membrana, hambre que crece, comer sacia, daño duele, huella de
   cada interacción, curiosidad por lo no probado. Niveles de mundo
   crecientes, 1000 pasos, 10 semillas: nivel 1 sobrevive 9/10,
   132,7 comidas, pasos por comida 8,4 → 6,3; nivel 2, 7/10 y
   13,6 → 11,0; nivel 3, 8/10 y 8,1 → 6,4; al azar muere casi
   siempre. El reflejo sin memoria come más sin peligro (166) pero
   se hace mucho más daño en el nivel 4 (83,5 dolores frente a 8,9);
   ahí el organismo sobrevive solo 4/10 y en el 5, olor mentiroso,
   1/10: se rompe. **Veredicto positivo en lo simple**, roto en lo
   difícil, declarado; no es inteligencia ni lenguaje, es observar,
   interactuar, aprender y repetir. 8 tests nuevos en
   `tests/test_wsplang_round65_seed_organism.py`; el recuento de
   `tests/test_wsplang*.py` queda en 606 en verde y 1 saltado (607
   recogidos, 122 subtests).
   Ronda 66 (2026-12-14): el hambre enseña a arriesgar (roadmap
   secciones 21 y 21.5), sin op nuevo; `HungryOrganism` en
   `engine/seed_organism.py`: con hambre, el olor tira más fuerte
   (moverse hacia el olor suma hambre × 0,1); saciado manda la
   huella, hambriento manda la nariz. El tirón es un rasgo
   heredable y mutable (`smell_pull`, `mutate()`), para que pueda
   evolucionar adaptativamente; selección aún no. Primera forma (dolor pesa en
   proporción a lo saciado) declarada matemáticamente inerte: cifras
   idénticas a la 65. Mismos mundos y semillas: niveles 1-3 sobrevive
   10/10 y come 154,8 / 152,6 / 155,1; nivel 4 sobrevive 10/10 y
   come 135,1 (65: 4/10 y 24,5) pero con 63,6 dolores (reflejo
   83,5); nivel 5 sobrevive 8/10 y come 29,8 (65: 1/10 y 10,3).
   Cuartos de pasos por comida planos junto al peligro (7,5 → 7,5):
   la supervivencia la compra el tirón del olor, no aprender mejor.
   **Veredicto parcial, no positivo** bajo la puerta pre-declarada:
   todo se cumple salvo dolores del nivel 4 ≤25. Vive donde se
   rompía, a precio casi de reflejo. 8 tests nuevos en
   `tests/test_wsplang_round66_hungry_organism.py`; el recuento de
   `tests/test_wsplang*.py` queda en 614 en verde y 1 saltado (615
   recogidos, 122 subtests).
   Ronda 67 (2026-12-14): el algoritmo básico ganador de los 30
   verificados entra en la librería, `GradientOrganism`: comparar
   ahora con antes, repite si te acercaste, gira si te alejaste,
   huye del peligro; rasgos mutables. Mundos 1-5: sobrevive 50/50,
   629,0 comidas en total, 0 dolores (la 66: 48/50 con 63,6 dolores
   en el nivel 4). Mundo nuevo sin dirección de olor, solo
   intensidad que cambia de escala ×10 y ×0,1: olor absoluto 0/10;
   gradiente de un paso 4/10 y 30,7 comidas; con nivel interno tipo
   metilación 5/10 pero 22,4 comidas. **Veredicto: positivo en el
   ganador, negativo en la metilación**, que queda retirada como
   defecto; quitar la dirección cuesta mucho, declarado. 8 tests
   nuevos en `tests/test_wsplang_round67_gradient_organism.py`; el
   recuento de `tests/test_wsplang*.py` queda en 622 en verde y 1
   saltado (623 recogidos, 122 subtests).
   Ronda 68 (2026-12-14): selección sobre rasgos mutables. Cinco
   rasgos heredables (cuánto tira el olor, cuánto huye, cuánto
   persiste, adaptación, banda muerta), población de 16, 20
   generaciones, 30.720 vidas en cuatro escenarios con controles
   selección-sin-mutación y mutación-sin-selección. Donde el olor
   miente su tirón cae a 0,03; donde dice la verdad sube a 0,78,
   fuera del rango inicial; en intensidad arriesgar compra
   supervivencia 0,99 frente a 0,57 del estático. **Veredicto
   parcial**: en el mundo que cambia la evolución solo supera en
   1 % a la selección sin mutación (puerta: 10 %); seleccionar
   hace casi todo el trabajo en 20 generaciones y mutar solo
   deriva. 6 tests nuevos en
   `tests/test_wsplang_round68_evolution.py`.
   Ronda 69 (2026-12-14): primer nano LLM de la semilla,
   `engine/nano_store.py`: conteos podados int8 de contextos hasta
   3 atrás más capa de reglas editables, predice solo desde el
   almacén, regla escrita con evidencia y borrada si el mundo la
   desmiente, edición manual local. 1980 pruebas en 8 familias de
   mundo: sorpresa estructurada 1,064 bits (memoria completa
   0,971, reglas solas 1,496), azar 3,381 sin inventar orden,
   1525 bytes media por mundo, edición 100 % éxito y 0 daño en
   360 ediciones. **Veredicto parcial**: no cumple sorpresa
   ≤ completa +0,05, bytes ≤1500 ni volver al mundo A tras el
   cambio dentro de +0,10; el mundo que cambia pide contexto más
   largo o poda más lista. 8 tests nuevos en
   `tests/test_wsplang_round69_nano_store.py`.
   Ronda 70 (2026-12-14): almacen dormido, `engine/nano_dormant.py`:
   la regla desmentida no se borra, duerme con su firma de contexto
   (longitud >=2) y vota al 50 % si el par vuelve; bytes dormidos
   contados. 3000 pruebas, protocolo de la 69 mas vuelta verdadera:
   sorpresa estructurada 1,064 identica al nano 69, bytes 1372,
   edicion 100 % y 0 dano, pero volver a A 4,323 frente a 3,648 de
   memoria completa. **Veredicto negativo bajo la puerta**: la
   analogia dormida se retira en esta forma; la vuelta verdadera ya
   la recordaba la memoria activa (0,162 bits) y el coste real es la
   confianza erronea cuando la familia vuelve con otra ley (5,58
   bits). Siguiente: decaimiento de conteos o reinicio por sorpresa.
   7 tests nuevos en `tests/test_wsplang_round70_dormant_store.py`.
   Ronda 71 (2026-12-14): olvido que cura,
   `engine/nano_forgetting.py`: decaimiento por fila con techo 32
   y reinicio por sorpresa sostenida armado tras madurez de 200
   simbolos, ediciones manuales conservadas. 3619 pruebas,
   protocolo 69/70 con vuelta viva precuencial: sorpresa
   estructurada 1,048 bits (nano 69: 1,064), bytes 1294, edicion
   100 % y 0 dano. Vuelta viva con otra ley 0,559 frente a 0,461
   de memoria completa (dentro de +0,10) y 0,903 del nano 69;
   vuelta verdadera viva 0,522 frente a 0,146; azar 3,482.
   **Veredicto parcial bajo la puerta**: olvidar cura el cambio
   de ley y cuesta la vuelta verdadera y el azar. Siguiente:
   olvido selectivo. 7 tests nuevos en
   `tests/test_wsplang_round71_nano_forgetting.py`.
   Ronda 72 (2026-12-14): olvido selectivo,
   `engine/nano_selective.py`: solo decae lo desmentido (fila segura
   contradicha se parte por la mitad, regla desmentida pierde la
   mitad de su confianza; lo no contradicho se conserva, ediciones
   manuales no decaen). 4319 pruebas, protocolo 69-71 con vuelta
   viva: sorpresa estructurada 1,032 bits (nano 69: 1,064), azar
   3,381 sin inventar orden, bytes 1349, edicion 100 % y 0 dano.
   Vuelta viva con otra ley 0,665 frente a 0,461 de memoria
   completa (olvido 71: 0,559, nano 69: 0,903); vuelta verdadera
   0,248 frente a 0,146 (puerta 0,246). **Veredicto parcial bajo la
   puerta**: cura sin afilar el azar y casi conserva la vuelta
   verdadera, pero adapta mas despacio que el reinicio porque lo
   mezclado de dos epocas ya no es seguro y no decae. Siguiente:
   decaer lo mezclado cuando la sorpresa se sostiene en ese
   contexto. 7 tests nuevos en
   `tests/test_wsplang_round72_nano_selective.py`.
   Ronda 73 (2026-12-14): decaer lo mezclado sostenido,
   `engine/nano_sustained.py`: fila mezclada (soporte >=20,
   precision en [0,5, 0,8)) contradicha en racha >=2 en ese
   contexto parte por la mitad solo el conteo del simbolo
   anunciado; la otra epoca se conserva y una confirmacion
   reinicia la racha. 4319 pruebas, protocolo 69-72 con vuelta
   viva: sorpresa estructurada 1,032 bits, azar 3,381 sin
   inventar orden, bytes 1349, edicion 100 % y 0 dano. Vuelta
   verdadera 0,220 frente a 0,146 de memoria completa (puerta
   0,246: cumple); vuelta con otra ley 0,629 frente a 0,461
   (puerta 0,561: no cumple; selectivo 72: 0,665, olvido 71:
   0,559). **Veredicto parcial bajo la puerta**: las dos vueltas
   se mueven en la direccion pedida pero adaptar sigue lento.
   Siguiente: decaer mas fuerte al crecer la racha, o confianza
   de fila sin tocar conteos. 8 tests nuevos en
   `tests/test_wsplang_round73_nano_sustained.py`.
   Ronda 74 (2026-12-14): decaer mas fuerte con la racha o
   confianza de fila, `engine/nano_adaptive.py`, las dos vias de
   la 73 como brazos con atribucion. 4979 pruebas, protocolo
   69-73 con vuelta viva: candidato confianza estructurada
   1,017 bits, azar 3,381, bytes 1428 con la confianza contada,
   edicion 100 % y 0 dano; familia cambio 0,502 frente a 0,595
   del sostenido. Pero vuelta viva con otra ley 0,671 (puerta
   0,561; sostenido 0,629) y verdadera 0,272 (puerta 0,246).
   Fuerte apenas mueve (0,626 / 0,216), ambos igual (0,628 /
   0,218). **Veredicto negativo bajo la puerta** para el
   candidato, y ninguna via pasa: bajar el voto no sustituye a
   decaer conteos viviendo la vuelta, y mas fuerza sobre el
   mismo conteo no era el cuello. Siguiente: atacar la mezcla
   de longitudes o reinicio selectivo por contexto. 8 tests
   nuevos en `tests/test_wsplang_round74_nano_adaptive.py`.
   Ronda 75 (2026-12-14): confianza por longitud,
   `engine/nano_length.py`, atacar la mezcla de longitudes de la
   74: las miradas largas (2 y 3) votan segun lo bien que han
   anunciado, la corta es el ancla que nunca pierde voto;
   atribuciones sin ancla y reinicio selectivo por contexto.
   4319 pruebas, protocolo 69-74: candidato estructurada 1,085
   bits, azar 3,381, bytes 1352, edicion 100 % y 0 dano; vuelta
   verdadera 0,220 (puerta 0,246: cumple) pero vuelta con otra
   ley 0,725 (puerta 0,561), peor que el sostenido (0,629): el
   ancla corta tambien es de la epoca vieja y vota mal protegida.
   Sin ancla: otra ley 0,588, verdadera 0,176, estructurada
   1,040. Reinicio por contexto: 0,601 / 0,204 / 1,030.
   **Veredicto negativo bajo la puerta** para el candidato, y
   ninguna via pasa: la confianza por longitud solo ayuda si
   ninguna mirada esta protegida, y ni asi basta frente al
   olvido en bloque (0,559). 10 tests nuevos en
   `tests/test_wsplang_round75_nano_length.py`.
   Ronda 76 (2026-12-14): reeducar la mirada corta,
   `engine/nano_relearn.py`, sin ancla como base y una pieza que
   acelera la reeducacion: si la longitud 1 ha perdido confianza,
   lo nuevo pesa hasta 4 veces en su fila; atribuciones peso en
   todas las longitudes y techo 16. 4979 pruebas, protocolo
   69-75: candidato estructurada 1,051 bits, azar 3,381, bytes
   1355, edicion 100 % y 0 dano; vuelta verdadera 0,174 (puerta
   0,246: cumple) pero vuelta con otra ley 0,587 (puerta 0,561),
   apenas mejor que sin ancla (0,588): la fila corta vota poco
   en la mezcla. Peso en todas las longitudes: otra ley 0,442,
   verdadera 0,181, estructurada 1,015, pero bytes 1657 por
   soporte inflado que guarda filas antes podadas. **Veredicto
   negativo bajo la puerta** para el candidato, y ninguna via
   pasa entera: reeducar en todas las miradas funciona, el
   precio esta en los bytes. Siguiente: podar por visitas y no
   por soporte pesado. 9 tests nuevos en
   `tests/test_wsplang_round76_nano_relearn.py`.
   Ronda 77 (2026-12-14): podar por visitas,
   `engine/nano_pruned.py`, fast_all de la 76 con una pieza: cada
   fila cuenta sus visitas de verdad y la poda al serializar usa
   visitas con los umbrales de siempre, no el soporte pesado; el
   peso acelera aprender, no compra sitio en el almacen.
   Atribucion prune_strict sin clausula de precision. 4980
   pruebas, protocolo 69-76: candidato estructurada 1,024 bits,
   azar 3,381, bytes 1408 frente a 1657 de fast_all, edicion
   100 % y 0 dano; vuelta con otra ley 0,442 (puerta 0,561) y
   verdadera 0,181 (puerta 0,246), identicas a fast_all.
   prune_strict 944 bytes pero estructurada 1,197. **Veredicto
   positivo bajo la puerta pre-declarada: pasa entera.** 9 tests
   nuevos en `tests/test_wsplang_round77_nano_pruned.py`.
   Ronda 78 (2026-12-14): el almacen aprende a vivir,
   `engine/nano_organism.py`, StoreOrganism cuya unica memoria es
   el almacen de la 77: cada latido son tres simbolos (sentido,
   accion, resultado; alfabeto 26), actua probando cada accion en
   su contexto y eligiendo el mejor resultado anunciado, sin
   huella de la 65; lo aprendido jugando se serializa y un recien
   nacido lo hereda en bytes. 2520 pruebas: entrena niveles 2-5
   sin muertes; recien nacido nivel 4 sobrevive 100 % y come
   119,5 por 1000 pasos, mas que el gradiente (96,7), 2,55
   dolores; nivel 5 olor mentiroso come 43,3 (puerta 60) con
   5,88 dolores, el almacen cree al olor y el gradiente no;
   herencia inmediata 1,23x (puerta 1,5x), bytes 5763 (puerta
   4096); la puerta de la 77 se repite entera. **Veredicto
   parcial bajo la puerta pre-declarada.** 5 tests nuevos en
   `tests/test_wsplang_round78_nano_organism.py`.
   Ronda 79 (2026-12-14): no creer al sentido cuando miente,
   `engine/nano_trust.py`, confianza por sentido (el paso que
   confirma al olor la duplica, el que lo desmiente la parte por
   la mitad; solo si supera 0,5 el olor cruza la membrana) y
   alfabeto grueso sin "cerca" (17 en vez de 26), brazos con
   atribucion. 3240 pruebas, protocolo de la 78: candidato nivel
   4 sobrevive 100 % y come 120,1 con 3,12 dolores, no pierde el
   nivel 4 ni la puerta de la 77 (estructurada 1,024, azar
   3,381, bytes 1408, edicion 100 %, vueltas 0,442/0,181); el
   alfabeto grueso baja los bytes de 5763 a 3546 sin perder
   comidas. Pero nivel 5 candidato 44,5 comidas (puerta 60) y
   6,87 dolores (puerta 5), bytes 4161 (puerta 4096), herencia
   inmediata 1,21x (puerta 1,5x). **Veredicto parcial bajo la
   puerta pre-declarada:** podar el alfabeto compra sitio; callar
   el olor no basta donde miente. 8 tests nuevos en
   `tests/test_wsplang_round79_nano_trust.py`.
   Ronda 80 (2026-12-14): lo que acaba de pasar pesa en la
   accion, `engine/nano_gradient.py`, la regla de la bacteria de
   la 67 como sumando (0,1, escala de acercarse) sobre el
   alfabeto grueso sin callar el olor: repetir si acerco, girar
   si alejo, huir del peligro. 3960 pruebas, protocolo de la 79:
   candidato nivel 4 sobrevive 100 % y come 113,7 con 2,45
   dolores, no pierde el nivel 4 ni la puerta de la 77
   (estructurada 1,024, azar 3,381, bytes 1408, edicion 100 %,
   vueltas 0,442/0,181); bytes entrenados 3251. Nivel 5 sube de
   44,5 a 59,4 comidas con 3,67 dolores, puerta 60, no la cruza
   por 0,6; herencia inmediata 0,83x (puerta 1,5x) porque el
   recien nacido con el mismo gradiente ya come 89,9 en nivel 5.
   Atribucion fuerte (0,3): nivel 5 98,0 comidas y 2,35 dolores,
   nivel 4 100,2 y 2,97, cruza las clausulas de nivel; sin huida
   63,1 comidas pero 6,57 dolores. **Veredicto parcial bajo la
   puerta pre-declarada:** lo que acaba de pasar si pesa y casi
   basta a 0,1; a 0,3 manda el gradiente y el almacen apenas
   anade. 7 tests nuevos en
   `tests/test_wsplang_round80_nano_gradient.py`.
   Ronda 81 (2026-12-14): el gradiente pesa segun la duda del
   almacen, `engine/nano_doubt.py`: margen entre la mejor y la
   segunda accion anunciado; margen grande peso 0,1, margen
   cero peso 0,3, lineal entre medias, sin constantes nuevas.
   3240 pruebas, protocolo de la 80: candidato nivel 5
   sobrevive 100 % y come 80,3 con 2,98 dolores (peso medio
   0,246), cruza el nivel 5 sin llegar al fuerte (98,0); no
   pierde la puerta de la 77; bytes entrenados 3241. Pero
   nivel 4 queda en 99,5 comidas (puerta 100; peso medio
   0,207, el almacen tambien duda donde el olor dice la
   verdad), suma 4+5 179,7 frente a 194,2 del gradiente solo
   y herencia inmediata 0,81x. La binaria conserva el nivel 4
   (113,2) y no cruza el 5 (59,5). **Veredicto parcial bajo la
   puerta pre-declarada:** la duda lineal compra el nivel 5 y
   cobra en el 4; el margen no distingue dudar porque el mundo
   miente de dudar porque aun no se sabe. 8 tests nuevos en
   `tests/test_wsplang_round81_nano_doubt.py`.
   Ronda 82 (2026-12-14): dudar de lo que paso,
   `engine/nano_surprise.py`: sorpresa sostenida del resultado
   anunciado, s = (s + |paso - anunciado|) / 2; peso 0,1 si
   s <= 0,1, 0,3 si s >= 0,3, lineal entre medias. 2880
   pruebas, protocolo de la 81: candidato nivel 5 sobrevive
   100 % y come 68,1 con 3,38 dolores, cruza el nivel 5 sin
   llegar a la duda por margen (80,3); no pierde la puerta de
   la 77; bytes entrenados 3232. Pero nivel 4 queda en 99,5
   comidas (puerta 100), suma 4+5 167,6 frente a 194,2 del
   gradiente solo y herencia inmediata 0,79x. La sorpresa
   media apenas distingue los mundos (0,147 nivel 4 frente a
   0,158 nivel 5; pesos 0,147 y 0,154 frente a 0,207 y 0,246
   del margen). **Veredicto parcial bajo la puerta
   pre-declarada:** el error contra lo anunciado lo domina la
   varianza propia del resultado y no dice si el mundo miente.
   6 tests nuevos en
   `tests/test_wsplang_round82_nano_surprise.py`.
   Ronda 83 (2026-12-14): sorpresa de direccion,
   `engine/nano_direction.py`: lo anunciado es solo acercarse
   o alejarse, (P(acercarse) - P(alejarse)) / (P(acercarse) +
   P(alejarse)), sin el suceso de comer; error
   |approach - anunciado| / 2, sorpresa y peso como la 82.
   3600 pruebas, protocolo de la 82 con fuerte 0,3 como brazo
   declarado: el candidato cruza los dos niveles a la vez,
   nivel 4 come 100,1 (puerta 100) con 2,90 dolores y peso
   medio 0,186, nivel 5 come 97,1 con 2,22 dolores y peso
   0,243, casi el fuerte (100,2 y 98,0) sin declararlo fijo.
   La sorpresa de direccion si distingue mundos (0,187 nivel
   4 frente a 0,271 nivel 5; diferencia 0,084 frente a 0,011
   de la de valor), no pierde la puerta de la 77, bytes
   entrenados 3201 y la suma 4+5 (197,2) por fin supera al
   gradiente solo (194,2). **Veredicto parcial bajo la puerta
   pre-declarada por una sola clausula:** herencia inmediata
   0,92x (puerta 1,0x), porque el recien nacido direccion sin
   nada ya come 110,1 y 95,9 aprendiendo deprisa, aunque
   duele mas (6,93 y 7,77 frente a 2,90 y 2,22). 8 tests
   nuevos en `tests/test_wsplang_round83_nano_direction.py`.
   Ronda 84 (2026-12-14): heredar tambien la duda,
   `engine/nano_inheritance.py`: la sorpresa sostenida del
   padre se guarda en 1 byte contado y el recien nacido
   empieza con esa duda; y la herencia se mide completa,
   declarada antes de medir, con la aptitud de la ronda 68:
   valor200 = comidas200 - 2*dolores200, con guardas de
   comer al menos 0,9x y no dolerse mas que el recien nacido
   sin nada. 2640 pruebas, protocolo de la 83 con direccion
   y candidato compartiendo entrenamiento: el candidato
   cruza los dos niveles (100,1 y 97,1 comidas, 2,90 y 2,18
   dolores), no pierde la puerta de la 77, bytes 3202 y suma
   4+5 197,1 frente a 194,2 del gradiente solo. Herencia
   completa: valor200 35,27 frente a 25,68 sin nada, con
   comidas200 0,92x visible y dolores200 1,88 frente a 8,32.
   **Veredicto positivo bajo la puerta pre-declarada, con
   atribucion honesta:** el byte no aporta (direccion 83 da
   valor200 35,30 contra el mismo criterio; la duda se parte
   por la mitad en cada latido y se olvida en pocos pasos);
   lo que cruza es medir la herencia completa, heredar ya
   valia contando dolores. El gradiente solo sigue ganando
   en valor completo (38,43, cero dolores). 8 tests nuevos
   en `tests/test_wsplang_round84_nano_inheritance.py`.
   Ronda 85 (2026-12-14): el dolor vale en la accion lo que
   vale en la aptitud, `engine/nano_fitness.py`: doler pasa de
   -1 a -2 en el valor anunciado, la escala de la aptitud de
   la 68, sin constantes nuevas. 2880 pruebas, protocolo de la
   84 con atribuciones dolor1/dolor3/huida dura/entrenado85:
   el candidato duele 2,31 en niveles 4+5 frente a 5,08 de la
   84, come 193,27 frente a 197,13 y la aptitud sube de
   286,96 a 288,63, pero el gradiente solo sigue en 294,21
   con cero dolores y ninguna atribucion lo alcanza (dolor3
   289,06, huida dura 288,35). Nivel 4 queda en 97,65 comidas
   (puerta 100), nivel 5 en 95,62 con 1,38 dolores; no pierde
   la puerta de la 77 ni la herencia completa (valor200
   36,83 frente a 27,62). **Veredicto parcial bajo la puerta
   pre-declarada:** el precio del dolor cura la mitad de los
   dolores pagando comidas, pero en estos mundos el gradiente
   solo ya es casi optimo en aptitud. Siguiente: mundos donde
   recordar deba aportar aptitud, peligro con identidad,
   epocas o rutas. 8 tests nuevos en
   `tests/test_wsplang_round85_nano_fitness.py`.
   Ronda 86 (2026-12-14): la clase cruza la membrana, dos
   bayas, `engine/nano_identity.py`: mundo simple donde lo
   sentido tiene identidad (una baya alimenta, una es
   venenosa, la clase se siente igual para todos y nadie dice
   cual es cual) y el simbolo de lo sentido guarda la clase
   sin peligro (alfabeto 20), sobre la 85 sin tocar clases
   65-85. 3480 pruebas, entrenamiento mixto niveles/bayas con
   brazos candidato/dolor1/sin_clase/clase_revuelta/
   invertido/fresh/gradiente: la clase si es la causa
   (candidato aptitud -6,85 con 9,22 dolores frente a
   sin_clase -27,50 con 52,45 y clase_revuelta -31,58), pero
   el organismo se muere de hambre evitando (supervivencia
   1,7 %, come 10,75; quedarse anuncia 0 y alejarse -0,1) y
   no alcanza al gradiente solo (-4,77, supervivencia 0 %:
   el mundo declarado es letal para todos). Invertido y
   herencia en bayas no cruzan, nivel 4 queda en 97,67
   comidas (puerta 100) y bytes 5246 (puerta 4096); no
   pierde la puerta de la 77. **Veredicto negativo bajo la
   puerta pre-declarada:** recordar la identidad evita
   dolores, pero sin que el hambre pese en la accion el
   organismo prefiere no moverse y se muere. Siguiente: que
   el hambre empuje cuando quedarse mata (ronda 66) o
   valorar alejarse de la venenosa como acercarse a la
   buena. 10 tests nuevos en
   `tests/test_wsplang_round86_nano_identity.py`.
   Ronda 87 (2026-12-14): el hambre empuja a moverse,
   `engine/nano_hunger.py`: sobre la 86 sin tocar clases
   65-86, moverse suma hambre * 0,3 al valor de la accion
   (escala de la huella 65 / gradiente fuerte 80), empujando
   a moverse y no hacia el olor, porque lo sentido puede ser
   la venenosa. 3720 pruebas, protocolo de la 86 sin ablandar
   el mundo, atribuciones base86/hambre_olor/alejarse_vale/
   sin_clase_hambre/clase_revuelta/invertido/fresh/gradiente:
   el hambre mueve pero no basta y cobra en dolores; en bayas
   supervivencia 8,3 % (puerta 90 %), 18,55 comidas, 15,52
   dolores, aptitud -8,32, por debajo del gradiente solo
   (-4,77) y de base86 (-5,55). La identidad sigue evitando
   dolores (15,52 frente a 61,32 sin clase con hambre y
   57,07 revuelta), pero el heredero queda bajo el fresh en
   bayas (aptitud 12,08, supervivencia 40 %) y la herencia
   completa no pasa (valor200 -6,28 frente a -4,32).
   hambre_olor peor (-11,55), alejarse_vale se esconde
   muriendo pronto (0 %, aptitud -2,88), invertido no cruza,
   nivel 4 en 97,43 comidas (puerta 100) y bytes 5345
   (puerta 4096); no pierde la puerta de la 77. **Veredicto
   negativo bajo la puerta pre-declarada:** empujar a moverse
   sin direccion recordada no convierte la cautela en vida.
   Siguiente: que el hambre empuje hacia la clase recordada
   como buena o rebaje el precio del dolor cuando quedarse
   mata. 10 tests nuevos en
   `tests/test_wsplang_round87_nano_hunger.py`.
   Ronda 88 (2026-12-14): el hambre empuja segun la clase
   recordada, `engine/nano_kind_hunger.py`: sobre la 87 sin
   tocar clases 65-87, v = P(comer) - 2*P(doler) anunciado
   hacia lo sentido y el hambre lo amplifica con direccion
   (hacia suma hambre * v, en contra -hambre * v), sin
   constantes nuevas. 3720 pruebas, protocolo de la 86/87 sin
   ablandar el mundo, atribuciones base87/base86/
   dolor_rebaja/sin_clase/clase_revuelta/invertido/fresh/
   gradiente: la direccion recordada no basta y el candidato
   se muere entero en bayas (supervivencia 0 %, puerta 90 %;
   9,28 comidas, 7,28 dolores, aptitud -5,28, bajo el
   gradiente solo -4,77, sobre sin_clase -37,82 y revuelta
   -32,63). La atribucion dolor_rebaja desde los mismos bytes
   si se mueve: supervivencia 60 %, 38,52 comidas, 33,10
   dolores, aptitud 2,32. Heredero bajo el fresh (14,88),
   herencia completa no pasa (valor200 -4,02 frente a -2,02),
   invertido no cruza, nivel 4 en 96,97 comidas (puerta 100)
   y bytes 5327 (puerta 4096); no pierde la puerta de la 77.
   **Veredicto negativo bajo la puerta pre-declarada:**
   amplificar v con el hambre no convierte la cautela en
   vida. Siguiente: declarar dolor_rebaja como candidato y
   entrenar con el precio del dolor cayendo con el hambre.
   12 tests nuevos en
   `tests/test_wsplang_round88_nano_kind_hunger.py`.
   Ronda 89 (2026-12-14): el precio del dolor cae con el
   hambre, `engine/nano_pain_discount.py`: dolor_rebaja de la
   88 declarado candidato y entrenando tambien con el, sobre
   la 87 sin tocar clases 65-88, precio del dolor en la
   accion dolor * (1 - hambre), sin empuje y sin constantes
   nuevas. 4080 pruebas, protocolo de la 86-88 sin ablandar
   el mundo, atribuciones rebaja_solo_eval/base88/sin_rebaja/
   sin_clase/clase_revuelta/invertido/fresh/gradiente:
   entrenar con la rebaja mejora la aptitud de la atribucion
   (bayas: supervivencia 53,3 %, puerta 90 %; 28,25 comidas,
   24,35 dolores, aptitud 6,22, sobre el gradiente solo
   -4,77, sin_clase -32,37, revuelta -26,72 y
   rebaja_solo_eval 2,32 reproducida exacta de la 88); sin
   rebaja desde los mismos bytes supervivencia 0 %, la rebaja
   es la causa de la vida comprada. Herencia completa no pasa
   (valor200 -6,77 frente a -3,28 del fresh), invertido no
   cruza (61,7 %), nivel 4 en 96,0 comidas (puerta 100) y
   bytes 5289 (puerta 4096); no pierde la puerta de la 77.
   **Veredicto negativo bajo la puerta pre-declarada:**
   rebajar el dolor compra vida y aptitud, no la vida entera
   ni heredada sin dolor. Siguiente: que esperar tambien
   cueste segun el hambre, o mirar mas alla de un paso
   rodeando la venenosa. 11 tests nuevos en
   `tests/test_wsplang_round89_nano_pain_discount.py`.
   Ronda 90 (2026-12-14): esperar tambien cuesta segun el
   hambre, `engine/nano_waiting.py`: sobre la 89 sin tocar
   clases 65-89, se conserva la rebaja del dolor y quedarse
   resta hambre * 0,3 (en valor relativo, la forma de la 87
   combinada por fin con la rebaja de la 89). 4080 pruebas,
   protocolo de la 86-89 sin ablandar el mundo, atribuciones
   base89/espera_solo_eval/sin_espera/sin_clase/clase_revuelta/
   invertido/fresh/gradiente: en bayas el candidato sobrevive
   63,3 % (puerta 90 %), 33,03 comidas, 29,53 dolores,
   aptitud 5,63, sobre el gradiente solo -4,77, sin_clase
   -35,98 y revuelta -26,92, pero bajo base89 (6,22) y
   sin_espera desde los mismos bytes (8,05); la espera solo
   al evaluar sobre el almacen cauteloso de la 89 si compra
   (71,7 %, aptitud 9,05, mejor brazo heredero). Herencia
   completa no pasa (valor200 -6,73 frente a -5,22 del fresh),
   invertido no cruza (70 %), nivel 4 en 95,08 comidas
   (puerta 100) y bytes 5311 (puerta 4096); no pierde la
   puerta de la 77. **Veredicto negativo bajo la puerta
   pre-declarada:** la espera ayuda al actuar sobre lo ya
   aprendido con cautela, no al aprender viviendo con ella.
   Siguiente: mirar mas alla de un paso rodeando la venenosa
   hacia la buena. 10 tests nuevos en
   `tests/test_wsplang_round90_nano_waiting.py`.
   Ronda 91 (2026-12-14): mirar mas alla de un paso,
   imaginar desde el almacen, `engine/nano_lookahead.py`:
   sobre la 90 sin tocar clases 65-90, al valor de un paso
   se le suma el valor imaginado de lo que vendra, calculado
   desde el propio almacen (predice resultado y siguiente
   lo sentido; valor de cada sentido repitiendo la cuenta
   con descuento 0,9, unica constante nueva declarada;
   tabla viva recalculada al nacer y cada 50 latidos, no
   serializada). 4080 pruebas, protocolo de la 86-90 sin
   ablandar el mundo, atribuciones base90/mirar_solo_eval/
   sin_mirar/sin_clase/clase_revuelta/invertido/fresh/
   gradiente: en bayas el candidato sobrevive 81,7 %
   (puerta 90 %; base90 63,3 % reproducida), 46,55 comidas,
   36,72 dolores, aptitud 13,95, sobre el gradiente solo
   -4,77, sin_clase -33,15, revuelta -27,85 y sin_mirar
   desde los mismos bytes (76,7 %, 11,95); mirar_solo_eval
   81,7 % y 13,55, entrenar mirando ya no cobra. El
   invertido cruza por primera vez (95 %, aptitud 6,43).
   Herencia completa no pasa (valor200 -8,57 frente a
   -5,12 del fresh), nivel 4 en 96,85 comidas (puerta 100)
   y bytes 5421 (puerta 4096); no pierde la puerta de la
   77. **Veredicto negativo bajo la puerta pre-declarada**,
   el mas cerca hasta ahora en bayas: imaginar el rodeo
   funciona, pero el heredero se duele pronto y el alfabeto
   con clase cuesta sitio. Siguiente: mirada que nazca
   cautelosa, o podar el alfabeto de latidos sin perder la
   clase. 10 tests nuevos en
   `tests/test_wsplang_round91_nano_lookahead.py`.
   Ronda 92 (2026-12-14): la mirada nace cautelosa hasta
   que el mundo la confirma, `engine/nano_cautious.py`:
   sobre la 91 sin tocar clases 65-91, lo imaginado pesa
   segun una confianza que nace en 1/16 (suelo de la 79),
   no se hereda, y se duplica o se parte segun la fila
   imaginada del siguiente lo sentido acierte al menos el
   uniforme. 4080 pruebas, protocolo de la 86-91 sin
   ablandar el mundo, atribuciones base91/
   cautelosa_solo_eval/sin_cautela/sin_clase/clase_revuelta/
   invertido/fresh/gradiente: la cautela no compra, porque
   el mundo la confirma demasiado facil (confianza media
   0,986 en bayas; nace cautelosa unos latidos y enseguida
   manda entera). En bayas el candidato sobrevive 81,7 %
   (puerta 90 %, igual que base91 reproducida), 45,27
   comidas, 38,08 dolores, aptitud 9,93, sobre el gradiente
   solo -4,77, sin_clase -41,80 y revuelta -34,63, pero
   bajo base91 (13,95) y cautelosa_solo_eval (85 %, 14,27,
   mejor heredero: nacer cauteloso compra algo, entrenar
   cauteloso lo cobra). Herencia completa no pasa y empeora
   (valor200 -9,78 frente a -5,27 del fresh), invertido
   cruza justo (90 %, aptitud 1,70), nivel 4 en 96,70
   comidas (puerta 100) y bytes 5416 (puerta 4096); no
   pierde la puerta de la 77. **Veredicto negativo bajo la
   puerta pre-declarada:** confirmar contra el uniforme es
   confirmar casi siempre; la cautela tendria que durar
   hasta que la mirada acierte donde duele, o podar el
   alfabeto de latidos sin perder la clase. 11 tests nuevos
   en `tests/test_wsplang_round92_nano_cautious.py`.

   Ronda 93 (2026-12-14): la cautela dura hasta acertar
   donde duele, `engine/nano_pain_caution.py`: sobre la 91
   sin tocar clases 65-92, la confianza en la mirada nace
   en 1/16 y multiplica lo imaginado como la 92, pero solo
   se actualiza cuando el latido duele (si lo anunciado
   para la accion hecha daba a doler al menos el uniforme
   entre resultados, 1/5, se duplica; si menos, se parte
   por la mitad con suelo 1/16). 4080 pruebas, protocolo de
   la 86-92 sin ablandar el mundo, atribuciones base92/
   dolor_solo_eval/sin_cautela/sin_clase/clase_revuelta/
   invertido/fresh/gradiente: la cautela dura mas
   (confianza media 0,730 frente a 0,986 de base92
   reproducida; 40,5 examenes de dolor, 33,1 acertados:
   donde duele tambien acierta casi siempre), pero no
   compra la puerta. En bayas el candidato sobrevive
   81,7 % (puerta 90 %), 49,37 comidas, 40,50 dolores,
   aptitud 9,20, sobre el gradiente solo -4,77, sin_clase
   -40,52 (confianza clavada en el suelo: sin clase nunca
   ve venir el dolor) y revuelta -36,70, pero bajo base92
   (9,93); dolor_solo_eval peor (73,3 %, 7,65). Herencia
   completa no pasa (valor200 -8,77 frente a -4,98 del
   fresh), el invertido ya no cruza (68,3 %, -2,98),
   nivel 4 en 96,42 comidas (puerta 100) y bytes 5377
   (puerta 4096); no pierde la puerta de la 77.
   **Veredicto negativo bajo la puerta pre-declarada:**
   examinar solo donde duele alarga la cautela sin
   convertirla en vida ni en herencia. Siguiente: podar el
   alfabeto de latidos como en la 79 sin perder la clase.
   12 tests nuevos en
   `tests/test_wsplang_round93_nano_pain_caution.py`.
   Ronda 94 (2026-12-14): podar el alfabeto de latidos sin
   perder la clase, `engine/nano_pruned_beat.py`: sobre la
   91 sin tocar clases 65-93 y sin la cautela de la 92/93,
   sin peligro cruza direccion x clase entera (6 simbolos)
   y con peligro solo el lado del peligro (2), extendiendo
   el principio de la 86 de que con peligro la clase no
   cruza: sentido 8, alfabeto 16 en vez de 20, sin
   constantes nuevas. 4380 pruebas, protocolo de la 86-93
   sin ablandar el mundo, atribuciones base91/poda_lado/
   sin_clase/clase_revuelta/invertido/fresh/gradiente:
   podar compra sitio y dolores en los mundos viejos, pero
   no la puerta. Bytes 4483 frente a 5421 de base91
   reproducida (puerta 4096; poda_lado 4794, sin_clase
   2772); niveles 4+5 con menos dolores que base91 (1,98
   frente a 3,42) y mas aptitud (289,63 frente a 285,20),
   nivel 4 en 97,03 comidas (puerta 100). Pero en bayas
   sobrevive 76,7 % (puerta 90 %; base91 81,7 %), 45,03
   comidas, 36,40 dolores, aptitud 10,57, sobre el
   gradiente solo -4,77, sin_clase -34,92 y revuelta
   -26,07, bajo base91 (13,95). Herencia completa no pasa
   (valor200 -7,80 frente a -5,23 del fresh), invertido
   ya no cruza entero (88,3 %, aptitud -0,05); no pierde
   la puerta de la 77. **Veredicto negativo bajo la puerta
   pre-declarada:** podar compra sitio sin perder la clase,
   pero no el sitio entero ni la vida en bayas. Siguiente:
   podar un simbolo mas o atacar la herencia. 11 tests
   nuevos en `tests/test_wsplang_round94_nano_pruned_beat.py`.
   Ronda 95 (2026-12-14): la clase no cruza cuando la
   direccion es cero, `engine/nano_merged_kind.py`: sobre
   la 94 sin tocar clases 65-94, sin peligro direccion -1
   x clase (2 simbolos), direccion 0 fundida (1) y
   direccion +1 x clase (2), con peligro solo el lado
   como la 94: sentido 7, alfabeto 15 en vez de 16, sin
   constantes nuevas. 4380 pruebas, protocolo de la 86-94
   sin ablandar el mundo, atribuciones base94/solo_dir0/
   sin_clase/clase_revuelta/invertido/fresh/gradiente:
   fundir compra sitio, pero no la puerta. Bytes 4293
   frente a 4483 de base94 reproducida (puerta 4096;
   solo_dir0 5232, sin_clase 2772); en bayas sobrevive
   76,7 %, igual que base94 (puerta 90 %), 45,73 comidas,
   37,93 dolores, aptitud 8,20, sobre el gradiente solo
   -4,77, sin_clase -34,92 y revuelta -34,13, bajo base94
   (10,57). Herencia completa no pasa y empeora (valor200
   -9,50 frente a -4,97 del fresh), el invertido si cruza
   entero (91,7 %, aptitud 1,47), nivel 4 en 96,75
   comidas (puerta 100); no pierde la puerta de la 77.
   **Veredicto negativo bajo la puerta pre-declarada:**
   fundir compra sitio sin perder la clase donde decide,
   pero no el sitio entero ni la vida en bayas. Siguiente:
   atacar la herencia o fundir "nada" con alejarse. 10
   tests nuevos en
   `tests/test_wsplang_round95_nano_merged_kind.py`.
   Ronda 96 (2026-12-14): "nada" y alejarse son el mismo
   simbolo, `engine/nano_merged_outcome.py`: sobre la 95
   sin tocar clases 65-95, los 5 resultados del latido se
   funden a 4 (alejarse y nada, un simbolo con valor
   -0,1): sentido 7, alfabeto 14 en vez de 15, sin
   constantes nuevas. 4380 pruebas, protocolo de la 86-95
   sin ablandar el mundo, atribuciones base95/
   solo_resultado/sin_clase/clase_revuelta/invertido/
   fresh/gradiente: fundir compra por fin el sitio
   entero, pero no la vida. Bytes 3848 frente a 4293 de
   base95 reproducida, primera vez bajo la puerta de
   4096 (maximo 4046; solo_resultado 4939, sin_clase
   2499); en bayas sobrevive 71,7 % (puerta 90 %; base95
   76,7 %), 49,00 comidas, 40,27 dolores, aptitud 4,30,
   sobre el gradiente solo -4,77, sin_clase -38,22 y
   revuelta -33,07, bajo base95 (8,20). Herencia completa
   no pasa (valor200 -8,90 frente a -5,60 del fresh), el
   invertido cruza entero (98,3 %, aptitud -4,13), nivel
   4 en 97,77 comidas (puerta 100); no pierde la puerta
   de la 77. **Veredicto negativo bajo la puerta
   pre-declarada:** la poda de resultados cierra la
   clausula de bytes sin perder la clase, pero la vida en
   bayas, la herencia y el nivel 4 siguen sin cruzar.
   Siguiente: atacar la herencia, ya sin la excusa del
   sitio. 10 tests nuevos en
   `tests/test_wsplang_round96_nano_merged_outcome.py`.
   Ronda 97 (2026-12-14): lo heredado llega atenuado,
   `engine/nano_faded_inheritance.py`: sobre la 96 sin
   tocar clases 65-96, al nacer desde bytes el soporte
   de cada fila, las visitas y la confianza de cada regla
   se parten por la mitad una sola vez, sin constantes
   nuevas; la distribucion no cambia, cambia cuanto
   manda lo heredado frente a la experiencia propia.
   3840 pruebas, protocolo de la 86-96 sin ablandar el
   mundo, atribuciones base96/fade4 desde los mismos
   bytes, sin_clase/clase_revuelta/invertido/fresh/
   gradiente: atenuar compra algo de vida, no la
   herencia. Entrenamiento y base96 reproducen la 96
   cifra a cifra (bytes 3848; bayas 71,7 %, aptitud
   4,30); candidato sobrevive 75,0 % en bayas (puerta
   90 %), 51,47 comidas, 42,08 dolores, aptitud 4,80,
   sobre el gradiente solo -4,77, sin_clase -45,92 y
   revuelta -36,87; fade4 vive mas (83,3 %, aptitud
   9,87). Pero el dolor temprano apenas se mueve
   (dolores200 10,60 y 10,25 fade4 frente a 8,88 del
   fresh) y la herencia completa no pasa (valor200
   -8,80 frente a -5,60 del fresh). El invertido cruza
   entero (93,3 %, aptitud -0,87), nivel 4 en 97,63
   comidas (puerta 100); no pierde la puerta de la 77.
   **Veredicto negativo bajo la puerta pre-declarada:**
   el dolor temprano no viene de cuanto manda el
   soporte heredado. Siguiente: heredar solo las reglas,
   o nacer sin la rebaja del dolor hasta que el mundo
   lo confirme. 10 tests nuevos en
   `tests/test_wsplang_round97_nano_faded_inheritance.py`.
   Ronda 98 (2026-12-15): prueba de escala ordenada por
   Antonio, sin pieza nueva: el mecanismo de la 77 tal
   cual con alfabeto 32, contexto 6 y reeducacion en
   1..6 como adaptacion declarada, umbrales sin escalar,
   en leyes no vistas en 65-97 (suma3, markov2,
   motivo12, roles, eco5 de estres, azar), entrena 4000
   y el heredero lee 500, 40 semillas, brazos tal_cual
   contexto 3, candidato, ctx6_fast13 y completa6.
   1280 pruebas: aguanta en sorpresa y se rompe en
   guardar. Estructurada congelada 3,045 bits frente a
   completa6 2,918 (puerta +0,25) y tal_cual 3,057;
   motivo12 0,872 y markov2 2,385 se aprenden, roles
   3,833 cerca de su suelo, suma3 5,092 y eco5 5,098 no
   se aprenden ni con memoria completa; azar 5,087 sin
   inventar orden; edicion 100 % y 0 dano en 80. Pero
   bytes 8448 frente a puerta 5000 (markov2 25680: cada
   fila cuesta el alfabeto entero aunque sea dispersa)
   y heredero 3,045 frente a vivo 2,870 (+0,176, puerta
   +0,10): la poda tira las filas largas que el vivo
   usa. Vueltas dentro de puerta relativa pero vacias
   en lo absoluto, vuelven a una suma3 no aprendida.
   **Veredicto parcial bajo la puerta pre-declarada:**
   generaliza aprender y editar; se rompe guardar.
   Siguiente: fila dispersa o poda que escale, y ver el
   simbolo lejano sin el contexto contiguo entero.
   6 tests nuevos en `tests/test_wsplang_round98_scale.py`.
   Ronda 99 (2026-12-15): la fila se guarda dispersa
   (`engine/nano_sparse.py`, NANO10 sobre la 77 sin tocar
   clases 69-98): pares (simbolo, cuantizado) solo de los
   simbolos que sobreviven en la fila densa, reconstruccion
   identica, escape denso cuando dispersa no ahorra y
   atribucion pura sin escape. Repite escala 98 y puerta
   77, 4160 pruebas: bytes en escala 3867 frente a 8448
   densa y puerta 5000 (markov2 10052 frente a 25680, nnz
   medio 3,33; pura 4207), sorpresa identica a la densa
   cifra a cifra, edicion 100 % y 0 dano; en alfabeto 10
   bytes 1093 frente a 1408 y la puerta de la 77 entera
   (1,024, azar 3,381, vueltas 0,442/0,181). Herencia en
   escala sigue en +0,176 frente a puerta +0,10, declarado
   de antemano: el sitio se cierra, la poda queda.
   **Veredicto parcial bajo la puerta pre-declarada:**
   guardar ya escala; siguiente, podar con umbral que
   escale sin perder la 77. 8 tests nuevos en
   `tests/test_wsplang_round99_nano_sparse.py`.
   Ronda 100 (2026-12-15): el umbral de poda escala con
   la longitud (`engine/nano_scaled_prune.py`, sobre el
   disperso de la 99 sin tocar clases 69-99): longitud
   <= 3 umbrales de siempre, por simbolo extra el umbral
   se parte por la mitad con suelo 2; atribuciones fuerte
   (cuartos) y alfabeto (10/alfabeto). Repite escala 98
   y puerta 77, 4160 pruebas: herencia en escala mejora
   de +0,176 a +0,127 (estructurada 2,996 frente a 3,045;
   markov2 2,201) pero no cruza +0,10, y bytes suben a
   7334 frente a puerta 5000 porque las filas largas
   rescatadas en suma3/motivo12 son densas y caras;
   fuerte cruza herencia (+0,085) con 64335 bytes y
   alfabeto mejor (+0,056) con 9378. En alfabeto 10
   identico a la 99 y la 77 entera.
   **Veredicto negativo bajo la puerta pre-declarada:**
   bajar el umbral compra herencia a precio de sitio y
   no basta en ninguna; siguiente, escalar por alfabeto
   con presupuesto de bytes. 8 tests nuevos en
   `tests/test_wsplang_round100_nano_scaled_prune.py`.

   Ronda 101 (2026-12-15): escalar por alfabeto con
   presupuesto de bytes (`engine/nano_budget.py`, sobre la
   100-alfabeto sin tocar clases 69-100): presupuesto
   150 x alfabeto contando el almacen entero, filas
   elegibles ordenadas por ganancia/byte con ganancia =
   visitas x KL(fila || sufijo) estimada sin mirar el test;
   atribuciones visitas y densa_fuera. Repite escala 98 y
   puerta 77, 4400 pruebas: bytes en escala 4272 media y
   4800 maximo por almacen frente a 9378 sin presupuesto,
   estructurada 2,987 y herencia +0,117 frente a puerta
   +0,10 (alfabeto sin presupuesto +0,056); el orden por
   ganancia compra sobre visitas (3,152) y gasta sobre
   todo en filas de longitud 2; densa_fuera es cifra a
   cifra la 100-alfabeto, las densas son de longitud 2 y
   no compra sitio. En alfabeto 10 la 77 pasa entera con
   tope por almacen (1,045, bytes 870 media y 1500 maximo,
   vueltas 0,442/0,181). **Veredicto parcial bajo la puerta
   pre-declarada:** cabe y casi hereda, falta herencia por
   0,017; siguiente, valorar la fila contra la mezcla sin
   ella o reservar presupuesto a longitudes largas. 9 tests
   nuevos en `tests/test_wsplang_round101_nano_budget.py`.

   Ronda 102 (2026-12-15): valorar la fila contra la
   mezcla sin ella (`engine/nano_mixture_budget.py`, sobre
   la 101 sin tocar clases 69-101): valor = visitas x
   sorpresa que la fila ahorra dentro de la mezcla de
   predict en su contexto exacto, contando que solo manda
   w/(W+w); atribucion reserva, mitad del sitio primero
   solo a longitudes > 3. Repite escala 98 y puerta 77,
   4080 pruebas: herencia en escala +0,093 frente a puerta
   +0,10 (base101 +0,117, alfabeto sin presupuesto +0,056
   con 9378 bytes), estructurada 2,963, bytes 4273 media
   y 4800 maximo por almacen; en markov2 compra filas de
   longitud 3 (14,7 frente a 0,8) y baja de 2,194 a 2,091.
   Reserva compra contexto largo pero deja la pareja sin
   sitio y la herencia se va a +0,253. En alfabeto 10 la
   77 pasa entera y mejor que base101 (1,024 frente a
   1,045, rec_ruido 1,402 frente a 1,551, vueltas
   0,442/0,181). **Veredicto positivo bajo la puerta
   pre-declarada:** guardar escala y hereda en ambas
   escalas. 9 tests nuevos en
   `tests/test_wsplang_round102_nano_mixture_budget.py`.

   Ronda 103 (2026-12-15): la mirada con hueco
   (`engine/nano_skip.py`, sobre la 102 sin tocar clases
   69-102): una fila por distancia 2..max_context y simbolo
   de hace esa distancia, voto solo si pasa el umbral de
   regla de siempre (soporte >= 20, precision >= 0,8, voto
   confianza x 20), guardada en seccion NANO11 con su coste
   reservado en el presupuesto. Repite escala 98 y puerta
   77 mas la clausula eco5 <= 2,00 declarada antes de
   medir, 3680 pruebas: eco5 heredero 1,023 frente a 5,118
   de base102 y 5,139 de completa contigua, 32 filas todas
   a distancia 5 y ninguna en suma3/markov2/roles/azar;
   motivo12 baja a 0,591. Votar como fila sin umbral da
   eco5 1,847 y sin guardar el heredero vuelve a 5,118.
   Escala entera: estructurada 2,892, herencia +0,087,
   bytes 4445/4800, azar 5,105, edicion 100 %/0, vueltas
   5,077/5,038; suma3 queda en 5,107, declarado. En
   alfabeto 10 estructurada mejora a 0,996 pero la vuelta
   con otra ley se va a 0,660 frente a puerta 0,561: la
   fila con hueco no decae y la epoca vieja vota al volver.
   **Veredicto parcial bajo la puerta pre-declarada:** ve
   el simbolo lejano y lo hereda, cobra en la vuelta de la
   77; siguiente, que decaiga cuando el mundo la desmiente.
   9 tests nuevos en `tests/test_wsplang_round103_nano_skip.py`.

   Ronda 104 (2026-12-15): la fila con hueco pierde voto
   (`engine/nano_skip_decay.py`, sobre la 103 sin tocar
   clases 69-103): confianza por fila que se parte por la
   mitad al ser desmentida, como las reglas contiguas, y se
   restaura al escribir reglas; estado vivo, no se
   serializa, NANO11 intacto. Repite escala 98, puerta 77 y
   clausula eco5 sin mover ninguna, 5040 pruebas: vuelta
   viva con otra ley de 0,660 a 0,456 (puerta 0,561,
   completa 0,461), verdadera 0,180; eco5 heredero 1,023
   cifra a cifra el de la 103 y escala entera identica
   (estructurada 2,892, herencia +0,087, bytes 4445/4800,
   azar 5,105, edicion 100 %/0); estructurada de la 77 en
   0,996, bytes 918. Decaer los conteos cura la vuelta
   (0,481) pero cobra el eco (2,650); sin restaurar la
   verdadera empeora a 0,195. **Veredicto positivo bajo la
   puerta pre-declarada:** pierde voto al ser desmentida
   sin perder el eco ni la escala, y la 77 pasa entera.
   10 tests nuevos en
   `tests/test_wsplang_round104_nano_skip_decay.py`.

   Ronda 105 (2026-12-15): la mirada con hueco de dos
   simbolos (`engine/nano_pair_skip.py`, sobre la 104 sin
   tocar clases 69-104): filas por pares de simbolos a
   todos los pares de distancias >= 2, misma disciplina de
   regla que la 103/104 (umbral soporte 20 y precision 0,8,
   voto confianza x 20 que decae al desmentir, NANO12
   dentro del presupuesto, recorte por soporte si no caben
   todas tras enmienda declarada por error de
   implementacion). Repite escala 98, puerta 77 y eco5 sin
   mover ninguna, mas suma3 heredero <= 2,00 (suelo de
   ruido 0,939), 5040 pruebas: suma3 queda en 5,107 como
   base104, cero filas de par que pasen el umbral (soporte
   medio 4,0) y sin umbral el vivo empeora a 5,183; donde
   el par determina ayuda (motivo12 0,551 frente a 0,591,
   rec2 0,136 frente a 0,178), pero en markov2 pasan 113,1
   filas y cobran (heredero 2,665 frente a 2,092, herencia
   +0,204 frente a puerta +0,10). Eco5 1,023, bytes
   4786/4800, azar 5,105, edicion 100 %/0, y la 77 pasa
   entera mejorando (estructurada 0,993, vueltas
   0,454/0,164). **Veredicto negativo bajo la puerta
   pre-declarada:** la fila tabular por pares no escala a
   alfabeto 32; siguiente, compartir estadistica entre
   pares con una relacion aprendida. 11 tests nuevos en
   `tests/test_wsplang_round105_nano_pair_skip.py`.

   Ronda 106 (2026-12-15): compartir estadistica con una
   relacion entre simbolos (`engine/nano_relation.py`, sobre
   la 104 sin la mirada de pares de la 105, sin tocar clases
   69-105): familia simple declarada antes de medir,
   anunciado = (c1*s1 + c2*s2 + c3*s3 + gamma) mod alfabeto
   con coeficientes en {-2..2}, estimada enumerando la
   familia entera sobre todas las visitas agregadas al
   cerrar learn y anotando la de mayor precision; misma
   disciplina de regla que la 103/104 (umbral soporte 20 y
   precision 0,8, voto confianza x 20 que decae al
   desmentir, NANO13 dentro del presupuesto). Repite escala
   98, puerta 77, eco5 y suma3 sin mover ninguna, 5960
   pruebas: suma3 heredero 1,018 frente a 5,107 de base104
   y puerta 2,00, relacion anotada (1, 2, 1) gamma 0 en
   las 40 semillas con precision 0,903; ninguna relacion
   pasa el umbral en las demas familias de escala (azar
   precision 0,042) y eco5 queda en 1,023. Escala entera:
   estructurada 1,870 frente a completa6 2,918, herencia
   +0,069, bytes 4446/4800, azar 5,105, edicion 100 %/0,
   vueltas 5,077/5,038. Sin umbral cobra donde la relacion
   no es la ley (markov2 vivo 1,943 frente a 1,776); sin
   guardar el heredero vuelve a 5,107; la relacion de dos
   simbolos no ve suma3 (precision 0,042). En alfabeto 10
   la 77 pasa entera y mejora: estructurada 0,934 frente a
   0,996 (rec_ruido 1,007 frente a 1,402 con la relacion
   (1, 1, 0) anotada), bytes 924/1500, vueltas
   0,458/0,186. **Veredicto positivo bajo la puerta
   pre-declarada:** una relacion aprendida con todas las
   visitas ve la ley de tres sin perder eco, escala ni la
   77; limite declarado, la familia es combinaciones
   enteras pequenas modulo el alfabeto de los tres
   simbolos recientes. 10 tests nuevos en
   `tests/test_wsplang_round106_nano_relation.py`.

   Ronda 107 (2026-12-15): el organismo de bayas con el
   almacen de la relacion (`engine/nano_relation_organism.py`,
   organismo de la 91 entero con el almacen de la 106
   entero en vez del de la 77, sin las podas 94-96 y sin
   tocar clases anteriores): presupuesto 150 x alfabeto
   tal cual (3000 bytes con alfabeto de latidos 20, mas 8
   de envoltura, bajo la puerta de 4096 sin moverla).
   Protocolo de la 86-97 sin mover puertas, 5340 pruebas:
   en bayas supervivencia 88,3 % (puerta 90 %; base91
   reproducida 81,7 %, base96 71,7 %), aptitud 13,72 sobre
   el gradiente solo (-4,77), bytes 3005 media y 3008
   maximo. La relacion nunca pasa el umbral en el latido
   (anotada (0, 0, 1) en las 60 semillas, precision 0,591)
   y candidato y sin_relacion son casi la misma vida
   (88,3 %, 13,83); lo que compra es el hueco y el
   presupuesto (sin_hueco 85,0 %, aptitud 14,67). Sin clase
   56,7 % y -40,33, clase revuelta 70,0 % y -29,47;
   invertido cruza entero (91,7 %, 2,68). Herencia no pasa
   (valor200 -9,68 frente a -5,62 del fresh, dolores200
   10,63 frente a 7,82) y nivel 4 queda en 96,60 comidas
   (puerta 100). La 77 pasa entera (estructurada 0,934,
   azar 3,381, bytes 924, edicion 100 %/0, vueltas
   0,458/0,186). **Veredicto negativo bajo la puerta
   pre-declarada**, el mas cerca en bayas: guardar por
   valor con hueco compra casi toda la vida y todo el
   sitio sin podar simbolos, pero el heredero se duele
   pronto y el nivel 4 no llega; siguiente, atacar el
   dolor temprano del heredero o gastar el sitio que sobra
   bajo la puerta de bytes. 10 tests nuevos en
   `tests/test_wsplang_round107_nano_relation_organism.py`.

   Ronda 108 (2026-12-15): gastar el sitio que sobra bajo
   4096 en mas filas guardadas
   (`engine/nano_roomy_organism.py`, organismo de la 107
   entero con el presupuesto del almacen en la puerta
   menos la envoltura, 4088 en vez de 150 x alfabeto; la
   seleccion por valor contra la mezcla de la 102 no
   cambia, y la clase de la 106 conserva su defecto).
   Protocolo de la 86-97 sin mover puertas, 3600 pruebas:
   el candidato gasta solo 3354 bytes media y 3447 maximo
   (base107 reproducida desde el mismo almacen con 3000:
   3005/3008, supervivencia 88,3 %, aptitud 13,72,
   valor200 -9,68, nivel 4 96,60, cifra a cifra la 107):
   las filas elegibles se agotan antes que el sitio. En
   bayas supervivencia 85,0 % (puerta 90 %), aptitud 13,67
   sobre el gradiente solo (-4,77); sin clase 56,7 % y
   -40,33, clase revuelta 63,3 % y -32,03; el invertido ya
   no cruza entero (85,0 %, aptitud 2,97). Herencia no
   pasa (valor200 -9,82 frente a -5,62 del fresh,
   dolores200 10,62 frente a 7,82) y nivel 4 queda en
   96,75 comidas (puerta 100; niveles 4+5 aptitud 286,10
   frente a 285,29 de base107). La 77 pasa entera
   (estructurada 0,934, azar 3,381, bytes 924, edicion
   100 %/0, vueltas 0,458/0,186). **Veredicto negativo
   bajo la puerta pre-declarada:** el dolor temprano del
   heredero no viene de que falten filas guardadas; las
   filas de menor valor cobran en bayas lo que ayudan en
   niveles. Siguiente, heredar solo las reglas o nacer
   sin la rebaja del dolor hasta que el mundo lo confirme.
   10 tests nuevos en
   `tests/test_wsplang_round108_nano_roomy_organism.py`.

   Ronda 109 (2026-12-15): el heredero nace solo con las
   reglas (`engine/nano_rules_heir.py`, entrenar y guardar
   es la 107 byte a byte y al nacer se conserva solo la
   capa de reglas contiguas con su confianza y el byte de
   duda, soltando conteos, hueco, relacion y confianza por
   longitud; inherit="full" desde los mismos bytes es la
   107 tal cual). Protocolo de la 86-97 sin mover puertas,
   3600 pruebas: base107 reproduce la 107 cifra a cifra
   (88,3 %, aptitud 13,72, valor200 -9,68, nivel 4 96,60,
   bytes 3005/3008). El candidato hereda 114,5 reglas de
   media y al volver a guardar ocupa 685 bytes, pero en
   bayas sobrevive 70,0 % (puerta 90 %), aptitud 15,05
   sobre el gradiente solo (-4,77); sin clase 80,0 % y
   -2,35, clase revuelta 68,3 % y -14,77; el invertido
   deja de cruzar (63,3 %, aptitud 11,68). Herencia mejora
   algo y no pasa (valor200 -8,65 frente a -5,62 del fresh
   y -9,68 de base107; dolores200 10,30 frente a 7,82).
   Nivel 4 cruza entero por primera vez en esta linea
   (106,03 comidas, puerta 100; niveles 4+5 aptitud
   273,72 frente a 285,29 de base107). La 77 pasa entera
   (estructurada 0,934, azar 3,381, bytes 924, edicion
   100 %/0, vueltas 0,458/0,186). **Veredicto negativo
   bajo la puerta pre-declarada:** supervivencia, herencia
   e invertido no cruzan; nivel 4, bytes y la 77 si. El
   dolor temprano no viene de heredar las distribuciones.
   Siguiente, la que queda de la 97: nacer sin la rebaja
   del dolor hasta que el mundo lo confirme. 10 tests
   nuevos en
   `tests/test_wsplang_round109_nano_rules_heir.py`.

   Ronda 110 (2026-12-15): nacer sin la rebaja del dolor
   hasta que el mundo confirme
   (`engine/nano_confirmed_discount.py`, entrenar y
   guardar es la 107 byte a byte y el heredero elige con
   el precio del dolor entero hasta su primera comida
   propia, confirmacion declarada antes de medir; desde
   entonces la rebaja de la 89 como siempre;
   discount_birth="always" desde los mismos bytes es la
   107 tal cual y "never" no rebaja nunca). Protocolo de
   la 86-97 sin mover puertas, 3660 pruebas: base107
   reproduce la 107 cifra a cifra (88,3 %, aptitud 13,72,
   valor200 -9,68, nivel 4 96,60, bytes 3005/3008). El
   candidato confirma en el paso 17,27 de media en bayas
   (98,3 % confirma) y sobrevive lo mismo, 88,3 %
   (puerta 90 %), aptitud 13,98 sobre el gradiente solo
   (-4,77); herencia mejora algo y no pasa (valor200
   -9,25 frente a -5,62 del fresh; dolores200 10,45
   frente a 7,82). Sin rebaja nunca se duele poco pronto
   (valor200 -5,83) pero muere evitando: supervivencia
   3,3 %, aptitud -7,10. Sin clase 46,7 % y -36,93,
   clase revuelta 71,7 % y -29,47; el invertido cruza
   entero (91,7 %, aptitud 2,68); nivel 4 queda en 96,60
   (puerta 100). La 77 pasa entera (estructurada 0,934,
   azar 3,381, bytes 924, edicion 100 %/0, vueltas
   0,458/0,186). **Veredicto negativo bajo la puerta
   pre-declarada:** supervivencia, herencia y nivel 4 no
   cruzan; bytes, invertido y la 77 si. Las tres piezas
   de la 97 quedan probadas y negativas: el dolor
   temprano no viene de cuanto hereda ni de cuando
   arriesga, y la rebaja es la causa de la vida que hay.
   Siguiente, que la confirmacion exija mas que una
   comida o atacar la supervivencia por otro frente. 10
   tests nuevos en
   `tests/test_wsplang_round110_nano_confirmed_discount.py`.
   Ronda 111 (2026-12-15): confirmacion por balance, la
   rebaja entra en positivo
   (`engine/nano_balance_discount.py`, entrenar y guardar
   es la 107 byte a byte y el heredero elige con el
   precio del dolor entero hasta que sus comidas propias
   acumuladas superan a sus dolores propios acumulados,
   sin constantes nuevas; discount_birth="always" desde
   los mismos bytes es la 107 tal cual, "confirm" la 110
   y "never" no rebaja nunca). Protocolo de la 86-97 sin
   mover puertas, 3720 pruebas: base107 reproduce la 107
   cifra a cifra (88,3 %, aptitud 13,72, valor200 -9,68,
   nivel 4 96,60, bytes 3005/3008) y primera_comida la
   110 (88,3 %, valor200 -9,25). El candidato confirma
   en el paso 27,37 de media en bayas y solo confirma
   el 90,0 %, y sobrevive menos, 80,0 % (puerta 90 %),
   aptitud 12,75 sobre el gradiente solo (-4,77);
   herencia mejora y no pasa (valor200 -8,45 frente a
   -5,62 del fresh; dolores200 9,75 frente a 7,82). El
   10 % que nunca queda en positivo muere evitando sin
   rebaja. Sin clase 50,0 % y -37,67, clase revuelta
   71,7 % y -27,65; el invertido cruza entero (91,7 %,
   aptitud 2,85); nivel 4 queda en 96,60 (puerta 100).
   La 77 pasa entera (estructurada 0,934, azar 3,381,
   bytes 924, edicion 100 %/0, vueltas 0,458/0,186).
   **Veredicto negativo bajo la puerta pre-declarada:**
   supervivencia, herencia y nivel 4 no cruzan; bytes,
   invertido y la 77 si. La confirmacion al nacer queda
   agotada en sus dos formas; siguiente, atacar la
   supervivencia por otro frente que no sea el
   nacimiento. 12 tests nuevos en
   `tests/test_wsplang_round111_nano_balance_discount.py`.
   Ronda 112 (2026-12-15): la mirada imaginada rebaja
   el dolor como el paso
   (`engine/nano_imagined_discount.py`, en la iteracion
   de valor imaginado el dolor vale -effective_pain_price(),
   el precio rebajado por el hambre de ahora, en vez de
   -2 fijo; sin constantes nuevas, pieza toda la vida en
   entrenamiento y evaluacion; imagined_discount=False
   es la 107 tal cual). Protocolo de la 86-97 sin mover
   puertas, 4020 pruebas: base107 entrenada y evaluada
   apagada reproduce la 107 cifra a cifra (88,3 %,
   aptitud 13,72, valor200 -9,68, nivel 4 96,60, bytes
   3005/3008). El candidato (precio imaginado medio 1,63
   en bayas) sobrevive menos, 83,3 % (puerta 90 %),
   aptitud 11,82 sobre el gradiente solo (-4,77);
   herencia no pasa (valor200 -9,15 frente a -5,85 del
   fresh con la misma pieza). Pieza_apagada sobre los
   bytes del candidato sobrevive lo mismo (83,3 %,
   aptitud 11,67): el cobro venia en el almacen entrenado
   imaginando rebajado y en la evaluacion la pieza es
   casi neutra. Sin clase 61,7 % y -40,73, clase revuelta
   76,7 % y -32,68; el invertido deja de cruzar (81,7 %,
   aptitud 0,50); nivel 4 queda en 96,57 (puerta 100).
   La 77 pasa entera (estructurada 0,934, azar 3,381,
   bytes 924, edicion 100 %/0, vueltas 0,458/0,186).
   **Veredicto negativo bajo la puerta pre-declarada:**
   supervivencia, herencia, nivel 4 e invertido no
   cruzan; bytes y la 77 si. Imaginar a precio entero
   ensenaba un mapa mas prudente que el cuerpo heredaba.
   Siguiente, la pieza solo en la evaluacion del heredero
   sobre el almacen de la 107, o atacar la supervivencia
   por el hambre misma. 10 tests nuevos en
   `tests/test_wsplang_round112_nano_imagined_discount.py`.

   Ronda 113 (2026-12-15): la imaginacion rebajada solo
   en el heredero
   (`engine/nano_eval_imagined_discount.py`, entrenar y
   guardar es la 107 byte a byte y al nacer de bytes la
   mirada imaginada cobra el dolor a
   -effective_pain_price(), reutilizando la 112; sin
   constantes nuevas; eval_imagined_discount=False es la
   107 tal cual desde los mismos bytes). Protocolo de la
   86-97 sin mover puertas, 3960 pruebas: base107 desde
   los mismos bytes reproduce la 107 cifra a cifra
   (88,3 %, aptitud 13,72, valor200 -9,68, nivel 4
   96,60, bytes 3005/3008). El candidato (precio
   imaginado medio 1,64 en bayas) sobrevive lo mismo,
   88,3 % (puerta 90 %), aptitud 12,62 sobre el
   gradiente solo (-4,77); herencia no pasa (valor200
   -9,55 frente a -5,62 del fresh). Sin clase 65,0 % y
   -39,37, clase revuelta 78,3 % y -31,50; el invertido
   deja de cruzar (88,3 %, aptitud 1,92; en la 107
   cruzaba con 91,7 %); nivel 4 queda en 96,53 (puerta
   100). La 77 pasa entera (estructurada 0,934, azar
   3,381, bytes 924, edicion 100 %/0, vueltas
   0,458/0,186). **Veredicto negativo bajo la puerta
   pre-declarada:** supervivencia, herencia, nivel 4 e
   invertido no cruzan; bytes y la 77 si. La imaginacion
   rebajada queda agotada en sus dos formas; siguiente,
   atacar la supervivencia por el hambre misma. 10 tests
   nuevos en
   `tests/test_wsplang_round113_nano_eval_imagined_discount.py`.

   Ronda 114 (2026-12-15): comer vale segun el hambre
   (`engine/nano_hungry_food.py`, en el valor de un paso
   comer vale 1 + hambre, es decir se suma hambre x
   P(comer | contexto); mirada imaginada entera; sin
   constantes nuevas; hungry_food=False es la 107 tal
   cual). Protocolo de la 86-97 sin mover puertas, 4020
   pruebas: base107 entrenada y evaluada apagada
   reproduce la 107 cifra a cifra (88,3 %, aptitud
   13,72, valor200 -9,68, nivel 4 96,60, bytes
   3005/3008). El candidato sobrevive mucho menos,
   66,7 % (puerta 90 %), aptitud 5,37 sobre el
   gradiente solo (-4,77); herencia no pasa (valor200
   -10,83 frente a -5,80 del fresh con la misma pieza).
   Pieza_apagada desde los mismos bytes sobrevive 65,0
   %: el cobro viene del entrenamiento. Sin clase 61,7
   % y -43,18, clase revuelta 70,0 % y -31,73; el
   invertido cruza entero (93,3 %, aptitud 3,58); nivel
   4 queda en 97,07 (puerta 100). La 77 pasa entera
   (estructurada 0,934, azar 3,381, bytes 924, edicion
   100 %/0, vueltas 0,458/0,186). **Veredicto negativo
   bajo la puerta pre-declarada:** supervivencia,
   herencia y nivel 4 no cruzan; bytes, invertido y la
   77 si. Siguiente, la pieza solo en la evaluacion del
   heredero, o atacar el hambre por su ritmo. 10 tests
   nuevos en
   `tests/test_wsplang_round114_nano_hungry_food.py`.

   Ronda 115 (2026-12-15): comer segun el hambre solo
   en el heredero (`engine/nano_eval_hungry_food.py`,
   padre 107 byte a byte, heredero suma hambre x
   P(comer | contexto); sin constantes nuevas;
   eval_hungry_food=False es la 107 desde los mismos
   bytes). Protocolo 86-97 sin mover puertas, 3960
   pruebas: base107 reproduce la 107 cifra a cifra
   (88,3 %, aptitud 13,72, valor200 -9,68, nivel 4
   96,60, bytes 3005/3008). El candidato sobrevive
   81,7 % (puerta 90 %), aptitud 10,20; herencia no
   pasa (valor200 -9,75 frente a -5,62). Sin clase
   55,0 % y -39,60, clase revuelta 60,0 % y -33,50;
   invertido cruza entero (91,7 %, aptitud 0,95);
   nivel 4 queda en 96,77 (puerta 100). La 77 entera
   (0,934, azar 3,381, bytes 924, edicion 100 %/0,
   vueltas 0,458/0,186). **Veredicto negativo bajo la
   puerta pre-declarada:** supervivencia, herencia y
   nivel 4 no cruzan; bytes, invertido y la 77 si.
   Comer segun el hambre agotado en sus dos formas;
   siguiente, atacar el hambre por su ritmo. 10 tests
   nuevos en
   `tests/test_wsplang_round115_nano_eval_hungry_food.py`.

   Ronda 116 (2026-12-16): el hambre sentida llega con
   ritmo (`engine/nano_hunger_rhythm.py`, sentida =
   (sentida + corporal) / 2 tras cada paso; la rebaja
   89 y el empuje 90 leen la sentida, el cuerpo no
   cambia; sin constantes nuevas; hunger_rhythm=False
   es la 107 tal cual). Protocolo 86-97 sin mover
   puertas, 4080 pruebas: base107 reproduce la 107
   cifra a cifra (88,3 %, aptitud 13,72, valor200
   -9,68, nivel 4 96,60, bytes 3005/3008). El
   candidato sobrevive 65,0 % (puerta 90 %), aptitud
   4,30; herencia no pasa (valor200 -9,57 frente a
   -6,12 del fresh con la pieza). Pieza_apagada 68,3
   % y aptitud 9,33: el cobro viene sobre todo del
   entrenamiento. Sin clase 56,7 % y -43,38, clase
   revuelta 76,7 % y -28,28; invertido deja de cruzar
   (81,7 %, aptitud -3,13); nivel 4 queda en 96,10
   (puerta 100). La 77 entera (0,934, azar 3,381,
   bytes 924, edicion 100 %/0, vueltas 0,458/0,186).
   **Veredicto negativo bajo la puerta pre-declarada:**
   supervivencia, herencia, nivel 4 e invertido no
   cruzan; bytes y la 77 si. El pico instantaneo era
   informacion, no ruido. Siguiente, el ritmo solo en
   el heredero, o salir del hambre a otro frente. 10
   tests nuevos en
   `tests/test_wsplang_round116_nano_hunger_rhythm.py`.

   Ronda 117 (2026-12-16): el heredero no tira los
   dados (`engine/nano_quiet_heir.py`, salir del hambre
   a la exploracion: padre 107 byte a byte con epsilon
   0,1, heredero nace de bytes con epsilon 0, fresh
   conserva 0,02; sin constantes nuevas; quiet_heir=
   False es la 107 desde los mismos bytes). Protocolo
   86-97 sin mover puertas, 4080 pruebas: base107 y
   pieza_apagada reproducen la 107 cifra a cifra
   (88,3 %, aptitud 13,72, valor200 -9,68, nivel 4
   96,60, bytes 3005/3008). El candidato sobrevive
   85,0 % (puerta 90 %), aptitud 14,53; herencia no
   pasa (valor200 -8,25 frente a -5,62, mejora el
   -9,68). Sin clase 58,3 % y -38,48, clase revuelta
   66,7 % y -30,98; invertido deja de cruzar (86,7 %,
   aptitud 1,72); nivel 4 sube a 97,92 (puerta 100),
   aptitud 4+5 290,89 frente a 285,29. La 77 entera
   (0,934, azar 3,381, bytes 924, edicion 100 %/0,
   vueltas 0,458/0,186). **Veredicto negativo bajo la
   puerta pre-declarada:** supervivencia, herencia,
   nivel 4 e invertido no cruzan; bytes y la 77 si.
   Los dados eran un seguro: sin ellos duele menos
   pronto y vale mas, pero muere mas en bayas.
   Siguiente, explorar segun la duda, o el ritmo del
   hambre solo en el heredero. 10 tests nuevos en
   `tests/test_wsplang_round117_nano_quiet_heir.py`.

   Ronda 118 (2026-12-16): explorar segun la duda
   (`engine/nano_doubtful_explore.py`, padre 107 byte a
   byte con epsilon 0,1, heredero nace de bytes con
   epsilon = 0,02 x sorpresa de direccion sostenida
   de la 83, fresh conserva 0,02 a ciegas; sin
   constantes nuevas; doubtful_explore=False es la 107
   desde los mismos bytes). Protocolo 86-97 sin mover
   puertas, 4260 pruebas: base107 y pieza_apagada
   reproducen la 107 cifra a cifra (88,3 %, aptitud
   13,72, valor200 -9,68, nivel 4 96,60, bytes
   3005/3008) y sin_dados reproduce la 117 (85,0 %,
   aptitud 14,53, valor200 -8,25). El candidato
   (epsilon medio 0,00297 en bayas) sobrevive 86,7 %
   (puerta 90 %), aptitud 13,80; herencia no pasa
   (valor200 -8,60 frente a -5,62, entre los dos
   extremos). Sin clase 50,0 % y -42,58, clase
   revuelta 80,0 % y -28,42; invertido sube a 88,3 %
   y aptitud 4,18 sin cruzar entero; nivel 4 queda en
   97,95 (puerta 100), aptitud 4+5 289,70 frente a
   285,29. La 77 entera (0,934, azar 3,381, bytes 924,
   edicion 100 %/0, vueltas 0,458/0,186). **Veredicto
   negativo bajo la puerta pre-declarada:**
   supervivencia, herencia, nivel 4 e invertido no
   cruzan; bytes y la 77 si. El seguro concentrado
   tras las desmentidas compra una semilla sobre no
   tirar dados, no la vida de los dados a ciegas.
   Siguiente, el ritmo del hambre solo en el heredero
   sobre el almacen de la 107. 11 tests nuevos en
   `tests/test_wsplang_round118_nano_doubtful_explore.py`.

   Ronda 119 (2026-12-16): el ritmo del hambre solo en
   el heredero (`engine/nano_eval_hunger_rhythm.py`,
   padre 107 byte a byte sintiendo al instante,
   heredero nace de bytes sintiendo a ritmo de medias
   de la 116, fresh siente al instante; sin constantes
   nuevas; eval_hunger_rhythm=False es la 107 desde
   los mismos bytes). Protocolo 86-97 sin mover
   puertas, 4020 pruebas: base107 y pieza_apagada
   reproducen la 107 cifra a cifra (88,3 %, aptitud
   13,72, valor200 -9,68, nivel 4 96,60, bytes
   3005/3008). El candidato (apartamiento medio
   sentida-corporal 0,0183 en bayas) sobrevive 81,7 %
   (puerta 90 %), aptitud 8,47; herencia no pasa
   (valor200 -9,57 frente a -5,62). Sin clase 58,3 % y
   -39,50, clase revuelta 70,0 % y -34,92; invertido
   deja de cruzar entero (85,0 %, aptitud -2,28);
   nivel 4 queda en 96,52 (puerta 100), aptitud 4+5
   285,35 frente a 285,29. La 77 entera (0,934, azar
   3,381, bytes 924, edicion 100 %/0, vueltas
   0,458/0,186). **Veredicto negativo bajo la puerta
   pre-declarada:** supervivencia, herencia, nivel 4
   e invertido no cruzan; bytes y la 77 si. El ritmo
   del hambre queda agotado en sus dos formas (116
   toda la vida 65,0 %, solo heredero 81,7 %): el
   pico instantaneo era informacion tambien para el
   hijo. Siguiente, salir del hambre y de la
   exploracion a otro frente. 12 tests nuevos en
   `tests/test_wsplang_round119_nano_eval_hunger_rhythm.py`.

   Ronda 120 (2026-12-16): la mirada imaginada compone
   el estado (`engine/nano_composed_gaze.py`, estado
   imaginado (resultado anterior, sentido), 60 estados
   en vez de los 12 de la 91, resultado anunciado desde
   (resultado anterior, sentido, accion) y siguiente
   sentido desde (sentido, accion, resultado), precio
   entero y descuento 0,9 sin mover, toda la vida; sin
   constantes nuevas; composed_gaze=False es la 107 tal
   cual). Protocolo 86-97 sin mover puertas, 4020
   pruebas: base107 reproduce la 107 cifra a cifra
   (88,3 %, aptitud 13,72, valor200 -9,68, nivel 4
   96,60, bytes 3005/3008). El candidato (futuro
   imaginado medio 0,857 en bayas) sobrevive 86,7 %
   (puerta 90 %), come 54,35 con 42,87 dolores, aptitud
   11,95; herencia no pasa (valor200 -9,38 frente a
   -5,88 del fresh con la misma pieza). Pieza_apagada
   sobrevive 76,7 % con aptitud 5,22: el cobro viene
   del mapa entrenado imaginando compuesto, y encender
   la pieza en el heredero compra diez puntos de vida
   sobre su propio mapa sin llegar a la 107. Sin clase
   63,3 % y -41,57, clase revuelta 78,3 % y -25,53;
   invertido sobrevive 95,0 % pero aptitud -5,75, bajo
   el gradiente, no cruza entero; nivel 4 queda en
   96,95 (puerta 100), aptitud 4+5 287,53 frente a
   285,29. La 77 entera (0,934, azar 3,381, bytes 924,
   edicion 100 %/0, vueltas 0,458/0,186). **Veredicto
   negativo bajo la puerta pre-declarada:**
   supervivencia, herencia, nivel 4 e invertido no
   cruzan; bytes y la 77 si. Siguiente, la mirada
   compuesta solo en el heredero sobre el almacen de
   la 107, o salir a otro frente. 11 tests nuevos en
   `tests/test_wsplang_round120_nano_composed_gaze.py`.

   Ronda 121 (2026-12-16): la mirada compuesta solo en
   el heredero (`engine/nano_eval_composed_gaze.py`,
   padre 107 byte a byte con la mirada de la 91 y
   heredero imaginando el estado compuesto de la 120,
   60 estados; sin constantes nuevas;
   eval_composed_gaze=False es la 107 tal cual).
   Protocolo 86-97 sin mover puertas, 4020 pruebas:
   base107 y pieza_apagada reproducen la 107 cifra a
   cifra (88,3 %, aptitud 13,72, valor200 -9,68, nivel
   4 96,60, bytes 3005/3008). El candidato (futuro
   imaginado medio 0,764 en bayas) sobrevive 85,0 %
   (puerta 90 %), come 48,78 con 36,83 dolores, aptitud
   17,62; herencia mejora y no pasa (valor200 -8,17
   frente a -5,62 del fresh). Sin clase 48,3 % y
   -44,32, clase revuelta 66,7 % y -28,48; invertido
   cruza entero (93,3 %, aptitud 1,63); nivel 4 queda
   en 96,55 (puerta 100), aptitud 4+5 285,45 frente a
   285,29. La 77 entera (0,934, azar 3,381, bytes 924,
   edicion 100 %/0, vueltas 0,458/0,186). **Veredicto
   negativo bajo la puerta pre-declarada:**
   supervivencia, herencia y nivel 4 no cruzan; bytes,
   invertido y la 77 si. La mirada compuesta queda
   agotada en sus dos formas (120 toda la vida 86,7 %,
   solo heredero 85,0 %). Siguiente, salir a otro
   frente. 10 tests nuevos en
   `tests/test_wsplang_round121_nano_eval_composed_gaze.py`.

   Ronda 122 (2026-12-16): consolidar al comer o doler
   (`engine/nano_event_rules.py`, organismo de la 107
   entero y el almacen escribe sus reglas tras cada
   latido en que come o duele, ademas del ritmo de cada
   50 latidos y del cierre al guardar; sin constantes
   nuevas; event_rules=False es la 107 tal cual).
   Protocolo 86-97 sin mover puertas, 4020 pruebas:
   base107 apagada reproduce la 107 cifra a cifra
   (88,3 %, aptitud 13,72, valor200 -9,68, nivel 4
   96,60, bytes 3005/3008). El candidato (84,35
   escrituras por evento en bayas) sobrevive 81,7 %
   (puerta 90 %), come 47,35 con 37,00 dolores, aptitud
   14,18; herencia no pasa (valor200 -10,23 frente a
   -5,70 del fresh con la pieza). Pieza_apagada
   sobrevive lo mismo (81,7 %, aptitud 11,97): el cobro
   venia en el mapa entrenado. Sin clase 65,0 % y
   -41,65, clase revuelta 61,7 % y -34,45; invertido
   deja de cruzar entero (81,7 %, aptitud 0,18); nivel
   4 queda en 96,28 (puerta 100), aptitud 4+5 286,33
   frente a 285,29. La 77 entera (0,934, azar 3,381,
   bytes 924, edicion 100 %/0, vueltas 0,458/0,186).
   **Veredicto negativo bajo la puerta pre-declarada:**
   supervivencia, herencia, nivel 4 e invertido no
   cruzan; bytes y la 77 si. Consolidar pronto no es
   consolidar bien. Siguiente, la pieza solo en el
   heredero sobre el almacen de la 107, o salir a otro
   frente. 10 tests nuevos en
   `tests/test_wsplang_round122_nano_event_rules.py`.


   Ronda 123 (2026-12-16): consolidar al evento solo en
   el heredero (`engine/nano_eval_event_rules.py`, padre
   107 byte a byte consolidando a ritmo y heredero
   escribiendo las reglas tras cada latido en que come o
   duele, ademas del ritmo de cada 50 latidos; sin
   constantes nuevas; eval_event_rules=False es la 107
   tal cual). Protocolo 86-97 sin mover puertas, 3660
   pruebas: base107 y pieza_apagada reproducen la 107
   cifra a cifra (88,3 %, aptitud 13,72, valor200 -9,68,
   nivel 4 96,60, bytes 3005/3008). El candidato (89,85
   escrituras por evento en bayas) sobrevive lo mismo,
   88,3 % (puerta 90 %), come 50,18 con 39,67 dolores,
   aptitud 15,02; herencia mejora apenas y no pasa
   (valor200 -9,52 frente a -5,62 del fresh). Sin clase
   53,3 % y -43,73, clase revuelta 60,0 % y -30,20;
   invertido cruza entero justo en la puerta (90,0 %,
   aptitud 2,78); nivel 4 queda en 96,07 (puerta 100),
   aptitud 4+5 283,15 frente a 285,29. La 77 entera
   (0,934, azar 3,381, bytes 924, edicion 100 %/0,
   vueltas 0,458/0,186). **Veredicto negativo bajo la
   puerta pre-declarada:** supervivencia, herencia y
   nivel 4 no cruzan; bytes, invertido y la 77 si.
   Consolidar al evento queda agotado en sus dos formas
   (122 toda la vida 81,7 %, solo heredero 88,3 % como
   la 107): neutra en vida, compra aptitud. Siguiente,
   salir a otro frente. 10 tests nuevos en
   `tests/test_wsplang_round123_nano_eval_event_rules.py`.

   Ronda 124 (2026-12-17): refrescar la mirada al comer
   o doler (`engine/nano_event_gaze.py`, organismo de la
   107 entero y la tabla imaginada se invalida tras cada
   latido en que come o duele, recalculandose en la
   siguiente decision ademas del ritmo de cada 50
   latidos; sin constantes nuevas; event_gaze=False es
   la 107 tal cual). Protocolo 86-97 sin mover puertas,
   4020 pruebas: base107 apagada reproduce la 107 cifra
   a cifra (88,3 %, aptitud 13,72, valor200 -9,68,
   nivel 4 96,60, bytes 3005/3008). El candidato
   (78,27 refrescos por evento en bayas) sobrevive
   73,3 % (puerta 90 %), come 42,87 con 35,40 dolores,
   aptitud 8,73; herencia no pasa (valor200 -9,92
   frente a -6,37 del fresh con la pieza). Pieza_apagada
   sobrevive 76,7 % con aptitud 10,88: el cobro viene
   del mapa entrenado refrescando y de refrescar al
   evaluar. Sin clase 55,0 % y -45,88, clase revuelta
   71,7 % y -26,70; invertido cruza entero justo en la
   puerta (90,0 %, aptitud 2,45); nivel 4 queda en
   96,70 (puerta 100), aptitud 4+5 286,45 frente a
   285,29. La 77 entera (0,934, azar 3,381, bytes 924,
   edicion 100 %/0, vueltas 0,458/0,186). **Veredicto
   negativo bajo la puerta pre-declarada:**
   supervivencia, herencia y nivel 4 no cruzan; bytes,
   invertido y la 77 si. Imaginar con el mapa recien
   tocado por el evento cobra. Siguiente, la pieza solo
   en el heredero sobre el almacen de la 107, o salir a
   otro frente. 11 tests nuevos en
   `tests/test_wsplang_round124_nano_event_gaze.py`.

   Ronda 125 (2026-12-17): refrescar la mirada solo en
   el heredero (`engine/nano_eval_event_gaze.py`, padre
   107 byte a byte imaginando a ritmo y heredero
   invalidando la tabla imaginada tras cada latido en
   que come o duele, ademas del ritmo de cada 50
   latidos; sin constantes nuevas; eval_event_gaze=False
   es la 107 tal cual). Protocolo 86-97 sin mover
   puertas, 3660 pruebas: base107 y pieza_apagada
   reproducen la 107 cifra a cifra (88,3 %, aptitud
   13,72, valor200 -9,68, nivel 4 96,60, bytes
   3005/3008). El candidato (85,13 refrescos por evento
   en bayas) sobrevive 83,3 % (puerta 90 %), come 47,25
   con 37,88 dolores, aptitud 13,15; herencia mejora y
   no pasa (valor200 -9,10 frente a -5,62 del fresh).
   Sin clase 55,0 % y -41,83, clase revuelta 63,3 % y
   -34,25; invertido deja de cruzar entero (88,3 %,
   aptitud 0,22); nivel 4 queda en 96,55 (puerta 100),
   aptitud 4+5 284,65 frente a 285,29. La 77 entera
   (0,934, azar 3,381, bytes 924, edicion 100 %/0,
   vueltas 0,458/0,186). **Veredicto negativo bajo la
   puerta pre-declarada:** supervivencia, herencia,
   nivel 4 e invertido no cruzan; bytes y la 77 si.
   Refrescar la mirada al evento queda agotado en sus
   dos formas (124 toda la vida 73,3 %, solo heredero
   83,3 %): imaginar con el mapa recien tocado por el
   evento cobra tambien al heredero. Siguiente, salir a
   otro frente. 11 tests nuevos en
   `tests/test_wsplang_round125_nano_eval_event_gaze.py`.

   Ronda 126 (2026-12-17): el gradiente filtrado por
   la memoria (`engine/nano_filtered_gradient.py`,
   organismo de la 107 entero y el bonus del gradiente
   de una accion anulado cuando el almacen anuncia
   para esa accion mas probabilidad de doler que de
   comer; sin constantes nuevas; filtered_gradient=
   False es la 107 tal cual). Protocolo 86-97 sin
   mover puertas, 4020 pruebas: base107 apagada
   reproduce la 107 cifra a cifra (88,3 %, aptitud
   13,72, valor200 -9,68, nivel 4 96,60, bytes
   3005/3008). El candidato (366,95 bonus anulados en
   bayas) sobrevive 70,0 % (puerta 90 %), come 28,62
   con 21,23 dolores, aptitud 21,15: duele la mitad y
   come la mitad, muere evitando; herencia mejora
   mucho y no pasa (valor200 -4,65 frente a -3,05 del
   fresh con la pieza). Pieza_apagada 80,0 % y 10,75;
   sin clase 50,0 % y -38,02, clase revuelta 83,3 % y
   -11,02; invertido no cruza entero (76,7 %, aptitud
   17,07); nivel 4 queda en 91,72 (puerta 100),
   aptitud 4+5 280,05 frente a 285,29. La 77 entera
   (0,934, azar 3,381, bytes 924, edicion 100 %/0,
   vueltas 0,458/0,186). **Veredicto negativo bajo la
   puerta pre-declarada:** supervivencia, herencia,
   nivel 4 e invertido no cruzan; bytes y la 77 si. El
   empuje hacia la baya cercana, tambien la venenosa,
   compraba vida: anunciar doler mas que comer es lo
   normal lejos de la baya. Siguiente, la pieza solo
   en el heredero, el filtro solo con dolor seguro, o
   salir a otro frente. 11 tests nuevos en
   `tests/test_wsplang_round126_nano_filtered_gradient.py`.

   Ronda 127 (2026-12-17): filtrar el gradiente solo
   ante dolor seguro
   (`engine/nano_certain_filtered_gradient.py`,
   organismo de la 107 entero y el bonus del gradiente
   anulado solo cuando doler es al menos el 80 % entre
   los desenlaces decisivos anunciados, la precision
   que el almacen exige a una regla; enmienda declarada
   antes de medir: P(doler) > 1/2 era inerte porque el
   sentido no lleva distancia;
   certain_filtered_gradient=False es la 107 tal cual).
   Protocolo 86-97 sin mover puertas, 4020 pruebas:
   base107 apagada reproduce la 107 cifra a cifra
   (88,3 %, aptitud 13,72, valor200 -9,68, nivel 4
   96,60, bytes 3005/3008). El candidato anula solo
   0,25 bonus en bayas (la 126 anulaba 366,95):
   sobrevive 88,3 % (puerta 90 %), come 51,70 con
   41,17 dolores, aptitud 13,53; herencia no pasa
   (valor200 -9,95 frente a -4,12 del fresh con la
   pieza, que anula 169,85 con el almacen joven).
   Pieza_apagada 86,7 % y 12,52; sin clase 60,0 % y
   -38,87, clase revuelta 71,7 % y -29,80; invertido
   no cruza entero (83,3 %, aptitud -3,15); nivel 4
   queda en 96,73 (puerta 100), aptitud 4+5 285,57
   frente a 285,29. La 77 entera (0,934, azar 3,381,
   bytes 924, edicion 100 %/0, vueltas 0,458/0,186).
   **Veredicto negativo bajo la puerta pre-declarada:**
   supervivencia, herencia, nivel 4 e invertido no
   cruzan; bytes y la 77 si. Entre el filtro ancho de
   la 126, que mata evitando, y el seguro, que en el
   heredero casi nunca dispara, no queda umbral
   honesto que buscar sin ajustar a mano. Siguiente,
   la pieza de la 126 solo en el heredero, o salir a
   otro frente. 12 tests nuevos en
   `tests/test_wsplang_round127_nano_certain_filtered_gradient.py`.

   Ronda 128 (2026-12-17): filtrar el gradiente solo
   en el heredero
   (`engine/nano_eval_filtered_gradient.py`, padre 107
   byte a byte y solo el heredero anula el bonus cuando
   el almacen anuncia mas doler que comer, pieza de la
   126; eval_filtered_gradient=False es la 107 tal cual
   desde los mismos bytes). Protocolo 86-97 sin mover
   puertas, 4020 pruebas: base107 y pieza_apagada
   reproducen la 107 cifra a cifra (88,3 %, aptitud
   13,72, valor200 -9,68, nivel 4 96,60, bytes
   3005/3008). El candidato (313,13 bonus anulados)
   sobrevive 70,0 % (puerta 90 %), como la 126, come
   30,62 con 22,50 dolores, aptitud 20,62; herencia
   valor200 -5,28 frente a -5,62 del fresh si pasa y
   dolores200 si, pero comidas200 7,65 frente a 10,02
   no, la guarda cae. Sin clase 56,7 % y -40,03, clase
   revuelta 71,7 % y -16,35; invertido no cruza entero
   (85,0 %, aptitud 10,00); nivel 4 queda en 91,63
   (puerta 100), aptitud 4+5 280,70 frente a 285,29.
   La 77 entera (0,934, azar 3,381, bytes 924, edicion
   100 %/0, vueltas 0,458/0,186). **Veredicto negativo
   bajo la puerta pre-declarada:** supervivencia,
   herencia entera, nivel 4 e invertido no cruzan;
   bytes y la 77 si. Filtrar el gradiente agotado en
   sus tres formas; el cobro es del filtro al elegir,
   no del mapa entrenado filtrando. Siguiente, salir a
   otro frente. 11 tests nuevos en
   `tests/test_wsplang_round128_nano_eval_filtered_gradient.py`.

   Ronda 129 (2026-12-17): el bit de la clase, escrito
   como regla (`engine/nano_kind_bit.py`, share por clase
   agrupando direcciones desde las filas del almacen,
   moverse hacia lo sentido suma 0,3*share y alejarse
   resta; kind_bit=False es la 107 tal cual). Protocolo
   86-97 sin mover puertas, 4020 pruebas: base107
   reproduce la 107 cifra a cifra (88,3 %, aptitud
   13,72, valor200 -9,68, nivel 4 96,60, bytes
   3005/3008). El candidato sobrevive 93,3 % (puerta
   90 %), come 51,88 con 29,63 dolores, aptitud 39,28;
   pieza_apagada 88,3 % y 10,78. Nivel 4 cruza entero
   con 112,58 comidas (puerta 100) e invertido cruza
   entero (96,7 %, aptitud 112,42); bytes 3004/3008.
   Sin clase 56,7 % y -40,33, clase revuelta 63,3 % y
   -36,65. Pero la herencia no pasa: valor200 -5,27
   frente a 17,68 del fresh con la pieza (en bayas
   102,57 comidas, 1,02 dolores, aptitud 143,87),
   comidas200 y dolores200 tampoco. Share0 1,0 siempre,
   share1 media -0,12, signos correctos 45/60: el
   segundo hueco es clase en bayas y "cerca" en niveles
   y el alias contamina el bit heredado; nivel 5 cae a
   37,92 comidas frente a 94,28 base107. La 77 entera
   (0,934, azar 3,381, bytes 924, edicion 100 %/0,
   vueltas 0,458/0,186). **Veredicto negativo bajo la
   puerta pre-declarada:** herencia no cruza;
   supervivencia, nivel 4, bytes, invertido y la 77 si.
   Escribir el bit compra la vida que dieciocho rondas
   de ajuste no compraron; cobra el alias entre mundos.
   Siguiente, contar el bit solo con desenlaces propios
   desde el nacimiento, o separar el significado del
   segundo hueco. 11 tests nuevos en
   `tests/test_wsplang_round129_nano_kind_bit.py`.

   Ronda 130 (2026-12-17): el bit contado solo con
   desenlaces propios desde el nacimiento
   (`engine/nano_own_kind_bit.py`, share por clase de los
   propios comio/dolio al moverse hacia lo sentido,
   heredero nace con conteos a cero y no reconstruye el
   bit de las filas heredadas; own_kind_bit=False es la
   129 tal cual). Protocolo 86-97 sin mover puertas, 4560
   pruebas: base129 reproduce la 129 cifra a cifra
   (93,3 %, aptitud 39,28, valor200 -5,27, nivel 4
   112,58, bytes 3004/3008) y base107 la 107 (88,3 %,
   13,72, -9,68, 96,60, 3005/3008). El candidato
   sobrevive 95,0 % (puerta 90 %), come 113,38 con 1,07
   dolores, aptitud 158,75, sobre el fresh con la pieza
   (86,7 %, 102,57, 1,02, 143,87); pieza_apagada 78,3 %
   y 5,30. Nivel 4 cruza entero con 112,15 comidas
   (puerta 100) e invertido cruza entero (100 %, 119,57
   comidas, 1,08 dolores, aptitud 167,40); bytes
   3005/3008. Sin clase 56,7 % y -40,33, clase revuelta
   20,0 % y -14,70. Herencia casi entera: valor200
   20,02 frente a 17,68 del fresh y comidas200 22,08
   frente a 19,68 pasan, pero dolores200 1,033 frente a
   1,000 no pasa la guarda, por 0,033. Share propio al
   cerrar el entrenamiento share0 1,0, share1 media
   +0,199, signos 0/60: el alias cobra al contar en
   mundos mezclados y nivel 5 sigue caido (39,20 frente
   a 94,28 base107). La 77 entera (0,934, azar 3,381,
   bytes 924, edicion 100 %/0, vueltas 0,458/0,186).
   **Veredicto negativo bajo la puerta pre-declarada:**
   la guarda de dolores200 no cruza; supervivencia,
   valor200, comidas200, nivel 4, bytes, invertido y la
   77 si. Olvidar el bit heredado era la pieza; queda el
   alias al contar en mundos mezclados. Siguiente,
   separar el significado del segundo hueco por mundo
   sentido, o reiniciar el conteo propio cuando el mundo
   sentido cambia. 13 tests nuevos en
   `tests/test_wsplang_round130_nano_own_kind_bit.py`.

   Ronda 131 (2026-12-18): el conteo propio se reinicia
   al contradecirse (`engine/nano_epoch_kind_bit.py`, si
   un desenlace decisivo propio contradice el signo de
   share de su clase, el conteo de esa clase empieza de
   nuevo con solo ese desenlace; epoch_kind_bit=False es
   la 130 tal cual). Protocolo 86-97 sin mover puertas,
   4560 pruebas: base130 reproduce la 130 cifra a cifra
   (95,0 %, aptitud 158,75, valor200 20,02, dolores200
   1,033, nivel 4 112,15, bytes 3005/3008) y base107 la
   107 (88,3 %, 13,72, -9,68, 96,60, 3005/3008). El
   candidato sobrevive 100 % (puerta 90 %), come 119,62
   con 1,28 dolores, aptitud 167,05, sobre el fresh con
   la pieza (86,7 %, 102,57, 1,02, 143,87, identico a
   la 130); pieza_apagada 80,0 % y 1,20, dolores200
   15,88. Nivel 4 cruza entero con 113,12 comidas
   (puerta 100), 0,67 dolores; invertido cruza entero e
   identico a la 130 (100 %, 119,57, 1,08, 167,40),
   nunca reinicia con la clase 0 venenosa; bytes
   2983/3008. Sin clase 56,7 % y -40,33; clase revuelta
   0,0 % y -2,13, el riesgo declarado. Herencia:
   valor200 20,95 frente a 17,68 y comidas200 23,38
   frente a 19,68 pasan, pero dolores200 1,217 frente a
   1,000 no pasa la guarda, peor que la 130. El alias al
   contar queda resuelto en el entrenamiento: share por
   fase [0, +1] tras nivel 2, [+1, -1] tras bayas con
   signos 60/60, [+1, +0,10] tras nivel 3 y [+1, -1]
   tras bayas, nivel 4 y nivel 5; entrenar duele 14,10
   frente a 188,13, aunque muere mas (3,73 frente a
   1,40) y come menos (541,00 frente a 592,67); nivel 5
   sigue caido (38,50 frente a 94,28 base107). La 77
   entera (0,934, azar 3,381, bytes 924, edicion
   100 %/0, vueltas 0,458/0,186). **Veredicto negativo
   bajo la puerta pre-declarada:** solo la guarda de
   dolores200 no cruza; supervivencia, valor200,
   comidas200, nivel 4, bytes, invertido y la 77 si. Lo
   que el padre evita viviendo, el heredero lo paga en
   sus primeros 200 latidos: el almacen limpio avisa
   menos. Siguiente, que el bit de la epoca viaje en
   los bytes, o separar el significado por mundo
   sentido conservando el aviso. 14 tests nuevos en
   `tests/test_wsplang_round131_nano_epoch_kind_bit.py`.

   Ronda 132 (2026-12-18): el bit de la epoca viaja en
   los bytes (`engine/nano_traveling_epoch_bit.py`, al
   guardar se anaden 4 bytes contados con los conteos
   propios decisivos por clase capados a 255 y el
   heredero nace sembrado con ellos;
   epoch_bit_travels=False es la 131 tal cual con bytes
   identicos). Protocolo 86-97 sin mover puertas, 4560
   pruebas: base131 reproduce la 131 cifra a cifra
   (100 %, aptitud 167,05, valor200 20,95, dolores200
   1,217, nivel 4 113,12, bytes 2983/3008) y base107 la
   107 (88,3 %, 13,72, -9,68, 96,60, 3005/3008); el
   entrenamiento del candidato es identico al de base131
   (541,00 comidas, 14,10 dolores), como se declaro. El
   candidato (conteos que viajan [255, 0, 0, 1,98],
   heredero nace con share [+1, -1], signos 60/60)
   sobrevive 100 % (puerta 90 %), come 120,05 con 0,38
   dolores, aptitud 169,28, sobre el fresh con la pieza
   (86,7 %, 102,57, 1,02, 143,87, identico a la 131);
   pieza_apagada 80,0 % y 1,20, dolores200 15,88,
   identica a la 131. Herencia entera: valor200 23,20
   frente a 17,68, comidas200 23,90 frente a 19,68 y
   dolores200 0,350 frente a 1,000; la guarda que caia
   desde la 130 cruza con margen. Nivel 4 cruza entero
   con 107,53 comidas (puerta 100), 1,80 dolores,
   aunque cobra frente a base131 (113,12), el riesgo
   declarado; invertido cruza entero y mejora (100 %,
   120,47, 0,03, 170,40); bytes 2987/3012. Sin clase
   56,7 % y -40,33; clase revuelta 0,0 % y -1,37, come
   1,13. Nivel 5 sigue caido y cobra mas (32,08 frente
   a 38,50 base131 y 94,28 base107, aptitud 4+5 229,78
   frente a 246,41 y 285,29). La 77 entera (0,934, azar
   3,381, bytes 924, edicion 100 %/0, vueltas
   0,458/0,186). **Veredicto positivo bajo la puerta
   pre-declarada:** supervivencia, herencia entera con
   sus dos guardas, nivel 4, bytes, invertido y la 77
   cruzan; la puerta de bayas queda cruzada entera por
   primera vez. Lo que el padre evito viviendo ya no lo
   paga el heredero: nace sabiendo. Siguiente, separar
   el significado del segundo hueco por mundo sentido
   para que el bit que viaja no cobre en los niveles, o
   subir el mundo para obligar a componer. 12 tests
   nuevos en
   `tests/test_wsplang_round132_nano_traveling_epoch_bit.py`.

   Ronda 133 (2026-12-18): el peligro sentido separa el
   significado del bit
   (`engine/nano_danger_silenced_bit.py`, en cuanto el
   peligro cruza la membrana en esta vida el bit deja
   de mandar y de contar; el cerrojo es estado vivo y
   no viaja, el heredero nace sin el;
   danger_silences_bit=False es la 132 tal cual con
   bytes identicos). Enmienda declarada antes de la
   demo: subir el mundo componiendo lado y clase en el
   anillo resulto letal por geometria en humo de 3
   semillas (la mas cercana de cada lado venenosa a la
   vez, oscilacion en el antipodo tambien sabiendo la
   ley), se abandono esa forma. Protocolo 86-97, puerta
   de la 132 sin mover mas nivel 5 >= 90, 4560 pruebas:
   base132 reproduce la 132 cifra a cifra (100 %,
   aptitud 169,28, valor200 23,20, dolores200 0,350,
   nivel 4 107,53, nivel 5 32,08, bytes 2987/3012) y
   base107 la 107 (88,3 %, 13,72, -9,68, 96,60, 94,28,
   3005/3008). El candidato entrena mejor (589,73
   comidas y 12,02 dolores frente a 541,00 y 14,10), el
   cerrojo cierra en el latido 4005 y el conteo que
   viaja queda congelado en el bit limpio de bayas
   ([219,83, 0, 0, 1,98], signos 60/60). Bayas 100 %,
   120,43 comidas, 0,08 dolores, aptitud 170,27, sobre
   el fresh (86,7 %, 102,57, 1,02, 143,87);
   pieza_apagada 70,0 % y -0,80. Herencia entera con
   mas margen: valor200 23,78 frente a 17,68,
   comidas200 23,88 frente a 19,68, dolores200 0,050
   frente a 1,000. Invertido entero e identico a la
   132 (100 %, 120,47, 0,03, 170,40); bytes 2996/3012
   sin bytes nuevos. Sin clase 56,7 % y -40,33; clase
   revuelta 0,0 % y -1,00. Nivel 5 se cura entero:
   94,08 comidas (puerta 90) frente a 32,08 base132 y
   94,28 base107, 100 % supervivencia, 9,12
   aplicaciones antes del cerrojo; aptitud 4+5 285,56
   frente a 229,78 y 285,29. Pero nivel 4 cae: 98,58
   frente a puerta 100 y 107,53 base132; lo que
   compraba ahi era el bit leyendo "cerca" donde el
   olor dice verdad. La 77 entera (0,934, azar 3,381,
   bytes 924, edicion 100 %/0, vueltas 0,458/0,186).
   **Veredicto negativo bajo la puerta pre-declarada:**
   solo el nivel 4 no cruza, por 1,42 comidas;
   supervivencia, herencia entera, nivel 5, bytes,
   invertido y la 77 si. Siguiente, dos conteos por
   mundo sentido (bit de clase y bit de "cerca", cada
   uno viajando), o un cerrojo que distinga el nivel
   donde el olor miente. 11 tests nuevos en
   `tests/test_wsplang_round133_nano_danger_silenced_bit.py`.

   Ronda 134 (2026-12-18): dos conteos por mundo sentido
   (`engine/nano_two_world_bits.py`, bit de clase sin
   peligro sentido y bit de "cerca" tras el cerrojo,
   cada uno contando desenlaces propios por epoca y
   viajando en 4 bytes contados; two_world_bits=False
   es la 133 tal cual con bytes identicos). Protocolo
   86-97, puerta sin mover (bayas >= 90 %, herencia
   entera, nivel 4 >= 100, nivel 5 >= 90, bytes
   <= 4096, invertido entero, la 77 entera), 4560
   pruebas: base133 reproduce la 133 cifra a cifra
   (100 %, aptitud 170,27, valor200 23,78, dolores200
   0,050, nivel 4 98,58, nivel 5 94,08, bytes
   2996/3012) y base107 la 107 (88,3 %, 13,72, -9,68,
   96,60, 94,28, 3009/3012). El candidato entrena peor
   (556,30 comidas frente a 589,73), cerrojo en el
   latido 4005, conteo de clase limpio ([219,83, 0, 0,
   1,98], signos 60/60) y de "cerca" de un solo lado
   ([95,17, 0, 0, 0], share [+1, 0]). Bayas 100 %,
   120,47 comidas, 0,20 dolores, aptitud 170,07, sobre
   el fresh (86,7 %, 102,57, 1,02, 143,87);
   pieza_apagada 71,7 % y -1,77. Herencia entera:
   valor200 23,75 frente a 17,68, comidas200 24,02
   frente a 19,68, dolores200 0,133 frente a 1,000.
   Invertido entero (100 %, 120,47, 0,03, 170,40);
   bytes 2977/3016. Sin clase 56,7 % y -40,33; clase
   revuelta 0,0 % y -1,13. Nivel 4 se cura entero:
   113,82 comidas (puerta 100) frente a 98,58 base133.
   Pero nivel 5 cae: 37,85 frente a puerta 90 y 94,08
   base133; aptitud 4+5 245,66 frente a 285,56 y
   285,29. La 77 entera (0,934, azar 3,381, bytes 924,
   edicion 100 %/0, vueltas 0,458/0,186).
   **Veredicto negativo bajo la puerta pre-declarada:**
   solo el nivel 5 no cruza; supervivencia, herencia
   entera, nivel 4, bytes, invertido y la 77 si. Dos
   mundos sentidos no bastan: los niveles 4 y 5 se
   sienten igual por el peligro y se distinguen por si
   el olor dice verdad. Siguiente, un cerrojo que
   distinga el nivel donde el olor miente, sentido por
   la propia vida. 11 tests nuevos en
   `tests/test_wsplang_round134_nano_two_world_bits.py`.

   Ronda 135 (2026-12-18): la duda de direccion rebaja
   el bit de "cerca" (`engine/nano_doubted_near_bit.py`,
   bonus tras el cerrojo multiplicado por la confianza
   complemento del peso del gradiente de la 82,
   (0,3 - peso) / 0,2; bit de clase en bayas entero,
   contar no cambia, sin bytes nuevos;
   doubted_near_bit=False es la 134 tal cual con bytes
   identicos). Protocolo 86-97, puerta sin mover
   (bayas >= 90 %, herencia entera, nivel 4 >= 100,
   nivel 5 >= 90, bytes <= 4096, invertido entero, la
   77 entera), 4560 pruebas: base134 reproduce la 134
   cifra a cifra (100 %, aptitud 170,07, valor200
   23,75, dolores200 0,133, nivel 4 113,82, nivel 5
   37,85, bytes 2977/3016) y base107 la 107 (88,3 %,
   13,72, -9,68, 96,60, 94,28, 3009/3012). El
   candidato entrena mejor (586,22 comidas frente a
   556,30), cerrojo en el latido 4005, conteo de clase
   limpio y de "cerca" de un solo lado ([107,28, 0, 0,
   0]). Bayas 100 %, 120,50 comidas, 0,20 dolores,
   aptitud 170,10; pieza_apagada 60,0 % y -2,78.
   Herencia entera: valor200 23,47 frente a 17,68,
   comidas200 23,77 frente a 19,68, dolores200 0,150
   frente a 1,000. Invertido entero (100 %, 120,47,
   0,03, 170,40); bytes 3010/3016. Sin clase 56,7 % y
   -40,33; clase revuelta 0,0 % y -0,98. Nivel 4 cruza
   entero: 107,22 comidas (puerta 100), confianza
   media 0,655. Nivel 5 se recupera de 37,85 a 79,68
   pero no cruza la puerta 90, confianza media 0,218,
   sorpresa media 0,308; aptitud 4+5 281,56 frente a
   245,66 base134 y 285,29 base107. La 77 entera
   (0,934, azar 3,381, bytes 924, edicion 100 %/0,
   vueltas 0,458/0,186).
   **Veredicto negativo bajo la puerta pre-declarada:**
   solo el nivel 5 no cruza; supervivencia, herencia
   entera, nivel 4, bytes, invertido y la 77 si. La
   duda distingue los niveles pero rebajar en
   proporcion deja demasiado bit donde el olor miente.
   Siguiente, que la duda calle del todo al cruzar su
   cota 0,3, o contar el bit de "cerca" solo cuando
   moverse hacia lo sentido acerca de verdad. 12 tests
   nuevos en
   `tests/test_wsplang_round135_nano_doubted_near_bit.py`.

   Ronda 136 (2026-12-18): el cerrojo de duda calla el
   bit de "cerca" (`engine/nano_doubt_latched_near_bit.py`,
   bit entero como la 134 mientras la sorpresa de
   direccion no cruce la cota alta 0,3 de la 82, y al
   cruzarla tras el cerrojo de peligro calla del todo
   el resto de la vida como la 133; bit de clase en
   bayas entero, cerrojo vivo que no viaja, contar no
   cambia, sin bytes nuevos;
   doubt_latched_near_bit=False es la 135 tal cual con
   bytes identicos). Protocolo 86-97, puerta sin mover
   (bayas >= 90 %, herencia entera, nivel 4 >= 100,
   nivel 5 >= 90, bytes <= 4096, invertido entero, la
   77 entera), 4560 pruebas: base135 reproduce la 135
   cifra a cifra (100 %, aptitud 170,10, valor200
   23,47, dolores200 0,150, nivel 4 107,22, nivel 5
   79,68, bytes 3010/3016) y base107 la 107 (88,3 %,
   13,72, -9,68, 96,60, 94,28, 3009/3012). El
   candidato entrena como la 133 (589,82 comidas y
   11,93 dolores), cerrojo cerrado en el latido
   4008,98 del entrenamiento en las 60 semillas,
   conteo de clase limpio y de "cerca" de un solo lado
   ([109,52, 0, 0, 0]). Bayas 100 %, 120,43 comidas,
   0,08 dolores, aptitud 170,27; pieza_apagada 70,0 %
   y -0,72. Herencia entera: valor200 23,78 frente a
   17,68, comidas200 23,88 frente a 19,68, dolores200
   0,050 frente a 1,000. Invertido entero (100 %,
   120,47, 0,03, 170,40); bytes 3001/3016. Sin clase
   56,7 % y -40,33; clase revuelta 0,0 % y -1,00.
   Nivel 5 se cura entero: 94,23 comidas (puerta 90),
   cerrojo en el latido 12,37 en las 60 semillas.
   Pero nivel 4 cae: 99,07 frente a puerta 100,
   cerrojo tambien en las 60 semillas en el latido
   44,28; aptitud 4+5 286,57 frente a 281,56 base135
   y 285,29 base107. La 77 entera (0,934, azar 3,381,
   bytes 924, edicion 100 %/0, vueltas 0,458/0,186).
   **Veredicto negativo bajo la puerta pre-declarada:**
   solo el nivel 4 no cruza, por 0,93 comidas;
   supervivencia, herencia entera, nivel 5, bytes,
   invertido y la 77 si. El cerrojo sin reapertura no
   distingue, solo llega antes en el 5 que en el 4.
   Siguiente, cerrojo con reapertura en la cota baja
   0,1 de la 82, o contar el bit de "cerca" solo
   cuando moverse hacia lo sentido acerca de verdad.
   11 tests nuevos en
   `tests/test_wsplang_round136_nano_doubt_latched_near_bit.py`.

   Ronda 137 (2026-12-18): el cerrojo de duda se reabre
   en la cota baja (`engine/nano_reopening_doubt_latch.py`,
   cierra en la cota alta 0,3 de la 82 como la 136 y se
   reabre en la cota baja 0,1, histeresis entre las dos
   cotas existentes sin constante nueva; cerrado el bit
   de "cerca" calla del todo, abierto manda entero, bit
   de clase en bayas entero, cerrojo vivo que no viaja,
   contar no cambia, sin bytes nuevos;
   reopening_doubt_latch=False es la 136 tal cual con
   bytes identicos). Protocolo 86-97, puerta sin mover
   (bayas >= 90 %, herencia entera, nivel 4 >= 100,
   nivel 5 >= 90, bytes <= 4096, invertido entero, la
   77 entera), 4560 pruebas: base136 reproduce la 136
   cifra a cifra (100 %, aptitud 170,27, valor200
   23,78, dolores200 0,050, nivel 4 99,07, nivel 5
   94,23, bytes 3001/3016) y base107 la 107 (88,3 %,
   13,72, -9,68, 96,60, 94,28, 3009/3012). El
   candidato entrena mejor que base136 (595,57 comidas
   y 12,15 dolores), primer cierre en el latido
   4008,98 en las 60 semillas, 41,67 reaperturas al
   entrenar, conteo de clase limpio y de "cerca" de un
   solo lado ([114,72, 0, 0, 0]). Bayas 100 %, 120,22
   comidas, 0,12 dolores, aptitud 169,98;
   pieza_apagada 65,0 % y -2,25. Herencia entera:
   valor200 23,67 frente a 17,68, comidas200 23,80
   frente a 19,68, dolores200 0,067 frente a 1,000.
   Invertido entero (100 %, 120,47, 0,03, 170,40);
   bytes 3004/3016. Sin clase 56,7 % y -40,33; clase
   revuelta 0,0 % y -1,00. Nivel 4 se cura entero:
   108,63 comidas (puerta 100), 17,80 reaperturas,
   199,63 latidos cerrado. Nivel 5 cruza por 0,60:
   90,60 comidas (puerta 90), 25,83 reaperturas, 893,25
   latidos cerrado; aptitud 4+5 293,16 frente a 286,57
   base136 y 285,29 base107. La 77 entera (0,934, azar
   3,381, bytes 924, edicion 100 %/0, vueltas
   0,458/0,186).
   **Veredicto POSITIVO bajo la puerta pre-declarada:**
   todo cruza a la vez por primera vez, el nivel 5 por
   0,60 comidas. La histeresis distingue: cerrado 893
   de 1000 latidos donde el olor miente y solo 200
   donde dice verdad. Siguiente, subir el mundo para
   obligar a componer con geometria no letal y esta
   puerta como no-regresion. 11 tests nuevos en
   `tests/test_wsplang_round137_nano_reopening_doubt_latch.py`.

   Ronda 138 (2026-12-18): subir el mundo para obligar
   a componer clase x lado (`engine/nano_side_kind_bit.py`,
   mundo nuevo SideKindWorld: una baya en anillo de 21,
   clase al azar al reaparecer, alimenta si la clase
   difiere del lado de aproximacion y envenena si
   coincide; humo previo: con dos bayas el oraculo muere
   oscilando en el antipodo, con una vive entero 100 %,
   94,68 comidas, 0 dolores, y el solo-clase muere;
   pieza: conteo propio por celdas lado x clase con
   reinicio de epoca por celda, bonus 0,3*share de la
   celda rebajado x(1-hambre) por enmienda declarada
   antes de la demo, celdas en 8 bytes contados nuevos;
   side_kind_bit=False es la 137 tal cual con bytes
   identicos). Puerta: la entera de la 137 sin mover mas
   mundo nuevo heredero >= 90 % supervivencia, >= 60
   comidas, <= 10 dolores; 5160 pruebas: base137 y
   base107 reproducidas cifra a cifra. Bayas 100 %,
   119,95 comidas, 0,18 dolores, aptitud 169,58;
   herencia entera; invertido entero; bytes 3020/3024;
   la 77 entera; nivel 4 108,47 pero nivel 5 cae a
   89,53 (puerta 90). Mundo clase x lado: heredero
   candidato 61,7 % supervivencia, 52,15 comidas, 1,65
   dolores, signos 37/60; base137 0 % y 0,48 comidas,
   pieza_apagada 26,7 % y 41,32 dolores, sin_clase
   28,3 %, clase_revuelta 28,3 %; fresh compone 95,0 %,
   87,07 comidas, 2,13 dolores, signos 57/60.
   **Veredicto NEGATIVO bajo la puerta pre-declarada:**
   mundo nuevo y nivel 5 no cruzan. Componer se aprende
   de la propia vida; heredarlo al reves atrapa al
   heredero en el antipodo en 23 de 60 semillas.
   Siguiente: celda heredada sin confirmar mandando
   rebajada y la propia entera, o duda por ayuno
   sostenido. 12 tests nuevos en
   `tests/test_wsplang_round138_nano_side_kind_bit.py`.

   Ronda 139 (2026-12-18): la celda confirmada por
   vida propia manda entera
   (`engine/nano_confirmed_side_bit.py`, sobre la 138
   sin tocar clases anteriores, sin op nuevo, sin
   constantes nuevas y sin bytes nuevos; la rebaja por
   hambre x(1-hambre) del bonus por celda solo se
   aplica a la celda sin desenlace decisivo propio en
   esta vida, confirmada manda 0,3*share entero;
   confirmacion por celda en estado vivo, no viaja, el
   heredero nace sin confirmar y el fresh no paga la
   rebaja; confirmed_side_bit=False es la 138 tal cual
   con bytes identicos). Puerta sin mover, 5160
   pruebas: base138 y base107 reproducidas cifra a
   cifra. Candidato entrena peor (550,33 comidas, 5,35
   muertes frente a 672,67 y 0 base138). Bayas 100 %,
   120,28 comidas, 0,05 dolores, aptitud 170,18;
   herencia entera; invertido entero; bytes 3007/3024;
   la 77 entera; nivel 4 108,60 y nivel 5 se cura a
   90,77. Mundo clase x lado: heredero 66,7 %, 55,28
   comidas, 1,12 dolores, signos 40/60, sin cruzar
   90 %/60; pieza_apagada 25,0 %, sin_clase 28,3 %,
   clase_revuelta 0,0 %; fresh compone 96,7 %, 88,62
   comidas, signos 58/60; ley invertida heredero
   65,0 %. **Veredicto NEGATIVO bajo la puerta
   pre-declarada:** solo el mundo nuevo no cruza.
   Confirmar compra el nivel 5 y un poco de heredero,
   pero la trampa sigue antes del primer desenlace:
   las celdas oeste solo se confirman en el 73 % y el
   67 % de las semillas. Siguiente: duda por ayuno
   sostenido que calle la regla heredada hasta probar.
   12 tests nuevos en
   `tests/test_wsplang_round139_nano_confirmed_side_bit.py`.

   Ronda 140 (2026-12-19): duda por ayuno sostenido,
   la heredada calla hasta probar
   (`engine/nano_fasting_doubt_bit.py`, sobre la 139
   sin tocar clases anteriores, sin op nuevo, sin
   constantes nuevas y sin bytes nuevos; latidos
   propios sin comer contados en estado vivo, al
   llegar al ritmo de consolidacion existente de 50
   latidos la celda sin confirmar calla del todo
   hasta probar o hasta comer, la confirmada nunca
   calla, el fresh no paga; fasting_doubt_bit=False
   es la 139 tal cual con bytes identicos). Puerta
   sin mover, 5160 pruebas: base139 y base107
   reproducidas cifra a cifra; candidato identico a
   la 139 en entrenamiento y protocolo viejo (ayuno
   maximo en bayas 17,18 latidos, nunca llega a 50):
   bayas 100 %, 120,28 comidas, 0,05 dolores,
   aptitud 170,18, herencia entera, invertido
   entero, bytes 3007/3024, la 77 entera, nivel 4
   108,60, nivel 5 90,77. Mundo clase x lado:
   heredero cruza entero, 95,0 % supervivencia,
   83,20 comidas, 1,45 dolores, signos 57/60,
   celdas oeste confirmadas en 100 % y 95 %,
   ayuno maximo 65,07 y 17,03 latidos callada;
   pieza_apagada 25,0 %, sin_clase 28,3 %,
   clase_revuelta 0,0 %; fresh 96,7 %, 88,62
   comidas, signos 58/60; ley invertida heredero
   91,7 %. **Veredicto POSITIVO bajo la puerta
   pre-declarada:** todo cruza a la vez, tambien el
   mundo nuevo. Donde la regla acierta se come y
   nunca calla; donde atrapa, el cuerpo ayuna, la
   regla calla y el heredero prueba. Siguiente:
   subir el mundo otra vez para componer mas, con
   esta puerta entera como no-regresion. 12 tests
   nuevos en
   `tests/test_wsplang_round140_nano_fasting_doubt_bit.py`.

   Ronda 141 (2026-12-19): la ley cambia en vida,
   el ayuno duda tambien de lo vivido
   (`engine/nano_changing_law_bit.py`, sobre la 140
   sin tocar clases anteriores, sin op nuevo, sin
   constantes nuevas y sin bytes nuevos; mundo
   clase x lado cuya ley se invierte sin aviso en
   el latido 500 de 1000, y al ayunar 50 latidos la
   celda calla este confirmada o no hasta comer;
   fasting_doubt_confirmed=False es la 140 tal cual
   con bytes identicos). Puerta de la 140 entera
   mas mundo nuevo heredero y fresh >= 90 %,
   >= 60 comidas, <= 10 dolores; 5640 pruebas:
   base140 y base107 reproducidas cifra a cifra;
   candidato entrena mejor (677,82 comidas, 0
   muertes frente a 550,33 y 5,35) y la puerta
   vieja cruza (bayas 100 %, 120,38 comidas, 0,13
   dolores, herencia entera con fresh en bayas
   caido a 75,0 % declarado, nivel 4 108,67,
   nivel 5 90,00 exactos, invertido entero, bytes
   3017/3024, la 77 entera, clase x lado heredero
   91,7 % y 81,05 comidas). Mundo ley cambiante:
   heredero 76,7 %, 65,17 comidas, 5,62 dolores,
   signos de la ley invertida 46/60; base140 muere
   entero (0 %, ayuno maximo 157,5), pieza_apagada
   36,7 %, sin_clase 38,3 %, clase_revuelta
   31,7 %; fresh 75,0 %, 66,10 comidas.
   **Veredicto NEGATIVO bajo la puerta
   pre-declarada:** solo la supervivencia en el
   mundo nuevo no cruza; dudar de lo vivido compra
   la vida (0 % a 76,7 %) pero 50 latidos de ayuno
   llegan tarde para una de cada cuatro vidas.
   Siguiente: que la confirmacion caduque sin
   desenlace, o duda por contradiccion sentida.
   12 tests nuevos en
   `tests/test_wsplang_round141_nano_changing_law_bit.py`.


   Ronda 142 (2026-12-19): duda por contradiccion
   sentida (`engine/nano_contradiction_doubt_bit.py`,
   sobre la 141 sin tocar clases anteriores, sin op
   nuevo, sin constantes nuevas y sin bytes nuevos;
   desenlace decisivo que desmiente una celda
   confirmada desconfirma las cuatro celdas clase x
   lado y la sin confirmar calla del todo hasta
   probarse de nuevo; contradiction_doubt_bit=False
   es la 141 tal cual con bytes identicos; enmienda
   declarada antes de la demo: la contradiccion
   tambien se siente entrenando al cambiar el
   significado del segundo hueco entre fases, alias
   de la 129). Puerta de la 141 entera sin mover;
   5640 pruebas: base141 y base107 reproducidas
   cifra a cifra; candidato entrena un poco peor
   (671,35 comidas, 3,0 contradicciones de fase) y
   bayas 100 %, herencia entera, nivel 4 108,75,
   invertido entero, bytes 3016/3024, la 77 entera,
   clase x lado heredero 90,0 % exactos cruzan;
   nivel 5 cae a 89,92, por 0,08. Mundo ley
   cambiante: heredero cruza entero, 90,0 %
   exactos, 78,30 comidas, 4,05 dolores, signos
   54/60, 0,90 contradicciones de media;
   pieza_apagada 40,0 %, sin_clase 38,3 %,
   clase_revuelta 38,3 %; fresh 86,7 %, 79,78
   comidas. **Veredicto NEGATIVO bajo la puerta
   pre-declarada:** solo el fresh en ley cambiante
   y el nivel 5 no cruzan; la contradiccion compra
   la vida sin esperar al ayuno (76,7 % a 90,0 %
   heredero) y cobra donde el hueco cambia de
   significado sin que la ley cambie. Siguiente:
   separar el significado del hueco por mundo
   sentido, o que la confirmacion caduque sin
   desenlace. 12 tests nuevos en
   `tests/test_wsplang_round142_nano_contradiction_doubt_bit.py`.


   Ronda 143 (2026-12-19): la duda invierte lo no
   probado (`engine/nano_inverted_doubt_bit.py`,
   sobre la 142 sin tocar clases anteriores, sin op
   nuevo, sin constantes nuevas y sin bytes nuevos;
   mientras dure la duda por contradiccion la celda
   sin confirmar manda invertida entera, -0,3 por
   cuota, en vez de callar; el ayuno sigue callando
   a los 50 latidos; inverted_doubt_bit=False es la
   142 tal cual con bytes identicos; humo previo: las
   contradicciones de fase tambien son unanimes, la
   unanimidad no separa el significado del hueco).
   Puerta de la 142 entera sin mover; 5640 pruebas:
   base142 y base107 reproducidas cifra a cifra;
   entrenando la inversion cobra (532,53 comidas
   frente a 671,35 base142, 890,12 latidos
   invertidos) y aun asi bayas 100 %, herencia
   entera, nivel 4 108,68, nivel 5 90,00 exactos,
   invertido entero, bytes 3020/3024, la 77 entera,
   clase x lado heredero 90,0 % exactos cruzan.
   Mundo ley cambiante: heredero cruza entero,
   90,0 % exactos, 80,43 comidas, 2,93 dolores;
   pieza_apagada 38,3 %, sin_clase 38,3 %,
   clase_revuelta 36,7 %; signos al cerrar 0/60
   declarado, lo invertido guia sin reescribir las
   cuotas; fresh 88,3 %, 81,03 comidas, desde
   86,7 % en la 142, y muere aprendiendo tambien
   sin cambio de ley. **Veredicto NEGATIVO bajo la
   puerta pre-declarada:** solo el fresh en ley
   cambiante no cruza, por una semilla; invertir
   compra donde callar dejaba mandar al almacen y
   cobra entrenando donde el hueco cambia de
   significado. Siguiente: retirar o rebajar el
   ayuno que calla lo confirmado (141), que cobra
   al fresh aprendiendo, o escribir lo invertido
   en las cuotas. 12 tests nuevos en
   `tests/test_wsplang_round143_nano_inverted_doubt_bit.py`.

   Ronda 144 (2026-12-19): retirar el silencio por
   ayuno de lo confirmado
   (`engine/nano_retired_fasting_silence_bit.py`,
   sobre la 143 sin tocar clases anteriores, sin op
   nuevo, sin constantes nuevas y sin bytes nuevos;
   el ayuno ya no calla la celda confirmada, lo
   vivido manda entero tambien hambriento como en la
   140, se conserva el silencio de la sin confirmar;
   retired_fasting_silence=False es la 143 tal cual
   con bytes identicos). Puerta de la 143 entera sin
   mover; 5640 pruebas: base143 y base107
   reproducidas cifra a cifra; entrenando cobra en
   muertes (3,88 frente a 0,10 base143, ayuno maximo
   683,2 latidos) y aun asi bayas 100 %, herencia
   entera, nivel 4 108,33, nivel 5 90,53, invertido
   entero, bytes 3017/3024, la 77 entera cruzan.
   Clase x lado heredero 96,7 %, 85,92 comidas, y el
   fresh recupera el 96,7 % de la 139. Mundo ley
   cambiante: heredero 96,7 %, 84,92 comidas, 2,42
   dolores; fresh 96,7 %, 87,98 comidas, desde
   88,3 %; pieza_apagada 35,0 %, sin_clase 38,3 %,
   clase_revuelta 0,0 %; signos al cerrar 0/60
   declarado. **Veredicto POSITIVO bajo la puerta
   pre-declarada:** todo cruza a la vez; el silencio
   de la 141 era andamio, cuando la contradiccion
   aprendio a dudar de lo vivido el andamio cobraba
   al que aprendia y ya no compraba nada al
   heredero. Siguiente: subir el mundo otra vez con
   esta puerta entera como no-regresion, o escribir
   lo invertido en las cuotas. 12 tests nuevos en
   `tests/test_wsplang_round144_nano_retired_fasting_silence_bit.py`.

   Ronda 145 (2026-12-19): la ley cambia dos veces y
   lo invertido se escribe
   (`engine/nano_written_inversion_bit.py`, mundo
   TwiceChangingSideKindWorld con inversiones sin
   aviso en los latidos 333 y 666; sobre la 144 sin
   tocar clases anteriores, sin op nuevo, sin
   constantes nuevas y sin bytes nuevos; al sentir la
   contradiccion se intercambian [comidas, dolores]
   en las cuatro celdas y la sin confirmar manda
   entera con su cuota ya escrita;
   written_inversion_bit=False es la 144 tal cual con
   bytes identicos). Puerta de la 144 entera mas ley
   que cambia dos veces heredero y fresh; 6120
   pruebas: base144 y base107 reproducidas cifra a
   cifra; bayas 100 %, herencia entera, nivel 4
   108,83, nivel 5 90,58, invertido entero, bytes
   3017/3024, la 77 entera cruzan. Clase x lado
   heredero 96,7 %, 84,73 comidas. Ley cambiante
   heredero 96,7 %, 84,23 comidas, signos al cerrar
   58/60 frente a 0/60 sin escribir; fresh 96,7 %.
   Ley que cambia dos veces: heredero 96,7 %, 83,15
   comidas, 3,47 dolores, 1,93 escrituras, signos
   58/60 frente a 95,0 % y 14/60 base144; fresh
   96,7 %, 87,25 comidas; pieza_apagada 30,0 %,
   sin_clase 33,3 %, clase_revuelta 1,7 %.
   **Veredicto POSITIVO bajo la puerta
   pre-declarada:** todo cruza a la vez; escribir lo
   invertido hace que la cuota diga lo que la guia
   hace, los signos viajan y la segunda
   contradiccion reescribe. Siguiente: subir el mundo
   otra vez (deriva, u otra dimension) con esta
   puerta entera como no-regresion. 12 tests nuevos
   en `tests/test_wsplang_round145_nano_written_inversion_bit.py`.

   Ronda 146 (2026-12-19): la ley deriva y sin salida
   el hambre calla la regla
   (`engine/nano_no_exit_bit.py`, mundo
   DriftingSideKindWorld con probabilidad de ley
   invertida creciendo linealmente de 0 a 1 entre los
   latidos 400 y 600; sobre la 145 sin tocar clases
   anteriores, sin op nuevo y sin bytes nuevos, unica
   cota la mitad de la escala del hambre; si las dos
   celdas de la clase sentida anuncian no alimentar y
   el hambre llega a la mitad, el bonus calla entero y
   mandan almacen y gradiente; no_exit_bit=False es la
   145 tal cual con bytes identicos). Puerta de la 145
   entera mas deriva heredero y fresh; 6600 pruebas:
   base145 y base107 reproducidas cifra a cifra; bayas
   100 %, herencia entera, nivel 4 108,77, nivel 5
   90,42, invertido exacto 90,0 %, bytes 3020/3024, la
   77 entera cruzan. Clase x lado heredero 96,7 %,
   84,68 comidas; ley cambiante 96,7 %, 83,57; dos
   veces 96,7 %, 83,45; fresh 95,0 % en los tres.
   Deriva: heredero 80,0 %, 61,77 comidas, 7,90
   dolores, 23,33 latidos callados, signos 48/60,
   frente a base145 10,0 % y 38,68 comidas; fresh
   70,0 %, 62,33 comidas, 8,83 dolores;
   pieza_apagada 41,7 %, sin_clase 25,0 %,
   clase_revuelta 10,0 %. **Veredicto NEGATIVO bajo la
   puerta pre-declarada:** solo la supervivencia en
   deriva, heredero y fresh, no cruza; callar sin
   salida compra la vida de 10 % a 80 %, pero probar a
   ciegas no basta con 200 latidos de mezcla.
   Siguiente: escritura por contradiccion con mayoria
   sentida, para no escribir el ruido de la deriva.
   12 tests nuevos en
   `tests/test_wsplang_round146_nano_no_exit_bit.py`.

   Ronda 147 (2026-12-19): la escritura exige mayoria
   sentida (`engine/nano_majority_doubt_bit.py`; sobre
   la 146 sin tocar clases anteriores, sin op nuevo,
   sin constantes nuevas y sin bytes nuevos; la
   primera contradiccion sentida abre la duda y lo no
   probado manda invertido pero no escribe, la celda
   queda pendiente; una segunda en celda distinta es
   mayoria y lo invertido se escribe en las cuatro
   celdas; la misma celda dos veces no es mayoria y
   si la duda se cierra la pendiente se limpia;
   majority_doubt_bit=False es la 146 tal cual con
   bytes identicos). Puerta de la 146 entera mas
   deriva heredero y fresh; 6600 pruebas: base146 y
   base107 reproducidas cifra a cifra; bayas 100 %,
   herencia entera, nivel 4 108,55, nivel 5 90,75,
   invertido 100 % (sana desde el 90,0 % exacto),
   bytes 3021/3024, la 77 entera cruzan. Clase x lado
   heredero 98,3 %, 87,18 comidas; ley cambiante
   98,3 %, 86,13 sin escribir nunca; dos veces
   98,3 %, 81,83; fresh 95,0 % en los tres. Deriva:
   heredero 78,3 %, 65,40 comidas, 7,70 dolores,
   0,88 escrituras por mayoria frente a 2,95 base146,
   signos 37/60 frente a 48/60; fresh 70,0 %, 64,52
   comidas, 8,22 dolores; pieza_apagada 25,0 %,
   sin_clase 25,0 %, clase_revuelta 15,0 %.
   **Veredicto NEGATIVO bajo la puerta
   pre-declarada:** solo la supervivencia en deriva,
   heredero y fresh, no cruza; esperar mayoria come
   mas y duele menos pero muere una semilla mas, y
   los signos caen porque lo invertido manda sin
   escribirse. Siguiente: cuota que se ablanda al
   escribir, desenlace pesado por la mezcla, o
   probar sin salida hacia la comida; que la cadena
   elija. 12 tests nuevos en
   `tests/test_wsplang_round147_nano_majority_doubt_bit.py`.

   Ronda 148 (2026-12-20): la mezcla se escribe
   blanda y sin salida se prueba por el lado menos
   malo (`engine/nano_softened_probe_bit.py`; sobre
   la 147 sin tocar clases anteriores, sin op nuevo,
   sin constantes nuevas y sin bytes nuevos; la
   mayoria se retira, al sentir la contradiccion lo
   invertido se escribe intercambiando y partiendo
   por la mitad las cuentas de las cuatro celdas, la
   duda no se abre y las celdas siguen confirmadas;
   sin salida y con hambre a la mitad el bonus manda
   el lado menos malo en vez de callar ciego;
   softened_probe_bit=False es la 147 tal cual con
   bytes identicos). Puerta de la 147 entera mas
   deriva heredero y fresh; 6600 pruebas: base147 y
   base107 reproducidas cifra a cifra; bayas 96,7 %,
   herencia entera, nivel 4 108,53, nivel 5 89,67
   (puerta 90), invertido exacto 90,0 %, bytes
   3020/3024, la 77 entera. Clase x lado heredero
   93,3 %, 82,05 comidas; ley cambiante 93,3 %,
   80,75; dos veces 93,3 %, 80,68; fresh 100 % en
   los tres. Deriva: heredero 83,3 %, 65,13 comidas,
   8,63 dolores, signos 43/60; fresh 88,3 % a una
   semilla, 73,50 comidas, 7,88 dolores;
   pieza_apagada 20,0 %, sin_clase 25,0 %,
   clase_revuelta 16,7 %. **Veredicto NEGATIVO bajo
   la puerta pre-declarada:** no cruzan la
   supervivencia en deriva, heredero y fresh, ni el
   nivel 5; la pieza transforma al fresh (deriva de
   70,0 % a 88,3 %) y sube al heredero en deriva de
   78,3 % a 83,3 %, pero entrenando cobra en el
   almacen que viaja y el heredero cae de 98,3 % a
   93,3 % en los mundos de lado. Siguiente: que la
   pieza no cobre entrenando, probar solo tras
   contradiccion sentida en esta vida. 12 tests
   nuevos en
   `tests/test_wsplang_round148_nano_softened_probe_bit.py`.

   Ronda 149 (2026-12-20): ablandar solo cuando la
   mezcla se siente en las dos clases, y sin salida
   callar (`engine/nano_both_kinds_bit.py`; sobre la
   148 sin tocar clases anteriores, sin op nuevo,
   sin constantes nuevas y sin bytes nuevos; la
   prueba relativa se retira y sin salida el bonus
   calla entero como en la 146; al sentir la
   contradiccion, si en esta vida solo se ha
   contradicho una clase lo invertido se escribe
   entero como en la 145, y si la contradiccion es
   de la otra clase el cerrojo se arma y desde
   entonces cada contradiccion escribe blando como
   en la 148; both_kinds_bit=False es la 148 tal
   cual con bytes identicos). Humo previo: la prueba
   no cobra entrenando, cobran las escrituras
   blandas; las contradicciones entrenando son todas
   de la clase 1 y en deriva se sienten en las dos.
   Puerta de la 148 entera; 6600 pruebas: base148 y
   base107 reproducidas cifra a cifra; entrenando
   0 escrituras blandas, muertes 0,53 y comidas
   541,00 frente a 0,80 y 528,73 base148; bayas
   100 %, herencia entera, nivel 4 108,77, nivel 5
   90,42, invertido exacto 90,0 %, bytes 3020/3024,
   la 77 entera, las cifras de la 146. Clase x lado
   heredero 96,7 %, 84,68 comidas; ley cambiante
   96,7 %, 83,57; dos veces 96,7 %, 83,45; fresh
   95,0 % en los tres. Deriva: heredero 75,0 %,
   61,33 comidas, 8,35 dolores, 1,95 escrituras
   blandas frente a 5,08 base148, signos 41/60;
   fresh 70,0 %, 63,45 comidas, 8,95 dolores;
   pieza_apagada 41,7 %, sin_clase 25,0 %,
   clase_revuelta 11,7 %. **Veredicto NEGATIVO bajo
   la puerta pre-declarada:** solo la supervivencia
   en deriva, heredero y fresh, no cruza; no cobrar
   entrenando sana la herencia de vuelta a las
   cifras de la 146, pero el cerrojo se arma tarde
   en la mezcla y callar pierde lo que la prueba
   relativa gano (deriva de 83,3 %/88,3 % a
   75,0 %/70,0 %). Siguiente: un discriminador mas
   temprano que no cobre entrenando; que la cadena
   elija. Nota de roadmap prometida: «Breaking the
   Token Ceiling» (Meta FAIR + University of
   Washington, post de X de CrazyShyyt 2026-12-19;
   cifras del post sin verificar: el diccionario de
   embeddings es ~500M parametros, ~29 % de un
   modelo de 1B con vocabulario de 100K tokens;
   tokens contra bytes con los mismos 1.280M en el
   transformador y destilacion End-Of-Token en una
   pasada; con mas computo el de bytes supera al de
   tokens segun extrapolaciones del post). Nos toca
   porque el bit de clase no vive como direccion
   limpia en los embeddings (coseno 0,09-0,24 frente
   a puerta 0,7) y un modelo de bytes no tiene ese
   diccionario que diseccionar ni que escribir;
   candidato con puerta sin encolar, como manda el
   roadmap §20.5: comparar la diseccion en tokens
   contra bytes del mismo tamano. 12 tests nuevos en
   `tests/test_wsplang_round149_nano_both_kinds_bit.py`.


   Ronda 150 (2026-12-20): la contradiccion
   reescribe solo su clase, entera
   (`engine/nano_local_kind_bit.py`; sobre la 149 sin
   tocar clases anteriores, sin op nuevo, sin
   constantes nuevas y sin bytes nuevos; al sentir la
   contradiccion, las dos celdas de la clase
   contradicha intercambian [comidas, dolores]
   enteras y la otra clase no se toca, sin escritura
   blanda ni cerrojo de las dos clases, la localidad
   sustituye al discriminador; sin salida el bonus
   sigue callando entero como en la 146/149;
   local_kind_bit=False es la 149 tal cual con bytes
   identicos). Humo previo: la oscilacion en la celda
   sube el fresh en deriva a 100 % pero ablanda
   entrenando y el nivel 5 cae a 88,9; la escritura
   local entrena con 0 muertes y 677,75 comidas.
   Puerta de la 149 entera; 6600 pruebas: base149 y
   base107 reproducidas cifra a cifra; entrenando
   0 muertes y 676,03 comidas frente a 0,53 y 541,00
   base149, 3,00 escrituras locales y 0 blandas;
   bayas 100 %, herencia entera, nivel 4 108,88,
   nivel 5 90,18, invertido entero 100 %, bytes
   3020/3024, la 77 entera. Clase x lado heredero
   96,7 %, 84,58 comidas; ley cambiante 96,7 %,
   82,65; dos veces 96,7 %, 80,62; fresh 95,0 %,
   95,0 % y 93,3 %. Deriva: heredero 80,0 %, 65,77
   comidas, 7,47 dolores, 5,40 escrituras locales,
   signos 39/60; fresh 85,0 %, 76,60 comidas, 8,07
   dolores, signos 54/60; pieza_apagada 33,3 %,
   sin_clase 25,0 %, clase_revuelta 13,3 %.
   **Veredicto NEGATIVO bajo la puerta
   pre-declarada:** solo la supervivencia en deriva,
   heredero y fresh, no cruza; todo lo demas si,
   nivel 5 incluido. La escritura local es el
   discriminador mas temprano que no cobra
   ablandando y la deriva sube de 75,0 %/70,0 % a
   80,0 %/85,0 %, pero el heredero sigue escribiendo
   y desescribiendo por clases en la mezcla.
   Siguiente: que la escritura local no se deshaga a
   si misma en la mezcla; que la cadena elija. 12
   tests nuevos en
   `tests/test_wsplang_round150_nano_local_kind_bit.py`.

   Ronda 151 (2026-12-21): sin salida, probar el
   lado menos malo desde un quinto del hambre
   (`engine/nano_early_probe_bit.py`; sobre la 150
   sin tocar clases anteriores, sin op nuevo y sin
   bytes nuevos; la escritura local queda intacta y,
   sin salida y con hambre al menos 0,20, el bonus es
   la prueba relativa de la 148 en vez del silencio
   sin salida de la 146/149/150 que pedia la mitad
   del hambre; early_probe_bit=False es la 150 tal
   cual con bytes identicos). Humo previo: la
   memoria de la ultima escritura en todas sus formas
   empeora la deriva o cobra entrenando; probar con
   la cota de la mitad llega tarde para el heredero;
   el barrido de la cota separa 0,20 (deriva 90 %/95 %
   en el humo, nivel 5 89,60), declarado como
   elegido en el humo. Puerta de la 150 entera; 6600
   pruebas: base150 y base107 reproducidas cifra a
   cifra; entrenando 0,017 muertes y 684,13 comidas
   frente a 0 y 676,03 base150; bayas 100 %,
   herencia entera, nivel 4 108,70, nivel 5 89,40,
   invertido entero 100 %, bytes 3017/3024, la 77
   entera. Clase x lado heredero 96,7 %, 86,52
   comidas; ley cambiante 96,7 %, 84,82; dos veces
   96,7 %, 82,82; fresh 100 % en los tres. Deriva:
   heredero 88,3 %, 73,08 comidas, 9,65 dolores,
   36,25 latidos de prueba, signos 44/60; fresh
   90,0 %, 81,53 comidas, 8,13 dolores, signos
   56/60; pieza_apagada 23,3 %, sin_clase 25,0 %,
   clase_revuelta 10,0 %. **Veredicto NEGATIVO bajo
   la puerta pre-declarada:** no cruzan la deriva del
   heredero (88,3 % frente a 90 %, una semilla corta)
   ni el nivel 5 (89,40 frente a 90); todo lo demas
   si. Probar temprano es forma: la deriva sube de
   80,0 %/85,0 % a 88,3 %/90,0 %, pero cobra en
   dolores y en el nivel 5. Siguiente: probar
   temprano sin cobrar ahi; que la cadena elija. 11
   tests nuevos en
   `tests/test_wsplang_round151_nano_early_probe_bit.py`.
   MCP ejercitado y mejorado en la ronda: get_spec
   ya encuentra las notas 9.N de la spec 0.7
   (enrutado por seccion y parametro doc), con test.

   Ronda 152 (2026-12-21): sin salida sostenida
   seis latidos, probar el lado menos malo
   (`engine/nano_sustained_probe_bit.py`; sobre la
   151 sin tocar clases anteriores, sin op nuevo y
   sin bytes nuevos; la escritura local y la prueba
   relativa quedan intactas, pero la prueba solo se
   abre si la clase sentida lleva 6 latidos seguidos
   sin salida; sin sostenida manda el silencio de la
   150; sustained_probe_bit=False es la 151 tal cual
   con bytes identicos). Humo previo: probar tras la
   escritura llega tarde (deriva heredero 80 %); la
   fuerza creciente con el hambre no cambia las
   decisiones; sin salida sostenida separa el seis
   (deriva 100 %/95 % en el humo, nivel 5 90,05),
   declarado como elegido en el humo. Puerta de la
   151 entera; 6600 pruebas: base151 y base107
   reproducidas cifra a cifra; entrenando 0 muertes
   y 676,98 comidas frente a 0,017 y 684,13 base151;
   bayas 100 %, herencia entera, nivel 4 108,82,
   nivel 5 90,20, invertido entero 100 %, bytes
   3020/3024, la 77 entera. Clase x lado heredero
   96,7 %, 85,55 comidas; ley cambiante 96,7 %,
   83,67; dos veces 96,7 %, 81,53; fresh 98,3 % en
   los tres. Deriva: heredero 91,7 %, 75,92 comidas,
   9,12 dolores, 30,93 latidos de prueba, signos
   49/60; fresh 90,0 %, 81,68 comidas, 8,18 dolores,
   signos 57/60; pieza_apagada 33,3 %, sin_clase
   25,0 %, clase_revuelta 13,3 %. **Veredicto
   POSITIVO entero bajo la puerta pre-declarada:**
   cruza todo, y el mundo que deriva cruza entero
   por primera vez en la cadena. La mezcla sentida
   como duracion es la forma que faltaba. Siguiente:
   subir el mundo otra vez; que la cadena elija. 11
   tests nuevos en
   `tests/test_wsplang_round152_nano_sustained_probe_bit.py`.
   MCP ejercitado y mejorado en la ronda:
   round_status dice la ronda de la ultima nota y si
   nota y test coinciden, y validate_plan exige uso
   del MCP, sin push y exclusion de nanowsp_key,
   con test.

   Ronda 153 (2026-12-21): sin salida el doble de
   sostenida, partir las cuentas; deriva larga
   (`engine/nano_halved_counts_bit.py`; sobre la 152
   sin tocar clases anteriores, sin op nuevo y sin
   bytes nuevos; mundo nuevo cuya ley deriva entre
   350 y 650, mezcla de 300 latidos; si la racha sin
   salida llega a 12, las cuentas de lado × clase se
   parten por la mitad, una vez por episodio;
   halved_counts_bit=False es la 152 tal cual con
   bytes identicos). Humo previo: la deriva rapida
   es mas facil, lo que cuesta es la duracion de la
   mezcla (350–650: 80 %/95 % base152); partir al
   llegar la racha a 12 da 95 %/95 % en evaluacion,
   declarado como elegido en el humo. Puerta de la
   152 entera mas deriva larga heredero y fresh
   ≥90 %/≥60 comidas/≤10 dolores; 7080 pruebas:
   base152 y base107 reproducidas cifra a cifra;
   entrenando 0 muertes y 676,85 comidas; bayas
   100 %, herencia entera, nivel 4 108,97, nivel 5
   90,05, invertido entero 100 %, bytes 3020/3024,
   la 77 entera. Clase × lado, cambiante y dos veces
   heredero 95,0 %, fresh 96,7 %. Deriva vieja
   heredero 88,3 %, 77,25 comidas, 8,80 dolores,
   signos 55/60; fresh 90,0 %. Deriva larga heredero
   83,3 %, 71,60 comidas, 11,70 dolores, signos
   54/60 frente a 75,0 % y 41/60 base152; fresh
   83,3 %, 75,53, 11,90; pieza_apagada 23,3 %,
   sin_clase 25,0 %, clase_revuelta 15,0 %.
   **Veredicto NEGATIVO bajo la puerta
   pre-declarada:** no cruzan la deriva larga
   heredero y fresh ni la vieja del heredero; todo
   lo demas si. Partir a doble sostenida es forma,
   pero los dolores de la mezcla larga no bajan de
   10 y cobra una semilla en la vieja. Siguiente:
   bajar los dolores en la mezcla larga sin cobrar
   en la vieja; que la cadena elija. 10 tests nuevos
   en `tests/test_wsplang_round153_nano_halved_counts_bit.py`.
   MCP ejercitado y mejorado en la ronda: el error
   de seccion de get_spec ya es acotado, con nota
   anterior, sin volcar el indice entero, con test.

   Ronda 154 (2026-12-21): sin salida el doble de
   sostenida, probar el doble de fuerte
   (`engine/nano_doubled_probe_bit.py`; sobre la
   153 sin tocar clases anteriores, sin op nuevo y
   sin bytes nuevos; si la racha sin salida llega a
   12, el bonus de clase se duplica, en el mismo
   momento en que la 153 parte las cuentas;
   doubled_probe_bit=False es la 153 tal cual con
   bytes identicos). Humo previo: partir mas tarde,
   otra vez, cuarto o solo la clase sentida no
   bajan dolores; callar con hambre baja tampoco;
   duplicar el bonus a racha 12 baja dolores del
   heredero de 11,85 a 10,85 en el humo, declarado
   como elegido en el humo. Puerta de la 153 entera
   con deriva larga heredero y fresh
   ≥90 %/≥60 comidas/≤10 dolores; 7080 pruebas:
   base153 y base107 reproducidas cifra a cifra;
   entrenando 0 muertes y 676,80 comidas; bayas
   100 %, herencia entera, nivel 4 108,85, nivel 5
   89,83, invertido entero 100 %, bytes 3020/3024,
   la 77 entera. Clase × lado, cambiante y dos
   veces heredero 95,0 %, fresh 98,3 %. Deriva
   vieja heredero 88,3 %, 77,03 comidas, 8,70
   dolores; fresh 90,0 %. Deriva larga heredero
   83,3 %, 71,90 comidas, 11,22 dolores frente a
   11,70 base153; fresh 83,3 %, 75,45, 11,90;
   pieza_apagada 23,3 %, sin_clase 25,0 %,
   clase_revuelta 13,3 %. **Veredicto NEGATIVO bajo
   la puerta pre-declarada:** no cruzan la deriva
   larga heredero y fresh, la vieja del heredero
   ni el nivel 5; todo lo demas si. Probar el
   doble de fuerte baja dolores sin cobrar
   supervivencia, pero fresh no se mueve y el
   nivel 5 cae bajo puerta. Siguiente: que fresh
   tambien sienta la mezcla larga; que la cadena
   elija. 9 tests nuevos en
   `tests/test_wsplang_round154_nano_doubled_probe_bit.py`.
   MCP ejercitado y mejorado en la ronda: las
   pistas de get_spec nombran la ultima nota
   existente, no una fija, con test.

   Ronda 155 (2026-12-21): sin salida cuatro
   latidos, probar el doble de fuerte
   (`engine/nano_early_doubled_probe_bit.py`; sobre
   la 154 sin tocar clases anteriores, sin op nuevo
   y sin bytes nuevos; si la racha sin salida llega
   a 4, el bonus de clase se duplica, y a racha 12
   es el cuadruple porque el duplicado de la 154 ya
   va dentro; early_doubled_probe_bit=False es la
   154 tal cual con bytes identicos). Fresh apenas
   sentia la mezcla larga (prueba 2,98 latidos
   frente a 20,87 del heredero); humo previo de
   cuatro humos: casi nada que toque cuentas mueve
   a fresh, el peso del bonus si, y duplicar desde
   racha 4 entero da larga heredero 90 % y fresh
   90 % con dolores 10,75/11,50 en el humo,
   declarado como elegido en el humo. Puerta de la
   154 entera con deriva larga heredero y fresh
   ≥90 %/≥60 comidas/≤10 dolores y nivel 5 ≥90;
   7080 pruebas: base154 y base107 reproducidas
   cifra a cifra; entrenando 0 muertes y 677,25
   comidas; bayas 100 %, herencia entera, nivel 4
   109,15, nivel 5 90,20, invertido entero 100 %,
   bytes 3017/3024, la 77 entera. Clase × lado,
   cambiante y dos veces heredero 95,0 %, fresh
   98,3 %. Deriva vieja heredero 81,7 %, 73,93
   comidas, 8,82 dolores; fresh 90,0 %. Deriva
   larga heredero 86,7 %, 73,42 comidas, 11,60
   dolores; fresh 81,7 %, 74,62, 11,47 frente a
   11,90 base154; pieza_apagada 28,3 %, sin_clase
   25,0 %, clase_revuelta 11,7 %. **Veredicto
   NEGATIVO bajo la puerta pre-declarada:** no
   cruzan la deriva larga heredero y fresh ni la
   vieja del heredero; todo lo demas si, nivel 5
   incluido. Duplicar antes mueve a fresh pero
   cobra supervivencia en la vieja y en fresh.
   Siguiente: bajar dolores sin cobrar
   supervivencia; que la cadena elija. 9 tests
   nuevos en
   `tests/test_wsplang_round155_nano_early_doubled_probe_bit.py`.
   MCP ejercitado y mejorado en la ronda:
   validate_plan comprueba tambien humo, riesgos,
   suite y nota, con test.

   Ronda 156 (2026-12-21): sin salida cuatro
   latidos, dados a mitad
   (`engine/nano_calm_dice_bit.py`; sobre la 155
   sin tocar clases anteriores, sin op nuevo y sin
   bytes nuevos; si la racha sin salida llega a 4,
   el epsilon de ese latido se parte por la mitad
   al actuar y se restaura despues;
   calm_dice_bit=False es la 155 tal cual con
   bytes identicos). Seis humos previos:
   refractario y esperar bajan dolores cobrando
   supervivencia, partir a racha 8 sube
   supervivencia pero dolores y entero cobra
   entrenando, partir en duda no se dispara, y
   epsilon mitad desde racha 4 entero da larga
   heredero 85 % y 10,75 dolores, fresh 90 % y
   11,45, vieja 95 %, nivel 5 88,95 en el humo,
   declarado como elegido en el humo. Puerta de la
   155 entera con deriva larga heredero y fresh
   ≥90 %/≥60 comidas/≤10 dolores, vieja heredero
   ≥90 % y nivel 5 ≥90; 7080 pruebas: base155 y
   base107 reproducidas cifra a cifra; entrenando
   0 muertes y 678,88 comidas; bayas 100 %,
   herencia entera, nivel 4 108,38, nivel 5
   90,28, invertido entero 100 %, bytes
   3015/3024, la 77 entera. Clase × lado,
   cambiante y dos veces heredero 96,7 %, fresh
   98,3 %. Deriva vieja heredero 86,7 %, 76,32
   comidas, 8,63 dolores; fresh 90,0 %. Deriva
   larga heredero 81,7 %, 70,40 comidas, 11,73
   dolores; fresh 81,7 %, 74,68, 11,45;
   pieza_apagada 28,3 %, sin_clase 25,0 %,
   clase_revuelta 11,7 %. **Veredicto NEGATIVO
   bajo la puerta pre-declarada:** no cruzan la
   deriva larga heredero y fresh ni la vieja del
   heredero; todo lo demas si, nivel 5 incluido.
   Calmar dados sube la vieja y los mundos de
   lado, pero en la mezcla larga cobra
   supervivencia y no baja dolores: no eran azar.
   Siguiente: bajar dolores sin cobrar
   supervivencia en la mezcla larga; que la
   cadena elija. 10 tests nuevos en
   `tests/test_wsplang_round156_nano_calm_dice_bit.py`.
   MCP ejercitado y mejorado en la ronda:
   validate_plan exige suite, ruff, nota en spec
   0.7 y entrada en WSP-LANG.md por separado, con
   test.

   Ronda 157 (2026-12-21): sin salida sostenida,
   escribir la ley entera
   (`engine/nano_frozen_write_bit.py`; sobre la 156
   sin tocar clases anteriores, sin op nuevo y sin
   bytes nuevos; si la racha sin salida llega a 6,
   la sostenida de la 152, la escritura local no se
   hace y manda la entera de la 145, que reescribe
   las dos clases; frozen_write_bit=False es la 156
   tal cual con bytes identicos). Tres humos previos:
   dados calientes suben supervivencia con dolores,
   bonus en racha satura, esperar baja dolores
   cobrando supervivencia, y escribir entero en la
   sostenida da larga heredero 90 % y 11,15 dolores,
   fresh 90 % y 11,45, vieja 95 % en el humo,
   declarado como elegido en el humo. Puerta de la
   156 entera con deriva larga heredero y fresh
   ≥90 %/≥60 comidas/≤10 dolores, vieja heredero
   ≥90 % y nivel 5 ≥90; 7080 pruebas: base156 y
   base107 reproducidas cifra a cifra; entrenando
   cifra a cifra como la 156, 0 muertes y 678,88
   comidas; bayas 100 %, herencia entera, nivel 4
   108,38, nivel 5 90,28, invertido entero 100 %,
   bytes 3015/3024, la 77 entera. Clase × lado,
   cambiante y dos veces heredero 96,7 %, fresh
   98,3 %. Deriva vieja heredero 86,7 %, 76,35
   comidas, 8,62 dolores; fresh 90,0 %. Deriva
   larga heredero 83,3 %, 71,28 comidas, 11,73
   dolores, signos 54/60; fresh 81,7 %, 74,68,
   11,45; pieza_apagada 28,3 %, sin_clase 25,0 %,
   clase_revuelta 8,3 %. **Veredicto NEGATIVO
   bajo la puerta pre-declarada:** no cruzan la
   deriva larga heredero y fresh ni la vieja del
   heredero; todo lo demas si, nivel 5 incluido.
   Escribir entero sube la supervivencia larga del
   heredero de 81,7 % a 83,3 % sin cobrar dolores,
   pero fresh no se mueve y los dolores no bajan.
   Siguiente: bajar dolores sin cobrar
   supervivencia en la mezcla larga; que la
   cadena elija. 8 tests nuevos en
   `tests/test_wsplang_round157_nano_frozen_write_bit.py`.
   MCP ejercitado y mejorado en la ronda:
   validate_plan exige los tres controles y la
   reproduccion cifra a cifra por separado, con
   test.

   Ronda 158 (2026-12-21): con hambre, la regla
   habla mas alto (`engine/nano_hunger_root_bit.py`;
   sobre la 157 sin tocar clases anteriores, sin op
   nuevo y sin bytes nuevos; el bonus de clase se
   divide por la raiz de (1-hambre) con suelo 0,05,
   duplicandose con hambre 0,75 frente a saciado;
   hunger_root_bit=False es la 157 tal cual con
   bytes identicos). Tres humos previos: partir
   cuentas al doler es catastrofe, memoria de dolor
   y refractario de escritura cobran, bonus
   relativo cobra al heredero, y la raiz en
   evaluacion da larga heredero 90 % y 11,10
   dolores, fresh 90 % y 11,45, vieja 95 %;
   candidato entero 85 %, 11,05, nivel 5 89,40 en
   el humo, declarado como elegido en el humo.
   Puerta de la 157 entera con deriva larga
   heredero y fresh ≥90 %/≥60 comidas/≤10 dolores,
   vieja heredero ≥90 % y nivel 5 ≥90; 7080
   pruebas: base157 y base107 reproducidas cifra a
   cifra; entrenando 0 muertes, 678,25 comidas,
   13,58 dolores; bayas 100 %, herencia entera,
   nivel 4 108,67, nivel 5 89,95, invertido entero
   100 %, bytes 3014/3024, la 77 entera. Clase ×
   lado, cambiante y dos veces heredero 95,0 %,
   fresh 98,3 %. Deriva vieja heredero 85,0 %,
   76,00 comidas, 8,77 dolores; fresh 90,0 %.
   Deriva larga heredero 85,0 %, 72,55 comidas,
   11,63 dolores; fresh 81,7 %, 74,68, 11,45;
   pieza_apagada 25,0 %, sin_clase 25,0 %,
   clase_revuelta 8,3 %. **Veredicto NEGATIVO
   bajo la puerta pre-declarada:** no cruzan la
   deriva larga heredero y fresh, la vieja del
   heredero ni el nivel 5; todo lo demas si. La
   raiz sube la supervivencia larga del heredero
   de 83,3 % a 85,0 % sin cobrar dolores, pero
   cobra donde la ley es firme y fresh no se
   mueve. Siguiente: bajar dolores sin cobrar
   supervivencia en la mezcla larga; que la
   cadena elija. 7 tests nuevos en
   `tests/test_wsplang_round158_nano_hunger_root_bit.py`.
   MCP ejercitado y mejorado en la ronda:
   validate_plan exige HEAD remoto, tests nuevos y
   git diff --check, con test.

   Ronda 159 (2026-12-21): tras doler, esperar
   tres encuentros (`engine/nano_pain_wait_bit.py`;
   sobre la 158 sin tocar clases anteriores, sin op
   nuevo y sin bytes nuevos; al doler quedan tres
   encuentros decisivos de espera si el hambre es
   menor que 0,5, con hambre mayor come como
   siempre; pain_wait_bit=False es la 158 tal cual
   con bytes identicos). Tres humos previos:
   esperar saciado sin salida cobra, raiz en racha
   y escritura entera antes o despues no mueven,
   dados a cero curan el nivel 5 pero cobran
   supervivencia larga y no mueven a fresh, y
   esperar tras doler es lo unico que mueve los
   dolores de fresh (11,45 a 10,80 en evaluacion);
   candidato entero 85 %/11,00 heredero, 90 %/10,80
   fresh, nivel 5 87,90 en el humo, declarado como
   elegido en el humo. Puerta de la 158 entera con
   deriva larga heredero y fresh ≥90 %/≥60
   comidas/≤10 dolores, vieja heredero ≥90 % y
   nivel 5 ≥90; 7080 pruebas: base158 y base107
   reproducidas cifra a cifra; entrenando 0
   muertes, 672,57 comidas, 31,30 dolores; bayas
   100 %, herencia entera, nivel 4 107,77, nivel 5
   88,23, invertido entero 100 %, bytes 3021/3024,
   la 77 entera. Clase × lado y cambiante heredero
   95,0 %, dos veces 96,7 %, fresh 98,3 %. Deriva
   vieja heredero 91,7 %, 77,08 comidas, 7,92
   dolores; fresh 90,0 %: la vieja cruza entera.
   Deriva larga heredero 85,0 %, 71,38 comidas,
   10,72 dolores; fresh 81,7 %, 70,08, 10,33;
   pieza_apagada 25,0 %, sin_clase 25,0 %,
   clase_revuelta 6,7 %. **Veredicto NEGATIVO
   bajo la puerta pre-declarada:** no cruzan la
   deriva larga heredero y fresh ni el nivel 5;
   todo lo demas si, vieja incluida. La quietud
   baja dolores largos sin cobrar supervivencia,
   pero cobra donde la ley es firme. Siguiente:
   bajar dolores sin cobrar supervivencia ni
   nivel 5 en la mezcla larga; que la cadena
   elija. 8 tests nuevos en
   `tests/test_wsplang_round159_nano_pain_wait_bit.py`.
   MCP ejercitado y mejorado en la ronda:
   validate_plan exige brazo fresh y bytes 4096,
   con test.

   Ronda 160 (2026-12-21): sin salida cuatro
   latidos, no tirar dados
   (`engine/nano_zero_dice_bit.py`; sobre la 159
   sin tocar clases anteriores, sin op nuevo y sin
   bytes nuevos; si la racha sin salida llega a 4
   el epsilon de ese latido es cero y se restaura
   despues; zero_dice_bit=False es la 159 tal cual
   con bytes identicos). Humo previo: acotar la
   espera de la 159 cura el nivel 5 en evaluacion
   pero cobra supervivencia larga, esperar cinco
   baja dolores cobrando supervivencia, ventana
   misma clase da fresh 95 % en evaluacion y
   heredero entero 80 %, sorpresa entera nivel 5
   90,25 pero larga heredero 75 %, y dados a cero
   desde racha 4 es el unico entero con heredero y
   fresh largos en 90 % a la vez (73,65/11,50 y
   76,70/10,80, vieja 95 %, nivel 5 88,75),
   declarado como elegido en el humo. Puerta de la
   159 entera con deriva larga heredero y fresh
   ≥90 %/≥60 comidas/≤10 dolores, vieja heredero
   ≥90 % y nivel 5 ≥90; 7080 pruebas: base159 y
   base107 reproducidas cifra a cifra; entrenando
   0 muertes, 673,62 comidas, 32,43 dolores; bayas
   100 %, herencia entera, nivel 4 107,92, nivel 5
   88,68, invertido entero 100 %, bytes 3021/3024,
   la 77 entera. Clase × lado y cambiante heredero
   96,7 %, dos veces 96,7 %, fresh 98,3 %. Deriva
   vieja heredero 88,3 %, 74,48 comidas, 8,20
   dolores; fresh 90,0 %. Deriva larga heredero
   85,0 %, 69,30 comidas, 10,67 dolores; fresh
   81,7 %, 70,08, 10,33; pieza_apagada 31,7 %,
   sin_clase 25,0 %, clase_revuelta 6,7 %.
   **Veredicto NEGATIVO bajo la puerta
   pre-declarada:** no cruzan la deriva larga
   heredero y fresh, la vieja del heredero ni el
   nivel 5; todo lo demas si. Apagar los dados
   ayuda donde la ley es firme y no mueve la
   mezcla larga. Siguiente: bajar dolores sin
   cobrar supervivencia ni nivel 5 en la mezcla
   larga; que la cadena elija. 7 tests nuevos en
   `tests/test_wsplang_round160_nano_zero_dice_bit.py`;
   suite 2776 en verde, 27 saltados. MCP ejercitado y mejorado en la
   ronda: validate_plan exige nivel 5, deriva
   larga, invertido y puerta de la 77, con test.

   Ronda 161 (2026-12-22): sin salida doce
   latidos, no tirar dados
   (`engine/nano_late_zero_dice_bit.py`; sobre la
   160 sin tocar clases anteriores, sin op nuevo y
   sin bytes nuevos; dados enteros hasta racha sin
   salida 12 y desde ahi epsilon cero, sustituyendo
   calmar y apagar a racha 4;
   late_zero_dice_bit=False es la 160 tal cual con
   bytes identicos). Humo previo: acotar la espera
   de la 159 cura el nivel 5 en evaluacion pero
   cobra supervivencia larga, bonus a 0,75 sube al
   heredero en evaluacion cobrando fresh y vieja,
   bonus relativo cura el nivel 5 cobrando heredero
   y dolores, escritura entera antes o despues
   cifra a cifra igual, y dados a cero a racha 12
   es el entero mas cerca de la puerta en conjunto
   (heredero 85 %, 72,00/10,85, fresh 95 %,
   78,85/10,95, vieja 90 %, nivel 5 88,35),
   declarado como elegido en el humo. Puerta de la
   160 entera con deriva larga heredero y fresh
   ≥90 %/≥60 comidas/≤10 dolores, vieja heredero
   ≥90 % y nivel 5 ≥90; 7080 pruebas: base160 y
   base107 reproducidas cifra a cifra; entrenando
   0 muertes, 671,03 comidas, 33,88 dolores; bayas
   100 %, herencia entera, nivel 4 108,15, nivel 5
   89,07, invertido entero 100 %, bytes 3021/3024,
   la 77 entera. Clase × lado y cambiante heredero
   95,0 %, dos veces 96,7 %, fresh 98,3 %. Deriva
   vieja heredero 91,7 %, 76,87 comidas, 7,92
   dolores; fresh 90,0 %: la vieja cruza entera.
   Deriva larga heredero 83,3 %, 69,07 comidas,
   11,03 dolores; fresh 83,3 %, 70,82, 10,38;
   pieza_apagada 35,0 %, sin_clase 25,0 %,
   clase_revuelta 5,0 %. **Veredicto NEGATIVO bajo
   la puerta pre-declarada:** no cruzan la deriva
   larga heredero y fresh ni el nivel 5; todo lo
   demas si, vieja incluida. Dados tarde curan la
   vieja y acercan el nivel 5, pero en la mezcla
   larga cobran heredero y suben dolores.
   Siguiente: bajar dolores sin cobrar
   supervivencia ni nivel 5 en la mezcla larga;
   que la cadena elija. 7 tests nuevos en
   `tests/test_wsplang_round161_nano_late_zero_dice_bit.py`;
   suite 2783 en verde, 27 saltados. MCP ejercitado y mejorado en la ronda:
   validate_plan exige herencia, nivel 4, clase x
   lado, ley cambiante, dos veces y deriva vieja,
   con test.

   Ronda 162 (2026-12-22): confiar un poco menos
   en la regla escrita
   (`engine/nano_gentle_rule_bit.py`; sobre la 161
   sin tocar clases anteriores, sin op nuevo y sin
   bytes nuevos; el bonus de clase se multiplica
   por 0,9, todo lo demas intacto;
   gentle_rule_bit=False es la 161 tal cual con
   bytes identicos). Humo previo: calmar o apagar
   dados mas tarde no baja dolores del heredero,
   acotar o alargar la espera cobra supervivencia
   larga, partir cuentas tarde baja dolores pero
   la vieja cae a 85 %, y bonus a 0,9 entero es el
   que baja dolores del heredero, sube la vieja y
   acerca el nivel 5 a la vez sin cobrar fresh
   (heredero 85 %, 72,25/10,60, fresh 95 %,
   78,85/10,95, vieja 95 %, nivel 5 88,95),
   declarado como elegido en el humo. Puerta de la
   161 entera con deriva larga heredero y fresh
   ≥90 %/≥60 comidas/≤10 dolores, vieja heredero
   ≥90 % y nivel 5 ≥90; 7080 pruebas: base161 y
   base107 reproducidas cifra a cifra; entrenando
   0,017 muertes, 672,45 comidas, 35,13 dolores;
   bayas 100 %, herencia entera, nivel 4 107,68,
   nivel 5 88,87, invertido entero 100 %, bytes
   3021/3024, la 77 entera. Clase × lado y
   cambiante heredero 96,7 %, dos veces 96,7 %,
   fresh 98,3 %. Deriva vieja heredero 95,0 %,
   78,97 comidas, 7,67 dolores; fresh 90,0 %: la
   vieja cruza entera y mejor. Deriva larga
   heredero 85,0 %, 70,62 comidas, 10,77 dolores;
   fresh 83,3 %, 70,82, 10,38, cifra a cifra como
   la 161; pieza_apagada 25,0 %, sin_clase 25,0 %,
   clase_revuelta 11,7 %. **Veredicto NEGATIVO bajo
   la puerta pre-declarada:** no cruzan la deriva
   larga heredero y fresh ni el nivel 5; todo lo
   demas si, y clase x lado, cambiante y vieja
   suben. Suavizar la regla recupera una semilla
   de heredero largo y baja sus dolores, pero
   fresh no se mueve y el nivel 5 retrocede.
   Siguiente: bajar dolores sin cobrar
   supervivencia ni nivel 5 en la mezcla larga;
   que la cadena elija. 6 tests nuevos en
   `tests/test_wsplang_round162_nano_gentle_rule_bit.py`;
   suite 2789 en verde, 27 saltados. MCP ejercitado y mejorado en la ronda:
   validate_plan exige bayas, base107 y ley que
   nace invertida y normaliza el blanco antes de
   buscar, con test.

   Ronda 163 (2026-12-22): esperar mas antes de
   partir las cuentas
   (`engine/nano_late_halved_counts_bit.py`; sobre
   la 162 sin tocar clases anteriores, sin op nuevo
   y sin bytes nuevos; las cuentas propias se
   parten una vez por episodio sin salida a racha
   24 en vez de 12, todo lo demas intacto;
   late_halved_counts_bit=False es la 162 tal cual
   con bytes identicos). Humo previo: bajar mas el
   bonus cobra heredero, subirlo no mueve a fresh,
   esperar tras doler cobra supervivencia o nivel
   5, partir otra vez apenas mueve, y partir solo
   tarde a racha 24 baja dolores fresh sin cobrar
   heredero en el humo (heredero 85 %, 72,50/10,60,
   fresh 95 %, 79,80/10,45, vieja 90 %, nivel 5
   88,95), declarado como elegido en el humo.
   Puerta de la 162 entera con deriva larga
   heredero y fresh ≥90 %/≥60 comidas/≤10 dolores,
   vieja heredero ≥90 % y nivel 5 ≥90; 7080
   pruebas: base162 y base107 reproducidas cifra a
   cifra; entrenando 0,017 muertes, 672,03 comidas,
   35,38 dolores; bayas 100 %, herencia entera,
   nivel 4 107,63, nivel 5 88,82, invertido entero
   100 %, bytes 3021/3024, la 77 entera. Clase ×
   lado, cambiante y dos veces heredero 96,7 %,
   fresh 100 %. Deriva vieja heredero 95,0 %,
   79,43 comidas, 7,88 dolores; fresh 96,7 %: la
   vieja cruza entera y fresh mejora. Deriva larga
   heredero 81,7 %, 69,67 comidas, 10,87 dolores;
   fresh 88,3 %, 75,73, 10,25; pieza_apagada
   25,0 %, sin_clase 25,0 %, clase_revuelta
   11,7 %. **Veredicto NEGATIVO bajo la puerta
   pre-declarada:** no cruzan la deriva larga
   heredero y fresh ni el nivel 5; todo lo demas
   si, y fresh mejora en todos los mundos de lado
   y deriva. Partir tarde ayuda a quien aprende de
   cero y cobra al heredero en la mezcla larga: lo
   heredado necesita partirse antes que lo propio.
   Siguiente: bajar dolores sin cobrar
   supervivencia ni nivel 5 en la mezcla larga;
   que la cadena elija. 6 tests nuevos en
   `tests/test_wsplang_round163_nano_late_halved_counts_bit.py`;
   suite 2795 en verde, 27 saltados. MCP ejercitado y mejorado en la ronda:
   validate_plan exige gradiente solo, dosis
   contada, sin op nuevo y clases anteriores
   intactas, con test.

   Ronda 164 (2026-12-22): lo heredado se parte
   antes que lo propio
   (`engine/nano_inherited_halved_bit.py`; sobre
   la 163 sin tocar clases anteriores, sin op nuevo
   y sin bytes nuevos; las cuentas se parten una
   vez por episodio sin salida: a racha 12 si el
   organismo nacio de bytes, a racha 24 si nacio
   de cero, todo lo demas intacto;
   inherited_halved_bit=False es la 163 tal cual
   con bytes identicos). Humo previo: partir a
   racha fija 16/18/20 cobra a fresh, otra vez a
   36 no mueve, umbral de cuentas parecido con
   numero arbitrario, bonus x1,1 entero cobra, y
   heredero a 12 con fresh a 24 combina lo mejor
   de cada uno (heredero 85 %, 72,25/10,60, fresh
   95 %, 79,80/10,45, vieja heredero 95 %, nivel 5
   88,95), declarado como elegido en el humo.
   Puerta de la 163 entera con deriva larga
   heredero y fresh ≥90 %/≥60 comidas/≤10 dolores,
   vieja heredero ≥90 % y nivel 5 ≥90; 7080
   pruebas: base163 y base107 reproducidas cifra a
   cifra; entrenando cifra a cifra como la 163,
   0,017 muertes, 672,03 comidas, 35,38 dolores;
   bayas 100 %, herencia entera, nivel 4 107,63,
   nivel 5 88,82, invertido entero 100 %, bytes
   3021/3024, la 77 entera. Clase × lado, cambiante
   y dos veces heredero 96,7 %, fresh 100 %. Deriva
   vieja heredero 95,0 %, 79,07 comidas, 7,67
   dolores; fresh 96,7 %: la vieja cruza entera.
   Deriva larga heredero 85,0 %, 70,70 comidas,
   10,77 dolores; fresh 88,3 %, 75,73, 10,25;
   pieza_apagada 25,0 %, sin_clase 25,0 %,
   clase_revuelta 11,7 %. **Veredicto NEGATIVO bajo
   la puerta pre-declarada:** no cruzan la deriva
   larga heredero y fresh ni el nivel 5; todo lo
   demas si. Partir lo heredado antes deshace el
   cobro de la 163 al heredero sin perder lo que
   fresh gano partiendo tarde, pero deshacer no es
   avanzar. Siguiente: bajar dolores sin cobrar
   supervivencia ni nivel 5 en la mezcla larga;
   que la cadena elija. 6 tests nuevos en
   `tests/test_wsplang_round164_nano_inherited_halved_bit.py`;
   suite 2801 en verde, 27 saltados. MCP
   ejercitado y mejorado en la ronda: validate_plan
   exige los umbrales numericos supervivencia
   ≥ 90 %, comidas ≥ 60 y dolores ≤ 10, con test.

   Ronda 165 (2026-12-22): el heredero espera
   solo donde la clase manda
   (`engine/nano_heir_side_wait_bit.py`; sobre
   la 164 sin tocar clases anteriores, sin op nuevo
   y sin bytes nuevos; entrenando y fresh esperan
   tras doler como la 164, y quien nacio de bytes
   solo guarda quietud donde el lado por clase
   esta activo, todo lo demas intacto;
   heir_side_wait_bit=False es la 164 tal cual
   con bytes identicos). Humo previo: bonus
   x1,05/x1,1 enteros cobran, partir cuentas y
   dados apenas mueven o cobran, acotar la espera
   por hambre o racha cobra supervivencia, sin
   espera suben dolores largos y nivel 5, y
   esperar solo donde el lado manda deja la
   evaluacion como la base en deriva y sube el
   nivel 5 a 89,30, pero entero en entrenando
   cobra supervivencia larga; acotado solo al
   heredero, entero como en evaluacion, declarado
   como elegido en el humo.
   Puerta de la 164 entera con deriva larga
   heredero y fresh ≥90 %/≥60 comidas/≤10 dolores,
   vieja heredero ≥90 % y nivel 5 ≥90; 7080
   pruebas: base164 y base107 reproducidas cifra a
   cifra; entrenando cifra a cifra como la 164,
   0,017 muertes, 672,03 comidas, 35,38 dolores;
   bayas 100 %, herencia entera, nivel 4 108,17,
   nivel 5 89,40, invertido entero 100 %, bytes
   3021/3024, la 77 entera. Clase × lado, cambiante
   y dos veces heredero 96,7 %, fresh 100 %, cifra
   a cifra como la 164. Deriva vieja heredero
   95,0 %, 79,07 comidas, 7,67 dolores; fresh
   96,7 %: la vieja cruza entera. Deriva larga
   heredero 85,0 %, 70,70 comidas, 10,77 dolores;
   fresh 88,3 %, 75,73, 10,25; pieza_apagada
   18,3 %, sin_clase 25,0 %, clase_revuelta
   11,7 %. **Veredicto NEGATIVO bajo la puerta
   pre-declarada:** no cruzan la deriva larga
   heredero y fresh ni el nivel 5; todo lo demas
   si. Acotar la quietud del heredero sube los
   niveles 4 y 5 sin cobrar en lado ni deriva,
   pero no basta ni toca la mezcla larga.
   Siguiente: bajar dolores sin cobrar
   supervivencia ni nivel 5 en la mezcla larga;
   que la cadena elija. 9 tests nuevos en
   `tests/test_wsplang_round165_nano_heir_side_wait_bit.py`;
   suite 2810 en verde, 27 saltados. MCP
   ejercitado y mejorado en la ronda: validate_plan
   exige el protocolo 60 semillas y 1000 latidos
   y el umbral nivel 4 ≥ 100, con test.

   Ronda 166 (2026-12-22): el heredero sin dados
   donde hay peligro
   (`engine/nano_heir_danger_dice_bit.py`; sobre
   la 165 sin tocar clases anteriores, sin op nuevo
   y sin bytes nuevos; entrenando y fresh tiran
   dados como la 165, y quien nacio de bytes actua
   con epsilon cero donde el lado por clase no esta
   activo, todo lo demas intacto;
   heir_danger_dice_bit=False es la 165 tal cual
   con bytes identicos). Humo previo: bonus x1,05
   baja dolores del heredero pero fresh no se
   mueve y escalarlo con racha no mueve nada,
   esperar mas o con mas hambre cobra
   supervivencia, escribir al doler es desastre en
   deriva, dados de fresh a la mitad cobran, y
   dados del heredero a la mitad cobran solo con el
   lado activo; sin dados donde el lado no manda,
   deriva cifra a cifra como la base y nivel 5
   91,80 en el humo, declarado como elegido.
   Puerta de la 165 entera con deriva larga
   heredero y fresh ≥90 %/≥60 comidas/≤10 dolores,
   vieja heredero ≥90 % y nivel 5 ≥90; 7080
   pruebas: base165 y base107 reproducidas cifra a
   cifra; entrenando cifra a cifra como la 165,
   0,017 muertes, 672,03 comidas, 35,38 dolores;
   bayas 100 %, herencia entera, nivel 4 110,75,
   nivel 5 91,22, invertido entero 100 %, bytes
   3021/3024, la 77 entera. Clase × lado, cambiante
   y dos veces heredero 96,7 %, fresh 100 %, cifra
   a cifra como la 165. Deriva vieja heredero
   95,0 %, 79,07 comidas, 7,67 dolores; fresh
   96,7 %: la vieja cruza entera. Deriva larga
   heredero 85,0 %, 70,70 comidas, 10,77 dolores;
   fresh 88,3 %, 75,73, 10,25; pieza_apagada
   28,3 %, sin_clase 25,0 %, clase_revuelta
   11,7 %. **Veredicto NEGATIVO bajo la puerta
   pre-declarada:** no cruza la deriva larga
   heredero y fresh; todo lo demas si, incluido el
   nivel 5, que cruza por primera vez en esta
   linea. Sin dados donde hay peligro sube los
   niveles 4 y 5 sin cobrar en lado ni deriva,
   pero no toca la mezcla larga. Siguiente: bajar
   dolores sin cobrar supervivencia en la mezcla
   larga, sin perder el nivel 5; que la cadena
   elija. 9 tests nuevos en
   `tests/test_wsplang_round166_nano_heir_danger_dice_bit.py`;
   suite 2819 en verde, 27 saltados. MCP
   ejercitado y mejorado en la ronda: validate_plan
   distingue plan de ronda de plan lateral
   (kind="lateral"), con test.

   Ronda 167 (2026-12-22): la regla del heredero
   habla mas alto
   (`engine/nano_heir_kind_bonus_bit.py`; sobre
   la 166 sin tocar clases anteriores, sin op nuevo
   y sin bytes nuevos; entrenando y fresh escuchan
   el bonus como la 166, y quien nacio de bytes lo
   multiplica por 1,05, todo lo demas intacto;
   heir_kind_bonus_bit=False es la 166 tal cual
   con bytes identicos). Humo previo: bonus del
   heredero x1,05 baja dolores largos y viejos sin
   cobrar, fresh no se mueve, escala entera x1,05
   entrenando cobra dolores largos, dados y saltos
   cobran supervivencia o la vieja, esperar con
   menos hambre cobra, sostenida y partido apenas
   mueven o cobran; declarado como elegido el
   bonus solo del heredero. Puerta de la 166 entera
   con deriva larga heredero y fresh ≥90 %/≥60
   comidas/≤10 dolores, vieja heredero ≥90 % y
   nivel 5 ≥90; 7080 pruebas: base166 y base107
   reproducidas cifra a cifra; entrenando cifra a
   cifra como la 166, 0,017 muertes, 672,03
   comidas, 35,38 dolores; bayas 100 % con dolores
   0,35, herencia entera, nivel 4 110,75, nivel 5
   91,17, invertido entero 100 %, bytes 3021/3024,
   la 77 entera. Clase × lado, cambiante y dos
   veces heredero 96,7 %, fresh 100 %. Deriva vieja
   heredero 93,3 %, 78,63 comidas, 7,72 dolores;
   fresh 96,7 %: la vieja cruza entera pero cobra
   una semilla. Deriva larga heredero 83,3 %,
   70,03 comidas, 10,78 dolores; fresh 88,3 %,
   75,73, 10,25; pieza_apagada 28,3 %, sin_clase
   25,0 %, clase_revuelta 6,7 %. **Veredicto
   NEGATIVO bajo la puerta pre-declarada:** no cruza
   la deriva larga heredero y fresh; todo lo demas
   si, incluido el nivel 5. La ganancia del humo
   de 20 semillas no generaliza a las 60: escuchar
   mas alto lo heredado mejora bayas pero cobra
   una semilla en cada deriva sin bajar dolores de
   la mezcla. Siguiente: bajar dolores sin cobrar
   supervivencia en la mezcla larga, sin perder el
   nivel 5; que la cadena elija. 9 tests nuevos en
   `tests/test_wsplang_round167_nano_heir_kind_bonus_bit.py`;
   suite 2830 en verde, 27 saltados. MCP
   ejercitado y mejorado en la ronda: validate_plan
   exige el umbral nivel 5 ≥ 90 y sin bytes nuevos
   por separado, con test.

   Ronda 168 (2026-12-22): los dados del heredero
   un 10 % mas altos
   (`engine/nano_heir_dice_bit.py`; sobre la 167
   sin tocar clases anteriores, sin op nuevo y
   sin bytes nuevos; entrenando y fresh tiran
   dados como la 167, y quien nacio de bytes
   multiplica su epsilon por 1,1 al actuar, en
   peligro sentido sigue sin dados, todo lo
   demas intacto; heir_dice_bit=False es la 167
   tal cual con bytes identicos). Humo previo:
   bonus por racha o hambre no mueve, espera y
   saltos cobran, dados por racha apenas mueven,
   decaimiento sube comidas sin bajar dolores,
   partir heredero a 9-14 baja dolores a 10,35,
   heredero x1,1 baja dolores largos de 10,40 a
   9,80 y viejos de 8,00 a 7,90 sin cobrar
   supervivencia ni nivel 5; declarado como
   elegido un solo cambio. Puerta de la 167
   entera con deriva larga heredero y fresh
   ≥90 %/≥60 comidas/≤10 dolores, vieja heredero
   ≥90 % y nivel 5 ≥90; 7080 pruebas: base167 y
   base107 reproducidas cifra a cifra; entrenando
   cifra a cifra como la 167, 0,017 muertes,
   672,03 comidas, 35,38 dolores; bayas 100 % con
   dolores 0,42, herencia entera, nivel 4 110,75,
   nivel 5 91,08, invertido entero 100 %, bytes
   3021/3024, la 77 entera. Clase × lado,
   cambiante y dos veces heredero 95,0 %, fresh
   100 %. Deriva vieja heredero 90,0 %, 76,65
   comidas, 7,97 dolores; fresh 96,7 %: la vieja
   cruza justo en la puerta, cobrando dos
   semillas. Deriva larga heredero 83,3 %, 69,90
   comidas, 10,53 dolores; fresh 88,3 %, 75,73,
   10,25; pieza_apagada 28,3 %, sin_clase 25,0 %,
   clase_revuelta 6,7 %. **Veredicto NEGATIVO
   bajo la puerta pre-declarada:** no cruza la
   deriva larga heredero y fresh; todo lo demas
   si, incluido el nivel 5. Mas azar heredado
   baja dolores de la mezcla de 10,78 a 10,53 sin
   cobrar supervivencia en la larga, pero cobra
   donde la ley es firme. Siguiente: bajar
   dolores sin cobrar supervivencia en la mezcla
   larga, sin perder el nivel 5; que la cadena
   elija. 9 tests nuevos en
   `tests/test_wsplang_round168_nano_heir_dice_bit.py`;
   suite 2839 en verde, 27 saltados. MCP
   ejercitado y mejorado en la ronda: validate_plan
   exige bytes ≤ 4096 y valor200, con test.

   Ronda 169 (2026-12-23): el heredero parte sus
   cuentas antes
   (`engine/nano_heir_early_halved_bit.py`; sobre
   la 168 sin tocar clases anteriores, sin op
   nuevo y sin bytes nuevos; entrenando y fresh
   parten como la 168 a racha 24, y quien nacio
   de bytes parte una vez por episodio sin salida
   al llegar a racha 10 en vez de 12, todo lo
   demas intacto; heir_early_halved_bit=False es
   la 168 tal cual con bytes identicos). Humo
   previo: partir heredero a 10 baja dolores
   largos de 9,80 a 9,75 sin cobrar supervivencia
   ni nivel 5, bonus fresh entero cobra al
   heredero, mas dados y espera cobran, partir al
   doler es desastre; declarado como elegido un
   solo cambio. Puerta de la 168 entera con deriva
   larga heredero y fresh ≥90 %/≥60 comidas/≤10
   dolores, vieja heredero ≥90 % y nivel 5 ≥90;
   7080 pruebas: base168 y base107 reproducidas
   cifra a cifra; entrenando cifra a cifra como
   la 168, 0,017 muertes, 672,03 comidas, 35,38
   dolores; bayas 100 % con dolores 0,42,
   herencia entera, nivel 4 110,75, nivel 5
   91,08, invertido entero 100 %, bytes
   3021/3024, la 77 entera. Clase × lado,
   cambiante y dos veces heredero 95,0 %, fresh
   100 %. Deriva vieja heredero 90,0 %, 76,57
   comidas, 8,10 dolores; fresh 96,7 %: la vieja
   cruza justo en la puerta. Deriva larga
   heredero 83,3 %, 70,10 comidas, 10,52 dolores;
   fresh 88,3 %, 75,73, 10,25; pieza_apagada
   28,3 %, sin_clase 25,0 %, clase_revuelta
   10,0 %. **Veredicto NEGATIVO bajo la puerta
   pre-declarada:** no cruza la deriva larga
   heredero y fresh; todo lo demas si, incluido
   el nivel 5. Partir antes apenas mueve la
   mezcla, de 10,53 a 10,52 dolores, cobrando en
   la vieja; el umbral del partido no era el
   cuello. Siguiente: bajar dolores sin cobrar
   supervivencia en la mezcla larga, sin perder
   el nivel 5; que la cadena elija. 9 tests
   nuevos en
   `tests/test_wsplang_round169_nano_heir_early_halved_bit.py`;
   suite 2848 en verde, 27 saltados. MCP
   ejercitado y mejorado en la ronda: validate_plan
   exige las guardas comidas200 y dolores200,
   con test.

   Ronda 170 (2026-12-23): el heredero prueba un
   latido antes
   (`engine/nano_heir_sustained_probe_bit.py`;
   sobre la 169 sin tocar clases anteriores, sin
   op nuevo y sin bytes nuevos; entrenando y
   fresh prueban como la 169 desde racha 6, y
   quien nacio de bytes prueba el lado menos
   malo desde racha 5 sin salida, todo lo demas
   intacto; heir_sustained_probe_bit=False es la
   169 tal cual con bytes identicos). Humo
   previo: ablaciones cobran o no mueven salvo
   sin prueba sostenida; sostenida desde 4 es
   desastre y desde 8 no mueve; desde 5 solo
   heredero baja dolores largos de 9,75 a 9,00
   sin cobrar fresh ni nivel 5, y entero tambien
   entrenando cobra la vieja; declarado como
   elegido un solo cambio. Puerta de la 169
   entera con deriva larga heredero y fresh
   ≥90 %/≥60 comidas/≤10 dolores, vieja heredero
   ≥90 % y nivel 5 ≥90; 7080 pruebas: base169 y
   base107 reproducidas cifra a cifra; entrenando
   cifra a cifra como la 169, 0,017 muertes,
   672,03 comidas, 35,38 dolores; bayas 100 %
   con dolores 0,47, herencia entera, nivel 4
   110,75, nivel 5 91,08, invertido entero
   100 %, bytes 3021/3024, la 77 entera. Clase ×
   lado, cambiante y dos veces heredero 96,7 %,
   fresh 100 %: los mundos de lado mejoran.
   Deriva vieja heredero 86,7 %, 73,87 comidas,
   7,88 dolores; fresh 96,7 %: la vieja deja de
   cruzar. Deriva larga heredero 78,3 %, 67,03
   comidas, 9,95 dolores; fresh 88,3 %, 75,73,
   10,25; pieza_apagada 28,3 %, sin_clase
   25,0 %, clase_revuelta 8,3 %. **Veredicto
   NEGATIVO bajo la puerta pre-declarada:** no
   cruza la deriva larga heredero y fresh ni la
   vieja heredero; todo lo demas si, incluido el
   nivel 5 y los dolores largos del heredero,
   que bajan de 10,52 a 9,95 y cruzan su umbral
   por primera vez en esta linea. Probar antes
   compra dolores cobrando supervivencia en
   deriva: callar un latido mas era proteccion.
   Siguiente: bajar dolores sin cobrar
   supervivencia en la mezcla larga, sin perder
   el nivel 5; que la cadena elija. 9 tests
   nuevos en
   `tests/test_wsplang_round170_nano_heir_sustained_probe_bit.py`;
   suite 2857 en verde, 27 saltados. MCP ejercitado y
   mejorado en la ronda: validate_plan exige el
   epsilon del protocolo y la aptitud del
   invertido sobre el gradiente, con test.

   Ronda 171 (2026-12-23): el heredero prueba
   antes solo si le dolio hace poco
   (`engine/nano_heir_hurt_probe_bit.py`;
   sobre la 170 sin tocar clases anteriores, sin
   op nuevo y sin bytes nuevos; entrenando y
   fresh prueban como la 170, y quien nacio de
   bytes prueba a racha 5 solo si el ultimo
   dolor fue hace <= 50 latidos, sin dolor
   reciente calla como la 169, todo lo demas
   intacto; heir_hurt_probe_bit=False es la
   170 tal cual con bytes identicos). Humo
   previo: escalar el bonus de la prueba no
   mueve, el bonus satura el argmax; probar
   antes solo con hambre, solo las primeras
   veces o tambien fresh cobra o devuelve la
   169; solo si dolio en los ultimos 50 latidos
   sube la larga del heredero a 90 % con
   dolores 9,75 sin cobrar fresh ni nivel 5;
   declarado como elegido un solo cambio.
   Puerta de la 170 entera con deriva larga
   heredero y fresh ≥90 %/≥60 comidas/≤10
   dolores, vieja heredero ≥90 % y nivel 5 ≥90;
   7080 pruebas: base170 y base107 reproducidas
   cifra a cifra; entrenando cifra a cifra como
   la 170, 0,017 muertes, 672,03 comidas, 35,38
   dolores; bayas 100 % con dolores 0,42,
   herencia entera, nivel 4 110,75, nivel 5
   91,08, invertido entero 100 %, bytes
   3021/3024, la 77 entera. Clase × lado,
   cambiante y dos veces heredero 95,0 %, fresh
   100 %. Deriva vieja heredero 86,7 %, 74,10
   comidas, 7,95 dolores; fresh 96,7 %: la
   vieja sigue sin cruzar. Deriva larga
   heredero 80,0 %, 67,82 comidas, 10,18
   dolores; fresh 88,3 %, 75,73, 10,25;
   pieza_apagada 28,3 %, sin_clase 25,0 %,
   clase_revuelta 6,7 %. **Veredicto NEGATIVO
   bajo la puerta pre-declarada:** no cruza la
   deriva larga heredero y fresh ni la vieja
   heredero; todo lo demas si, incluido el
   nivel 5. Probar antes solo tras dolor
   reciente recupera una semilla larga frente a
   la 170 pero devuelve los dolores sobre el
   umbral: reparte el cobro entre supervivencia
   y dolores sin quitarlo. Siguiente: bajar
   dolores sin cobrar supervivencia en la
   mezcla larga, sin perder el nivel 5; que la
   cadena elija. 10 tests nuevos en
   `tests/test_wsplang_round171_nano_heir_hurt_probe_bit.py`;
   suite 2867 en verde, 27 saltados. MCP
   ejercitado y mejorado en la ronda:
   validate_plan exige el epsilon 0,02 de
   heredero y fresh y el entrenamiento mixto,
   con test.

   Ronda 172 (2026-12-23): el fresh adulto
   escucha la regla mas bajo
   (`engine/nano_fresh_age_bonus_bit.py`;
   sobre la 171 sin tocar clases anteriores, sin
   op nuevo y sin bytes nuevos; entrenando y
   heredero escuchan como la 171, y quien no
   nacio de bytes y explora poco (epsilon 0,02)
   cuenta latidos adultos y desde 500 su bonus
   de clase se multiplica por 0,95, todo lo demas
   intacto; fresh_age_bonus_bit=False es la
   171 tal cual con bytes identicos). Humo
   previo: ventana de dolor y contar dolores no
   mueven, la condicion esta saturada; dados por
   edad cobran; bonus x0,95 desde el latido 500
   baja dolores fresh sin cobrar supervivencia
   ni heredero si la dosis es solo del fresh
   adulto, entero entrenando cobra porque los
   bytes cambian; declarado como elegido un solo
   cambio. Puerta de la 171 entera con deriva
   larga heredero y fresh ≥90 %/≥60 comidas/≤10
   dolores, vieja heredero ≥90 % y nivel 5 ≥90;
   7080 pruebas: base171 y base107 reproducidas
   cifra a cifra; entrenando cifra a cifra como
   la 171, 0,017 muertes, 672,03 comidas, 35,38
   dolores; bayas 100 % con dolores 0,42,
   herencia entera, nivel 4 110,75, nivel 5
   91,08, invertido entero 100 %, bytes
   3021/3024, la 77 entera. Heredero cifra a
   cifra como la 171 en todo. Deriva vieja
   heredero 86,7 %, 74,10 comidas, 7,95 dolores;
   fresh 96,7 %, 82,60, 7,73: la vieja sigue sin
   cruzar. Deriva larga heredero 80,0 %, 67,82
   comidas, 10,18 dolores; fresh 88,3 %, 75,80,
   10,18; pieza_apagada 28,3 %, sin_clase 25,0 %,
   clase_revuelta 6,7 %. **Veredicto NEGATIVO
   bajo la puerta pre-declarada:** no cruza la
   deriva larga heredero y fresh ni la vieja
   heredero; todo lo demas si, incluido el
   nivel 5. Atenuar al fresh adulto baja dolores
   fresh de 10,25 a 10,18 sin cobrar, pero no
   basta: el cuello sigue en supervivencia en
   deriva. Siguiente: bajar dolores sin cobrar
   supervivencia en la mezcla larga, sin perder
   el nivel 5; que la cadena elija. 10 tests
   nuevos en
   `tests/test_wsplang_round172_nano_fresh_age_bonus_bit.py`;
   suite 2877 en verde, 27 saltados. MCP ejercitado y
   mejorado en la ronda: validate_plan exige la
   inversion en 500 y los cambios 333 y 666,
   con test.

   Ronda 173 (2026-12-23): el heredero adulto
   tira dados mas altos
   (`engine/nano_heir_age_dice_bit.py`;
   sobre la 172 sin tocar clases anteriores, sin
   op nuevo y sin bytes nuevos; entrenando y
   fresh tiran como la 172, y quien nacio de
   bytes cuenta latidos y desde 500 su epsilon
   se multiplica por 1,3 al actuar, todo lo demas
   intacto; heir_age_dice_bit=False es la
   172 tal cual con bytes identicos). Humo
   previo: bonus por ventana, hambre, dolor o
   comida reciente, racha y edad no mueve la
   larga o cobra dolores; dados por ventana,
   espera por hambre, sostenida desde 5, partir
   otra vez, decaimiento y saltar decisivos
   cobran; dados del heredero x1,3 desde 500
   baja dolores largos y viejos sin cobrar
   supervivencia ni nivel 5 si la dosis es solo
   del heredero adulto; declarado como elegido
   un solo cambio. Puerta de la 172 entera con
   deriva larga heredero y fresh ≥90 %/≥60
   comidas/≤10 dolores, vieja heredero ≥90 % y
   nivel 5 ≥90; 7080 pruebas: base172 y base107
   reproducidas cifra a cifra; entrenando cifra
   a cifra como la 172, 0,017 muertes, 672,03
   comidas, 35,38 dolores; bayas 100 % con
   dolores 0,43, herencia entera, nivel 4
   110,75, nivel 5 91,08, invertido entero
   100 %, bytes 3021/3024, la 77 entera. Deriva
   vieja heredero 86,7 %, 73,57 comidas, 7,80
   dolores; fresh 96,7 %, 82,60, 7,73: la vieja
   sigue sin cruzar. Deriva larga heredero
   80,0 %, 68,12 comidas, 9,93 dolores; fresh
   88,3 %, 75,80, 10,18; pieza_apagada 28,3 %,
   sin_clase 25,0 %, clase_revuelta 8,3 %.
   **Veredicto NEGATIVO bajo la puerta
   pre-declarada:** no cruza la deriva larga
   heredero y fresh ni la vieja heredero; todo
   lo demas si, incluido el nivel 5 y los
   dolores largos del heredero bajo el umbral.
   Mas azar heredado adulto alivia dolores en
   deriva sin cobrar supervivencia, pero no la
   sube: el cuello sigue en supervivencia en
   deriva. Siguiente: bajar dolores sin cobrar
   supervivencia en la mezcla larga, sin perder
   el nivel 5; que la cadena elija. 10 tests
   nuevos en
   `tests/test_wsplang_round173_nano_heir_age_dice_bit.py`;
   suite 2887 en verde, 27 saltados. MCP
   ejercitado y mejorado en la ronda:
   validate_plan exige los rangos 350-650 y
   400-600 de las derivas, con test.

   Ronda 174 (2026-12-23): el heredero adulto
   escucha la regla mas bajo
   (`engine/nano_heir_age_bonus_bit.py`;
   sobre la 173 sin tocar clases anteriores, sin
   op nuevo y sin bytes nuevos; entrenando y
   fresh escuchan como la 173, y quien nacio de
   bytes cuenta latidos y desde 500 su bonus de
   clase se multiplica por 0,9, todo lo demas
   intacto; heir_age_bonus_bit=False es la
   173 tal cual con bytes identicos). Humo
   previo: dados del fresh por edad, de joven,
   por ventana, por hambre y por dolor o comida
   reciente cobran supervivencia o dolores;
   espera fresh, partir otra vez, decaimiento y
   partir o reescribir al doler cobran; bonus
   del heredero adulto x0,9 desde 500 sube
   comidas viejas sin cobrar supervivencia,
   dolores ni nivel 5 si la dosis es solo del
   heredero adulto; declarado como elegido
   un solo cambio. Puerta de la 173 entera con
   deriva larga heredero y fresh ≥90 %/≥60
   comidas/≤10 dolores, vieja heredero ≥90 % y
   nivel 5 ≥90; 7080 pruebas: base173 y base107
   reproducidas cifra a cifra; entrenando cifra
   a cifra como la 173, 0,017 muertes, 672,03
   comidas, 35,38 dolores; bayas 100 % con
   dolores 0,45, herencia entera, nivel 4
   110,75, nivel 5 91,08, invertido entero
   100 %, bytes 3021/3024, la 77 entera. Deriva
   vieja heredero 88,3 %, 74,27 comidas, 7,75
   dolores; fresh 96,7 %, 82,60, 7,73: la vieja
   sigue sin cruzar, pero sube una semilla.
   Deriva larga heredero 81,7 %, 68,80 comidas,
   9,85 dolores; fresh 88,3 %, 75,80, 10,18;
   pieza_apagada 28,3 %, sin_clase 25,0 %,
   clase_revuelta 6,7 %. **Veredicto NEGATIVO
   bajo la puerta pre-declarada:** no cruza la
   deriva larga heredero y fresh ni la vieja
   heredero; todo lo demas si, incluido el
   nivel 5 y los dolores largos del heredero
   bajo el umbral. Escuchar la regla mas bajo
   de adulto sube una semilla en cada deriva
   sin cobrar en lado ni niveles, pero no
   basta: el cuello sigue en supervivencia en
   deriva. Siguiente: bajar dolores sin cobrar
   supervivencia en la mezcla larga, sin perder
   el nivel 5; que la cadena elija. 10 tests
   nuevos en
   `tests/test_wsplang_round174_nano_heir_age_bonus_bit.py`;
   suite 2897 en verde, 27 saltados. MCP ejercitado y
   mejorado en la ronda: validate_plan exige la
   secuencia 2/bayas/3/bayas/4/5 y el heredero
   de bytes, con test.

   Ronda 175 (2026-12-23): el heredero adulto
   tira dados aun mas altos
   (`engine/nano_heir_adult_dice_bit.py`;
   sobre la 174 sin tocar clases anteriores, sin
   op nuevo y sin bytes nuevos; entrenando y
   fresh tiran como la 174, y quien nacio de
   bytes desde 500 latidos multiplica otra vez
   su epsilon por 1,2 al actuar, todo lo demas
   intacto; heir_adult_dice_bit=False es la
   174 tal cual con bytes identicos). Humo
   previo: bonus por edad no mueve o cobra;
   dados del fresh por edad, por ventana, tras
   dolor o por racha cobran supervivencia o
   dolores; espera por umbral o sin espera
   cobra; dados del heredero adulto x1,2 extra
   desde 500 bajan dolores sin cobrar
   supervivencia, fresh ni nivel 5 si la dosis
   es solo del heredero adulto; declarado como
   elegido un solo cambio. Puerta de la 174
   entera con deriva larga heredero y fresh
   ≥90 %/≥60 comidas/≤10 dolores, vieja
   heredero ≥90 % y nivel 5 ≥90; 7080 pruebas:
   base174 y base107 reproducidas cifra a
   cifra; entrenando cifra a cifra como la 174,
   0,017 muertes, 672,03 comidas, 35,38
   dolores; bayas 100 % con dolores 0,52,
   herencia entera, nivel 4 110,75, nivel 5
   91,08, invertido entero 100 %, bytes
   3021/3024, la 77 entera. Deriva vieja
   heredero 88,3 %, 73,77 comidas, 7,77
   dolores; fresh 96,7 %, 82,60, 7,73: la vieja
   sigue sin cruzar. Deriva larga heredero
   81,7 %, 68,48 comidas, 9,98 dolores; fresh
   88,3 %, 75,80, 10,18; pieza_apagada 28,3 %,
   sin_clase 25,0 %, clase_revuelta 6,7 %.
   **Veredicto NEGATIVO bajo la puerta
   pre-declarada:** no cruza la deriva larga
   heredero y fresh ni la vieja heredero; todo
   lo demas si, incluido el nivel 5 y los
   dolores largos del heredero bajo el umbral.
   Mas dados adultos no suben supervivencia y
   devuelven dolores de 9,85 a 9,98: la dosis
   del humo no generaliza y el cuello sigue en
   supervivencia en deriva. Siguiente: bajar
   dolores sin cobrar supervivencia en la
   mezcla larga, sin perder el nivel 5; que la
   cadena elija. 10 tests nuevos en
   `tests/test_wsplang_round175_nano_heir_adult_dice_bit.py`;
   suite 2907 en verde, 27 saltados. MCP
   ejercitado y mejorado en la ronda:
   validate_plan exige nada encolado con la
   cadena eligiendo y el humo de 20 semillas,
   con test.

   Ronda 176 (2026-12-23): dados tranquilos en
   racha (`engine/nano_streak_calm_dice_bit.py`;
   sobre la 175 sin tocar clases anteriores, sin
   op nuevo y sin bytes nuevos; entrenando tira
   como la 175, y heredero y fresh con racha sin
   salida de al menos 4 multiplican su epsilon
   por 0,8 al actuar, todo lo demas intacto;
   streak_calm_dice_bit=False es la 175 tal cual
   con bytes identicos). Humo previo: ninguna
   variante baja dolores sin cobrar
   supervivencia; dados y bonus por edad, de
   joven, por ventana, espera, prueba sostenida,
   partir, decaimiento, bonus tras dolor o
   comida reciente cobran o no mueven; dados
   x0,8 desde racha 4 dejan dolores largos cifra
   a cifra, suben comidas fresh y cobran comidas
   heredero; declarado como elegido un solo
   cambio. Puerta de la 175 entera con deriva
   larga heredero y fresh ≥90 %/≥60 comidas/≤10
   dolores, vieja heredero ≥90 % y nivel 5 ≥90;
   7080 pruebas: base175 y base107 reproducidas
   cifra a cifra; entrenando cifra a cifra como
   la 175, 0,017 muertes, 672,03 comidas, 35,38
   dolores; bayas 100 % con dolores 0,52,
   herencia entera, nivel 4 110,75, nivel 5
   91,08, invertido entero 100 %, bytes
   3021/3024, la 77 entera. Deriva vieja
   heredero 88,3 %, 73,80 comidas, 7,77
   dolores; fresh 96,7 %, 82,55, 7,77: la vieja
   sigue sin cruzar. Deriva larga heredero
   81,7 %, 68,40 comidas, 9,88 dolores; fresh
   88,3 %, 75,63, 10,25; pieza_apagada 28,3 %,
   sin_clase 25,0 %, clase_revuelta 5,0 %.
   **Veredicto NEGATIVO bajo la puerta
   pre-declarada:** no cruza la deriva larga
   heredero y fresh ni la vieja heredero; todo
   lo demas si, incluido el nivel 5 y los
   dolores largos del heredero bajo el umbral.
   Dados tranquilos bajan dolores heredero de
   9,98 a 9,88 pero cobran comidas y dolores
   fresh: la dosis del humo no generaliza y el
   cuello sigue en supervivencia en deriva.
   Siguiente: bajar dolores sin cobrar
   supervivencia en la mezcla larga, sin perder
   el nivel 5; que la cadena elija. 10 tests
   nuevos en
   `tests/test_wsplang_round176_nano_streak_calm_dice_bit.py`;
   suite 2917 en verde, 27 saltados. MCP
   ejercitado y mejorado en la ronda:
   validate_plan exige el humo sin puerta
   medida y el historico preservado, con test.

   Ronda 177 (2026-12-23): dados tranquilos en
   racha solo fresh
   (`engine/nano_fresh_streak_calm_dice_bit.py`;
   sobre la 176 sin tocar clases anteriores, sin
   op nuevo y sin bytes nuevos; entrenando tira
   como la 176, el heredero como la 175, y solo
   el fresh con racha sin salida de al menos 4
   multiplica su epsilon por 0,8 al actuar, todo
   lo demas intacto;
   fresh_streak_calm_dice_bit=False es la 176 tal
   cual con bytes identicos). Humo previo: dados
   tranquilos solo fresh devuelven heredero a la
   175 y conservan la ganancia fresh de la 176;
   solo heredero la pierde; bonus en racha no
   mueve; espera en racha, epsilon fresh, prueba
   sostenida fresh, partido y decaimiento cobran;
   declarado como elegido un solo cambio. Puerta
   de la 176 entera con deriva larga heredero y
   fresh ≥90 %/≥60 comidas/≤10 dolores, vieja
   heredero ≥90 % y nivel 5 ≥90; 7080 pruebas:
   base176 y base107 reproducidas cifra a cifra;
   entrenando cifra a cifra como la 176, 0,017
   muertes, 672,03 comidas, 35,38 dolores; bayas
   100 % con dolores 0,52, herencia entera, nivel
   4 110,75, nivel 5 91,08, invertido entero
   100 %, bytes 3021/3024, la 77 entera. Deriva
   vieja heredero 88,3 %, 73,77 comidas, 7,77
   dolores; fresh 96,7 %, 82,55, 7,77: la vieja
   sigue sin cruzar. Deriva larga heredero
   81,7 %, 68,48 comidas, 9,98 dolores; fresh
   88,3 %, 75,63, 10,25; pieza_apagada 28,3 %,
   sin_clase 25,0 %, clase_revuelta 6,7 %.
   **Veredicto NEGATIVO bajo la puerta
   pre-declarada:** no cruza la deriva larga
   heredero y fresh ni la vieja heredero; todo
   lo demas si, incluido el nivel 5 y los
   dolores largos del heredero bajo el umbral.
   Dados tranquilos solo fresh devuelven al
   heredero a la 175 y dejan al fresh como la
   176: repartir la dosis no mueve supervivencia
   y el cuello sigue en supervivencia en deriva.
   Siguiente: bajar dolores sin cobrar
   supervivencia en la mezcla larga, sin perder
   el nivel 5; que la cadena elija. 11 tests
   nuevos en
   `tests/test_wsplang_round177_nano_fresh_streak_calm_dice_bit.py`;
   suite 2928 en verde, 27 saltados. MCP
   ejercitado y mejorado en la ronda:
   validate_plan exige sin clase inerte,
   congelado no entra y nada nuevo viaja, con
   test.

   Ronda 178 (2026-12-23): el fresh parte otra
   vez a racha 36
   (`engine/nano_fresh_again_halved_bit.py`;
   sobre la 177 sin tocar clases anteriores, sin
   op nuevo y sin bytes nuevos; entrenando y
   heredero parten como la 177, y solo el fresh,
   una vez por episodio sin salida al llegar la
   racha a 36, parte sus cuentas propias por la
   mitad otra vez, todo lo demas intacto;
   fresh_again_halved_bit=False es la 177 tal
   cual con bytes identicos). Humo previo: dados
   tranquilos fresh x0,6, x0,7 y racha 3 dan lo
   mismo; x0,9 y racha 5 pierden la ganancia;
   bonus y dados por edad, ventana, dolor
   reciente y hambre cobran o no mueven; espera
   fresh cobra supervivencia; partir otra vez a
   36 no mueve ninguna cifra; declarado como
   elegido un solo cambio. Puerta de la 177
   entera con deriva larga heredero y fresh
   ≥90 %/≥60 comidas/≤10 dolores, vieja
   heredero ≥90 % y nivel 5 ≥90; 7080 pruebas:
   base177 y base107 reproducidas cifra a cifra;
   entrenando cifra a cifra como la 177, 0,017
   muertes, 672,03 comidas, 35,38 dolores; bayas
   100 % con dolores 0,52, herencia entera, nivel
   4 110,75, nivel 5 91,08, invertido entero
   100 %, bytes 3021/3024, la 77 entera. Deriva
   vieja heredero 88,3 %, 73,77 comidas, 7,77
   dolores; fresh 96,7 %, 82,55, 7,77: la vieja
   sigue sin cruzar. Deriva larga heredero
   81,7 %, 68,48 comidas, 9,98 dolores; fresh
   88,3 %, 75,63, 10,25; pieza_apagada 28,3 %,
   sin_clase 25,0 %, clase_revuelta 6,7 %.
   Dosis 0 en todo: la racha 36 no se alcanza.
   **Veredicto NEGATIVO bajo la puerta
   pre-declarada:** no cruza la deriva larga
   heredero y fresh ni la vieja heredero; todo
   lo demas si, incluido el nivel 5 y los
   dolores largos del heredero bajo el umbral.
   Partir otra vez no entra nunca y el candidato
   es cifra a cifra la 177: el umbral queda fuera
   de lo vivido y el cuello sigue en
   supervivencia en deriva. Siguiente: bajar
   dolores sin cobrar supervivencia en la mezcla
   larga, sin perder el nivel 5; que la cadena
   elija. 11 tests nuevos en
   `tests/test_wsplang_round178_nano_fresh_again_halved_bit.py`;
   suite 2939 en verde, 27 saltados. MCP
   ejercitado y mejorado en la ronda:
   validate_plan exige puerta sin mover,
   declarada antes de medir y atribuciones
   completas, con test.

   Ronda 179 (2026-12-23): en racha la regla
   suena mas bajo
   (`engine/nano_streak_bonus_bit.py`;
   sobre la 178 sin tocar clases anteriores, sin
   op nuevo y sin bytes nuevos; entrenando
   escucha como la 178, y heredero y fresh, con
   racha sin salida de al menos 6, multiplican
   su bonus de clase por 0,9 al actuar, todo lo
   demas intacto;
   streak_bonus_bit=False es la 178 tal
   cual con bytes identicos). Humo previo: partir
   otra vez cobra o no mueve; bonus y dados por
   edad, ventana, joven, espera y sostenida
   cobran o no mueven; bonus en racha 6 x0,9 no
   mueve ninguna cifra; declarado como
   elegido un solo cambio. Puerta de la 178
   entera con deriva larga heredero y fresh
   ≥90 %/≥60 comidas/≤10 dolores, vieja
   heredero ≥90 % y nivel 5 ≥90; 7080 pruebas:
   base178 y base107 reproducidas cifra a cifra;
   entrenando cifra a cifra como la 178, 0,017
   muertes, 672,03 comidas, 35,38 dolores; bayas
   100 % con dolores 0,52, herencia entera, nivel
   4 110,75, nivel 5 91,08, invertido entero
   100 %, bytes 3021/3024, la 77 entera. Deriva
   vieja heredero 88,3 %, 73,77 comidas, 7,77
   dolores; fresh 96,7 %, 82,55, 7,77: la vieja
   sigue sin cruzar. Deriva larga heredero
   81,7 %, 68,48 comidas, 9,98 dolores; fresh
   88,3 %, 75,63, 10,25; pieza_apagada 28,3 %,
   sin_clase 25,0 %, clase_revuelta 6,7 %.
   Dosis 45,72 latidos heredero en deriva larga,
   12,27 fresh: entra pero no mueve ninguna
   cifra, el bonus satura el argmax.
   **Veredicto NEGATIVO bajo la puerta
   pre-declarada:** no cruza la deriva larga
   heredero y fresh ni la vieja heredero; todo
   lo demas si, incluido el nivel 5 y los
   dolores largos del heredero bajo el umbral.
   Siguiente: bajar dolores sin cobrar
   supervivencia en la mezcla larga, sin perder
   el nivel 5; que la cadena elija. 12 tests
   nuevos en
   `tests/test_wsplang_round179_nano_streak_bonus_bit.py`;
   suite 2951 en verde, 27 saltados. MCP
   ejercitado y mejorado en la ronda:
   validate_plan exige checkpoint de la demo y
   parametro apagado, con test.

   Ronda 180 (2026-12-23): en racha la regla
   suena aun mas bajo
   (`engine/nano_deep_streak_bonus_bit.py`;
   sobre la 179 sin tocar clases anteriores, sin
   op nuevo y sin bytes nuevos; entrenando
   escucha como la 179, y heredero y fresh, con
   racha sin salida de al menos 6, multiplican
   su bonus de clase por 0,7 total al actuar en
   vez del 0,9 de la 179, todo lo demas intacto;
   deep_streak_bonus_bit=False es la 179 tal
   cual con bytes identicos). Humo previo: bonus
   en racha x0,7 y x1,3 no mueven ninguna cifra;
   x0,6 cobra heredero y x0,5 en ambos brazos;
   dados en racha, sostenida, espera, edad y
   dolor reciente cobran o no mueven; declarado
   como elegido un solo cambio. Puerta de la 179
   entera con deriva larga heredero y fresh
   ≥90 %/≥60 comidas/≤10 dolores, vieja
   heredero ≥90 % y nivel 5 ≥90; 7080 pruebas:
   base179 y base107 reproducidas cifra a cifra;
   entrenando cifra a cifra como la 179, 0,017
   muertes, 672,03 comidas, 35,38 dolores; bayas
   100 % con dolores 0,52, herencia entera, nivel
   4 110,75, nivel 5 91,08, invertido entero
   100 %, bytes 3021/3024, la 77 entera. Deriva
   vieja heredero 88,3 %, 73,73 comidas, 7,77
   dolores; fresh 96,7 %, 82,55, 7,77: la vieja
   sigue sin cruzar. Deriva larga heredero
   81,7 %, 68,48 comidas, 9,98 dolores; fresh
   88,3 %, 75,63, 10,25; pieza_apagada 28,3 %,
   sin_clase 25,0 %, clase_revuelta 6,7 %.
   Dosis 45,72 latidos heredero en deriva larga,
   12,27 fresh: entra pero apenas mueve ninguna
   cifra salvo 0,04 comidas en la vieja, el bonus
   sigue saturando el argmax.
   **Veredicto NEGATIVO bajo la puerta
   pre-declarada:** no cruza la deriva larga
   heredero y fresh ni la vieja heredero; todo
   lo demas si, incluido el nivel 5 y los
   dolores largos del heredero bajo el umbral.
   Siguiente: bajar dolores sin cobrar
   supervivencia en la mezcla larga, sin perder
   el nivel 5; que la cadena elija. 12 tests
   nuevos en
   `tests/test_wsplang_round180_nano_deep_streak_bonus_bit.py`;
   suite 2963 en verde, 27 saltados. MCP
   ejercitado y mejorado en la ronda:
   validate_plan exige bytes identicos y
   entrenando igual que la base, con test.

   Ronda 181 (2026-12-23): en racha larga la
   regla suena a mitad
   (`engine/nano_late_streak_bonus_bit.py`;
   sobre la 180 sin tocar clases anteriores, sin
   op nuevo y sin bytes nuevos; entrenando
   escucha como la 180, y heredero y fresh, con
   racha sin salida de al menos 12, multiplican
   su bonus de clase por 0,5 total al actuar en
   vez del 0,7 desde racha 6 de la 180, todo lo
   demas intacto; late_streak_bonus_bit=False
   es la 180 tal cual con bytes identicos).
   Humo previo: bonus en racha 12 x0,5 no mueve
   ninguna cifra; en racha 10 cobra; dados en
   racha, espera, sostenida desde 5, partir otra
   vez y comida reciente cobran o no mueven;
   declarado como elegido un solo cambio.
   Puerta de la 180 entera con deriva larga
   heredero y fresh ≥90 %/≥60 comidas/≤10
   dolores, vieja heredero ≥90 % y nivel 5
   ≥90; 7080 pruebas: base180 y base107
   reproducidas cifra a cifra; entrenando cifra
   a cifra como la 180, 0,017 muertes, 672,03
   comidas, 35,38 dolores; bayas 100 % con
   dolores 0,52, herencia entera, nivel 4
   110,75, nivel 5 91,08, invertido entero
   100 %, bytes 3021/3024, la 77 entera.
   Deriva vieja heredero 88,3 %, 73,77 comidas,
   7,77 dolores; fresh 96,7 %, 82,55, 7,77: la
   vieja sigue sin cruzar. Deriva larga
   heredero 81,7 %, 68,48 comidas, 9,98
   dolores; fresh 88,3 %, 75,63, 10,25;
   pieza_apagada 28,3 %, sin_clase 25,0 %,
   clase_revuelta 6,7 %. Dosis 36,20 latidos
   heredero en deriva larga, 6,75 fresh: entra
   pero apenas mueve ninguna cifra salvo 0,04
   comidas en la vieja, el bonus sigue
   saturando el argmax.
   **Veredicto NEGATIVO bajo la puerta
   pre-declarada:** no cruza la deriva larga
   heredero y fresh ni la vieja heredero; todo
   lo demas si, incluido el nivel 5 y los
   dolores largos del heredero bajo el umbral.
   Siguiente: bajar dolores sin cobrar
   supervivencia en la mezcla larga, sin perder
   el nivel 5; que la cadena elija. 12 tests
   nuevos en
   `tests/test_wsplang_round181_nano_late_streak_bonus_bit.py`;
   suite 2975 en verde, 27 saltados. MCP
   ejercitado y mejorado en la ronda:
   validate_plan exige signos contados y fresh
   en bayas, con test.

   Ronda 182 (2026-12-24): partir otra vez a
   racha 24 (`engine/nano_again_halved_bit.py`;
   sobre la 181 sin tocar clases anteriores, sin
   op nuevo y sin bytes nuevos; entrenando parte
   como la 181, y heredero y fresh, con racha
   sin salida de al menos 24, parten otra vez
   sus cuentas propias a mitad una vez por
   episodio, todo lo demas intacto;
   again_halved_bit=False es la 181 tal cual con
   bytes identicos). Humo previo: silenciar o
   invertir la regla en racha cobra,
   intercambiar cuentas es desastroso, dados
   cero en racha no mueven o cobran, sostenida
   desde 4 y esperar solo en racha cobran;
   partir otra vez a 24 cobra solo comidas
   fresh; declarado como elegido un solo cambio.
   Puerta de la 181 entera con deriva larga
   heredero y fresh ≥90 %/≥60 comidas/≤10
   dolores, vieja heredero ≥90 % y nivel 5
   ≥90; 7080 pruebas: base181 y base107
   reproducidas cifra a cifra; entrenando cifra
   a cifra como la 181, 0,017 muertes, 672,03
   comidas, 35,38 dolores; bayas 100 % con
   dolores 0,52, herencia entera, nivel 4
   110,75, nivel 5 91,08, invertido entero
   100 %, bytes 3021/3024, la 77 entera.
   Deriva vieja heredero 88,3 %, 73,82 comidas,
   7,73 dolores; fresh 96,7 %, 82,53, 7,73: la
   vieja sigue sin cruzar. Deriva larga
   heredero 81,7 %, 68,40 comidas, 10,00
   dolores; fresh 88,3 %, 75,63, 10,25;
   pieza_apagada 28,3 %, sin_clase 25,0 %,
   clase_revuelta 5,0 %. Dosis 0,85 partidos
   heredero en deriva larga, 0,27 fresh: entra
   poco y apenas mueve, dolores largos justo
   en el umbral.
   **Veredicto NEGATIVO bajo la puerta
   pre-declarada:** no cruza la deriva larga
   heredero y fresh ni la vieja heredero; todo
   lo demas si, incluido el nivel 5.
   Siguiente: bajar dolores sin cobrar
   supervivencia en la mezcla larga, sin perder
   el nivel 5; que la cadena elija. 11 tests
   nuevos en
   `tests/test_wsplang_round182_nano_again_halved_bit.py`;
   suite 2986 en verde, 27 saltados. MCP
   ejercitado y mejorado en la ronda:
   validate_plan exige dosis contada en latidos
   y HEAD remoto al empezar y al cerrar, con
   test.

   Ronda 183 (2026-12-24): partir otra vez solo
   heredero (`engine/nano_heir_again_halved_bit.py`;
   sobre la 182 sin tocar clases anteriores, sin
   op nuevo y sin bytes nuevos; entrenando parte
   como la 182, el heredero parte otra vez a
   racha 24 y el fresh no, todo lo demas intacto;
   heir_again_halved_bit=False es la 182 tal cual
   con bytes identicos). Humo previo: partir otra
   vez a 18 cobra supervivencia, a 30 o 36 o
   apagarlo devuelve comidas fresh sin cobrar, y
   a 24 solo heredero da lo mismo que apagarlo;
   bonus y dados en racha no mueven o cobran,
   sostenida desde 7 u 8 no mueve, decaimiento,
   esperar dos y saltar decisivos cobran;
   declarado como elegido un solo cambio.
   Puerta de la 182 entera con deriva larga
   heredero y fresh ≥90 %/≥60 comidas/≤10
   dolores, vieja heredero ≥90 % y nivel 5
   ≥90; 7080 pruebas: base182 y base107
   reproducidas cifra a cifra; entrenando cifra
   a cifra como la 182, 0,017 muertes, 672,03
   comidas, 35,38 dolores; bayas 100 % con
   dolores 0,52, herencia entera, nivel 4
   110,75, nivel 5 91,08, invertido entero
   100 %, bytes 3021/3024, la 77 entera.
   Deriva vieja heredero 88,3 %, 73,82 comidas,
   7,73 dolores; fresh 96,7 %, 82,55, 7,77: la
   vieja sigue sin cruzar. Deriva larga
   heredero 81,7 %, 68,40 comidas, 10,00
   dolores; fresh 88,3 %, 75,63, 10,25;
   pieza_apagada 28,3 %, sin_clase 25,0 %,
   clase_revuelta 5,0 %. Dosis 0,85 partidos
   heredero en deriva larga, 0,00 fresh:
   heredero cifra a cifra la 182 y fresh de
   vuelta a las cifras de la 181 en mundos de
   lado, cifra a cifra en la larga.
   **Veredicto NEGATIVO bajo la puerta
   pre-declarada:** no cruza la deriva larga
   heredero y fresh ni la vieja heredero; todo
   lo demas si, incluido el nivel 5.
   Siguiente: bajar dolores sin cobrar
   supervivencia en la mezcla larga, sin perder
   el nivel 5; que la cadena elija. 11 tests
   nuevos en
   `tests/test_wsplang_round183_nano_heir_again_halved_bit.py`;
   suite 2997 en verde, 27 saltados. MCP
   ejercitado y mejorado en la ronda:
   validate_plan exige puerta vieja entera como
   no-regresion y demo de 7080 pruebas, con
   test.

   Ronda 184 (2026-12-24): tras doler, el heredero
   escucha mas bajo
   (`engine/nano_heir_recent_hurt_bonus_bit.py`;
   sobre la 183 sin tocar clases anteriores, sin
   op nuevo y sin bytes nuevos; quien nacio de
   bytes, en los 5 latidos tras el ultimo dolor,
   multiplica su bonus de clase por 0,7 al
   actuar, entrenando y fresh como la 183, todo
   lo demas intacto;
   heir_recent_hurt_bonus_bit=False es la 183
   tal cual con bytes identicos). Humo previo:
   partir otra vez a otra racha o factor, apagar
   partidos, bonus y dados por edad, espera con
   hambre, sostenida desde 6, dados tras dolor
   o en ventana y decaimiento cobran o no
   mueven; atenuar tras dolor reciente x0,7 en
   5 latidos solo heredero baja dolores largos
   9,55 a 9,15 sin cobrar supervivencia;
   declarado como elegido un solo cambio.
   Puerta de la 183 entera con deriva larga
   heredero y fresh ≥90 %/≥60 comidas/≤10
   dolores, vieja heredero ≥90 % y nivel 5
   ≥90; 7080 pruebas: base183 y base107
   reproducidas cifra a cifra; entrenando cifra
   a cifra como la 183, 0,017 muertes, 672,03
   comidas, 35,38 dolores; bayas 100 % con
   dolores 0,52, herencia entera, nivel 4
   110,75, nivel 5 91,08, invertido entero
   100 %, bytes 3021/3024, la 77 entera.
   Deriva vieja heredero 90,0 %, 74,82 comidas,
   7,95 dolores; fresh 96,7 %, 82,55, 7,77: la
   vieja cruza por primera vez en esta linea.
   Deriva larga heredero 85,0 %, 70,15 comidas,
   10,12 dolores; fresh 88,3 %, 75,63, 10,25;
   pieza_apagada 28,3 %, sin_clase 25,0 %,
   clase_revuelta 11,7 %. Dosis 59,50 latidos
   atenuados heredero en deriva larga, 0,00
   fresh: dos semillas mas en la larga y una
   en la vieja, dolores largos sobre el umbral.
   **Veredicto NEGATIVO bajo la puerta
   pre-declarada:** no cruza la deriva larga
   heredero y fresh; todo lo demas si,
   incluido el nivel 5 y la vieja heredero.
   Siguiente: bajar dolores sin cobrar
   supervivencia en la mezcla larga, sin perder
   el nivel 5; que la cadena elija. 11 tests
   nuevos en
   `tests/test_wsplang_round184_nano_heir_recent_hurt_bonus_bit.py`;
   suite 3008 en verde, 27 saltados. MCP
   ejercitado y mejorado en la ronda:
   validate_plan exige variantes solo en
   evaluacion y candidato entero del humo, con
   test.

   Ronda 185 (2026-12-24): tras doler, el heredero
   escucha aun mas bajo
   (`engine/nano_heir_deeper_hurt_bonus_bit.py`;
   sobre la 184 sin tocar clases anteriores, sin
   op nuevo y sin bytes nuevos; quien nacio de
   bytes, en los 5 latidos tras el ultimo dolor,
   multiplica su bonus de clase por 0,6 total al
   actuar en vez del 0,7 de la 184, entrenando y
   fresh como la 184, todo lo demas intacto;
   heir_deeper_hurt_bonus_bit=False es la 184
   tal cual con bytes identicos). Humo previo:
   escuchar mas bajo tambien fresh cobra,
   ventana heredero de 8 cobra supervivencia y
   de 3 devuelve dolores; x0,6 total en 5
   latidos baja dolores largos heredero 9,15 a
   9,10 sin cobrar supervivencia; atenuar tras
   comida, dados tras dolor, espera fresh,
   sostenida fresh, bonus adulto fresh,
   decaimiento y partir al doler cobran o no
   mueven; declarado como elegido un solo
   cambio. Puerta de la 184 entera con deriva
   larga heredero y fresh ≥90 %/≥60 comidas/≤10
   dolores, vieja heredero ≥90 % y nivel 5
   ≥90; 7080 pruebas: base184 y base107
   reproducidas cifra a cifra; entrenando cifra
   a cifra como la 184, 0,017 muertes, 672,03
   comidas, 35,38 dolores; bayas 100 % con
   dolores 0,52, herencia entera, nivel 4
   110,75, nivel 5 91,08, invertido entero
   100 %, bytes 3021/3024, la 77 entera.
   Deriva vieja heredero 95,0 %, 77,62 comidas,
   8,07 dolores; fresh 96,7 %, 82,55, 7,77: la
   vieja cruza y sube. Deriva larga heredero
   80,0 %, 68,60 comidas, 10,35 dolores; fresh
   88,3 %, 75,63, 10,25; pieza_apagada 28,3 %,
   sin_clase 25,0 %, clase_revuelta 13,3 %.
   Dosis 60,55 latidos aun mas bajos heredero
   en deriva larga, 0,00 fresh: ayuda en la
   vieja y cobra tres semillas en la larga.
   **Veredicto NEGATIVO bajo la puerta
   pre-declarada:** no cruza la deriva larga
   heredero y fresh; todo lo demas si,
   incluido el nivel 5 y la vieja heredero.
   Siguiente: bajar dolores sin cobrar
   supervivencia en la mezcla larga, sin perder
   el nivel 5 ni la vieja; que la cadena elija.
   11 tests nuevos en
   `tests/test_wsplang_round185_nano_heir_deeper_hurt_bonus_bit.py`;
   suite 3019 en verde, 27 saltados. MCP
   ejercitado y mejorado en la ronda:
   validate_plan lateral exige umbral numerico,
   brazos y retenido/OOD, con test.

   Ronda 186 (2026-12-24): aun mas bajo solo si
   el dolor se repite
   (`engine/nano_heir_repeat_hurt_bonus_bit.py`;
   sobre la 185 sin tocar clases anteriores, sin
   op nuevo y sin bytes nuevos; quien nacio de
   bytes, en los 5 latidos tras el ultimo dolor,
   escucha x0,6 total solo si dolio 3 veces en
   los ultimos 100 latidos y si no x0,7 como la
   184, entrenando y fresh como la 185;
   heir_repeat_hurt_bonus_bit=False es la 185
   tal cual con bytes identicos). Humo previo:
   3 dolores en 100 baja dolores largos heredero
   9,10 a 8,90 sin cobrar supervivencia ni nivel
   5; en ambos brazos no mueve fresh y solo
   fresh cobra. Puerta de la 185 entera con
   deriva larga heredero y fresh ≥90 %/≥60
   comidas/≤10 dolores, vieja heredero ≥90 % y
   nivel 5 ≥90; 7080 pruebas: base185 y base107
   reproducidas cifra a cifra; entrenando cifra
   a cifra como la 185; bayas 100 %, herencia
   entera, nivel 4 110,75, nivel 5 91,08,
   invertido entero, bytes 3021/3024, la 77
   entera. Deriva vieja heredero 88,3 %, 74,15
   comidas, 8,00 dolores: deja de cruzar.
   Deriva larga heredero 80,0 %, 68,23 comidas,
   9,92 dolores (cruzan); fresh 88,3 %, 75,63,
   10,25; pieza_apagada 28,3 %, sin_clase
   25,0 %, clase_revuelta 13,3 %. Dosis 32,82
   latidos por repeticion heredero en deriva
   larga, 0,00 fresh. **Veredicto NEGATIVO bajo
   la puerta pre-declarada:** no cruza la deriva
   larga heredero y fresh ni la vieja heredero;
   todo lo demas si, incluido el nivel 5.
   Siguiente: bajar dolores sin cobrar
   supervivencia en la mezcla larga, sin perder
   el nivel 5 ni la vieja; que la cadena elija.
   11 tests nuevos en
   `tests/test_wsplang_round186_nano_heir_repeat_hurt_bonus_bit.py`;
   suite 3030 en verde, 27 saltados. MCP
   ejercitado y mejorado en la ronda:
   validate_plan lateral exige constante,
   checkpoint y metrica secundaria, con test.

   Ronda 187 (2026-12-24): atenuacion graduada
   por repeticion
   (`engine/nano_heir_graded_hurt_bonus_bit.py`;
   sobre la 186 sin tocar clases anteriores, sin
   op nuevo y sin bytes nuevos; quien nacio de
   bytes, en los 5 latidos tras el ultimo dolor,
   escucha x0,7 con un dolor, x0,6 con dos en
   100 latidos y x0,514 con tres o mas,
   entrenando y fresh como la 186;
   heir_graded_hurt_bonus_bit=False es la 186
   tal cual con bytes identicos). Humo previo:
   graduada sube larga heredero 90 % a 95 % y
   baja dolores 8,90 a 8,95 frente a base, sin
   cobrar vieja ni nivel 5; en fresh atenuar
   cobra o no mueve. Puerta de la 186 entera con
   deriva larga heredero y fresh ≥90 %/≥60
   comidas/≤10 dolores, vieja heredero ≥90 % y
   nivel 5 ≥90; 7080 pruebas: base186 y base107
   reproducidas cifra a cifra; entrenando cifra
   a cifra como la 186; bayas 100 %, herencia
   entera, nivel 4 110,75, nivel 5 91,08,
   invertido entero, bytes 3021/3024, la 77
   entera. Deriva vieja heredero 90,0 %, 75,07
   comidas, 7,85 dolores: vuelve a cruzar.
   Deriva larga heredero 80,0 %, 67,77 comidas,
   9,88 dolores (cruzan); fresh 88,3 %, 75,63,
   10,25; pieza_apagada 28,3 %, sin_clase
   25,0 %, clase_revuelta 11,7 %. Dosis 45,13
   latidos graduados heredero en deriva larga,
   0,00 fresh. **Veredicto NEGATIVO bajo la
   puerta pre-declarada:** no cruza la deriva
   larga heredero y fresh; todo lo demas si,
   incluido el nivel 5 y la vieja recuperada.
   Siguiente: bajar dolores sin cobrar
   supervivencia en la mezcla larga, sin perder
   el nivel 5 ni la vieja; que la cadena elija.
   11 tests nuevos en
   `tests/test_wsplang_round187_nano_heir_graded_hurt_bonus_bit.py`;
   suite 3041 en verde, 27 saltados. MCP
   ejercitado y mejorado en la ronda:
   validate_plan exige declarar el fichero ajeno
   que no se toca, con test.

6. Uso real: `delta_to_lora` (trasplante con veredicto de energía) en 7 donantes de Qwen3.5-9B; el resultado
   principal está confirmado en un conjunto sellado (results §43.15). `contrast_vector` (vector de control a partir
   de dos conjuntos de textos, o por posición con filas `think`/`focus`) pasó su criterio en el estudio de felicidad
   (results §43.13). El veredicto devuelve `no_change` cuando el "fine-tune" es la base (Δ = 0), como OmniCoder-9B y
   OxCoder-9B en el hub.
7. Suite completa del repo (ronda 16, 2026-12-08): `pytest tests/` en el venv con torch CPU 2.15.0
   y `transformers` 5.27.0 (instalado en la ronda; `requirements.txt` ya lo pedía, el venv no lo
   tenía, y por eso `tests/test_blind_self_repair.py` fallaba en colección). Primera pasada:
   1417 recogidos, 1388 en verde, 27 saltados, 2 fallos, 311 subtests, 777 s. Los 2 fallos:
   `tests/test_discrete_writer.py` (la tolerancia 1e-12 de la aserción estaba por debajo del
   ulp float32, ~3,6e-12, a esa magnitud; el movimiento elegido es el argmin exacto en float64,
   así que la aserción ahora compara en float64 — el test, no el solver) y
   `tests/test_record_v6.py` (el clon local era superficial, 15 commits, y el commit de
   pre-registro `6ba876c` no estaba en el historial; existe en GitHub y el test pasa con el
   historial completo, `git fetch --unshallow`). Tras ambos arreglos, repetición:
   **1417 recogidos, 1390 en verde, 27 saltados, 0 fallos, 311 subtests, 625 s**.
   Repetición en la ronda 22 (2026-12-09), sobre `07e3208` con la corrección de
   `subspace_transfer` pero antes de sus 6 tests nuevos: **1406 en verde, 27 saltados,
   0 fallos, 311 subtests, 830 s** (1433 recogidos). Frente a la ronda 16: +16 en verde,
   mismos 27 saltados. Una recolección `--collect-only` hoy sobre `ddff0c5` da 1418
   recogidos, no 1417, así que el crecimiento real de recogidos es +15, exactamente los
   15 tests nuevos de WSP-Lang de las rondas 17-21; el +16 en verde incluye además un test
   que en el registro de la ronda 16 no llegó a recogerse.
   Repetición en la ronda 26 (2026-12-09), sobre `d1d334d` con la corrección de
   `bench_run` `control_vector=`/`lora=` y sus 9 tests nuevos: **1435 en verde, 27 saltados,
   0 fallos, 311 subtests, 859 s** (1462 recogidos). Frente a la ronda 22: +29 en verde,
   mismos 27 saltados. Reconciliación: +6 son los 6 tests de `subspace_transfer` de la
   propia ronda 22 (su pasada completa corrió antes de escribirlos), +14 los de la ronda 25
   y +9 los de esta ronda; una recolección `--collect-only` sobre `07e3208` da 1433
   recogidos y sobre `d1d334d` 1453, así que el crecimiento real es +20 y +9.
   Los 27 saltados son todos de entorno: 14 piden `hf_cache/qwen35-08b-hf`, 3 ficheros reales
   de Qwen3.5-9B, 2 el checkpoint nanowsp3, 1 el tokenizador de Qwen3.5-9B, 1 CUDA, 1 la traza
   de fine-tune, 1 ifeval, 1 triviaqa, 1 ficheros de datos, 1 el tokenizador Llama y 1
   `models/nanowsp/model.safetensors` (el saltado de WSP-Lang). Quedan 6 avisos
   `FutureWarning` de `transformers` 5.27.0 (`past_key_values` obsoleto en `Qwen2`/`Qwen3.5`),
   preexistentes, sin fallo. En un clon superficial la prueba de procedencia de v6 seguirá
   fallando hasta traer el historial completo.
   Repetición en la ronda 33 (2026-12-10), sobre `96bf916` con los 35 tests nuevos de las
   rondas 27-32, en copia aislada limpia (worktree sobre el commit, sin
   `data/nanowsp_key.npz` ni `data/nanowsp3_weights.safetensors`): **1469 en verde,
   28 saltados, 0 fallos, 311 subtests, 1980 s** (1497 recogidos). Frente a la ronda 26:
   +34 en verde, +35 recogidos y un saltado más. Los 35 tests nuevos pasan todos; el
   saltado extra es `tests/test_mcp_server.py:51`, que en la ronda 26 pasaba porque corría
   en la copia principal, donde existe el fichero local e ignorado
   `data/nanowsp3_weights.safetensors`, y en la copia limpia salta por su ausencia — no es
   una regresión ni un test nuevo que salte (verificado: el mismo subconjunto de ficheros
   con condiciones de salto da 189 en verde y 27 saltados en la copia principal, y 188 en
   verde y 28 saltados en la limpia). Los 28 saltados son todos de entorno, con la misma
   composición que los 27 de la ronda 26 más ese: 14 piden `hf_cache/qwen35-08b-hf`,
   3 ficheros reales de Qwen3.5-9B, 2 el checkpoint nanowsp3, 1
   `data/nanowsp3_weights.safetensors`, 1 el tokenizador de Qwen3.5-9B, 1 CUDA, 1 la traza
   de fine-tune, 1 ifeval, 1 triviaqa, 1 ficheros de datos, 1 el tokenizador Llama y 1
   `models/nanowsp/model.safetensors` (el saltado de WSP-Lang). Siguen los mismos 6 avisos
   `FutureWarning` de `transformers` 5.27.0 (`past_key_values` obsoleto), preexistentes,
   sin fallo. Matriz sin cambios (58 PASS / 36 FAIL) y suite WSP-Lang + admisión en 313 en
   verde y 1 saltado (274 wsplang + 39 admisión, 166 subtests; 1615 s, con la suite completa
   corriendo a la vez bajo carga).

### Reproducibilidad canónica

`--check` valida sintaxis, presupuestos y factibilidad; no ejecuta. En un checkout limpio
(sin `hf_cache/`, sin `models/`, sin `lab/runs/`) el resultado esperado es:

| Programa | Requiere (fuera del repo) | `python -m engine.wsplang <programa> --check` |
| --- | --- | --- |
| `programs/canonical/00_offline_smoke.wspl` | Nada: solo ops `core` de solo lectura / pila de parches y un `require` sobre un informe versionado | `[PASS]`, exit 0 |
| `programs/canonical/01_control_vector_compile.wspl` | `--check`: solo `hf_cache/cc/cc_v2.gguf` (el vector; `model=` y `base_gguf=` no se validan en `--check`, solo hacen falta en `--run`) | `[FAIL]` (`artefacto inexistente`), exit 1 |
| `programs/canonical/02_knowledge_compile_and_uncompile.wspl` | Modelo `HuggingFaceTB/SmolLM2-1.7B` (solo en `--run`; `--check` no lo necesita) | `[PASS]`, exit 0 |
| `programs/canonical/03_sealed_evaluation_and_rollback.wspl` | Nada (ops de pila de parches) | `[PASS]`, exit 0 |

El `[FAIL]` de 01 en checkout limpio es el guardarraíl de factibilidad funcionando, no un
programa roto: `check_feasibility` rechaza referencias a artefactos inexistentes antes de ejecutar.
El único bloqueo de `--check` es el vector `hf_cache/cc/cc_v2.gguf` (un fichero vacío en esa ruta
ya da `[PASS]`, Steps: 1); el modelo y la base GGUF solo hacen falta en `--run`. No hay fixture
versionable para el vector: `*.gguf` y `hf_cache/` están gitignoreados y es el artefacto real del
autor, producido por `programs/cc_vector_v2.wspl` desde el modelo real.
Cubierto por `tests/test_wsplang_canonical.py` (ejecuta el CLI real como subprocess).

`--dry-run` de 00: `[PASS]` (exit 0) en un venv con torch CPU 2.15.0 (2026-12-08, commit `58c7719`):
`list_patches [ok]`, `rollback_last [simulated]`, `require [ok]`. Sin torch, `--dry-run` falla antes
de ejecutar ningún paso con `ModuleNotFoundError: No module named 'torch'` (`execute_plan_v4`
importa `engine.wsplang_ops`, que importa torch en el módulo; ver "Limitaciones" en el informe
de la ronda 2). `--check` no necesita torch y pasa en ambos entornos.

`--run` de 00: exit 0, también verificado (2026-12-08, ronda 3, en una copia aislada del repo,
nunca contra el checkout real): `list_patches [ok]`, `rollback_last [simulated]`, `require [ok]`.
Es seguro porque con `allow_write = false` el `rollback_last` se simula incluso en `--run` y
ningún paso escribe pesos; el único efecto es el manifiesto `challenges/wsplang/canonical_offline_smoke.manifest.json`
(además del directorio vacío `lab/runs/session_patches/`, que crea `list_patches` al leer la pila).
Ambos están gitignoreados (ronda 4): son artefactos de sesión reproducibles, no evidencia;
los demás manifiestos de `challenges/wsplang/` sí se versionan como evidencia.
Cubierto por `tests/test_wsplang_canonical.py`, que ejecuta `--run` en una copia temporal.

Matriz `--check` de los 94 programas (`programs/*.wspl` + canónicos), verificada el 2026-12-08
sobre el commit `c066e4d` en checkout limpio: 66 PASS, 28 FAIL (18 por artefacto inexistente,
7 por op de escritura sin `--model` safetensors, 1 por modelo SafeTensors inexistente, 1 por
input de `bench_compare` inexistente, 1 por op no implementada `poke`): ver
[`docs/wsplang_programs_check_matrix.md`](docs/wsplang_programs_check_matrix.md).

## 4. Caso de uso completo: `compile_control_vector` (2026-11-11)

El primer pipeline WSPLang que va **de conducta a pesos confirmados en sellado**, todo en un programa declarativo
(`engine/cc_compile.py`; plan `lab/probes/cc_weights/OP_PLAN.md`):

```
experiment compile_conclude:
steps:
    step contrast_vector ... out=hf_cache/cc/cc.gguf          # vector "concluir" (o placebo= con placebo_seed=)
    step compile_control_vector model=hf_cache/qwen35-9b-hf vector=hf_cache/cc/cc.gguf \
         calib=lab/runs/cc/traces.jsonl out=lab/runs/cc_weights/vec base_gguf=hf_cache/h4/A0-Q6_K.gguf
```

- Escribe, en ficheros NUEVOS (nunca sobre la entrada): `fit.pt` (u por capa, ridge cerrado), `merged-Q6_K.gguf`
  (copia requantizada con `dW = v·uᵀ` en cada `ffn_down`), LoRA r1 PEFT, y el placebo compilado de misma norma.
- Gate **G0** incluido (mediana entre capas del error reservado |u·x−1| ≤ 0.5): sin benchmark, el gate evita
  promocionar el resultado; los benchmarks van aparte sobre conjunto sellado (`verdict.py` modo sellado, C1-C4).
- Procedencia del resultado que motivó el op: results §43.19 (dev GSM8K 50→87, MATH 6→34, placebo compilado 28/6);
  el sellado de la versión-.wspl era la aceptación declarada del plan.

## 5. Reglas de seguridad vivas (runtime, no prompt)

- `FORBIDDEN_TENSORS` / `FORBIDDEN_PATTERNS` (embeddings, lm_head, output_norm): protegidos salvo
  `budgets unlock_tensors` explícito.
- Presupuestos duros: `max_modified_weights`, `max_delta_norm`, `target_parameter_fraction`; formas y dtypes deben
  coincidir 1:1 (ni añadir, ni quitar, ni cambiar la forma de tensores).
- Chequeo de factibilidad antes de ejecutar: rechaza ops no implementadas (regla 2026-11-04), ops de escritura sobre
  GGUF (redirige a `wsp.py`) y referencias a archivos inexistentes.
- Cada intervención deja manifiesto con `wsplang_version` y resultados JSON inspeccionables.

## 6. Registro de experimentos

ExperimentRecord: hypothesis, evidence, target, intervention, model_hash, benchmark_version, baseline_result,
candidate_result, placebo_result, holdout_result, conclusion ∈ {SUPPORTED, REJECTED, INCONCLUSIVE}. Un experimento
fallido queda como conocimiento reutilizable (tabla de ideas retiradas en `FOUNDATIONS.md`).

## 7. Historia de versiones

- 0.1 (2026-11-03): spec original de Antonio (8 primitivas, ExperimentRecord, criterio de aceptación); el texto
  íntegro está en el historial de git de este fichero (`git show 4bd3603:WSP-LANG.md`).
- 0.2-0.6: `docs/wsplang_0.N_spec.md` (addenda por versión) y `docs/wsplang_specification.md`.
- 0.7: parser + compilador + runtime con chequeo de factibilidad; ops de producto `delta_to_lora` (con
  `transfer_verdict` sobre `energy.json`) y `contrast_vector`.
- 0.8 (2026-11-18, `docs/wsplang_0.8_spec.md`): localización y composición. `edit_column` / `edit_neurons` (una
  columna o pocas neuronas, placebo estructural de misma norma obligatorio para evaluar, `budget_params`, informe con
  parámetros tocados, manifiesto, programa para el GGUF), parches `.weightpatch.json` con `apply_patch` /
  `rollback_last` / `list_patches` / `commit_manifest` (pila en disco, hashes de base y delta verificados, nunca sobre
  la entrada), y `ternary_survival` (medida; sin escritor ternario, results §45.23). Reproduce la edición Exp 8 del MIT
  byte a byte a través del op nuevo. Sin resultado de conducta propio: cualquier afirmación sigue necesitando dev,
  placebo y sellado (§43.17).
- 0.8.1 (2026-11-18): **benchmarks como sección del lenguaje** (`docs/wsplang_0.8_bench_addendum.md`): suites estándar
  en `engine/bench_suites/` (dev-2048, dev-8192, sellados 1-3 con un solo uso, nanowsp-wspx) con hash, ops `bench_run`
  (identidad obligatoria: sha del modelo servido, del vector/LoRA, del binario y de la suite; `provenance=` verificada
  para modelos generados por WSP-Lang; clases de modelo con la NanoWSP en proceso) / `bench_compare` (pares, binomial en
  los dos correctores, placebo, banda de ruido con la base dos veces, preservación; veredicto solo para una edición
  frente a su base) / `bench_table` (registro y tabla `docs/wsplang_benchmarks.md`); `evaluate_benchmark` pasa por la
  misma ruta. Escritura ternaria para NanoWSP: `ternarize`, `imprint_ternary` (`docs/wsplang_0.8_ternary_addendum.md`;
  results §45.25: la capacidad ternaria es 1/18-1/4,5 de la float).
- 0.8.2 (2026-11-19): `model_report` lee GGUF directamente (`engine/gguf_reader.py`; SenseNova-Loop-9B §45.33).
- 0.8.3 (2026-11-20): op **`quantize`** — quantización extrema vía `llama-quantize` + `llama-imatrix` (calibración
  WikiText-2 train), manifiesto de procedencia (sha in/out, bits/weight, caveats de requant desde Q6_K) y
  `bench_run provenance=` que enlaza el modelo quantizado a su base. Op nativa sobre GGUF (`GGUF_WRITE_OPS`:
  escribe fichero NUEVO, nunca la entrada). 13 tests + smoke real 0.8B (Q6_K→Q2_K, 4.45 bits/weight por la
  embedding/head en más precisión). Fila 53 (lab/probes/quantize/PLAN.md): ¿la edición rank-1 "conclude"
  sobrevive a 2 bits? — en ejecución (lab/runs/quant/chain.sh).
- 0.8.4: guard **`require`** (`engine/wsplang_require.py`) sobre artefactos JSON, evaluado estáticamente en `--check`
  cuando la ruta ya existe y en tiempo de ejecución en caso contrario (`guard_failed` / `skipped_by_guard`).
- 0.9.0 (`docs/wsplang_0.9_spec.md`): localización acotada (`probe_columns`, `probe_neurons`), ranking preregistrado en dev
  (`rank_candidates`), congelación y evaluación sellada con rollback exacto (`freeze_evaluation`, `evaluate_candidate`,
  `apply_patch exact=true`, `rollback_last verify_exact=true`), política `on_error` (`stop` por defecto), auditoría
  `imprint_corpus audit=leave_one_out` y cierre hermético de `--dry-run` y caché GGUF en Windows.
- 0.9.1–0.9.4: `materialize_candidates`, `compose_patches`, servidores gestionados single-GPU, `gate_matrix`,
  despacho declarativo `OP_HANDLERS`, `STEP_ARG_SCHEMAS` con guard AST, `run_program_text` y MCP `run_wsplang_program`.
- 1.0.0: compilación de conocimiento en espacio nulo (`compile_knowledge`: multi-token, $P_{\text{null}}$ acumulativo en
  5 lotes / 50 hechos sin olvido, bidireccional contra la *reversal curse* con margen contrastivo, soporte híbrido
  `Qwen3.5` + exportación `Q6_K` GGUF), deltas compactos firmados de rango bajo (`apply_knowledge_delta`,
  `uncompile_knowledge`), clasificación formal de estabilidad en `OP_REGISTRY` (`core` / `experimental` / `stub`) y
  4 programas canónicos verificados en `programs/canonical/` (00 es el smoke offline; 01 y 02 requieren
  artefactos locales, ver "Reproducibilidad canónica" en §3).

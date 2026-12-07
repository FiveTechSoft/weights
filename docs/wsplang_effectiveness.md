# Efectividad de WSP-Lang: qué está verificado, qué rechazado, qué sin probar

Estado consolidado (2026-12-06). La efectividad en este repo se demuestra **por operación**
(no global): cada op necesita su propia evidencia conductual con placebo y conjunto sellado.
Este fichero es un índice honesto de esa evidencia; las fuentes son `results.md`, los
`ExperimentRecord` en `lab/runs/records/` y los tests.

## 1. La pila de verificación (tres niveles)

| Nivel | Qué responde | Herramientas |
|---|---|---|
| **Mecánico** | ¿El runtime hace lo que dice? | Suite pytest (173 tests wsplang verdes, 1 skip; el repo completa ~1050 colectados), spec↔runtime (`tests/test_wsplang_spec.py`), ops fantasma rechazadas (`test_wsplang_phantom_ops.py`), seguridad (`test_wsplang_security.py`), `ruff`, CLI `--check/--plan/--dry-run` |
| **Conductual** | ¿La edición mejora el comportamiento? | `bench_run`/`bench_compare`: dev + **placebo de misma norma** + **conjunto sellado** de un solo uso, dos correctores, binomial en ambos, banda de ruido (base ejecutada 2 veces), veredicto solo edición-vs-su-base |
| **Causal** | ¿Por qué funciona (o falla)? | `energy.json` predice transferencia **antes** de evaluar; gate G0; placebo estructural obligatorio; holdouts que no alimentan diseño; `ExperimentRecord` con conclusión ∈ {SUPPORTED, REJECTED, INCONCLUSIVE} |

Regla viva: una afirmación de conducta sin dev + placebo + sellado no se publica
(`behaviour_claim: none` en los informes de ops que solo escriben pesos).

## 2. Estado por operación

### SUPPORTED (evidencia positiva medida)

| Op / vía | Evidencia clave | Fuente |
|---|---|---|
| `delta_to_lora` (trasplante de delta de bajo rango) | Jackrong r64 conserva 99.97 % de ‖D‖²; su r16 ×0.5: MATH-A 1/16→14/16, McNemar **p = 0.0002**; `energy.json` lo predice antes de evaluar | results §43.4–43.6 |
| `compile_control_vector` + `contrast_vector` (dirección "concluir" compilada, rango 1, Q6_K) | Pasa en dev (criterios C1–C4); reproducida **desde un programa `.wspl`**, GGUF fusionado byte a byte idéntico al evaluado → ACEPTADO | results §43.19, §43.25 |
| `edit_column` / `edit_neurons` (réplica quirúrgica) | Réplica del Exp 8 del MIT **bit-exacta** (SHA-256 base→editado); ediciones debe ser direccionales y de bajo rango | results (serie E), §45.12 |
| `imprint_corpus` / MEMIT en el mismo modelo (NanoWSP-3) | 23 hechos, **100 % recall en 154 ms** en CPU, 0 gradientes; M-2: 72 hechos, 102× más rápido que AdamW | README; results (serie M) |
| `rosetta_align` / `cross_project` (traducción de UN vector entre modelos) | MiMo-9B→TinyLlama: cos medio 0.8246 sobre 2000 anclas, semi-ortogonalidad 1.8e-4, LEACE 99.9999 % borrado; reproducido 2026-12-06 | `rig_runs/cross_model_transfer_report.json` |
| MEMIT de hechos concretos entre modelos (MiMo→TinyLlama) | 8 hechos objetivo 5/8→**7/8 (+25 %)**, 0 gradientes; tras el sweep de (scale, λ): **holdout 8/8, cero regresiones**, perturbación 2.1–2.5 %/capa (la config original scale 3.0 daba 7 %/capa y 3 regresiones) | `rig_runs/tinyllama_memit_sweep.json`, `rig_runs/mimo_to_tinyllama_full_migration_report.json` (2026-12-06) |
| Records M-1/M-1b/M-3 (cirugía closed-form sobre features congeladas) | SUPPORTED / tier EXACT (fidelidad 1.000 en train); M-3 SUPPORTED / tier APPROX / keep | `lab/runs/records/e2026.116…`, `e2026.118…` |
| `quantize` (Q6_K→Q2_K con imatrix) | Smoke real 0.8B, manifiesto de procedencia (sha in/out, bits/peso); ¿sobrevive la edición rank-1 a 2 bits? fila 53 **en ejecución** | WSP-LANG.md 0.8.3; `lab/probes/quantize/PLAN.md` |
| `ternarize` / `imprint_ternary` (dirección) | La escritura sobrevive en dirección; capacidad cae a 1/18–1/4.5 de la float | results §45.25 |
| `model_report` (lectura GGUF) | SenseNova-Loop-9B: cos 0.95–0.99, 14–32 % de cambio relativo por matriz | results §45.33 |
| Supervivencia GGUF del imprint MEMIT (TinyLlama, 2026-12-06) | Cadena fp32→GGUF verificada con llama-server: f16/Q8_0 conservan 7/8+7/8 (Burkina caso límite por redondeo); **Q4_K_M degrada a 6/8+6/8** (Astana→Almaty, water→helium) — análogo de la fila 53 para hechos MEMIT. Caveat: la plantilla de chat oficial de TinyLlama no cuadra con el condicionamiento efectivo (degrada los hechos en modo chat); servir en chat exige re-imprimir con claves templadas | `rig_runs/tinyllama_gguf_provenance.json` |

### REJECTED / descartados (el knowledge de los fallos es el producto)

| Vía | Por qué se rechazó | Fuente |
|---|---|---|
| Transferencia de capacidades **generales** entre modelos heterogéneos (Qwen→micro) por proyecciones lineales | **FALACIA TÉCNICA**: colapso espectral 54.7 %, vocabulario BPE-248k vs bytes-256, arquitectura no equivalente, y Procrustes solo orienta subespacios (no transfiere dinámica causal). La vía válida es destilación con gradiente | results §23 |
| LoRA de un fine-tune **difuso** (MiMo) | Conserva solo ~11 % ponderado a r64; ninguna variante se distingue de la base (p ≤ 0.008). `energy.json` lo predice | results §43.6 |
| Amplificación multiplicativa de columnas ("Logic Boost" E7) | Empata con su placebo (6/10 vs 6/10) y rompe problemas basales → DESCARTADO como mejora neta | results (serie E7) |
| Áreas semánticas estáticas H1/H2/H3 | Drift ortogonal a los ejes semánticos medidos (share ~1/√4096 en todas) → RECHAZADOS | results (auditoría semántica) |
| MEMIT generalizando a claves no vistas | Frontera de inducción: claves no vistas rinden al azar (5.4 % ≈ 1/19). Es memorístico por diseño | results (serie M-2) |
| Ops fantasma (`distributed_memit`, `surprise_fwp` en listas) | Figuraban implementadas sin ejecutor; retiradas, el validador las rechaza | `tests/test_wsplang_phantom_ops.py` |

### NO PROMOCIONADOS / pendientes de evidencia (señal sí, promoción no)

| Vía | Estado |
|---|---|
| Vector de bucle en MiMo-9B (loop-fix) | Señal causal real (70 %→35 % loops vs placebo 65 %; p ≤ 0.01 en dev) **pero** holdout fresco vs placebo p = 0.654 → no promovido; exige n ≥ 60 + holdout + no-regresión GSM8K |
| Loop-fix MiMo n=20 | 14/20→7/20 (placebo 13/20): Fisher p 0.056 base-edit, p 0.11 edit-placebo → insuficiente |
| `contrast_vector` felicidad (rev 2026-11-11) | Pasaba con el op antiguo; **con la capa 31 corregida FALLA C4/C5** (§45.3) |
| M-2b readout-recall | SUPPORTED en train (tier EXACT) pero **UNREACHABLE en holdout puro** |
| TinyLlama holdout (2026-12-06) | **Resuelto por sweep**: la escala 3.0 (config original) causaba 3 regresiones; con `MEMIT_SCALE=1.0` objetivo 7/8 **y holdout 8/8**. Limitación restante: Z=47 (plata) falla por cross-talk con Z=79 (oro). **Ambas direcciones de colocación de capas quedan REFUTADAS**: (a) misma capa — `rig/test_chem_same_layer.py`, 6/8 en ambas, la resolución conjunta es ill-conditioned y oro revierte a "lead"; (b) capas posteriores — `rig/test_chem_later_layer.py` (`rig_runs/tinyllama_chem_later_layer.json`): `chem_both_L12` da 7/8 pero con **oro→"lead"** y `chem_split_L12_13` da 7/8 con **plata→"gold"**; en toda disposición falla exactamente uno de los dos hechos químicos. Diagnóstico: el cross-talk lo provoca la **similitud de las claves**, no la capa. El último lever — **claves más distintas** (MEMIT multi-clave, `rig/multikey_memit_tinyllama.py`, P27) — queda igualmente **REFUTADO**: el coseno de las claves Z=79/Z=47 es ≈ 0.99 (prácticamente colineales; los prompts solo difieren en el token numérico) y ninguna de las intervenciones (paráfrasis multi-clave, captura limpia de claves, keep-keys de residual cero) invierte Z=47→plata (todas 7/8 con Z=47→"gold"; keep-keys además rompe un holdout: "opposite of cold"→"warm"). El cross-talk es un límite fundamental del prompt: MEMIT lineal no separa claves casi colineales. Frente cerrado en 7/8 + 8/8 |

### STUB declarados (sin afirmación causal)

`leace_erase`, `surprise_fwp`: devuelven `stub_result`; el validador los acepta como stub
pero no producen afirmación causal (`STUB_OPS`).

## 3. Huecos sin probar (honestos)

- **MoE**: las ops están verificadas en modelos densos; los tensores de expertos
  (`experts.*`, p. ej. Qwen4-35B-A3B) no han sido cubiertos. Referencia (2026-12-06): ISTA-DASLab
  liberó cuantizaciones GGUF GSQ-RCO de Qwen4-35B-A3B (MoE híbrido 35B/3B-activo, 256 expertos por
  capa, 30 capas Gated DeltaNet + 10 sparse; IQ3_XXS 3.25 bpw ≈ 100.2% del base) —
  `hf.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`. **No desbloquea la cirugía MoE**: son pesos
  cuantizados (sin float resoluble con MEMIT/LEACE) y la build exige una tabla n-gram de 21-41 GB
  en RAM; la cirugía seguiría requiriendo el base BF16 (~70 GB). Queda como referencia
  arquitectónica y para el frente de cuantización extrema (fila 53).
- **Arquitecturas híbridas SSM/atención (Qwen3.5-0.8B)**: verificadas a nivel **mecánico +
  runtime** — las 9 ops quirúrgicas agnósticas al tensor cargan y borran su `down_proj` en la ruta
  anidada `model.language_model.layers` con certificado, y el modelo multimodal completo carga +
  genera vía transformers 5.24.1 (`Qwen3_5ForConditionalGeneration`; atención híbrida Mamba vía
  kernels de referencia) (`rig/probe_qwen35_compat.py`, `rig_runs/qwen35_compat.json`);
  La **erasure de concepto conductual** (P23, `rig/erasure_concept_qwen35.py`,
  `rig_runs/qwen35_concept_erasure.json`) dio **resultado negativo**: la dirección contrastiva
  "Z=79 oro vs Z=78/80/77" no es separable en ninguna capa (separation<1 del nulo, p≈0.9) y el
  modelo genera en formato múltiple-choice ("A. Gold / B. Platinum…"), así que el borrado
  certificado (leak→1e-8) no cambió la conducta (3/6→3/6 "Gold"). `behaviour_claim: none`.
  La captura **mid-generation en el punto de decisión** (P24, `rig/midgen_erasure_qwen35.py`,
  `rig_runs/qwen35_midgen_erasure.json`) mejoró la separabilidad (capa 18: 1.35×, p=0.07 vs
  0.65×, p≈0.9 del último token) pero la conducta siguió sin cambio (3/6→3/6; solo la opción
  distractora C cambió Silver→Mercury): el conocimiento "Z=79→oro" es redundante/distribuido y
  una erasure rank-1 no lo remueve. La sonda de **control de formato** (P26,
  `rig/format_control_probe_qwen35.py`, `rig_runs/qwen35_format_control.json`) cierra el frente:
  ningún formato zero-shot (0/8 limpio-correcto; 3 MCQ, 4 degenerados, 1 confabulado) ni few-shot
  (2/9; solo Z=26→hierro, el único hecho que el modelo sabe) produce un objetivo conductual
  limpio — la erasure de concepto sobre conocimiento fáctico atómico está **bloqueada** por el
  grounding débil/no fiable del modelo (prior MCQ "A. Gold" robusto + confabulación +
  degeneración), no por artefacto de formato. `behaviour_claim: none`. Pendiente real: un modelo
  con grounding fáctico más fuerte, o un concepto que el modelo exprese de forma fiable.
- **Multilingüe / dominios fuera de MATH-GSM8K-HumanEval** para la mayoría de ops. Línea base
  medida para Qwen3.5-0.8B (P25, `rig/multiling_probe_qwen35.py`,
  `rig_runs/qwen35_multiling_probe.json`): conocimiento fáctico atómico→elemento EN 3/8 >
  ES 2/8 > FR 1/8 = DE 1/8 > ZH 0/8 (7/40, símbolos químicos aceptados); Z=79→oro es el hecho
  más robusto y DE/ZH confabulan. La cirugía multilingüe sobre esta familia partirá de una base
  no-EN débil; sigue sin probarse en el resto de ops/modelos.
- **Preservación multi-skill más allá de 3 skills** (P14: tres skills aceptadas conjuntas;
  más allá, puertas separadas pendientes).
- **Cuantización extrema de modelos editados a escala** (fila 53 en ejecución).
- Transferencia de hecho→hecho entre familias distintas de TinyLlama/MiMo (solo ese par
  tiene evidencia).

## 4. Receta: verificar un op nuevo

1. Tests unitarios + dispatch (`tests/test_wsplang_*`), spec sincronizada.
2. `--check` y caso negativo (op inventado / escritura sobre input rechazada).
3. Gates de seguridad: presupuestos, `FORBIDDEN_TENSORS`, write guard (fichero NUEVO,
   nunca sobre la entrada), manifiesto con `wsplang_version`.
4. Evidencia conductual: `bench_run` en dev, `bench_compare` vs base con placebo de misma
   norma y banda de ruido, veredicto solo en sellado.
5. `ExperimentRecord` con conclusión; si falla, se documenta igual (regla del repo).

## 5. Fuentes

- `results.md` (registro maestro, 4000+ líneas), `WSP-LANG.md`, `docs/wsplang_specification.md`.
- `lab/runs/records/*.json` (ExperimentRecord), `rig_runs/*.json` (benchmarks), `CHANGELOG.md`.
- Tests: `tests/test_wsplang*.py` (173), `tests/test_*placebo*`, `tests/test_*lora*`.
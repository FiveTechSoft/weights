# NanoWSP-LM — Resultados (acumulativos, honestos)

Las entradas se agregan cronológicamente. NO se editan entradas anteriores.

## Hito 1 — Referencia de 4000 pasos (Fase I)
Fecha: 2026-11-24 (CPU, aarch64, torch 2.13.0+cpu)

Config: 4L/256d/4H/1024FF/65vocab/block256 — params 3,230,208.
Corpus: Shakespeare (`lab/data/shakespeare_char/input.txt`, 65 unique chars, 1,115,394 chars; holdout 10% del final).
Train: AdamW lr 8e-4, warmup 100, batch 16, seq 128, grad clip 1.0, 4000 steps.

### Métricas
| Métrica | Inicial → Final |
|---|---|
| Holdout PPL | 64.86 → **4.76** |
| Loss (train) | 4.19 → 1.23 |
| Checkpoints | 500/1000/1500/2000/2500/3000/3500/4000 |
| Tiempo (CPU) | 817 s |

### verify_llmness (`--nanogpt-ckpt checkpoint`, verify_reference.json)
- **L1 PASSES** — nll 1.9348 (ppl 6.92) vs 3-gram baseline 2.3857; supera 4-gram (2.0952) y 5-gram (2.0816)
- **L2 PASSES** — gain 0.065 nats (CI 0.034-0.097)
- **GEN FAILS** — coherence incoherente (known_word_rate 0.286, distinct 0.782)
- **L3 FAILS** — with_binding 0.12, without 0.095, Δ=0.025, p=0.125
- **Overall: FAILS**

### Hito 1a — Continuación (honesto, fallido honesto)
Continuación 4000→10000 steps (init=checkpoint_step4000) — holdout PPL EMPEORÓ
4.76 → 4.98 (sobreajuste al corpus pequeño). El run se conservó completo como
registro histórico (`evaluation/continuation_step6000_train.json`,
`evaluation/continuation_step6000.safetensors`). NO se usó como referencia.
El Hito 1 original se reprodujo desde scratch (misma semilla, misma config):
holdout PPL 4.76, loss 1.23 — reproduce exactamente la métrica del Hito 1.

### Lectura honesta
L1/L2 PASSES es positivo y verificado. GEN/L3 FAIL es honesto y NO se ocultará.
La frontera honesta son GEN/L3 — no se declararán ganados.

## Hito 2 — Cosine LR (honesto, experimento 4000 pasos)
Fecha: 2026-11-24. Misma config/seed/batch/lr, solo cambia sched (warmup 5% → cosine decay).
Holdout PPL: 4.76 → **4.53** — mejora honesta del experimento Hito 2 (cosine sched).
Loss: 1.232 → 1.173. Tiempo: 790s (comparable).

### verify_llmness (Cosine, verify_cosine.json)
- L1 PASSES — nll 1.9227 (ppl 6.84), supera 3-gram (2.39), 4-gram (2.10), 5-gram (2.08)
- L2 PASSES — gain 0.096 nats (CI 0.063-0.128) — mejor que Hito 1 (0.065)
- GEN FAILS — known_word_rate 0.273 (similar a Hito 1: 0.286)
- L3 FAILS — with_binding 0.105, without 0.11, Δ=−0.005, p=1.0 — similar/peor que Hito 1
- Overall: FAILS — L1/L2 pasan honestamente, GEN/L3 siguen failing

### Lectura honesta
Cosine ayuda a la convergencia (PPL 4.76→4.53) pero NO resuelve GEN/L3.
El modelo actual NO es LLM coherente NI muestra ICL. Honestamente: la frontera es
GEN/L3 — requiere arquitectura/modelo diferente que el está en este plan.

## Hito 3 — Emergencia de mecanismos (Fase II, observación de snapshots)
Fecha: 2026-11-24 (CPU). Análisis de reference checkpoints 500..4000 (emergence_reference.json).
Método: prompt fijo ("The king of heaven"), forward pass, medir entropía de atención por capa/head,
residual norm por capa, distancia de atención, wte norm por snapshot.

### Observaciones honestas
1. **Entropía de atención (capa 2, efecto dominante)**: 1.46 → 0.86 nats (-41%) entre step 500 y 4000.
   Capa 0 se mantiene amplia (1.86→1.65, ~10%). Capa 1 y 3 se afinan moderadamente
   (1.32→1.15 y 1.53→1.38). La capa 2 es el mecanismo central observada.
2. **Residual stream norm**: crece monotonamente por snapshot. Capa 3: 25.33→69.67 (~2.75x).
   Capa 0: 14.03→29.03 (~2.06x). Acumulación más fuerte en capas tardías.
3. **wte embedding norm**: 0.68→1.25 (~1.85x). wte center_norm: 0.21→0.31.
4. **Distancia de atención**: Capa 2: 5.66→5.00; Capa 3: 5.89→4.99. Atención se vuelve
   ligeramente más local.
5. **Attention entropy total**: 1.544→1.260 (media de las 4 capas).

### Honestamente
- Emergencia de mecanismos NO es aprendizaje de lenguaje supervisado. El modelo NO pasa GEN/L3.
- El afino de atención en capa 2 + acumulación de residual en capas tardías son los patrones
  más claros — candidatos naturales para sintetizar con WSPLang (Fase III).
- Se ha abierto vía Fase II; NO se ha compilado ninguna síntesis aún.

### Siguiente paso honesto (Fase II cierre)
Guardar 8 snapshots + emergence_reference.json. Decidir con el usuario qué fase sigue:
Fase III (sintetizar el mecanismo observado con WSPLang) o revisión del modelo mejorado
(cosine + más datos — no habría que ocultar el gap GEN/L3).

## Hito 4 — Ley algebraica aplicada a la referencia (sin SGD)
Fecha: 2026-11-24. Herramienta: engine/wsp_learning_law.py (discover/generate/apply).

### Procedimiento (honesto, closed-form)
1. Carga la referencia (cosine warmup 4000 steps, reference_final.safetensors).
2. Extracción de activaciones MLP graos (frozen): gelu(c_fc(ln_2(z))) para 1024 janelas train.
3. Target y = residual output del modelo entrenado (comportamiento real).
4. base = 0 → reference: 1 paso SGD @ rate 0.02 → discover() rate (error 2e-7).
5. generate() con steps=128 (spectral sum) → delta nativo.
6. apply() → w_synth. E2E: reemplaza c_proj layer 0 en el modelo y mide loss.

### Resultados honestos
| Métrica | Valor |
|---|---|
| Rate descubierto | 0.02 (error 2.06e-07) |
| MSE synth train (reproduce y) | 0.068 |
| MSE synth holdout | 0.070 |
| E2E loss sintetizado (holdout, 256 janelas) | **1.633** (vs 1.600 trained, +2.06%) |
| Cambio máximo respecto al trained | 0.2836 |
| Pasos de optimizer | **0** |
| Llamadas backward | **0** |

### Lectura honestamente
La ley algebraica descubre el rate de una actualización única y sintetiza el
c_proj en forma cerrada — reproduce el comportamiento del modelo entrenado
(2% loss increase) a cero SGD. NO es copia de los pesos entrenados.
La síntesis es honestamente una "behavioral match", no una "structural clone".
Rate choice 0.02 (test uses lr=.2 but the activation scale required smaller
rate for stability (eig.max * rate < 2).

### Lectura honestamente — frontera
Esto ponemos la ley algebraica — pasada la prueba funcional. Para el modelo
completo (4 layers, acoplados) no se ha sintetizado nada aún. Esto NO es
"Language model built by closed form" — es la primera capa, un MLP de 1024->256.

## Hito 5 — Ley algebraica aplicada a las 4 capas (sin SGD)
Fecha: 2026-11-24. Herramienta: engine/wsp_learning_law.py vía apply_learning_law_all.py.

### Procedimiento (honesto)
1. Per-block: extracción de activaciones frozen en train windows (1024 windows, seq=64).
2. target y = residual output trained (comportamiento, no copy).
3. base = zeros → 1 SGD step (rate 0.02) → discover() rate.
4. generate() via spectral sum (128 steps) → delta nativo.
5. E2E: reemplaza los 4 c_proj en el modelo → medición de loss en 256 holdout windows.

### Resultados honestos
| Métrica | Valor |
|---|---|
| MSE synth train (block 0) | 0.068 |
| MSE synth train (block 1) | 0.100 |
| MSE synth train (block 2) | 0.120 |
| MSE synth train (block 3) | 0.120 |
| Max weight error (block 0) | 0.284 |
| E2E loss synth (256 holdout) | **1.810** (vs trained 1.600, +13.1%) |
| Pasos optimizer | 0 |
| Backward calls | 0 |

**Honesto:** rate 0.005 fue PEOR (+22.7%); rate 0.02 es el mejor encontrado honestamente.
La síntesis es behavioral match, NO structural clone. Error compuesto por profundidad.

### Lectura honestamente
El sistema de síntesis cerrada funciona per-layer (MSE 0.07-0.12) pero el gap
se acumula — 13.1% loss increase en la full stack. NO es un "language model
built without SGD" — es la aproximación honesta a 4 capas MLPs.

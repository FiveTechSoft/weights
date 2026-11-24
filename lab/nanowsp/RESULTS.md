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

# NanoWSP — Plan para construir un modelo de lenguaje genuino

**Rama:** `experiment/nanowsp-language-core`
**Objetivo único:** WSPLang construye un modelo neuronal que aprenda y use el lenguaje, sin backpropagation en la síntesis final.
**Hardware real:** CPU (GB10 fuera de límites). El plan original asumía RTX 3060 12GB — material de fase: la configuración objetivo se traina en CPU.

## Fase I — Referencia (en curso)
**Estado:** skeleton creado + entrenamiento de referencia reproducible.
Config: 4L/256d/4H/1024FF/256block/65vocab ≈ 3.23M params (nanogpt_runtime.py de Karpathy, weight tying, init GPT-2).
Corpus: `lab/data/shakespeare_char/input.txt` (1.115M chars, 65 unique symbols; sustituye a "Tiny Shakespeare" del plan).
Holdout = tail 10% (mismo split que el trace local).
Checkpoints cada 500 pasos + métricas holdout cada 50.

## Fase II — Observar
Snapshots → estudios de embedded/atención/FFN/residual durante el entrenamiento.

## Fase III — Enseñar a WSPLang
Regla matemática → pesos sintetizados (no copia de pesos).
Cada mecanismo debe funcionar fuera del set de descubrimiento.

## Fase IV — Construir progresivamente
Símbolos → predicción local → memoria contextual → asociación dinámica → composición → generalización.

## Criterios (verify_llmness)
- NLL al menos 0.05 inferior al mejor n-gram
- Contexto distante: mejora causal y significativa
- Aprendizaje en contexto: ≥10pp mejora en asociaciones nuevas
- Generalización: evaluación con datos reservados
- Generación: texto reconocible/coherente
- Backpropagation = 0 en síntesis final
- Pesos de donante: ninguno

## Congelados
Coprocesadores, Semantic Bridge, Qwen surgery, transferencia de donantes (única como diagnóstico).

## Reglas
- Un solo plan, un solo historial de resultados, batería de evaluación común.
- No añadir mecanismos nuevos sin entender cómo contribuyen.
- La medida de progreso = mecanismos lingüísticos comprendidos y construibles deliberadamente.

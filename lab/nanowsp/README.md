# NanoWSP — Laboratorio

Este directorio aloja todo el trabajo de construcción de un modelo de lenguaje genuino
desde cero con WSPLang. Contiene referencia, checkpoints, análisis, síntesis, evaluación y
resultados. Un solo plan, un solo historial.

- `PLAN.md` — plan detallado (Fases I-IV).
- `reference/` — trainer de referencia (`train_reference.py`, Karpathy nanoGPT, 4L/256d/4H/1024FF/256block/65vocab).
- `checkpoints/` — checkpoints anotados con métricas de retención.
- `analysis/` — estudios de mecanismos (embeddings, Q/K, V/O, MLP, residual).
- `synthesis/` — WSPLang síntesis de mecanismos.
- `evaluation/` — `verify_llmness` y comparaciones n-gram.
- `RESULTS.md` — log honesto de resultados por hito.

Documento estructurado en unidades independientes. No duplicar planos por hipótesis.

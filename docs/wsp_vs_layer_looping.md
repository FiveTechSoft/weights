# WSP vs. layer-looping — y dos referencias externas (dic-2026)

Dos hilos de X recientes tocan el mismo espacio de diseño que este repo (construcción /
edición de modelos sin reentrenamiento masivo). Se recogen aquí porque (a) son validación
externa del enfoque y (b) uno contiene una afirmación — *"LoRA daña la lógica"* — que
conviene contrastar con lo que este repo ya midió.

> Nota de honestidad: nada de esto reproduce los experimentos externos. Los números citados
> de este repo provienen de mediciones previas (`results.md` §43.4–43.8) y de los tests de
> la maquinaria; no se ejecutó ningún benchmark nuevo en la elaboración de esta nota.

## 1. Las dos referencias

### 1.1 Tripwire quirúrgico (Deepak Singh / Braden Hancock)

- Booby-trap de **Qwen3.8-27B** con un tripwire de **120 neuronas**: inofensivo en settings
  benignos; al intentar des-censurarlo con *abliteration*, el modelo "se destruye"
  (0/653 peticiones dañinas, 0 en MMLU-Pro, respuestas en blanco en 250 prompts seguras).
- Braden Hancock: WSP abre "un nuevo espacio de diseño de ofensas y defensas".
- **Relación con este repo:** es la palanca `edit_neurons` / `edit_column` (WSP-Lang 0.8) —
  pocas neuronas/columnas, **placebo estructural de misma norma obligatorio**, informe +
  manifiesto + `.weightpatch.json`. La diferencia es de *intención* (tripwire defensivo),
  no de mecanismo.

### 1.2 Layer-looping — "Looped Qwen4-35B-A3B" (0xBakeer)

- Congela los 35B pesos; **bucea las capas intermedias 3 veces** y añade *bridges*
  aprendidos de **34.8 MB (0.05 % del modelo)**. Reportan **+7.1 % en GPQA Diamond** y
  **−26 % de tokens de pensamiento**.
- Lección que ellos mismos destacan: su primer intento con **adaptadores LoRA** degradó
  lógica (**−22.5 %**) y math rápida (**−12 %**) y alargó las respuestas; en v3.0
  **eliminaron LoRA** y entrenaron solo los *bridges*.

## 2. En qué se diferencia del WSP de este repo

| | WSP (este repo) | Layer-looping (0xBakeer) |
|---|---|---|
| Palanca | Edición directa de pesos: SVD rank-r, columnas/neuronas, vectores de control, cuantización | Recurrencia a test-time + *bridges* pequeños entrenados con gradiente |
| Compute en inferencia | Sin pasadas extra (LoRA/merged se aplican al servir) | Más passadas por capa (más compute) |
| Control | Quirúrgico, con presupuesto + placebo + manifiesto | Bridge global pequeño, entrenado |
| Verificación | `bench_compare` pareado + placebo + conjunto sellado | Head-to-head con suite propia (681 problemas) |

No compiten: son **palancas ortogonales**. WSP muta *qué* sabe / representa el modelo;
layer-looping cambia *cuánto compute* recibe por pasada. Un tripwire (1.1) y un bridge de
looping (1.2) incluso podrían coexistir en el mismo modelo.

## 3. Contrastar "LoRA daña la lógica" con lo que ya midió este repo

**Contexto distinto.** El −22.5 % de lógica de 0xBakeer proviene de usar LoRA *encima de
capas bucleadas* para hacer funcionar el looping. Este repo usa LoRA (`delta_to_lora`,
`engine/lora_export.py`) como **trasplante de un delta de fine-tune**: `D = W_model − W_base`
por matriz lineal, SVD exacta a rank `r`, escrito como adaptador PEFT. No es el mismo uso,
así que la cifra **no es directamente contradecible**.

**Lo que este repo sí midió** (`results.md` §43.4–43.8; inferencia real sobre Qwen3.5-9B,
McNemar pareado):

- Un LoRA **sí transfiere** la mejora cuando el delta es de bajo rango: *Jackrong* conserva
  **99.97 %** de ‖D‖² a r64; su **r16 ×0.5** sube MATH-A de **1/16 → 14/16** (p = 0.0002
  vs base). En **HumanEval** (código/lógica) **19/20 vs 20/20** de la base: dentro del
  ruido, **sin colapso de lógica**.
- Un LoRA **no captura** un fine-tune difuso: *MiMo* conserva solo ~11 % (ponderado por
  ‖D‖²) a r64 y ninguna variante se distingue de la base (p ≤ 0.008).
- **`energy.json` predice esto antes de evaluar** (parte de ‖D‖² que conserva el rango): es
  la puerta que evita publicar un adaptador que no transfiere.
- **Recortes parciales dañan**: solo-atención da 4/5/9 frente a 32 del adaptador completo
  (§43.4). Coherente con la lección de 0xBakeer de que un LoRA mal colocado degrada.

**Veredicto honesto.** No se reproduce aquí el experimento de 0xBakeer: requeriría su setup
de looping + sus modelos/benchmarks, y en este entorno no hay `llama-server` ni los donantes
necesarios. Lo verificable es:

1. La maquinaria `delta_to_lora` + placebo **pasa sus tests** (mecánica verde).
2. La disciplina del repo — `energy.json` como gate predictivo + placebo de misma norma +
   `bench_compare` sobre conjunto sellado — es precisamente lo que **detectaría un −22.5 %
   de lógica antes de promover** un adaptador.

Es decir: el repo **no afirma que LoRA nunca dañe**; afirma que *mide* si lo hace (gate
`energy.json` + placebo + sellado) y **no publica** el resultado si daña.

## 4. Referencias

- Hilo tripwire: `x.com/bradenjhancock/status/2129333812048052454` (y sub-hilo de
  `@deepaksinghml`).
- Hilo layer-looping: `x.com/0xBakeer/status/2129336224146215137`.
- Este repo: `engine/lora_export.py` (`delta_to_lora`), `engine/column_edit.py`
  (`edit_column`/`edit_neurons`), `engine/wsplang_bench.py` (`bench_compare`),
  `results.md` §43.4–43.8, `WSP-LANG.md`.
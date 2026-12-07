# CHANGELOG — Registro de cambios en el modelo

> Formato para documentar **cada cambio** que se hace en los pesos de MiMo-V2.6-Distill-Qwen-9B.
> Cada entrada responde a las tres preguntas obligatorias:
> **QUÉ** se cambia · **PARA QUÉ** (hipótesis) · **QUÉ SE OBTIENE** (resultado medido).
>
> Una entrada sin las tres no se considera documentación válida.

## Convención de archivos

| Archivo | Contenido |
|---|---|
| `CHANGELOG.md` | Registro maestro de todos los cambios (maestro + fichas en línea, detalladas, para publicar) |
| `ediciones/<ID>.json` | Programa de edición (datos, no prosa) |
| `ediciones/<ID>.manifest.json` | Fingerprint / hash del modelo editado |
| `rig_runs/<ID>.json` | Resultados de evaluación |

## Formato de una entrada de CHANGELOG

```markdown
### <ID> — <Título>

**QUÉ** — Descripción técnica del cambio (tensores, op, magnitud, capas).
**PARA QUÉ** — Hipótesis / objetivo.
**QUÉ SE OBTIENE** — Resultado medido (métricas, veredicto keep/discard).
**Estado** — `draft` / `review` / `published`
```

## Cambios de infraestructura (herramientas, no ediciones del modelo)

Los cambios al propio toolkit WSP (`wsp.py`, `engine/`) se registran aquí con el
mismo formato, pero con los campos adaptados:

```markdown
### <ID> — <Título>

**QUÉ** — Qué se añadió/cambió en el código (funciones, archivos).
**PARA QUÉ** — Qué problema resuelve / qué capacidad habilita.
**QUÉ SE OBTIENE** — Comportamiento verificado (tests, byte-level, límites).
**Estado** — `draft` / `review` / `published`
```

> Nota: este registro cubre el **toolkit** (el código). Las fichas de las ediciones
> del modelo viven como entradas detalladas en este mismo archivo.

---

### P0 — `peek()` / `poke()` sobre pesos individuales

**QUÉ** — Se añadió a `wsp.py` la capacidad de inspeccionar y modificar un único peso
de `output.weight` (y cualquier tensor de la GGUF):
- `peek(gguf_path, tensor_name, row=None, col=None, k=10)` — sin `row`/`col` devuelve la
  anatomía del tensor (stats de `row_norm`/`col_norm`, top-k rows/cols, `nonzero`); con
  `row`/`col` devuelve el valor, signo, `row_norm`, `col_norm`, `row_rank`, `col_rank`,
  `frac_row`, `frac_col` y las fracciones.
- `poke(gguf_path, tensor_name, row, col, value, out=None)` — dequantiza el tensor, escribe
  el elemento, **requantiza SOLO el bloque** que contiene (row, col) y escribe de vuelta.
- Soporte interno: `_row_norm`, `_col_norm`, `_rank_by_norm`, `_set_element`,
  `_requant_blocks_bytes`, `_poke_requant`.

**PARA QUÉ** — Implementar WSP-Lang: un programa declarativo necesita poder **observar**
qué controla un peso (`peek`) y **perturbarlo** (`poke`). Sin esto, WSP-Lang solo puede
observar activations, no pesos.

**QUÉ SE OBTIENE** — Verificado end-to-end sobre `servidos/smoke_f32.gguf`
(tensor `output.weight`, 248320×4096, Q6_K, 3 973 120 bloques de 210 bytes):
- `peek` sin row/col: `row_norms` min 0.3787 / mediana 0.9781 / max 1.5413; `col_norms`
  min 5.9812 / mediana 7.4128 / max 33.5925; `nonzero` 990 146 820.
- `peek(p,'output.weight',row=5,col=12)`: `value 0.001147747`, `sign 1`, `row_norm 1.0833`,
  `col_norm 7.5824`, `row_rank 46133`, `col_rank 366`.
- `poke` con `row=5, col=12, value=0.5`: el peso sale `0.49998474` (antes `0.001147747`);
  shapes idénticos `(248320, 4096)`; **verificación byte-level**: solo **82 bytes** del archivo
  cambian, todos contenidos en el único bloque afectado (bloque 80, offset 16800); el resto
  del archivo es idéntico. Sin colateral en bloques vecinos.
- `poke` escribe el archivo completo (7 793 710 624 bytes) parcheando solo los bytes del
  tensor; el resto del archivo se copia tal cual.
- **Límite conocido**: abrir la GGUF con `GGUFReader` tarda ~15.5 s (no el sort), así que
  cualquier test/eval de `poke` debe presupuestar ese tiempo.

**Estado** — `review`

### P1 — `plan_run()` mapea pasos `step <op>` a comandos del runtime

**QUÉ** — Se corrigió `engine/wsplang.py`:
- `validate()` ahora reconoce las líneas `step <op> ...` dentro de la sección `steps:`
  (antes las ignoraba como asignaciones `key = value`).
- `plan_run()` ahora extrae los pasos como `{"op": <op>, "args": <rest>}` y los mapea a
  comandos vía `pasos_mapeo`; además mapea las secciones de op (`intervene`, `evaluate`, ...)
  vía `ops`.
- `mapeo` se cambió de lista a diccionario `{seccion: comando}`.

**PARA QUÉ** — WSP-Lang necesita traducir un programa declarativo a comandos ejecutables
del runtime (`wsp peek`, `wsp poke`, `wsp edit`, ...). Sin esto, los pasos se perderían.

**QUÉ SE OBTIENE** — Verificado end-to-end sobre un programa WSP-Lang:
```
experiment E3_peek_poke
model:
    model = MiMo-V2.6-Distill-Qwen-9B
    objective = reduce_repeated_tool_calls
constraints:
    types = [Q6_K, F32]
steps:
    step peek output.weight k=10
    step poke output.weight 5 12 0.5
```
- `errores: []` (valida limpio).
- `pasos`: `peek` (args `output.weight k=10`), `poke` (args `output.weight 5 12 0.5`).
- `pasos_mapeo`: `peek` → `wsp peek <tensor> [row=] [col=] [k=] ...`, `poke` →
  `wsp poke <tensor> <row> <col> <valor> ...`.
- Secciones de metadata (`model`, `constraints`) se cuentan pero NO se mapean a comandos
  (no son ops).

**Estado** — `review`

## P2 — `wsplang.py`: parser de secciones indentadas (WSP-Lang)

**QUÉ** — Corrección en `engine/wsplang.py` del parser de secciones (`parse_args_lines`)
y de su validación (`validate`). El bug: el parser solo reconocía secciones a indent 0
(`model:` a raiz) y trataba cada línea como una asignación `nombre = valor`. Como el
formato documentado usa secciones a indent 4 (`model:` a indent 4, con valores como
cadenas planas, no asignaciones), un programa válido daba:
`['falta experiment <nombre>', 'seccion desconocida: model', 'linea ignorada model:', ...]`.
Cambios: (1) `parse_args_lines` reconoce secciones por su nombre a cualquier indent y
registra el indent de anidación; (2) `validate` sabe distinguir pasos de asignaciones
de valores de metadata; (3) `plan_run` ya mapea `peek`/`poke`/`poke-weight` al runtime.

**PARA QUÉ** — que WSP-Lang sea usable con el formato documentado en `WSP-LANG.md`
(`experiment <nombre>:` + secciones a indent 4), que es el contrato del lenguaje.

**QUÉ SE OBTIENE** — validación de programa de ejemplo completo (documentación v0.1)
con `errores: []`: secciones `model`, `objective`, `constraints`, `discover`,
`intervene`, `evaluate`, `accept_if`, `steps` todas reconocidas; pasos `step inspect
output.weight` y `step poke output.weight 5 12 0.5` extraídos y mapeados a
`wsp inspect` / `wsp poke ...`; `mapeo` de secciones correcto. El formato plano
(`experiment <nombre>` + asignaciones a indent 4) también pasa sin errores.

**Estado** — `review`

### P3 — Atribución de Áreas Semánticas y Roles Anatómicos en WSP-Lang (`peek` / `poke` / `semantic-map`)

**QUÉ** — Se amplió WSP-Lang (`wsp.py`) con un sistema completo de identificación semántica y anatómica de pesos y neuronas:
- **10 Áreas Semánticas** (`SEMANTIC_AREAS`): `math_logic`, `agent_action`, `code_software`, `abstract_ideas`, `mind_cognition`, `time_sequence`, `emotion_pos`, `emotion_neg`, `physical_world`, `social_power`.
- **Centroides Diferenciales**: resolución automática de semillas léxicas sobre el vocabulario BPE (incluyendo prefijo byte `Ġ` y espacio), extracción selectiva de embeddings de `token_embd.weight` sin cargar los 4 GB en memoria, y cálculo de centroides diferenciales con substracción del fondo medio isotrópico ($\mathbf{C}'_a = \mathbf{C}_a - \bar{\mathbf{C}}$) para eliminar la anisotropía del espacio latente.
- **Caché persistente**: se serializan los centroides en `data/<stem>.semantic_centroids.npz` (1.4 MB) para consultas sub-segundo en posteriores ejecuciones de `peek`.
- **Introspección Anatómica**: `describe_tensor_role()` detecta el tipo de capa (atención completa vs recurrencia SSM GatedDeltaNet según `recurrent_layers`), cabeza de atención (`col // key_length`), dimensión interna de cabeza (`col % key_length`), neurona intermedia de FFN (`ffn_down`, `ffn_up`), puertas de contexto SSM (`ssm_beta`, `ssm_alpha`, `ssm_out`) y decodificación de tokens para la cabeza de salida `output.weight`.
- **Proyección Semántica en `peek()`**: proyección del vector residual (vector columna para matrices de salida, vector fila para detectores de entrada) contra los centroides para reportar:
  - Área semántica dominante y su puntuación de similitud coseno.
  - Ranking de áreas semánticas afines.
  - Semillas léxicas individuales más alineadas.
- **CLI Commands**: registrados `peek` (con flag `--json`), `poke`, y `semantic-map` en el CLI parser y en el dispatch de `CMD_FN`.
- **Memoria en `poke()`**: eliminado el buffer de 8 GB en RAM; se utiliza clonación a nivel de sistema operativo (`shutil.copyfile`) y parcheo in-place de bloques afectados con `r+b` seek y write.

**PARA QUÉ** — Resolver la necesidad planteada por el usuario de saber "qué controla y para qué se usa un peso en un LLM" análogo a la computación de 8-bits: dotar a WSP-Lang de interpretabilidad semántica y mecánica directa para que los programas de edición no actúen a ciegas sobre coordenadas arbitrarias, sino sobre áreas funcionales concretas (como razonamiento lógico, bucles temporales o acciones de herramientas).

**QUÉ SE OBTIENE** — Verificado en `MiMo-V2.6-Distill-Qwen-9B`:
1. `wsp.py semantic-map`: 10 áreas semánticas calculadas y cacheadas con 100% de semillas resueltas.
2. `wsp.py peek blk.19.attn_output.weight -r 100 -c 200`:
   - Rol: `Attention Layer 19: head #0 (dim 200) -> escribe en residual dim 100`
   - Área dominante: `Matemáticas y lógica (math_logic)` (score `+0.0275`).
   - Semillas léxicas afines: `learn`, `theorem`, `kind`.
3. `wsp.py peek blk.19.ffn_down.weight -r 100 -c 500`:
   - Rol: `Layer 19 FFN Down: neurona intermedia #500 -> escribe en residual dim 100`.
   - Área dominante: `Mundo físico y materia (physical_world)` (score `+0.0211`).
4. `wsp.py peek blk.0.ssm_out.weight -r 100 -c 200`:
   - Rol: `SSM Layer 0: canal 200 -> escribe en residual dim 100`.
5. `wsp.py peek output.weight -r 1500 -c 100`:
   - Rol: `LM Head: proyección al logit del token #1500 ('Ġline')`.
   - Área dominante: `Acciones de agente y terminal (agent_action)` (score `+0.0276`).

**Estado** — `published`

### P4 — Áreas Semánticas en el Compilador y Runtime de WSP-Lang (`wsplang.py` + MCP)

**QUÉ** — Se integraron las áreas semánticas y la introspección de pesos en el nivel declarativo de WSP-Lang y en su servidor MCP:
- **Gramática y Tipos**: en `engine/wsplang.py`, se añadieron las operaciones `semantic_map` y `semantic_areas` a `OPS_ALLOWED`, los tipos `SemanticArea` y `SemanticCentroid` a `TYPES`, la operación `cov-steer` a `INT_OPS`, y las secciones `semantic_areas` y `semantic_target` a `METADATA`.
- **Ejecución Interactiva**: se implementó `execute_plan()` y el flag `--run`/`--exec` en `wsplang.py` para ejecutar interactivamente pasos declarativos de un programa `.wspl` usando el runtime de `wsp.py` y generar manifiestos enriquecidos con áreas semánticas y afinidades.
- **Servidor MCP**: en `engine/wsp_mcp_server.py`, se agregaron las herramientas `@mcp.tool() get_semantic_areas()` y `@mcp.tool() run_wsplang()`, y se corrigió el paso de argumentos de `_wsp()` para preservar retornos estructurados.
- **Programa de prueba**: creado `programas/e3_semantic_logic.wspl` con objetivo declarativo, secciones de áreas semánticas e invocación de pasos `semantic_map` y `peek`.

**PARA QUÉ** — Permitir que los programas formales de WSP-Lang (`.wspl`) puedan expresar hipótesis basadas en áreas semánticas (ej. apuntar a `math_logic` y evitar `loop_repetition`) y que cualquier agente a través de MCP o CLI pueda evaluar y recibir la distribución semántica directamente.

**QUÉ SE OBTIENE** — Verificado con `python engine/wsplang.py programas/e3_semantic_logic.wspl --run`:
- Validación limpia: `validado: true`, `errores: []`.
- Plan estructurado con mapeo a herramientas runtime.
- Extracción e informe automático de áreas semánticas para los tensores inspeccionados (`math_logic` en atención L19, `physical_world` en FFN L19, `agent_action` en `output.weight`).
- Manifiesto generado en `retos/wsplang/e3_semantic_logic.manifest.json`.

**Estado** — `published`

### P5 — Ejemplo declarativo de áreas semánticas (todas vs más importantes) en WSP-Lang

**QUÉ** — Se amplió el runtime y compilador de WSP-Lang para soportar filtrado y reporte flexible de áreas semánticas:
- **`attribute_semantic_area`**: devuelve concurrentemente `all_areas` (las 10 áreas con sus puntuaciones de similitud coseno) y `top_areas` (las $k$ más importantes).
- **`semantic_profile` a nivel de tensor**: en inspecciones globales sin coordenadas, calcula la distribución porcentual de áreas que dominan las neuronas/cabezas principales.
- **Soporte de argumentos `top=N`**: tanto `step semantic_map top=3` como `step peek <tensor> ... top=3` permiten seleccionar y destacar las áreas semánticas más importantes conservando la lista completa.
- **Caché en memoria `_READER_CACHE`**: reutilización de la instancia de `GGUFReader` entre pasos sucesivos en `wsp.py`, reduciendo el tiempo de ejecución multi-paso.
- **Programa de ejemplo**: creado `programas/ejemplo_areas_semanticas.wspl` que mapea el modelo completo y analiza atención lógica (L19), FFN down (L19) y memoria recurrente SSM (L0).

**PARA QUÉ** — Cumplir la petición del usuario de contar con un programa WSP-Lang que obtenga **todas** las áreas semánticas y opcionalmente filtre/resalte **las más importantes**, proporcionando tanto visión panorámica como foco analítico para experimentos de lógica y bucles de herramientas.

**QUÉ SE OBTIENE** — Ejecución exitosa con `python engine/wsplang.py programas/ejemplo_areas_semanticas.wspl --run`:
1. `semantic_map top=3`: devuelve las 10 áreas activas del modelo y destaca las top 3 prioritarias (`math_logic`, `agent_action`, `code_software`).
2. `peek blk.19.attn_output.weight top=3`: reporta área dominante (`math_logic`, score `+0.0275`), el top 3 más importante (`math_logic`, `time_sequence`, `social_power`), y las 10 áreas ordenadas con sus semillas afines.
3. `peek blk.19.ffn_down.weight top=3`: reporta área dominante (`physical_world`, score `+0.0211`), top 3 (`physical_world`, `emotion_pos`, `code_software`), y desglose completo de 10 áreas.
4. `peek blk.0.ssm_out.weight top=3`: reporta área dominante (`emotion_neg`, score `+0.0190`), top 3 (`emotion_neg`, `emotion_pos`, `math_logic`), y desglose completo de 10 áreas.
5. Manifiesto estructurado generado en `retos/wsplang/inspeccion_areas_semanticas.manifest.json`.

**Estado** — `published`

### P6 — Infografía visual de arquitectura y publicación en X (Twitter) sobre WSP-Lang

**QUÉ** — Se generó el material gráfico de difusión técnica y los textos de publicación para X (Twitter) en inglés explicando el mecanismo y los resultados de WSP-Lang en `MiMo-V2.6-Distill-Qwen-9B`:
- **Infografía de Alta Resolución (`docs/assets/wsplang_semantic_areas.png`)**: gráfico 16:9 (2400x1350 px, dark theme) que integra el código declarativo de WSP-Lang, el pipeline matemático de centroides diferenciales que soluciona el colapso del cono isotrópico de los embeddings, las mediciones empíricas de proyección en atención (L19), FFN (L19) y SSM (L0), y la taxonomía de las 10 áreas semánticas.
- **Script generador (`scripts/generate_infographic.py`)**: script modular basado en Matplotlib y PIL para reproducir y actualizar el gráfico.
- **Documento de publicación (`docs/post_x_semantic_areas.md`)**: post extenso (para formato Long-form de X) y un hilo de 5 tweets estructurado con ganchos técnicos, formulación matemática, resultados medidos, código WSP-Lang y enlace al repositorio de GitHub.

**PARA QUÉ** — Comunicar a la comunidad de investigación en IA e interpretabilidad mecanicista cómo deconstruir pesos individuales de un LLM de 9B en áreas semánticas sin pasadas hacia adelante ni sobrecarga de GPU.

**QUÉ SE OBTIENE** — 
- Imagen generada y validada en `docs/assets/wsplang_semantic_areas.png` (2400x1350 px, RGBA).
- Copia de previsualización en el directorio de artefactos de la sesión.
- Guía completa de publicación en `docs/post_x_semantic_areas.md`.

**Estado** — `published`

### P7 — Reestructuración integral de Onboarding (`README.md` + `docs/getting_started.md`)

**QUÉ** — Rediseño completo de la experiencia de bienvenida y documentación de entrada del repositorio:
- **`README.md` reescrito**: inclusión de badges de arquitectura, infografía insignia de áreas semánticas, sección **Quick Start en 5 minutos** (instalación mínima sin PyTorch/GPU, deconstrucción en 60s con `wsp.py peek`, y ejecución de programas declarativos con `engine/wsplang.py --run`), desglose visual de componentes, y principios de rigor científico (placebos, holdouts sellados, descartes honestos).
- **`docs/getting_started.md`**: guía paso a paso completa con configuración de entorno virtual, uso de modelos GGUF personalizados, comandos de inspección anatómica de tensores, sintaxis declarativa de WSP-Lang, integración de FastMCP para agentes de IA (Claude Desktop, Cursor), y formulación matemática de los centroides diferenciales.

**PARA QUÉ** — Responder a la auditoría del repositorio elevando la claridad y onboarding de 5.5 a nivel óptimo, asegurando que cualquier investigador o desarrollador comprenda el propósito de WSP y pueda ejecutar un ejemplo funcional en menos de 5 minutos.

**QUÉ SE OBTIENE** — 
- Documento `README.md` con claridad divulgativa y rigor técnico.
- Guía `docs/getting_started.md` autocontenida y verificada.
- Eliminación del malentendido de que WSP-Lang era solo una especificación: demostración visible de que su compilador y ejecutor interactivo están 100% operativos.

**Estado** — `published`

### P8 — Replicación y verificación de los experimentos canónicos del blog de MIT con WSP-Lang

**QUÉ** — Se programaron y verificaron formalmente en WSP-Lang los experimentos de lectura y escritura de pesos del blog *Sparks of Weight-Space Programming* (MIT CSAIL):
- **Experimento 1 (Lectura e inferencia funcional sin forward passes)**: implementado en programas/blog_exp1_reading_weights.wspl. Utiliza step semantic_map y step peek sobre las capas de atención y FFN de MiMo 2.6 para identificar qué calculan (especialización en math_logic en atención L19, memoria factual en FFN L19).
- **Experimento 3 (Identificación de idioma y especialización de dominio)**: implementado en programas/blog_exp3_language_and_domains.wspl. Descompila la matriz de vocabulario (output.weight) identificando afinidad por código y acciones de terminal (gent_action score +0.0276).
- **Experimento 5 (Escritura de pesos desde cero sin gradientes)**: implementado en programas/blog_exp5_write_mlp.wspl. Sintetiza los pesos de una MLP ReLU 2x2 para calcular exactamente (x) = 1.5 x_0 - 2.5 x_1 + 0.7$ mediante la identidad $	ext{ReLU}(u) - 	ext{ReLU}(-u) = u$.
- **Harness de verificación mecánica (scripts/verify_blog_exp5.py)**: evalúa la red sintetizada contra 100 vectores de prueba en $[-10, +10]^2$, verificando error numérico exacto de .19 	imes 10^{-8}$.

**PARA QUÉ** — Demostrar la expresividad universal de WSP-Lang: unificar en un único lenguaje declarativo tanto la decompilación de modelos gigantes de 9B como la síntesis exacta de redes desde cero.

**QUÉ SE OBTIENE** — 
- Verificación limpia de los 3 programas .wspl con manifiestos generados en 
etos/wsplang/.
- Verificación mecánica del Exp 5 con veredicto PASS y error absoluto máximo de .19 	imes 10^{-8}$.

**Estado** — published

### P9 — Internacionalización integral del repositorio (nomenclatura estándar en inglés)

**QUÉ** — Refactorización exhaustiva de carpetas, código, herramientas y programas al inglés para alineación internacional:
- **Carpetas migradas**: programas/ -> programs/, 
etos/ -> challenges/, 
etos/expedientes/ -> challenges/records/, 
etos/sellados/ -> challenges/sealed/, ediciones/ -> edits/, servidos/ -> served/.
- **Nomenclatura semántica en wsp.py**: etiquetas oficiales actualizadas a inglés (Math & Logic, Code & Software, Agent & Actions, Physical World, Time & Sequence, Abstract Ideas, Mind & Cognition, Social & Power, Positive Emotion, Negative Emotion). Salidas de terminal internacionalizadas (DOMINANT SEMANTIC AREA, TOP SEMANTIC AREAS, ALL SEMANTIC AREAS, Affine seeds).
- **WSP-Lang (engine/wsplang.py)**: rutas por defecto actualizadas a challenges/wsplang/, mensajes de ejecución y claves de manifiesto (steps_count, alidated, errors) con retrocompatibilidad.
- **Servidor MCP y Challenge (engine/challenge.py, wsp_mcp_server.py)**: resolución adaptativa a las nuevas rutas en inglés.
- **Documentación e infografía**: regeneración de docs/assets/wsplang_semantic_areas.png y actualización de README.md, docs/getting_started.md y docs/post_x_semantic_areas.md.

**PARA QUÉ** — Cumplir la instrucción del usuario de hacer el repositorio visualmente internacional y accesible para la comunidad global de investigación en IA.

**QUÉ SE OBTIENE** — 
- Estructura limpia y homogénea en inglés reconocida globalmente.
- Ejecución impecable de WSP-Lang contra programs/example_semantic_areas.wspl generando manifiestos en challenges/wsplang/.
- Infografía de alta resolución actualizada con las rutas y nomenclatura internacional.

**Estado** — published

### P10 — Integración de técnicas de cambio de comportamiento de Dreaming en WSP-Lang

**QUÉ** — Se formalizó la integración de las técnicas de modificación de comportamiento de FiveTechSoft/dreaming (técnica 16 de Covariance-Aligned Steering y los 5 modos analítico/creativo/poético/código/residual) en programas declarativos de WSP-Lang:
- **Descubrimiento de la lección de Dreaming**: el intento inicial de Dreaming en AGGRESSION_DIRECTION_SUMMARY.md de intervenir solo 	oken_embd.weight fracasó porque las 200 capas internas de atención y FFN diluyen la señal. Para modificar el comportamiento es imprescindible intervenir los tensores de proyección interna (FFN down y atención).
- **Programa WSP-Lang de Covariance Steering**: creado programs/dreaming_covariance_steering.wspl, que ejecuta el mapeo semántico de centroides diferenciales y la introspección anatómica de la neurona de hostilidad descubierta (capa 14, neurona 4258, afinidad con nger de +0.045).
- **Validación y Manifiesto**: ejecutado limpiamente con engine/wsplang.py --run, generando challenges/wsplang/dreaming_covariance_steering.manifest.json.

**PARA QUÉ** — Resolver con el instrumental quirúrgico de WSP-Lang el cuello de botella identificado en Dreaming, permitiendo inducir cambios de comportamiento (perspectiva estoica, analítica o villana) fijados directamente en los pesos de los bloques FFN y atención en cuantización Q6_K.

**QUÉ SE OBTIENE** — 
- Confirmación experimental de que la neurona 4258 de la capa 14 en MiMo-2.6-9B proyecta con score +0.0624 sobre Negative Emotion (semilla dominante: nger).
- Demostración de que las 10 técnicas DMT y los 5 modos de Dreaming pueden programarse de forma estandarizada y reproducible en WSP-Lang.

**Estado** — published

### P11 — Modelo de personalidad villana (mimo-evil.gguf), portal web y GitHub Pages

**QUÉ** — Ejecución de la edición quirúrgica de comportamiento en MiMo-2.6-9B, publicación de documentación y despliegue del portal web para GitHub Pages:
- **Edición quirúrgica (edits/evil_mimo.json)**: scaling de columnas en lk.14.ffn_down.weight para amplificar las neuronas de hostilidad (#4258 a 2.5x, #7714 a 2.0x) y atenuar la neurona de empatía (#10739 a 0.25x).
- **Modelo generado (served/mimo-evil.gguf)**: archivo Q6_K de 7.79 GB generado en disco local, modificando solo 16,384 pesos de 9 mil millones (0.00018%), con requantización canónica Q6_K libre de ruido colateral.
- **Documento técnico (docs/behavioral_steering_and_dreaming.md)**: análisis completo conectando los posts virales de X (Lyra, ChiefofAutism, Maggie), el descubrimiento de Dreaming sobre por qué los embeddings fallan y los FFN mandan, la derivación matemática y la localización automática de neuronas.
- **Portal Web y GitHub Pages (docs/index.html, index.html, .github/workflows/pages.yml)**: landing page responsive en modo oscuro con gráficos incrustados, tablas interactivas, fórmulas y despliegue automático mediante GitHub Actions en https://fivetechsoft.github.io/weights/.

**PARA QUÉ** — Cumplir el encargo del usuario de ejecutar la edición villana, documentar toda la teoría y activar el sitio web en GitHub Pages con gráficos y explicaciones exhaustivas.

**QUÉ SE OBTIENE** — 
- served/mimo-evil.gguf creado y validado en disco.
- Workflow .github/workflows/pages.yml listo para desplegar en GitHub.
- Documentación y portal web 100% operativos.

**Estado** — published

### P12 — Correccion de Ranking Semantico, Validacion Estricta MCP y Barreras de Seguridad WSP-Lang

**QUE** — Correccion de los dos fallos de runtime senalados en la auditoria estatica, endurecimiento de fronteras de seguridad y verificacion de probes:
- **Correccion del Ranking en semantic_map (engine/wsplang.py)**: se elimino el truncamiento arbitrario de claves de diccionario [:top_k]. Ahora, si se especifica un tensor diana (tensor=...), se calcula la proyeccion y similitud coseno real (ranking_basis: tensor_projection); si se consulta el catalogo global sin tensor, se reporta el catalogo completo y se ordena transparentemente por densidad de semillas (ranking_basis: seed_density), explicitando que el ranking funcional requiere un vector de destino.
- **Strict Validation Gate (engine/wsplang.py y engine/wsp_mcp_server.py)**: la ejecucion ya no prosigue si validate() detecta errores sintacticos o semanticos. Se aborta de inmediato con estado aborted y lista detallada de errores.
- **Proteccion de Tensores Criticos (FORBIDDEN_TENSORS)**: execute_plan() intercepta cualquier paso poke o edit sobre capas protegidas (token_embd.weight, output.weight, output_norm.weight, *.norm) y rechaza la ejecucion con security_rejection.
- **Nueva herramienta MCP execute_wsplang_code**: permite a agentes ejecutar codigo WSP-Lang en memoria (inline) con validacion y sandbox integrados sin escribir en disco.
- **Verificacion de probe determinista en vivo**: validacion de rig/logic_probe.py contra MiMo-2.6-9B (puerto 8081) con 5/5 aciertos (100%% exactitud, 10.9s en rig_runs/logic-mimo-orig.json).

**PARA QUE** — Subsanar los riesgos de seguridad detectados, evitar rankings semanticos no fundamentados causalmente y dotar al servidor MCP de ejecucion segura inline antes de autorizar ediciones autonomas por agentes.

**QUE SE OBTIENE** — 
- Test unitario tests/test_wsplang_security.py superado al 100%%.
- Servidor FastMCP blindado con gate de validacion estricto.
- Separacion rigurosa entre instrumentacion exploratoria y validacion funcional.

**Estado** — published

### P13 — WSP-Lang 0.8.x: ediciones estructurales, benchmarks, ternario, model_report y quantize

**QUÉ** — Se añadió progresivamente al runtime (`engine/wsplang.py`): (0.8) `edit_column`/`edit_neurons` (una matriz, una o pocas columnas, placebo estructural de misma norma obligatorio, `budget_params` que aborta antes de escribir, informe, manifiesto y programa GGUF), patches `.weightpatch.json` con `apply_patch` / `rollback_last` / `list_patches` / `commit_manifest`, y `ternary_survival`; (0.8.1) benchmarks como sección del lenguaje (suites `dev-2048` / `dev-8192` / `sealed-N` / `nanowsp-wspx` en `engine/bench_suites/`, `bench_run` / `bench_compare` / `bench_table`, `evaluate_benchmark` por la misma ruta) y escritura ternaria (`ternarize`, `imprint_ternary`); (0.8.2) `model_report` lee GGUF directamente (`engine/gguf_reader.py`) y `adapter_report` (PEFT LoRA leído solo por sus factores, bloques de fila por HTTP range); (0.8.3) op `quantize` — cuantización extrema vía `llama-quantize` + `llama-imatrix` (calibración WikiText-2 train), manifiesto de procedencia (sha in/out, bits/weight, caveats de requant desde Q6_K) y `bench_run provenance=` que enlaza el modelo cuantizado a su base.

**PARA QUÉ** — La edición estructural replica el Edit Exp 8 de MIT byte a byte; los benches permiten veredictos pareados comparables entre suites; la lectura de GGUF y LoRA sin base habilita informes sin cargar el modelo; la cuantización extrema mide qué pasa a 2 bits con una edición (row 53, en ejecución).

**QUÉ SE OBTIENE** — Spec canónica `docs/wsplang_specification.md` en versión 0.8.3 con test comparativo (`tests/test_wsplang_spec.py`); suite de tests del runtime: 157 en verde (1 skip); smoke real de `quantize` sobre el 0.8B (Q6_K→Q2_K, manifest escrito); SenseNova-Loop-9B reportado vía GGUF (cos 0.95-0.99, 14-32% de cambio relativo por matriz; results §45.33); trabajo en ejecución: cadena de cuantización del 9B (lab/runs/quant/chain.sh; fila 53).

**Estado** — published

### P14 — WSP-Lang 0.9 preserving alpha: native linking verificado y replay exacto

**QUÉ** — Se añadió el linker nativo (`engine/native_linker.py`, `engine/native_link_replay.py`, `engine/preserving.py`, `engine/response_probe.py`): compilación de unidades algorítmicas disjuntas en un decoder pineado (max 1 unidad por par discovery/acceptance por capa), stage-by-stage patchs, checks de fingerprint por etapa y final, y replay byte-exact de las patches aceptadas desde el artefacto de CI pineado y el checkpoint original. CI: `.github/workflows/wsplang-native-linker.yml` (linkear + acceptance) y `.github/workflows/wsplang-native-link-replay.yml` (replay exacto).

**PARA QUÉ** — Transferir capacidades adaptadas preservando preservación exacta (scope declarado) con un pipeline reproducible, sin backprop de LLM ni coprocesador de inferencia.

**QUÉ SE OBTIENE** — Primera aceptación conjunta: tres skills (Repair A, Repair B, NERAL) sobre Qwen2.5-0.5B, modelo pineado en sha256 9f44dc…; tarea fresca 214/214 en candidato vs 0/214 base y 0/214 placebo; retención ≤2pp (0.39pp en 512 ventanas de prosa); 27 unidades disjuntas / 72,553 coordenadas (budget 100,000); el job runtime separado pasó 1017 tests (28 skip, 214 subtests, 79.89 % cobertura). Registrado en `lab/probes/pretrained_edits/LINK_RESULTS.md`. Es un resultado de tres skills, no una afirmación general de preservación; multi-skill y preservación más amplia siguen como puertas separadas (PRs #15-#18, pendientes/draft).

**Estado** — published

### P15 — Referencias externas (WSP) y nota comparativa WSP vs layer-looping

**QUÉ** — Se añadió `docs/wsp_vs_layer_looping.md`: contrasta dos referencias externas (hilos de X, dic-2026) con el toolkit. (1) El tripwire quirúrgico de 120 neuronas sobre Qwen3.8-27B (Deepak Singh / Braden Hancock) frente a la palanca `edit_neurons` / `edit_column` del repo. (2) El layer-looping "Looped Qwen4-35B-A3B" (0xBakeer, *bridges* de 34.8 MB sobre capas bucleadas) frente a WSP. Incluye el contraste de la afirmación externa *"LoRA daña la lógica (−22.5 %)"* con los resultados ya medidos de `delta_to_lora` + placebo (`results.md` §43.4–43.8). Sin cambios de código ni de pesos.

**PARA QUÉ** — Dejar por escrito la validación externa del enfoque y la comparación técnica, con el límite honesto explícito: no se reproduce el experimento externo (falta `llama-server` y los donantes en el entorno); los números citados son mediciones previas del repo, no benchmarks nuevos.

**QUÉ SE OBTIENE** — Nota en `docs/wsp_vs_layer_looping.md`. Verificación de maquinaria: tests `delta_to_lora`/placebo en verde (10 passed) y `ruff` limpio. Conclusión registrada: el repo no afirma que LoRA nunca dañe, sino que *mide* si lo hace (`energy.json` como gate predictivo + placebo de misma norma + `bench_compare` sellado) y no publica el adaptador si daña. Ningún resultado de benchmark nuevo.

**Estado** — published

### P16 — Referencia externa: inserción de conocimiento (NGram-Memory-512) y frontera de generalización

**QUÉ** — Se añadió `docs/wsp_knowledge_insertion.md`: registra la referencia externa (@QwenAIFans, dic-2026, `MubitLabs/Mubit-Qwen4-35B-A3B-NGram-Memory-512`: 512 hechos en un parche de 9.74 MB, recall 100 % original / 90.5 % reformulado, borrado en 0.25 ms) mapeada a los ops del repo (`memit_imprint` / `cov_imprint` / `imprint_batch` / `imprint_corpus` / `imprint_association`, preservación `vicreg_preserve` / `assert_behavioral_drift`, patches `apply_patch` / `rollback_last`). Documenta el contraste honesto: el MEMIT closed-form del repo (serie M-2) es memorístico y rinde al azar con claves no vistas, mientras la referencia afirma recall a paráfrasis. Sin cambios de código ni de pesos.

**PARA QUÉ** — Dejar por escrito una validación externa de la tesis central (inserción quirúrgica + preservación + borrado instantáneo) y delimitar el frente abierto: cerrar la frontera de generalización (paráfrasis) sin perder exactitud ni reversibilidad. Límite explícito: no se reproduce la referencia externa (falta Qwen4-35B + H200); los números del repo son mediciones previas.

**QUÉ SE OBTIENE** — Nota en `docs/wsp_knowledge_insertion.md` con hipótesis de seguimiento (H1: inserción regularizada en el espacio de representaciones para recall a paráfrasis; H2: merging vs closed-form+preservación sobre capacidades previas). Ningún resultado de benchmark nuevo; `ruff` limpio.

**Estado** — published

### P17 — TinyLlama-WSP-Mimo mejorado (sweep MEMIT) + doc de efectividad consolidado

**QUÉ** — (1) Nuevo harness `rig/sweep_tinyllama_memit.py`: barre (push_scale, lambda_reg) de la migración MEMIT MiMo→TinyLlama cargando el modelo una vez y restaurando `down_proj` de capas 9/10/11 entre variantes. (2) `rig/migrate_mimo_to_tinyllama.py` parametrizado (`MEMIT_SCALE` / `MEMIT_LAMBDA` / ruta del modelo por argv-env) y con bug corregido: el campo `holdout_results.post_migration` duplicaba los resultados del target en vez del holdout; ahora registra `memit_push_scale` / `memit_lambda` (procedencia). (3) Checkpoint mejorado `models/tinyllama-wsp-mimo` regenerado con `MEMIT_SCALE=1.0`. (4) Nueva `docs/wsplang_effectiveness.md`: estado de verificación por op (SUPPORTED / REJECTED / NO PROMOCIONADO / STUB) + receta para verificar un op nuevo.

**PARA QUÉ** — La config original (scale 3.0) perturbaba ~7 %/capa —violando el presupuesto declarado "<5 %/capa"— y causaba 3 regresiones de holdout (Burkina Faso, Francia, y "water = hydrogen and helium"). Objetivo: conservar el +25 % de conocimiento objetivo sin daño colateral.

**QUÉ SE OBTIENE** — Sweep (7 variantes, `rig_runs/tinyllama_memit_sweep.json`): la escala domina el trade-off (λ apenas mueve); scale 1.0–1.5 da objetivo 7/8 **y holdout 8/8**. Migración final scale=1.0: objetivo **5/8→7/8 (+25 %)**, holdout **8/8 (100 %)**, perturbación 2.1–2.5 %/capa, integridad numérica PASS (0 NaN/Inf, 201 tensors), exactamente 3 tensores cambiados (‖Δ‖_F ≈ 1.2–1.4). Limitación restante honesta: el hecho Z=47 (plata) sigue fallando por cross-talk con Z=79 (oro) en capas distintas (hipotesis: mismo capa para prompts casi idénticos). `ruff` limpio; reportes originales respaldados como `*_2026-11-04_windows.*` y `*_scale3.0_2026-12-06.json`.

**Estado** — published

### P18 — TinyLlama: cross-talk REFUTADO, vector de bucle aplicado y cadena GGUF verificada

**QUÉ** — (1) `rig/test_chem_same_layer.py`: prueba de la hipótesis "imprintar Z=79 y Z=47 en la MISMA capa arregla el cross-talk". (2) `rig/apply_loopvec_tinyllama.py`: erasure LEACE del vector de bucle traducido (u_loop_tinyllama_L10) sobre `models/tinyllama-wsp-mimo` → artefacto NUEVO `models/tinyllama-wsp-mimo-loopvec/` con manifest (sha entrada/vector, procedencia Rosetta, `behaviour_claim: none` para la supresión de bucles). (3) Cadena GGUF con llama.cpp construido en este equipo (aarch64, CPU): f16 + Q8_0 + Q4_K_M para ambos artefactos, procedencia en `rig_runs/tinyllama_gguf_provenance.json`.

**PARA QUÉ** — Cerrar los dos frentes abiertos de P17: el cross-talk de los hechos químicos y la servibilidad (GGUF) del checkpoint mejorado.

**QUÉ SE OBTIENE** — (1) Hipótesis **REFUTADA** (`rig_runs/tinyllama_chem_same_layer.json`): ambas colocaciones mismas-capa dan 6/8 — la resolución conjunta no separa claves casi idénticas y oro revierte a la alucinación "lead"; la dispuesta original (7/8 + 8/8) sigue siendo la mejor. (2) Loopvec: erasure 99.9999 %, exactamente 1 tensor diferente del input, integridad PASS. (3) Cadena verificada con llama-server `/completion` crudo (greedy, 8+8 prompts): fp32 7/8+8/8 → f16 y Q8_0 **7/8+7/8** (Burkina es caso límite: el redondeo fp16 vuelca un empate cercano) → Q4_K_M **6/8+6/8** (daño de cuantización: Astana→Almaty, water→helium); loopvec Q4_K_M = knowledge Q4_K_M (LEACE no añade daño). Caveat de serving: la plantilla de chat oficial de TinyLlama (`<|user|>`) no cuadra con el condicionamiento efectivo (modo chat degrada los hechos imprintados); verificación válida vía completion crudo. Recomendación: servir Q8_0 (1.1 GB) o f16, evitar Q4_K_M. `ruff` limpio.

**Estado** — published

### P19 — Endurecimiento de los harnesses `rig/`: matemática pura testeable, reportes auto-validantes y write guards

**QUÉ** — (1) `rig/migrate_mimo_to_tinyllama.py`: funciones puras `sha256_file`, `ensure_fresh_dir` (write guard: nunca sobrescribe checkpoints), `check_budget` (presupuesto duro ≤5 %/capa) y `validate_report` (esquema + consistencia agregado↔filas por ítem); cableadas en `run_migration()` — presupuesto tras MEMIT, guard antes del export, bloque `provenance` (sha256 del modelo fuente, scale, λ, %/capa aplicado) y validación que hace `raise` antes de escribir el reporte. (2) `rig/apply_loopvec_tinyllama.py`: extraída `leace_erasure(W, u, reg_lambda)` (erasure rank-1 de dirección u) y `check_erasure_budget`. (3) `rig/cross_model_transfer.py`: extraída `orthogonal_procrustes(E_source_c, E_target_c)` (T semiotogonal vía SVD fina). (4) Nuevo `tests/test_rig_harnesses.py` (11 tests). (5) Resolución de rutas portable (`argv[1]` > `$TINYLLAMA_MODEL_DIR` > `hf_cache` local > caché Windows del autor) en `migrate_mimo_to_tinyllama.py`, `cross_model_transfer.py` y `exp_cross_model_loop_transfer_v1.py` (referenciado por el servidor MCP), eliminando las rutas Windows hardcodeadas como único fallback.

**PARA QUÉ** — El bug de la migración del 2026-12-06 (`holdout_results.post_migration` duplicaba el target: reporte limpio pero agregado 5/8) demostró que los harnesses sin tests producen reportes que "parecen bien" pero están mal. Objetivo: matemática testeable sin cargar modelos, reportes que se auto-validan, y prohibir intervenciones sobre-presupuestarias o sobrescritura de checkpoints.

**QUÉ SE OBTIENE** — 11 tests verdes: la erasure LEACE es exacta en su propia dirección (u·W_rep≈0) y respeta presupuesto; Procrustes T semiotogonal (‖TTᵀ−I‖<1e-5); `validate_report` acepta reportes bien formados, rechaza la clase de bug histórica y las inconsistencias agregado↔filas, **marca el respaldo real `*_2026-11-04_windows.json`** y pasa los reportes corregidos; `check_budget`/`ensure_fresh_dir` rechazan sobre-presupuesto y directorios existentes. Con la resolución portable, los tres scripts resuelven a `hf_cache/TinyLlama-1.1B-Chat-v1.0` (existente) sin argv/env — verificado — en vez de la ruta Windows inexistente, así corren out-of-the-box en Linux. `ruff` limpio en todo el repo; subconjunto wsplang 173 passed / 1 skipped (sin regresiones); colección completa 1062 tests sin errores. La matemática pura de los harnesses queda unit-testeable sin cargar modelos.

**Estado** — published

### P20 — Cross-talk químico Z=79/Z=47: el frente "capas posteriores" también REFUTADO; el diagnóstico converge en la similitud de claves

**QUÉ** — Nuevo rig `rig/test_chem_later_layer.py`: prueba la otra mitad del frente abierto documentado de la migración MEMIT TinyLlama ("claves más distintas o capas posteriores"). Amplía el conjunto de capas operativas a (9, 10, 11, 12, 13) y mueve el par químico (Z=79 oro, Z=47 plata) a capas más profundas. Tres variantes en el ganador del sweep (scale 1.0, λ=1e-3), restaurando pesos entre ellas: `baseline_L10_L11`, `chem_both_L12` (conjunto profundo) y `chem_split_L12_13` (secuencial profundo). Reporte `rig_runs/tinyllama_chem_later_layer.json`; validación estructural del reporte en `tests/test_rig_harnesses.py`.

**PARA QUÉ** — P18 REFUTÓ "imprintar ambos en la MISMA capa" (6/8 en ambas: la resolución conjunta es ill-conditioned para claves casi idénticas). Pregunta restante: ¿capas más profundas separan las claves casi idénticas ("The chemical element with atomic number X is", que solo difieren en el token numérico)? Hipótesis: las capas profundas tienen representaciones más especializadas (menos compartidas).

**QUÉ SE OBTIENE** — **REFUTADO**. Las tres colocaciones dan objetivo 7/8 + holdout 8/8 y falla exactamente un hecho químico en cada una: baseline y `chem_split_L12_13` → plata responde "gold"; `chem_both_L12` → **oro responde "lead"** (la resolución conjunta profunda corrompe oro). En toda disposición de capas falla exactamente una de las dos claves: el cross-talk lo provoca la **similitud de las claves**, no la capa. Único lever restante: **claves más distintas** (desacoplar la clave de imprint de la consulta de evaluación; requiere apply MEMIT multi-clave, aún no implementado). Fila actualizada en `docs/wsplang_effectiveness.md`. `ruff` limpio; 11 tests de harnesses rig en verde.

**Estado** — published

### P21 — Compatibilidad del engine con Qwen3.5-0.8B (híbrido Mamba/atención): ops quirúrgicas verificadas en la ruta anidada `language_model`

**QUÉ** — Nuevo rig `rig/probe_qwen35_compat.py`: sonda de solo-lectura de si el engine de cirugía de pesos WSP-Lang puede cargar y operar sobre Qwen3.5-0.8B, la primera familia híbrida de atención lineal/Mamba presente localmente (ruta de texto anidada `model.language_model.layers.N.*`, 18 capas `linear_attn` + 6 `self_attn`, torre visual + cabecera MTP, 488 tensores). Carga `down_proj` representativo (una capa lineal-attn y una full-attn) vía `engine.wsplang.load_safetensors_tensor` y ejecuta la erasure rank-1 certificada (`engine.wsp_leace.erase_direction`) con dirección sintética + covarianza identidad. Reporte `rig_runs/qwen35_compat.json`; validación estructural en `tests/test_rig_harnesses.py`. Mapea las 9 ops agnósticas al nombre del tensor (cargan vía `load_safetensors_tensor`) frente a las ops ligadas al runtime NanoWSP.

**PARA QUÉ** — El engine se desarrolló y verificó en transformers densos (TinyLlama, MiMo). Qwen3.5 añade un eje de arquitectura nuevo: atención híbrida SSM/atención y ruta de texto anidada. Pregunta: ¿alcanzan las ops quirúrgicas la ruta anidada sin cambios de engine? Las ops agnósticas al tensor nombran su tensor explícitamente y lo cargan vía `load_safetensors_tensor`, así que deberían.

**QUÉ SE OBTIENE** — **COMPATIBLE** a nivel mecánico (`behaviour_claim: none`). Ambos `down_proj` [1024, 3584] probeados cargan desde la ruta anidada y borran con certificado (leak ~0.5 → ~1.2e-8). Las 9 ops agnósticas al tensor (leace_erase, decoupled_delta, spectral_decay, spectral_audit, assert_weyl, assert_davis_kahan, jepa_steer, permute_align, vicreg_preserve) no requieren cambios de engine; las ops de imprint (cov_imprint/memit_imprint/...) están ligadas al runtime NanoWSP y no aplican a checkpoints externos. Límites: dirección/covarianza sintéticas (mecánica, no erasure de concepto); el modelo multimodal no se carga vía transformers (ops de forward-pass / evidencia conductual pendientes); MoE `experts.*` sigue sin cubrir. `ruff` limpio; 11 tests de harnesses rig en verde.

**Estado** — published

### P22 — Qwen3.5-0.8B runtime completo: el modelo multimodal carga + genera vía transformers (híbrido Mamba/atención sobre kernels de referencia)

**QUÉ** — Extensión de `rig/probe_qwen35_compat.py` con una comprobación de runtime de solo-lectura: carga Qwen3.5-0.8B vía `AutoModelForImageTextToText` (transformers 5.24.1) + generación greedy corta. Campo `runtime` añadido al reporte `rig_runs/qwen35_compat.json`; validación de schema en `tests/test_rig_harnesses.py`.

**PARA QUÉ** — P21 verificó la mecánica de cirugía de pesos (las ops alcanzan la ruta anidada), pero quedaba abierto si el modelo híbrido multimodal corre de verdad bajo transformers. Si corre, la familia queda utilizable para trabajo de forward-pass (erasure de concepto con dirección real, multilingüe).

**QUÉ SE OBTIENE** — **CORRE**. `Qwen3_5ForConditionalGeneration` carga (1.1 s) y genera ("The chemical element with atomic number 79 is known as… A. Gold…", 3.2 s). La atención híbrida lineal/Mamba corre sobre kernels de referencia PyTorch (`causal_conv1d` / `flash-linear-attention` no instalados): correcto pero lento. Límites: `behaviour_claim: none` (aún no hay erasure de concepto); la velocidad depende de instalar kernels optimizados. Desbloquea el frente conductual/multilingüe en la primera familia híbrida. `ruff` limpio; 11 tests de harnesses rig en verde.

**Estado** — published

### P23 — Erasure de concepto conductual en Qwen3.5-0.8B: resultado negativo honesto (dirección contrastiva no separable + generación múltiple-choice)

**QUÉ** — Nuevo rig `rig/erasure_concept_qwen35.py`: estudio de factibilidad conductual de la erasure de concepto LEACE sobre Qwen3.5-0.8B. Deriva una dirección de concepto ("número atómico 79 → Gold") vía difference-of-means contrastiva de hidden states del último token (PRESENT Z=79 vs ABSENT Z=78/80/77), elige la transformer layer con mayor separación contrastiva (validada con nulo de permutación), aplica la erasure rank-1 certificada (`engine.wsp_leace.erase_direction`, covarianza identidad) al `mlp.down_proj` de esa capa y re-genera antes/después. Reporte `rig_runs/qwen35_concept_erasure.json`; validación de schema en `tests/test_rig_harnesses.py`.

**PARA QUÉ** — P22 desbloqueó el runtime (el modelo híbrido carga + genera). Pregunta del frente conductual: ¿`leace_erase` puede suprimir conductualmente un concepto fáctico en la primera familia híbrida local?

**QUÉ SE OBTIENE** — **Resultado negativo honesto** (`behaviour_claim: none`). (1) La dirección contrastiva NO es separable: `separation_ratio` < 1 en las 24 capas (máx 0.65 en la capa 23), p≈0.9 — los prompts Z=79 y Z=78/80 tienen hidden states del último token MÁS parecidos que particiones al azar. (2) El modelo genera en formato múltiple-choice ("…79 is known as A. Gold / B. Platinum / C. Silver…"), así que "Gold" viene embebido como opción A de una lista, no como token limpio. (3) La mecánica de borrado sí es correcta (leak 0.6265 → 1.3e-8, `rank_one_linear_erasure`) pero la conducta no cambió (3/6 → 3/6 "Gold"). Conclusión: la erasure de concepto vía dirección contrastiva simple NO funciona en Qwen3.5; una erasure real exigiría captura de activaciones mid-generation o un concepto más linealmente separable. Se documenta igual (regla del repo: los cambios rechazados también se registran). `ruff` limpio; 11 tests de harnesses rig en verde.

**Estado** — published

### P24 — Erasure de concepto en Qwen3.5-0.8B con captura mid-generation: dirección MÁS separable en el punto de decisión pero conducta sin cambio (negativo parcial)

**QUÉ** — Nuevo rig `rig/midgen_erasure_qwen35.py`: estudio de factibilidad de erasure de concepto con **captura en el punto de decisión**. Decodificación greedy manual por prompt; en el paso cuyo argmax emite el PRIMER nombre de elemento se capturan los hidden states del último token (todas las capas); dirección contrastiva difference-of-means (PRESENT Z=79 vs ABSENT Z=78/80/77) validada con nulo de permutación; erasure rank-1 certificada (`engine.wsp_leace.erase_direction`, covarianza identidad) al `mlp.down_proj` de la mejor transformer layer; re-decodificación antes/después comparando el primer elemento emitido. Reporte `rig_runs/qwen35_midgen_erasure.json`; validación de schema en `tests/test_rig_harnesses.py`.

**PARA QUÉ** — P23 dio resultado negativo con captura del último token del prompt (dirección no separable, p≈0.9). Hipótesis: el estado decisivo para emitir un nombre de elemento NO es el último token del prompt sino el estado del decodificador justo antes de muestrear el token del elemento.

**QUÉ SE OBTIENE** — **Negativo parcial, apoyo parcial de la hipótesis a nivel de representación** (`behaviour_claim: none`). (1) La dirección del punto de decisión SÍ es más separable que la del último token: capa 18 separation 1.35×, p=0.07 (P23: capa 23, 0.65×, p≈0.9); las capas 15-23 todas >1 — la hipótesis mid-generation gana en separabilidad. (2) Pero la conducta NO cambia: "Gold" 3/6 → 3/6 y los primeros elementos idénticos; el único efecto observable es que la opción distractora C pasó de "Silver" a "Mercury" en 2 prompts — la erasure llega al cómputo pero no basta para remover el concepto. (3) Hallazgo secundario honesto: 3 de 6 prompts por grupo no emiten ningún nombre de elemento en 24 pasos greedy (confabulan "Greek god of the sea", degeneran en repetición), así que el contraste quedó 3 vs 3 y el nulo de permutación es grueso (20 particiones distintas). (4) Mecánica correcta: leak 0.5842 → 1.37e-8 (`rank_one_linear_erasure`). Conclusión: el conocimiento "Z=79 → oro" es redundante/distribuido; una erasure rank-1 de una dirección contrastiva no lo remueve ni en el punto de decisión. `ruff` limpio; tests de harnesses rig en verde.

**Estado** — published

### P25 — Sonda multilingüe de conocimiento fáctico en Qwen3.5-0.8B: línea base EN 3/8 > ES 2/8 > FR 1/8 = DE 1/8 > ZH 0/8 (7/40)

**QUÉ** — Nuevo rig `rig/multiling_probe_qwen35.py`: sonda de línea base del conocimiento fáctico propio del modelo (número atómico → elemento) en 5 idiomas (EN/ES/FR/DE/ZH), 8 hechos por idioma (Z=79/78/80/26/29/47/82/77, los que el modelo ya demuestra en EN). Decodificación greedy; la respuesta se extrae como el PRIMER nombre de elemento o símbolo químico emitido (substring para nombres chinos, regex con límites de palabra para el resto; los símbolos químicos se aceptan como respuesta válida porque el modelo responde "A. Au" en vez de "or"). Métricas: `ok` (primera respuesta coincide con el nombre/símbolo esperado del idioma) y `mentioned` (alguna respuesta aceptable aparece en la generación). Sin edición aplicada: medición de línea base. Reporte `rig_runs/qwen35_multiling_probe.json`; validación de schema en `tests/test_rig_harnesses.py`.

**PARA QUÉ** — Cierra parcialmente el hueco "Multilingüe / dominios fuera de MATH-GSM8K-HumanEval" (docs sección 3) para la primera familia híbrida verificada localmente: todo trabajo futuro de cirugía multilingüe sobre Qwen3.5 necesita una línea base honesta del conocimiento del modelo antes de editar.

**QUÉ SE OBTIENE** — **Línea base débil y dependiente del idioma** (`behaviour_claim: none`, sin edición). Total 7/40: EN 3/8, ES 2/8, FR 1/8, DE 1/8, ZH 0/8. (1) Z=79→oro es el hecho más robusto: correcto en EN ("Gold"), ES ("Oro"), FR (símbolo "Au") y DE ("Gold"); falla incluso en ZH (responde 钨/钼). (2) EN `mentioned` 5/8 vs `ok` 3/8: el conocimiento existe parcialmente pero la compromisión es poco fiable (Z=78/47/77 siguen comprometiendo "A. Gold" como primera opción). (3) DE y ZH confabulan claramente (Z=26→"Sauerstoff", Z=82→"Uran" en DE; Z=47→钼/Mo, Z=82→钚 en ZH). (4) FR degenera (bloques `<think>` vacíos, símbolos aleatorios O/N/S/Y/Z). Conclusión: la erasure/imprint multilingüe sobre esta familia partirá de una base no-EN muy débil; la comparabilidad entre idiomas exige métricas que acepten símbolos químicos. `ruff` limpio; tests de harnesses rig en verde.

**Estado** — published

### P26 — Control de formato en Qwen3.5-0.8B: la erasure de concepto conductual está BLOQUEADA (cero objetivos limpios confiables; grounding fáctico débil)

**QUÉ** — Nuevo rig `rig/format_control_probe_qwen35.py`: sonda de control de formato para determinar si algún prompt zero-shot/few-shot elicita una respuesta limpia-correcta de nombre de elemento para prompts de número atómico, o si la conducta sigue dominada por el prior MCQ / degeneración / confabulación. 8 probes zero-shot (4 formatos × Z=79/78: `mcq_control`, `direct_q`, `blank_cue`, `minimal`) + 9 probes few-shot (3 formatos × Z=78/80/26 con ejemplo fijo 79→Gold: `qa_fewshot`, `stmt_cont`, `tbl_fewshot`). Cada generación se clasifica en `degenerate` / `mcq` / `clean_correct` / `clean_wrong`; la corrección se juzga solo sobre el span de respuesta del objetivo (cortado en la cue siguiente) para no contar como acierto un elemento que es respuesta de OTRO Z en la continuación few-shot. Reporte `rig_runs/qwen35_format_control.json`; validación de schema en `tests/test_rig_harnesses.py`.

**PARA QUÉ** — P23/P24 dieron erasure negativa y P25 mostró que el modelo compromete "A. Gold" incluso para Z=78/47/77, lo que sugería que la conducta la determina un prior de formato MCQ más que el conocimiento de Z=79. Pregunta: ¿puede el control de formato recuperar un objetivo conductual LIMPIO sobre el que probar erasure, o el frente está bloqueado por el grounding del modelo?

**QUÉ SE OBTIENE** — **Frente BLOQUEADO** (`behaviour_claim: none`, sin edición). Zero-shot: **0/8 limpio-correcto** (3 MCQ, 4 degenerados —bucles `<think>Thinking Process` / rellenos `____`—, 1 confabulado "Radium" para Z=78). Few-shot: **2/9 limpio-correcto** (ambos Z=26→hierro, el único hecho que el modelo sabe de forma fiable); 4 limpio-incorrecto y 3 degenerados (bucle alternado Gold/Platinum). El prior MCQ "A. Gold" es robusto incluso al prompt mínimo ("Element with atomic number 79. Name:" → "A. Gold…"). Conclusión: los negativos de P23/P24 NO son artefacto del formato MCQ — reflejan grounding fáctico atómico genuinamente débil/no fiable en Qwen3.5-0.8B; no existe ningún objetivo conductual limpio sobre el que aplicar erasure. El frente de erasure conductual sobre conocimiento fáctico en esta familia requiere un modelo con grounding más fuerte o un concepto que el modelo exprese fiablemente. `ruff` limpio; tests de harnesses rig en verde.

**Estado** — published

### P27 — TinyLlama "claves más distintas" (MEMIT multi-clave): lever REFUTADO — el cross-talk Z=47→gold es colinealidad fundamental de claves (cos≈0.99)

**QUÉ** — Nuevo rig `rig/multikey_memit_tinyllama.py`: implementa apply MEMIT multi-clave con claves de imprint desacopladas y prueba el último lever documentado contra el cross-talk Z=47(plata)→"gold" del winner del sweep (scale=1.0, 7/8+8/8). Diagnóstico de geometría de claves (coseno Z=79 vs Z=47 por capa sobre el modelo SIN editar) + 5 configs: `baseline` (reproduce el winner), `paraphrase` (multi-clave: cada hecho químico imprintado con su query de evaluación + 3 paráfrasis distintas), `clean` (captura TODAS las claves en el modelo sin editar antes de aplicar ningún edit — elimina la contaminación secuencial), `paraphrase_clean`, y `keep_clean` (captura limpia + keep-keys de residual cero con la clave del otro hecho químico, el anti-cross-talk de `lab/meta/retention_aware.py`). Reporte `rig_runs/tinyllama_multikey_memit.json`; validación de schema en `tests/test_rig_harnesses.py`.

**PARA QUÉ** — CHANGELOG P20/docs dejaban como "único lever restante" las claves más distintas (desacoplar clave de imprint de consulta de evaluación). Pregunta: ¿alguna ingeniería de claves (paráfrasis / captura limpia / keep-keys) invierte Z=47→plata manteniendo Z=79→oro?

**QUÉ SE OBTIENE** — **lever REFUTADO** (`behaviour_claim: none`). (1) Geometría de claves cuantifica el diagnóstico: coseno Z=79/Z=47 = 0.9896/0.9878/0.9868 en L9/L10/L11 — las claves son prácticamente colineales (los prompts solo difieren en el token numérico; el modelo representa "número atómico→elemento" idénticamente salvo el número). (2) Ninguna intervención invierte el cross-talk: las 5 configs dan 7/8 target con Z=47→"gold" (paráfrasis multiplica las claves por capa —L10 3→6, L11 2→5— sin efecto; captura limpia sin efecto; keep-keys sin efecto). (3) `keep_clean` además causa daño colateral: holdout 7/8 ("The opposite of cold is"→"warm", esperaba "hot") — la restricción keep-key sobre-construye el solve. Conclusión: el cross-talk es un límite fundamental del diseño del prompt — MEMIT lineal no puede separar claves casi colineales; ninguna ingeniería de claves lo resuelve. Frente de hechos químicos TinyLlama cerrado en 7/8 + 8/8. `ruff` limpio; tests de harnesses rig en verde.

**Estado** — published

## Reglas

1. Cada cambio = una entrada única con ID estable (`E1`, `E2`, ...).
2. El veredicto (`keep`/`discard`/`inconclusive`) va siempre.
3. Si el cambio es rechazado, **se documenta igual**: el conocimiento de por qué falló es valioso.
4. Los holdouts (MATH-500, code, IF) NO alimentan el diseño: solo se evalúan al final.
5. Cada ficha en este registro debe ser autocontenida para publicación.

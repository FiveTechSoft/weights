# Roadmap WSP — Weight-Space Programming sobre MiMo-V2.6-Distill-Qwen-9B

Fecha: 2026-11-03. Estudio derivado del paper "Sparks of Weight-Space Programming" (MIT CSAIL, rikiyat.github.io/blog/weight-space-programming) — log Analysis: logs completos de los 8 experimentos en github.com/RikiyaT/lm_understand-logs; los editados en HF son de Qwen3.5-0.8B (exp 8: bucle de razonamiento).

## 1. Marco

El ajuste alcanzado corresponde a: **suficiente funcionalidad de edición** + **capacidad de mejora real del proceso** — objetivo separado para comprobarlos con datos:
- Suficiente funcionalidad técnica (edición costo HIPER): demostrado con 4 pases.
- Mejora de razonamiento/cajeta (project técnico final): par��: depende del destino.

Regla clave del paper (exp 8): WSP solo ayuda si existe una patología estructural; su control Gemma-270M (sin bucles) NO obtuvo mejora matemática.

## 2. Instanciado, verificado

### 2.1 wsp.py — toolkit de edición (skill weight-space-programming)
| Componente | Estado |
|---|---|
| info / tensors / stats / rows / delta / markers | OK verificado |
| edit in Q6_K (subtract-direction, scale rows/cols, blend-rows) | OK (copias en sitio + requant por bloques tocados) |
| requant Q6_K canónico (port de `quantize_row_q6_K_ref`) | OK: 87% byte-identidad sobre bloques reales no-editados; err decodificado 6e-6 |
| diff (-frac relativa) | OK verificado en smoke + E1 |
| serve (llama.cpp b11962, `-ngl 999 -c 16384 --jinja`) | OK: 3 cargas gestionadas (checin original/E1) |
| eval-harness agentic (port de mock_harness, format antml) | OK: baseline 6/10 loops |
| budget/journal (read≤200, write≤20, fwd≤6) | OK |
| manifiesto+fingerprint en cada edit | OK (idea del starter MCP) |

Maintenance: `C:\weights\{wsp.py, ediciones\, servidos\, rig_runs\, retos\, data\, logs\, journal\}` + skill global `~/.config/opencode/skills/weight-space-programming/SKILL.md`.

### 2.2 Diagnóstico del modelo (datos de este estudio)
- HF arch = `qwen3_5` multimodal: 32 capas texto; **atención en capas ≡3 (mod 4)**, resto GatedDeltaNet (`ssm_*`): estados clave para el diseño de intervenciones.
- Footprint de la destilación (base→distill): 99.999% de parámetros medianamente cambiar; mediana rel ~6.7%; **drift máx: ssm_beta profunda (blk.22 19%, blk.28 17.1%), ffn_gate medio (blk.17/19 ≈17%)**; **marcadores estructurales (72 tokens: `markers.json`): p95 23.3% en output.weight**.
- Baseline rig agentic (10 prompts rl_oss, seed 42, temp 0.3): **loop 6/10 (60%)** con patrón reproducible: re-llamada idéntica de comandos `ls /app/...`.
- R0 GSM8K diag (8 prompts): **8/8 (100%), 0 caps** — n.assert: nuestro modelo no HEREDA la patología matemática de Qwen3.5-0.8B (blog: 13.8% GSM8K, 93% caps). El cuello de nuestro modelo es el **comportamiento agéntico**, no math.
- E1 (subtract-direction SVD-drift, capas 17/19 ffn_down, target_frac 2%, mask top-64):
  - Patrón observado: filas con máximo drift repetidas entre capas 17 y 19 (843, 1047, 2479, 2610, 3321).
  - Resultado: **8/10 loops (peor que baseline 6/10) → DISCARDED** (semilla/idénticos prompts).
  - Conclusión experimental: la dirección del **drift de pesos** ≠ dirección del **comportamiento repetitivo**. blog: su `u` proviene de residuos observados (fwd4, salidas 16/20), NO del dif.
- Batería de páginas (MCP? no: run_battery.py P1/P5):
  - P1 (leer pesos → inferir qué calcula): **PASS** (el driver 9B razona la función sin fwd).
  - P5 (escribir pesos inline formato edits): **FAIL** técnico (el modelo no produce el bloque ```edits```: pendiente mejora prompt/parser de runtime batería).
- Serie causal E2–E5 (residuos reales + placebo) + P4: **CERRADA DISCARD** (ver results.md 2bis/2quinquies): placebo descartó el ruido de requant; la edición por activaciones solo "mejoró" en dev y EMPEORÓ en frescos (70% vs 55% loops).

### 2.3 Challenge Engine v0.2 (WSP-40)
- Catálogo formal: `retos\wsp40.json` (8 familias, 40 retos; etapa A=Qwen3.5-0.8B 01-22, B/C/D=MiMo).
- Jueces mecánicos implementados (computados SOLO al juzgar, nunca visibles antes): dims, emb_vocab, mlp_map, heads (metadata GQA), norms, outliers (Jaccard), delta_magnitud, similarity, emb_neighbors, estructura, markers, shared_rows, lang_rows + sellado de holdouts (LOCK tras 1 ejecución), historial y veredictos keep/discard.
- Retos aprobados actuales: **01–09** (9/40; 10–17 jueces implementados sin submit).
- MCP: `engine\wsp_mcp_server.py` (FastMCP stdio) + `C:\weights\opencode.json` con `mcpServers` — **requiere reinicio de opencode para activarse**; en formato CLI ya funciona.

### 2.4 Infra y datos
- datasets: `data\gsm8k_train.jsonl` (7473), `data\math500_test.jsonl` (500). Pendiente HumanEval/MBPP/IFEval.
- **Adaptador weightspace instalado**: `engine\ws_runner.py` + `.venv` (pip `weightspace`+`safetensors`, sin torch). Harness etapa A sobre F32/npz/safetensors: parches sparse (run/transcript/patch.npz) + replay de transcripciones sin tokens. API observada de leofmarciano/weightspace v0.2.0 (Result sin stop_reason). El pipeline GGUF/requant Q6_K sigue en wsp.py.
- HF checkpoint MiMo (18GB): descarga en background a `hf_cache\mimo-distill-hf` (necesario para captura de residuos).
- GPU 12GB: un llama-server Q6 a la vez (memoria 8.7GB + KV).
- Limpieza C:: liberados +121 GB (4 maestros F32 de sintetizaciones descartadas).

## 3. Conclusiones y aprendizajes de este estudio
> **Desde 2026-11-10 el fundamento consolidado está en [`FOUNDATIONS.md`](FOUNDATIONS.md)** (tesis T1-T8 con estado,
> evidencia, qué las refutaría, e ideas retiradas). Los puntos de abajo son históricos (2026-11-03).

1. **Metodología alineada al paper**: leer (sandbox estadístico), editar (ops quirúrgicas), evaluar (budget A/B keep-if-better). Y alineado en restricciones (sin gradiente/entrenamiento/fwd-tool-only; prohibido tocar head/lm_head).
2. **WSP ≠ fórmula mágica**: sin patología estructural charofizada, no hay mejora (evidencia: blog Gemma-270M + nuestra E1).
3. **Medir el comportamiento primero**: nuestro target real no es math (100% baseline), es el bucle agéntico. Reordenar las hipótesis según patologías reales del modelo local.
4. **La dirección de edición debe deriver del comportamiento** (residuos/activaciones), no directamente del drift de pesos.
5. **Ruido de cuantización**: ±2% por bloque tocado; ediciones < 0.5% de magnitud son indistinguibles del ruido: target_frac mínimo 0.01 + exigir baseline/placebo.
6. **Placebo + no-degradación** (control del confundante cuant): necesarios por protocolo; implementados como sellado y `diff`.
7. **Expedientes acumulativos**: retos con jueces externos y memoria de hipótesis/tensores/intervenciones/resultado: capacidad para la gen-2+ del agente investigador (Knowledge Transfer Between Experiments, ref. hip 5 del marco).

## 4. Pendiente (priorizado)

### 4.0sexies PRIORIDAD (decisión del driver 2026-11-09): trasplante de mejoras como producto (runtime WSP-Lang 0.7.0)

**Lo único demostrado:** WSPLang traslada la mejora de un fine-tune a la base como un adaptador pequeño, sin
entrenar (Jackrong → MATH 6→30/36, GSM8K 9→37/48), y `energy.json` predice antes de evaluar si se podrá (rango bajo sí,
difuso como MiMo no). Crear capacidades sin donante: 5 intentos, todos fallan; **no se sigue por ahí**.

**Objetivo:** un op que, dado base + fine-tune (local o en Hugging Face, sin copiarlo al disco):
1. mide con `energy.json` si el cambio cabe en un adaptador (veredicto antes de evaluar);
2. si cabe, escribe el adaptador (+ GGUF);
3. lo valida solo con la reward gain × retención (fast_eval + `reward.py`).

**Criterio de éxito:** un **segundo donante** distinto de Jackrong (otro autor u otro método) pasa por el op y su
veredicto acierta: si dice "cabe", el adaptador recupera la mayor parte de la mejora del donante completo con reward
> 0; si dice "no cabe", el adaptador no funciona. Si solo vale para Jackrong, se dice.

**Conjunto sellado de confirmación (2026-11-09):** `data/sealed_confirm.json` (GSM8K 100 + MATH-500 50, disjunto del
set de desarrollo, sha256 comprobado por `engine/sealed_set.py`). Un trasplante que pasa en desarrollo se confirma ahí
una sola vez antes de anunciarse; regla en `lab/probes/sealed/README.md`.

**Estado al cierre del 2026-11-09 (results §43.11-43.14):**
- Veredicto de energía coherente en 4 donantes: Jackrong 58.6 % → transfiere (MATH 6→30/36); OSS-Distilled 98.3 % →
  transfiere la conducta (pensar ≈ 3× menos, también sobre MiMo); LeoZotos 7.5 % y MiMo 3.8 % → el adaptador no
  transfiere de forma fiable.
- OSS sobre MiMo FALLA su criterio (acorta, pero −9 GSM8K, p = 0.035): transferir una conducta no garantiza que sea buena.
- `contrast_vector` (felicidad) PASA C1-C5 tras dos arreglos del juez: segundo uso del runtime, dirigir sin tocar pesos.
- Heretic frente a MiMo: empate estadístico en matemáticas; heretic piensa ≈ 2.5× menos.
- **2026-11-10: confirmación sellada del resultado principal CONFIRMA** (results §43.15): adaptador Jackrong ×0.5
  GSM8K 43 → 91/100, MATH 4 → 35/50 a 2 048 tokens, placebo 46 / 5; McNemar p < 1e-7 con dos correctores.
- Siguiente: un donante con mejora útil (no solo conducta) por el op.
- **2026-11-10, búsqueda de donantes (cadena `chain_donors4.sh`, veredicto por hub):** OmniCoder-9B (Tesslate, 697 likes)
  publica **los pesos de Qwen3.5-9B sin cambios** (Δ = 0 en las 248 matrices con el op; sha256 de 6 tensores idéntico al
  repo oficial `Qwen/Qwen3.5-9B` por HTTP range; pesos subidos una vez el 2026-03-12). Resto (results §43.16): OxCoder-9B
  **también es la base**; JackOD-9B-Coder 3.6 % unlikely (mezcla); HuatuoGPT-3-9B 25.3 % uncertain. Ningún donante de
  código útil en esta tanda. Bug del runtime corregido: Δ = 0 daba `likely`, ahora `no_change`.
- **2026-11-10, réplica "cc" sin donante — CONFIRMADA en el sellado (results §43.17-43.18):** dev GSM8K 50 → 84,
  MATH 6 → 32; sellado 43 → 87/100, 4 → 25/50; placebo de misma norma por debajo de la base (23 / 2). **Compilada en `down_proj`
  (rango 1 por capa en forma cerrada, fusionada en Q6_K, sin flags): PASA en dev (§43.19)** — GSM8K 50 → 87, MATH 6 → 34,
  igual que el vector (p 0.45 / 0.73), placebo compilado 28 / 6. **Sellado 2 CONFIRMA (§43.21):** GSM8K 46 → 89, MATH 7 → 26,
  placebo fusionado 30 / 4; HumanEval-20 19/20 (vector 15/20). Re-derivar en 0.8B falla: 1/256 trazas cierran (§43.22). Plan original `lab/probes/cc/PLAN.md`: dirección "concluir"
  sacada de las propias trazas de la base (últimos 48 tokens antes de `</think>` menos el resto del pensamiento), op
  `contrast_vector` ampliado con filas `think`/`focus` (posición), aplicada como vector de control; criba de escala en
  ítems no usados, dev con placebo de misma norma; si pasa, conjunto sellado y luego compilar en `down_proj`.
  Pregunta: ¿la base arregla "no saber cerrar" **sin donante**? Referencia:
  - Concept Country, *Gradient-Free Weight Editing Reduces Overthinking in Qwen3.8-27B* (working paper v1, 2026-11-08):
    https://concept.country/research/weight-space-programming · post: https://x.com/varien/status/2119880941711827025 ·
    código: github.com/conceptcountry/weight-space-programming · pesos: huggingface.co/ConceptCountry/qwen-concept-27b.
    Rango 1 en `down_proj` de 9 capas (32-48 pares), α 0.1; GPQA 81.8 → 86.1, LCB v6 58.0 → 71.0, −27-54 % tokens; control
    aleatorio de misma norma nulo. Límites: T = 1 con 1-2 muestras, cortes a 32k en todos los brazos (la prueba a 128k
    va por 5/48), un solo control aleatorio.
  - Relacionado: nathanrs.rs/posts/weight-space-lp (LP para la edición anti-bucle de MIT Exp 8; un empuje constante da
    casi lo mismo que la edición).

**Reglas:** nada de líneas nuevas mientras tanto; posts solo si cambian este plan; las cadenas ya en marcha (ronda 3,
cf6, placebo) terminan y se anotan, sin seguirlas con más variantes (el placebo sí cuenta: valida las cifras).

### 4.0septies ESTADO 2026-11-16 (sesión windows, Claude Code) — qué hay y qué falta

**Hecho desde el 2026-11-10** (detalle en results §45.x, README tabla de estado, FOUNDATIONS T1-T8, predictions filas 20-35):
- Dirección "concluir" sin donante, op corregido (cc_v2): dev y sellado confirman otra vez (§45.4); compilada en `down_proj`
  y recompilada: sellado 2 confirma (§45.8); placebo con 8 semillas: ninguna gana (§45.10); control de presupuesto a 8 192:
  el vector sigue +13 sobre la base y el fusionado +18 (§45.11, §45.13) → no es solo "acabar dentro del presupuesto".
- Mapas de activación 9B → 0.8B (puertas 1-3b, §45.12, §45.14): lo que cruza el mapa es "deja de pensar", no "termina
  tras razonar"; la curva de dosis lo muestra. Comprobación de neurona implantada (§43.24) hecha; Lazarus anotado en T8.
- **Segunda familia:** Phi-4-mini-reasoning 3,8B. Vector: dev pasa, sellado confirma (§45.15). **Compilado con la misma op:
  dev C1-C4 y sellado 2 confirman, igual que el vector (§45.16).** Cambia la dosis (×0,5), no la op.
- Infra: `served_info` (cada JSON guarda ruta y sha256 del modelo servido), `chain_guard` (config por cadena), smoke por
  configuración, sha256 en el log; `split_think` para plantillas que no separan el pensamiento.
- **Otra sesión (16-nov, 11:57, commits 1b09e9a y 46b620d):** `docs/phi_findings_2026-11-16.md`, síntesis de §45.15-45.17
  (qué establece y qué no), enlazada desde el README. Verificado aquí: sus cuentas (59/6 → 85/19 → 81/19; sellado 2
  62/7 → 86/14; 2 048: 81/26, 85/35, 91/29; 12/2 p 0,01294; 7/4 p 0,549; 25 de 42; 2 de 12 victorias sobre acabados
  mal; cuenta 6/14/12/4) coinciden con results y con el recuento propio; WeightBench (arXiv 2611.18553: Opus 5.5 0,535
  en 42, GPT-6.1-sol 0,568 vs 0,546 en 38) comprobado en el abstract y añadido a la lista de lectura; enlace awsp y
  directorios citados existen. Sin experimento nuevo. Su propuesta coincide con el hueco 2: sellado a 2 048 y brazo
  4 096 / 8 192 para MATH.

**Qué falta (del roadmap y de los límites declarados), por orden de lo que cambiaría una afirmación:**
1. **Muestreo.** Todo es voraz (FOUNDATIONS, límites). Un brazo base/fusionado a T 0,6 con varias semillas diría si el
   efecto de "concluir" sobrevive al muestreo (AHA y el MIT trabajan muestreando). Sin hacer.
2. **Control de presupuesto en Phi** (lo que §45.11/45.13 hicieron en Qwen): base, vector y fusionado a 2 048. Decide si en
   la segunda familia el efecto también excede "acabar dentro del presupuesto". **Hecho (§45.17, fila 36 ◐):** base
   81 / 26, fusionado 91 / 29 (+10 GSM con p 0,013; MATH +3, ruido), vector 85 / 35; la ganancia sale de los cortes de la
   base (techo AHA). En Phi el presupuesto explica la mitad de GSM y casi todo MATH a 1 024. Queda: brazo a 4 096-8 192
   para MATH (sigue cortando 24/50) y el sellado a 2 048.
3. **Segundo donante con mejora útil por el op** (criterio de 4.0sexies): no encontrado (OmniCoder/OxCoder = base, JackOD
   mezcla, Huatuo incierto, §43.16). Sigue abierto; depende de que exista en el hub.
4. **Intervención condicional** (v por LP en vez de ridge): hecha fuera por AHA con sus límites medidos (más condicional =
   peor). Comparar su u (pares rebobinar-remuestrear) con la nuestra (posición) en el 9B: experimento corto, no lanzado.
5. **Fila E** (réplica Exp 8 en el 0.8B con controles): en pausa; parcialmente cubierta por §9.1 (bit-exacta), §45.12 (el
   edit de Astra como referencia, 13/13) y por AHA/Barry desde fuera.
6. **Adaptadores de arquitectura para `model_report`** (J1: nombres mapeados, no calibrados); Phi da ya un segundo caso.
7. **Lazarus / `implant_detect` en la última capa** (T8, anotado por decisión del driver; sin hacer).
8. **Reconstrucción desde descripción** (T4, el test de legibilidad de iWSP): sin hacer.
9. Pendientes viejos congelados: P5 de la batería blog, retos WSP-40 10-17, auditoría punto 3, `comparative_drift` →
   `weight_diff`, mojibake de este archivo, purga de `.npz`.
10. Divulgación (no investigación): PR al awesome-list del survey con el hueco "Model Editing" en LLMs; solo con OK del
    driver.
11. **Firma de Adam en los embeddings de nuestros donantes** (revisión Chaudhuri del 16-nov, más abajo): filas a cero,
    filas de |Δ| constante, agrupación en pasos, en Jackrong y MiMo menos la base. CPU, minutos. Diría si el relato
    del hilo se sostiene en artefactos que ya tenemos, y daría a `implant_detect` una referencia sin base.
    **Hecho en Jackrong (§45.18, fila 39 ❌): embeddings y `lm_head` idénticos a la base; solo difieren las
    proyecciones lineales → LoRA fusionada, sin huella posible.** MiMo no está en HF en disco. **Hecho en un ajuste completo real (§45.38, fila 54 —, 28-nov;
    DeepSeek-R1-Distill-Qwen-7B − Qwen2.5-Math-7B, leído por HTTP range sin descarga): `lm_head` 100 % movido, 12,3 % de filas de embeddings
    exactamente a cero (tokens raros), decaimiento y un-paso no legibles en bf16, top-20 por ‖D‖ = tokens
    frecuentes de razonamiento. Referencia sin puerta para `implant_detect`.**
12. **Tercera familia (decisión del driver 2026-11-16: "verificación en tres").** `DeepSeek-R1-Distill-Llama-8B`
    (Llama, 32 capas, d 4 096; plantilla escribe `<think>\n`, regla de filas de Qwen). Plan `lab/probes/cc_llama/PLAN.md`
    fijado 2026-11-17 antes de correr, filas 37 (vector) y 38 (compilado) en predictions; misma op, mismos criterios
    C1-C3 / C1-C4, sellados 1 y 2 en primer uso con este modelo; una cadena (`lab/runs/cc_llama/chain.sh`) con las dos
    partes, la B solo si la A pasa dev. Gemma descartada por su norma tras `down_proj` (lección Muse/Kocabay). Descarga
    ≈ 23 GB aprobada. ≈ 12-14 GPU h. **Hecho 2026-11-17 (cadena 00:36-12:19, 11,7 GPU h; §45.19-45.20; filas 37 y 38
    ❌).** Dev PASS en las dos partes (vector 76 / 32 sobre 74 / 22, MATH p 0,021; fusionado 74 / 35), **sellados no
    confirman**: sellado 1 base 83 / 28 → vector 76 / 26, placebo 82 / 23; sellado 2 base 75 / 23 → fusionado 77 / 27,
    vector 77 / 28 (fusionado = vector ítem a ítem). El vector hace lo mecánico (cortes 13 → 2, −41 % tokens, placebo
    inerte, op fiel: G0 0,030, cos 0,74) pero pierde tantos ítems como recupera, acabándolos mal sin cortar. Lectura:
    ahorro de tokens a precisión igual en esta familia; ganancia de precisión mostrada en dos familias de tres. Abierto
    (no lanzado): otro presupuesto, muestreo T 0,6 (lo que pide la tarjeta). **Parte C (dosis, decisión del driver
    2026-11-17 16:1x): vector a 0,25 y 0,35 en dev, puerta prefijada (`dose_gate.py`), sellado 3 solo si pasa; fila 40;
    cadena `chain_c.sh` 16:58-21:54 (4,9 GPU h). Hecho (§45.21): dev 0,25 → 84 / 31, 0,35 → 81 / 37 (MATH 15/0); puerta
    elige 0,35; sellado 3 (200 + 100, primer uso) CONFIRMA: base 158 / 40 → vector 156 / 58 (14/16 p 0,86; 20/2 p 0,0001,
    dos correctores), placebo 152 / 38, tokens −31 % / −18 %, C3 en el límite. 19 de 20 MATH ganados son cortes de la base
    recuperados; 16 GSM perdidos acabados mal (10 % de los que la base acierta, frente a 17-20 % a 0,5): la dosis reduce
    a la mitad el cierre prematuro, no lo quita. Fila 40 ❌ (apostamos "no confirma"). Queda: compilado a 0,35, otro
    presupuesto, muestreo.**
13. **Poda D4k de alphaXiv sobre la réplica Exp 8 (0.8B)** (decisión del driver 2026-11-18): plan
    `lab/probes/exp8_prune/PLAN.md`, fila 41, cadena `lab/runs/exp8_prune/chain.sh` lanzada 04:09. Brazos `full` (réplica
    otra vez: ruido), `d4k` (4 096 entradas mayores por capa; conserva 0,76-0,79 del empuje a lo largo de u) y `d4k_comp`
    (las otras 61 440). Lecturas R1-R3 fijadas. ≈ 40 GPU min. **Hecho (§45.22, fila 41 ◐): `full` 8 (14-nov: 13, 11
    discordantes de 100 con el mismo archivo), `d4k` 2, `d4k_comp` 5; todas las diferencias dentro del ruido del voraz
    por lotes (± 5). La poda no mejora; si pierde no se decide a n = 100. Queda: 3 corridas por brazo o 300 ítems o
    `-np 1`, y D4k reescalado a 1 / 0,77. No lanzado.**
14. **Control de sesgo constante para el vector "concluir"** (lo que le falta a DAWE y a nosotros, 2026-11-18): un
    `logit_bias` sobre `</think>` (llama-server lo admite por petición) elegido en dev para igualar el ahorro de tokens
    del vector, contra el vector a la misma dosis en los mismos 150 ítems. Si el sesgo iguala la precisión, la parte
    "dependiente del estado" del vector no está demostrada (§45.12 ya vio que el puerto solo lleva "deja de pensar").
    Barato (2 brazos × 25 min en la 9B o la 0.8B); no lanzado.
15. **Qwen3.8-27B ternario (ttf, 6,74 GB) como cuarta familia por tamaño**, solo en espacio de activaciones (vector
    "concluir" por el protocolo §43.17): cabe en la 3060; hace falta compilar su fork de llama.cpp (parches CUDA) y
    comprobar `--control-vector`. No sirve para leer o escribir pesos (ternario + 72M tokens de recuperación). Descarga
    y compilación requieren OK del driver; ≈ 2,5 h por brazo de 150 ítems a ~35 tok/s. No lanzado.
16. **Backend ternario de WSPLang** (pedido del driver 2026-11-18): **medido y cerrado (§45.23, fila 42 ◐).** Op
    `ternary_survival` (`engine/ternary.py`, 11 tests, recuento independiente): a dosis 1 la edición Exp 8 sobrevive con
    cos 0,42-0,47 y el compilado con 0,08-0,10 bajo TQ2_0 (alpha 0,6-0,9, ruido 2-12×); Exp 8 necesita 10-20× dosis,
    el compilado no llega; `absmean` pierde dirección al subir k. La 0.8B a TQ2_0 sin recuperación: 0/10, ruido. No se
    construye escritor ternario; las ediciones van en escalas/adaptadores float (lo que ya existe). Queda, solo con un
    modelo ternario entrenado (ttf) y su runtime: medir conducta de la versión ruidosa (T7). No lanzado.
17. **Segunda conducta distinta de "concluir", mismo protocolo** (decisión del driver 2026-11-18 "ve a por todo"):
    dirección leída de las trazas de la propia base (`contrast_vector`), placebo de misma norma, dev y sellado nuevo,
    compilado solo si el vector pasa. Candidatas con margen medible en local: formato / idioma de respuesta, repetición
    de cómputo, supresión de bucles en la 0.8B. Plan `lab/probes/skill2/PLAN.md`, fila 44. Agente asignado.
    **Elegida "razonar en español" (formato y repetición sin margen). Parada por la regla en el descubrimiento (§45.28,
    fila 44 ❌): con la instrucción la 9B sigue pensando en inglés 64/64 y corta más; 11 pares de 30. Sin filas positivas
    no hay dirección. Queda: conducta con filas positivas en la base (respuesta en español medida en la respuesta con
    presupuesto mayor, o un formato que la base cumpla a veces), criba de 64 antes de prometer.**
18. **Control de sesgo constante** (`logit_bias` sobre `</think>`, elegido en dev para igualar el ahorro de tokens del
    vector) frente al vector "concluir" a la misma dosis en los mismos ítems de dev de la 9B. Si iguala la precisión,
    la parte dependiente del estado del vector no está demostrada. Plan `lab/probes/cc_bias/PLAN.md`, fila 43. ≈ 1 GPU h.
    Agente asignado. **Hecho (§45.27, fila 43 ◐): +2/+4/+6/+8 → GSM 53/54/59/60, MATH 6/9/7/9, cortes 96 → 80, tokens
    −7 %; el elegido (+8) pierde contra el vector 1/24 y 0/26. R2: el vector no es un empuje constante. Queda (no
    lanzado): sesgos +12/+16 para ver a qué precio igualarían los tokens.**
19. **Batería de preservación** para los sellados: HumanEval completo (164) y tasa de bucles/basura por brazo con datos
    locales; IFEval y TriviaQA requieren descarga (pedir OK al driver). Código `engine/preserve_bench.py` con tests.
    Agente asignado. **Hecho el código; primera fila (§45.29): base 9B HumanEval 144/164, cumplimiento 15/40, colas
    repetidas 38/204. Banda y comparaciones con la corrida doble de `bench_run` (cola 2).** IFEval (541, comprobador
    propio de los tipos deterministas) y TriviaQA (200 del rc validation, vía la API de filas de HF) aprobados por el
    driver ("como tú veas", 18-nov 12:30): componentes `ifeval` y `triviaqa` en `preserve_bench`, suite nueva
    `dev-2048-full` (la `dev-2048` no cambia de hash). Agente asignado; GPU tras `dist-shift`. **Corrida 18-nov
    (§45.32, 6,3 GPU h):** base 9B IFEval estricto 129 / 510 (25 %), laxo 134; TriviaQA em 77 / 200 con 78 cortes a
    2 048; HumanEval 148, cumplimiento 14; GSM 46 / 47 frente a 50 / 49 de la banda → 24 ítems discordantes con la
    misma base (los lotes de `-np 2` cambian con el conjunto): la banda de la medida es GSM |Δ| 4, MATH 1, HumanEval
    4-5, no la de la repetición idéntica (§45.30 enmendada). Queda: brazos en la suite completa solo si pasan la
    barata (≈ 6 GPU h cada uno); una corrida de la base con `-np 1` para separar lote de suite; que `bench_compare`
    acepte una banda de otra suite cuando los ítems de cada banco coinciden por índice.
20. **Escritor discreto por fila (mecanismo nuevo, prerrequisito de cualquier intento de crear capacidad sin
    donante):** nuestro objetivo de compilado (ridge) resuelto como problema discreto por fila de salida en el alfabeto
    bf16 (vuelcos de signo, desplazamientos de exponente; Tree-Ising 2611.14210) en vez de redondear (§45.23 muestra
    que redondear falla). Prototipo CPU con tests; dev en GPU solo si el prototipo reproduce el dW compilado con
    cos ≥ 0,7. Plan `lab/probes/discrete_writer/PLAN.md`, fila 45. Agente asignado.
21. **Op `edit_column` / `edit_neurons` con placebo estructural y parches con rollback** (del plan externo del 18-nov):
    columna o lista corta de neuronas, dosis, dirección; manifiesto con parámetros tocados, ‖Δ‖, cos; placebo de misma
    norma en la misma columna con dirección aleatoria; `.wsplpatch` (sha del tensor origen + índices + delta compacto),
    `apply_patch` / `rollback_last` con pila por sesión y reconstrucción exacta. CPU, TDD, sin GPU. Agente asignado.
    No se adopta "reproducir el +29 de Hu": es otro fenómeno (bucles de la 0.8B) y nuestro arnés de la 0.8B tiene
    ruido ± 5 (§45.22).
    **Cola de GPU (una a la vez, la coordina esta sesión): 18 → 19 (base) → 17 → 20.**

22. **Revisión externa del README (18-nov) triada:** ya en curso: batería de colaterales (19), ruido de la 0.8B
    (§45.22), ediciones condicionales (objetivo acoplado de §45.24 y AHA, hueco 4), dosis por métrica interna (regla
    de tokens de la fila 43). Cerrado: huella de Adam (§45.18, hace falta donante de ajuste completo); centroides de
    `peek` (heurística declarada; sondas = lectura, T7). Nuevo y barato: **supervivencia de ediciones a Q4_K_M /
    Q5_K_M** generalizando `engine/ternary.py` a redondeo de k bits por bloque (CPU, minutos) antes de escribir
    soporte Q4 en `wsp.py`. Pospuesto: conversor LoRA→GGUF nativo, `model_report` calibrado para Phi/Llama (J1, solo
    si el driver lo pide), panel visual (no mientras los resultados cambien a diario).

23. **Soporte ternario de escritura en WSP-Lang + prueba de compatibilidad NanoWSP** (pedido del driver 2026-11-18,
    tras cerrar §45.23 como "medir, no escribir"): ops `ternarize` (copia ternaria W = diag(s)·T con manifiesto) e
    `imprint_ternary` (asociación escrita en float y proyectada a {−1,0,+1}·s **resolviendo por fila**, con
    reimpresión del residuo R rondas, al estilo del acumulador de TTF). Banco: las mismas asociaciones escritas en un
    NanoWSP float y en su versión ternaria (una pasada frente a resuelta), capacidad n a recall ≥ 95 % por anchura,
    falsos positivos, y matriz de compatibilidad de las ops existentes sobre el modelo ternario. Plan
    `lab/probes/ternary_nanowsp/PLAN.md`, fila 46, CPU. **Hecho (§45.25, fila 46 ❌):** ops registradas con 9 tests;
    capacidad float 144 / 144 (d 64 / 128) frente a ternario 8 / 32, igual convertido que escrito en ternario; la
    dirección sobrevive (cos 0,88), la precisión de cancelación entre claves colineales no; la reimpresión diverge;
    `peek` lee el ternario, `project_out`, imprint float encima y delta pequeño fallan. Queda (no lanzado): tarea con
    claves menos colineales, reimpresión amortiguada prerregistrada, TQ1_P/ttf.

24. **Benchmarks como sección de WSP-Lang** (pedido del driver 2026-11-18; corrección: "parte integrante, no un
    WSPBench aparte"): suites estándar dentro del motor (`engine/bench_suites/dev-2048.json`, `dev-8192`, envoltorios
    de los sellados; versionadas con hash), ops `bench_run` / `bench_compare` / `bench_table` (y `evaluate_benchmark`
    pasa por la misma ruta), regla de veredicto (p < 0,05 en los dos correctores, placebo no significativo, |Δ| ≥ 2 ×
    banda de ruido de la base corrida dos veces, preservación no fallida), registro `lab/runs/bench/index.json`, tabla
    `docs/wsplang_benchmarks.md`, sección "Benchmarks" en la spec; relleno con las corridas de dev existentes que
    coincidan exactamente. Agente asignado. Primera corrida GPU a encolar: base 9B dos veces (banda).
    **Requisito del driver (18-nov): "valorar objetivamente cualquier modelo, incluidos los generados por WSPLang".**
    Añadido al diseño: (a) identidad obligatoria (sha del modelo servido vía `/props`, del vector/LoRA, del binario y
    de la suite; sin identidad no se registra); (b) procedencia `provenance=` (manifiesto de `wsp.py`, informe del
    compilado, bundle de `commit_manifest`, manifiesto de `edit_column`), verificada contra el sha servido, fila
    "base@sha + N parches"; "edición frente a su base" solo si la base del manifiesto es la base medida, si no "dos
    modelos"; (c) clase de modelo en la suite (`llm-chat-think`, `llm-chat`, `nanowsp`) con rechazo de desajustes y
    suite `nanowsp-wspx` (recall, parity8, mod13, fsm4, noecho, en CPU) para los micro-modelos sintetizados, incluidos
    los ternarios del hueco 23; (d) correctores válidos sin `<think>`; (e) `bench_compare` entre dos modelos cualesquiera
    (misma suite, pares y banda, sin veredicto de mejora, que exige placebo y procedencia). Objetividad = misma suite
    con hash + misma decodificación + dos correctores + banda de ruido medida + placebo si hay edición + identidad y
    procedencia en cada fila. **Hecho (0.8.1, 2026-11-18):** `engine/wsplang_bench.py`, seis suites, tres ops +
    `evaluate_benchmark` por la misma ruta, 20 tests, §5.9 de la spec, addendum; relleno de 16 corridas de dev
    (9B y Llama; Phi excluida por presupuesto 1 024) y 4 comparaciones (vector 9B mejora; vector Llama 0,5 y 0,35
    mejoran por MATH; fusionado 9B "dos modelos" por falta de sha). Regla (b) ajustada tras el relleno: el placebo
    bloquea si **gana** significativamente, no si daña (el placebo de la 9B está por debajo de la base). **Banda 9B
    medida (§45.30, 18-nov):** base dos veces por `bench_run` en `dev-2048`: GSM 0 / 100 discordantes (tokens
    idénticos), MATH 1 / 50, HumanEval 15 / 164 (saldo +1), cumplimiento 2 / 40; una tercera corrida (la base
    importada de §43.17) coincide 0 / 1. Aplicada a las dos comparaciones 9B (`gsm8k ±0; math500 ±1`). Queda: banda
    de Llama y Phi (sus filas dicen "none"), banda a 8 192 antes de volver a D4k, y pasar los brazos a `bench_run`
    propio.
25. **¿Banco desde los pesos?** (pregunta del driver 2026-11-18; T7 con número): ≈ 20 brazos con pesos y resultado
    (vectores/compilados 9B, Phi, Llama con placebos y dosis; Exp 8, D4k, complemento). Rasgos solo de pesos: magnitud
    (‖ΔW‖/‖W‖, rango efectivo, energía, G0) y dirección (proyección sobre la fila `</think>` del unembedding, sobre la
    dirección de contraste de la base, sobre las direcciones del placebo). Lecturas: Spearman con Δ aciertos y Δ tokens
    por familia y global; **AUC real frente a placebo** por rasgo. Predicción antes de calcular: magnitud AUC ≈ 0,5
    (por construcción), Spearman con tokens 0,6-0,8 dentro de familia; direccional AUC > 0,8; con aciertos entre
    familias nada > 0,5. Plan `lab/probes/weight2bench/PLAN.md`, fila 47, CPU. **Hecho (§45.26, fila 47 ◐):** 78
    brazos; magnitud AUC 0,21 (nada); alineación con la fila `</think>` AUC 0,93 real/placebo y ρ −0,6/−0,7 con el
    ahorro de tokens por familia; con aciertos |ρ| ≤ 0,42. Los pesos dicen qué empuja y cuánto recorta, no si acierta.
    Queda: encontrar la fila de lectura de una segunda conducta sin saberla de antemano (hueco 17).

26. **Suite `dist-shift` sobre las herramientas de llama.cpp** (OK del driver 2026-11-18 a descargas y GPU): KL frente a
    los logits guardados de la base (`llama-perplexity --kl-divergence`), perplejidad en WikiText-2, HellaSwag /
    Winogrande / MMLU en el formato de llama.cpp; clase de modelo `llm-logits` (GGUF directo, sin servidor) dentro de
    `bench_run`; regla "preserva distribución" con umbrales calibrados con el placebo de misma norma (nulos hasta
    medir); datos en `data/bench/` con sha y licencia. Primera cadena GPU: base 9B, compilado y placebo compilado
    (y vectores si `llama-perplexity` admite `--control-vector`), en cola tras la banda. Plan
    `lab/probes/dist_shift/PLAN.md`, fila 48. **Construido 2026-11-18:** `engine/dist_shift.py` (constructores de
    comandos y parsers con fixtures reales de la 0.8B en CPU), clase `llm-logits` en `bench_run` (`model=<gguf>
    base=<gguf>`), suite con los cuatro ficheros fijados por sha (WikiText-2 test vía el zip de `ggml-org/ci` que usa
    `scripts/get-wikitext-2.sh`; el parquet de HF no se pudo leer sin pyarrow), 13 tests, cadena
    `lab/runs/bench/chain_dist9b.sh` (base, fusionado, placebo fusionado, vector 1,0, placebo vector; ≈ 30 GPU min;
    logits de la base ≈ 2 GB, ignorados por git) en la cola 3 tras la banda. Umbrales nulos hasta calibrar con el
    placebo. MMLU en binario exige `-bf` (con `-f` Windows trunca el archivo; reproducido y arreglado). **Corrido
    18-nov (§45.31, fila 48 ❌):** 4 de 5 brazos; base ppl 8,03 / HS 0,78 / WG 0,715 / MMLU 0,41; vector 1,0 ppl
    ×1,156, KL 0,175, top-1 80,4 %; placebo vector KL 0,056; placebo fusionado KL 0,024. La primaria (placebo
    desplaza más que la edición real) falla al revés por 3× en el par del vector. El fusionado cayó por un bug del
    lector de procedencia (report con `files` en lista; arreglado con test) y va en la cola 6
    (`lab/runs/bench/chain_dist9b_merged.sh`) tras dt_bias. **Fusionado corrido 19-nov 03:13 (§45.31 post-data):** ppl
    ×1,060, KL 0,072, top-1 87,7 %: 3× su placebo (fila 48 ❌ en los dos pares) y 2,4× menos KL que el vector por la
    misma ganancia. Umbrales: propuesta KL ≤ 2 × placebo compilado (0,05) y top-1 ≥ 90 % → ninguna edición real pasa;
    mejor leer KL por punto ganado. **Decisión del driver pendiente**: fijar umbrales (nueva versión de la suite) o
    dejar la lectura relativa. Queda: vectores a 0,5 y 0,35.

27. **Sesgo de paso temporal +0,5 (Fan et al. 2611.21885) con placebo, en nuestra 9B** (18-nov): su edición de mayor
    ganancia (+6,6 en 490 ítems, sin control) es subir `dt_bias` de todas las capas de atención lineal en 0,5. En
    nuestro GGUF son `blk.N.ssm_dt.bias` (F32, 32 valores, 168 tensores ssm). Brazos en `dev-2048` por `bench_run`:
    +0,5, −0,5 y ±0,5 con signo aleatorio por capa (placebo), contra la base; lectura por tokens, cortes y aciertos;
    predicción antes (fila 49). Si +0,5 iguala al vector "concluir" en ahorro, es un cierre por otra vía (decaimiento de
    la memoria lineal), no por dirección. ≈ 3 GPU h. Agente asignado; cola 5 tras la base en `dev-2048-full`.
    **Corrido 19-nov (§45.34, fila 49 ◐):** +0,5 no hace casi nada (tokens −2 %, cortes −5, GSM −2); −0,5 daña (GSM
    37, p < 0,05 en los dos correctores, cortes +12, HumanEval −10); placebo en la base. Pomo asimétrico y constante;
    el +6,6 de Fan no se reproduce como mecanismo a 2 048 en la 9B. El plan deja el siguiente brazo (+0,5 solo en
    capas 21-30 a 4 096 tokens) condicionado a decisión del driver; no lanzado.

28. **Comunidades de neuronas (Goodfire, arXiv 2611.23112) como unidad de edición en WSP-Lang** (18-nov, pedido por el
    driver: "veamos cómo aplicarlo desde WSPLang"). Su unidad no es una dirección sino un *evento de token*: pocas
    neuronas (a menudo < 10, en varias capas) atribuidas juntas a la siguiente predicción, necesarias (quitarlas
    cambia la predicción) y suficientes en sus capas (quitando todo lo demás salvo unas "siempre activas" la
    predicción se conserva). Nuestro §43.23 midió la *dirección* "concluir" y la encontró repartida (~100 neuronas por
    capa, salvo la 26 con 4); eso no dice nada del evento "emitir `</think>` ahora". Plan
    `lab/probes/neuron_communities/PLAN.md` (fijado antes de código): fase A, atribución exacta por gradiente del
    logit de `</think>` (frente al token que siguió) en las posiciones de cierre de las 53 trazas `pos` y en
    posiciones emparejadas de las 53 `neg`, capa a capa con activaciones en disco; grafo de co-atribución (top-64
    por posición, PMI), comunidades Louvain (`networkx`), las tres pruebas de Goodfire con placebo de neuronas al
    azar del mismo tamaño por capa; fase B solo si A1-A2: `edit_neurons` (escala de las columnas de `down_proj` de la
    comunidad, placebo estructural del op) en `dev-2048` por `bench_run` frente a la banda de §45.32. Fila 50. ≈ 2 GPU h
    (A) + 2 × 1,7 GPU h (B). **OK del driver 18-nov 22:40.** Código de la fase A (agente, 11 tests primero,
    `lab/probes/neuron_communities/{attribute,communities}.py`): ruta por capas = autograd extremo a extremo en la
    0.8B con error 0,0; ablación de una fila = pase completo a 5 decimales. [rev] en PLAN: pos y neg son las mismas
    53 trazas y 9 caen en el held-out de cc_weights → descubrimiento con 44, prueba con 9. Cola 7
    (`lab/runs/queue7_20261118.sh`, única espera de `QUEUE6 DONE`) lanzada 23:07; corre tras la cola 6 (≈ 03:15),
    1,5-2 GPU h; resultado para la mañana del 19-nov. **Corrido (03:17-08:45, 5,5 GPU h; §45.35, fila 50 ◐):**
    comunidad candidata al tope (128 neuronas, 23 capas), A1 y A2 fallan (−0,2 % y 0,4 %), veredicto *nothing_sparse*,
    sin fase B. El evento "emitir `</think>`" no es disperso en la 9B; §43.23 vale también para el evento. Cerrado
    salvo otro evento (plural, "an") si el driver lo pide.

29. **Verificación rápida de un modelo publicado desde WSP-Lang** (18-nov, pedido por el driver sobre
    `harness-hub/Qwen3.8-27B-pi-adapted` y `SenseNova-Loop-9B`): qué se puede afirmar en minutos sin servir el modelo.
    Hoy `model_report` cubre "modelo completo frente a su base" por HTTP (27B validado). Faltan dos casos: (a)
    **repositorio solo-adaptador** (PEFT `adapter_model.safetensors`): informe del adaptador (r, alpha, módulos y
    capas tocadas, ‖B·A‖ por módulo frente a las filas de la base leídas por rango, consistencia de dirección entre
    capas, embeddings / cabeza intactos) sin descargar la base; (b) **linaje de una arquitectura nueva con formas de
    Qwen** (SenseNova: ¿parte de Qwen3.5-9B?): coseno por tensor y rango de `delta_to_lora` sobre los tensores de
    forma común, desde GGUF BF16 (18,4 GB, descarga pendiente de permiso) o safetensors (gated). Lo que ningún
    informe de pesos da: las cifras de banco del anuncio; eso exige servir (27B fuera de 12 GB; SenseNova exige un
    fork de llama.cpp compilado). **(a) hecho 18-nov 23:00 (0.8.2):** op `adapter_report` (`engine/adapter_report.py`,
    15 tests primero; `programs/adapter_report_pi.wspl`): pi-adapted = r 32, 256 módulos, 159 M parámetros, MLP en las
    64 capas + q/k/v/o solo en las 16 de atención completa, ‖ΔW‖/‖W‖ 0,2 % en todas partes, rango efectivo 25/32 en
    MLP y 1-4 en `v_proj` de las capas 3-15, sin dirección global. **(b) en curso:** GGUF BF16 de SenseNova
    descargado (18,4 GB, sha en `hf_cache/sensenova-loop-gguf/`); lectura por bloques de filas
    (`lab/runs/model_report/sensenova_rowblock_check.json`): embeddings cos 0,98, cabeza 0,96, matrices de atención
    y MLP cos 0,95-0,99 con cambio relativo 10-33 %, `ssm_out` igual salvo permutación de columnas (espectro cos
    1,000), normas reescaladas; pesos nuevos solo mHC (`hc_attn_fn` / `hc_ffn_fn`, 8192×8 + 8 por capa 4-27, F32).
    **(b) hecho 23:30 (0.8.2):** `engine/gguf_reader.py` (agente, 16 tests primero; deshace normas w + 1, −exp(A_log),
    entrelazado de cabezas de valor, bloques no contiguos, tensores fusionados; validado sobre A0: 427 / 427 formas,
    F32 exactos, Q6_K cos 0,9998) y `model_report model=<.gguf>`; `programs/sensenova_report.wspl` →
    `full_fine_tune`, 427 tensores, 0 desajustes, matrices 14-32 %, `dt_bias` 0,017 %: parte de Qwen3.5-9B (§45.33).
    Queda: el consejo "pierde la cabeza MTP" es falso para vistas GGUF (bloque 56 = MTP, agrupado 4 + 11); el lector
    no lee adaptadores GGUF; una cuantización frente a su propia base lee como cambio difuso del 1,8 % (suelo Q6_K).

31. **Cuantización extrema (2 bits) como op de WSP-Lang** (20-nov, pedido del driver: "¿podría WSPLang hacer
    cuantización extrema?"; "sí, constrúyelo"). Op `quantize model=<gguf> type=Q2_K|IQ2_XS|IQ2_XXS|Q3_K_S|...
    [imatrix=auto|<file>] [calib=<text>] [tensor_type=<name=type,...>] [allow_requantize=true] out=<gguf>` que envuelve
    `llama-quantize` (y `llama-imatrix` para la matriz de importancia, calibrada en WikiText-2 **train**, disjunto del
    test de `dist-shift`), escribe a `.tmp` y renombra, y deja un manifiesto con sha de entrada y salida, tipo, bits
    por peso, sha de la imatrix y del texto, y el comando; `read_provenance` lo reconoce, así que `bench_run
    provenance=` enlaza el cuantizado con su base. Límite declarado: no hay GGUF BF16 de nuestra 9B (el conversor
    local no conoce Qwen3.5), así que la fuente es el Q6_K con `--allow-requantize`; bajar el BF16 oficial (≈ 18 GB)
    es decisión del driver. Medida: brazos Q2_K e IQ2_XS (con imatrix) de la base y del compilado "concluir" en
    `dist-shift` (ppl, KL, top-1) y `rank-2048`; preguntas: cuánto cuesta 2 bits sin reentrenar en cada eje, y si la
    edición de rango 1 sobrevive (§43.19: Q6_K ya se come la mitad de su magnitud). Después: proteger por tensor (Q6
    en las capas que llevan la edición, Q2 en el resto, `tensor_type=`) y reinyectar la edición tras cuantizar.
    Plan `lab/probes/quantize/PLAN.md`, fila 53; cola tras los brazos de HumanEval.

30. **Libro de modelos (`docs/models.md`; regla del driver 19-nov: "cada modelo que analicemos, anotado con sus
    bancos; queremos identificar los mejores").** Una fila por modelo con tres columnas que no se mezclan: lo medido
    aquí bajo un protocolo (suite, sha, decodificación; § de results), lo que dicen los pesos (`model_report` /
    `adapter_report`: linaje y clase) y lo que afirma la ficha (sin verificar). Primera versión con 22 filas. Cómo
    comparar "inteligencia": sin número único; ejes bajo la misma suite y presupuesto, pareado con banda medida con
    lotes distintos, curva de presupuesto (2 048 / 8 192) y confirmación sellada; el proxy honesto es precisión
    held-out a presupuesto fijo en ejes no relacionados sin perder la distribución. **Ranking etapa 1 en marcha
    (19-nov, pregunta del driver "¿es MiMo 2.6 el más inteligente?"):** suite `rank-2048` (dev-2048 + TriviaQA 200, sin
    IFEval; ≈ 2,5 GPU h por 9B), seis configuraciones (base, MiMo, base + Jackrong ×0,5, compilado, R1-Llama-8B, Phi
    4-mini) en `lab/runs/rank/chain.sh`, cola 8 tras `QUEUE7 DONE` (≈ 14 GPU h; fin ≈ 19-nov tarde), plan
    `lab/probes/ranking/PLAN.md`, fila 51. `bench_run lora= scale=` arreglado con test (la ruta se iteraba como pares).
    Jackrong completo (Q6_K oficial) y TwIL balanced (Q4_K_M) descargados con el OK del driver y añadidos a la cadena
    (ocho brazos, ≈ 18 GPU h desde las 08:45). **Parcial 14:30 (§45.36):** MiMo y base + Jackrong ×0,5 empatan en GSM
    (93) y el trasplante va +4 en MATH; los dos pierden HumanEval (129 y 117 frente a 147: **el trasplante falla la
    preservación a 164 ítems** que HumanEval-20 no vio); MiMo sabe menos (TriviaQA 51 frente a 75 sobre las terminadas
    por los dos), el trasplante conserva el conocimiento. Queda: terminar los 8 brazos y puntuar la fila 51; etapa 2
    (`dev-2048-full` con IFEval a los dos primeros; `dev-8192` para la curva de presupuesto); columna de coste (tokens
    por acierto) en `bench_table`; **repetir la preservación a 164 en los sellados antiguos** (el 20-ítem era
    insuficiente).

### Versiones de WSP-Lang (anotado 2026-11-18 a petición del driver; textos externos contrastados con el repo)
- **0.8 "localización + composición" — hecho 2026-11-18** (`docs/wsplang_0.8_spec.md`): `edit_column` / `edit_neurons`
  con placebo estructural, `budget_params` e informe; parches `.weightpatch.json` con `apply_patch` / `rollback_last` /
  `list_patches` / `commit_manifest` (pila en disco, reconstrucción byte a byte); `ternary_survival`. Criterio de salida
  del texto externo ("edición < 2 000 parámetros con placebo, sellada y reconstruible") **cumplido en la parte mecánica**
  (Exp 8 reproducido byte a byte por el op; A→B→rollback = A por hash; base + parches = final) y **no en la de
  conducta**: no hay sellado de una edición de columna propia. Eso es un experimento, no una versión (hueco 17 / 21).
- **0.9 "descubrimiento + fiabilidad" (propuesta externa, no empezada):** `probe_columns` / `probe_neurons` /
  `rank_candidates` con placebo y held-out automáticos; `discrete_edit` (solo con objetivo acoplado, §45.24); selección
  de tensores con comodines; batería de preservación en todo sellado (hueco 19); composición de 10-30 parches;
  protocolo multi-familia (ya: Qwen, Phi, Llama). Corrección nuestra al texto: "concluir" **no** depende de un humano o
  frontier LLM (la dirección se lee de la base con un procedimiento fijo); el descubrimiento de locus solo tiene sentido
  para fenómenos con locus disperso (bucles de la 0.8B), no para "concluir" (§43.23, densa).
- **1.0 "programar el espacio de pesos" (propuesta externa):** las tres condiciones del texto: localización +
  descubrimiento automático con placebo y sellado; composición fiable; **al menos un caso prerregistrado de creación de
  capacidad nueva** (no activación ni transferencia) que pase todos los controles. Nuestro registro dice que la tercera
  es la que nadie tiene (H6/H7/H9, Naik, Ok & Lee); hasta entonces, 0.9x. De acuerdo con el texto en eso.
  Nota 18-nov: el mapa "descripción → ΔW" que los textos de 0.9/1.0 dejaban a un LLM externo existe ya como modelo
  entrenado (Cohen & Shalev, Qwen3.5-2B, 59/75 bancos arriba frente a la base con el mismo párrafo en el prompt, lista
  de lectura del README); lo que escribe son hábitos (sesgo de posición / etiqueta), no conocimiento, y daña con el
  razonamiento activado (MATH-500 22,8 → 10,5). No cambia la condición tercera: sigue sin haber creación.

### 4.0quinquies ESTADO 2026-11-09 (sesión windows, Claude Code) — RESUMIR AQUÍ si se corta

Dirección del driver (2026-11-08): partir del par base → mejorado, buscar diferencias reutilizables, solo pruebas de
minutos, y llegar a algo **concreto y demostrable** (comparado con `areu01or00/qwen0.8B-wsp`, que sí lo tiene).
Detalle y cifras: results.md §43, findings F49-F51. Métrica única nueva: **reward IWIBench = gain × retention**
(`lab/probes/close_probe/reward.py --all`; no-op = 0).

**Lo que funciona (resultado concreto):**
- Jackrong (fine-tune de rango bajo) → `delta_to_lora` r16 ×0.5, 87 MB, sobre la base sin tocar: MATH atascados 1→14/16
  (reward 0.867, más que MiMo completo 0.733), GSM8K 3→18/28 (0.600), HumanEval 20→19/20. **No borrar
  `hf_cache/dp_keep_dsv4_distill`: es el donante de la demo.**
- Demo `demos/math_transplant/` (README, `demo.py`, `programs/transplant_jackrong_math.wspl`): cifras del adaptador de
  laboratorio; confirmado con la salida exacta del op (30/36, 37/48, reward 0.800 / 0.560).

**Lo que no:** MiMo (fine-tune completo, Δ difuso: r512 guarda 45 % de energía) no cabe en ningún LoRA (≤4/16).
Destilación de conducta de MiMo r16 (1 pasada, 93 respuestas): reward 0.213 MATH / 0.467 GSM8K.

**En cola (un trabajo de GPU a la vez; logs en `lab/runs/close_probe/distill/`):**

| # | Cadena | Qué mide | Estado |
|---|---|---|---|
| 1 | `chain3.sh` | Destilación MiMo ronda 2: 171 respuestas (78 nuevas), r16 MLP, 1 pasada | HECHO: MATH 24/36, GSM8K 41/48, reward 0.400 / 0.720 (F52) |
| 2 | `chain_cf5.sh` | Ajuste en forma cerrada (idea WSP/MEMIT, sin gradientes): `down_proj` de cada capa sigue el residual de MiMo → LoRA r256 (`cf_distill.py`) | HECHO (5.º intento): MATH 17/36, GSM8K 25/48, reward 0.267 / 0.233 (F53) |
| 3 | `chain_demo.sh` + `chain_demo2.sh` | Op `delta_to_lora` exacto sobre Jackrong → demo + eval completa ×0.5 | HECHO: 30/36, 37/48, reward 0.800 / 0.560; lado a lado base 0/3, adaptador 3/3. README confirmado |
| 4 | `chain_self.sh` | **Sin donante** (STaR, 1 ronda voraz) | HECHO, NO FUNCIONA: 8/36, 15/48, no distinguible de la base (F52) |
| 5 | `chain_r3.sh` | Destilación MiMo ronda 3: últimos 150 ítems de MATH-500 (se agota) → r16 MLP sobre rondas 1+2+3. Lanzada 06:35 | HECHO: 27/36, 41/48 (r2: 24, 41); vs r2 MATH 4/1 p = 0.375, GSM8K igual → **se aplana**, no se sigue (§43.10) |
| 6 | `chain_cf6.sh` | Forma cerrada en dos escrituras por capa: salida de atención (`o_proj` / `linear_attn.out_proj`) y luego `down_proj`; mismos datos que cf5 → aísla la escritura extra (`cf_distill.py --targets attn,down`) | HECHO, NO MEJORA: 15/36, 26/48 (cf5: 17, 25) → techo del ajuste lineal capa a capa; **vía sin gradientes para conductas cerrada** (§43.10) |
| 7 | `chain_placebo.sh` | Placebo de cf5: mismo rango y norma de Frobenius por `down_proj`, direcciones aleatorias (`placebo_lora.py`, test) → solo evaluación. Descarta "cualquier cambio de ese tamaño hace cerrar" | HECHO: 10/36, 14/48; vs base no significativo (p 0.13 / 0.23) pero algo inespecífico; cf5 le gana (p 0.039 / 0.003) → leer cf5 frente al placebo (§43.10) |

Resumen 2026-11-09: tres vías transfieren conducta con medida significativa (pesos de rango bajo de Jackrong; destilar
respuestas de MiMo; forma cerrada sin gradientes). Sin donante, una ronda voraz no.

**Veredicto 2026-11-09 ~09:10 (cadenas 5–7 cerradas):** destilación sigue subiendo (r3: MATH 0.533, GSM8K 0.720 — solo
gana en MATH; la curva de datos manda → siguiente fuente de datos con muestreo por ítem). La forma cerrada extra de
atención (cf6) no aporta sobre cf5 → la vía de gradientes queda como la buena para subir el techo. El placebo de cf5
queda por debajo (3/16 vs 6/16) → señal cf5 confirmada, ya queda descartada la explicación "cualquier LoRA de esa
norma hace cerrar". Con esto cierra también la pregunta abierta de las decisiones del bloque anterior por ambos lados.
Donante descargado y verificado (`get_leo.done`), cadena donor2 lista para arrancar en cuanto el placebo cierre (~10 min, GSM8K en curso). Todo está en rieles. Disco: 75 GB libres.
**Cerrado 2026-11-09 10:33 (donor2, criterio de éxito del op de trasplante): CUMPLE.** Segundo donante
`LeoZotos/Qwen3.5-9B_math_grpo@bc9e0186`: `energy.json` dio veredicto **"unlikely"** (kept_weighted_at_16 = 0.0752, Δ
difuso) y el resultado confirmó la predicción: el adaptador r16 no hace nada (MATH 2/16 reward 0.040, GSM8K 6/28
0.060) y ni siquiera el donante COMPLETO en Q6_K suma (2/16, 8/28: 0.053/0.133 — el donante es débil, su delta no
representa una capacidad transferible). Second donor evaluado, el veredicto de energía ACIERTA por el lado negativo.
**Corrección (2026-11-09, results §43.11):** esas cifras son de un fast_eval de 16/28 ítems. Con la medida de §43.8
(36 + 48 ítems) el donante completo SÍ mejora GSM8K (9 → 21/48, McNemar 16/4, p = 0.012); el adaptador r16 (15/48) no
se distingue ni de la base (p = 0.21) ni del donante (p = 0.15). El veredicto "unlikely" es coherente, pero la prueba
es débil con este n: no separa "transfiere la mitad" de "no transfiere".
El criterio de éxito queda demostrado en ambos lados (Jackrong: verdict funciona; Leo: improbable→no hace nada) y ya
confirma el dato de fondo: las capacidades transferibles por este op son las de rango bajo. Este op es el producto.
Se anota y cierra; viene el experimento único 4.0sexto.
**mimo_verify (2026-11-11 07:52, re-evaluación fresca sin tocar nada):** `distill3_mimo_r16` (trasplante de
conducta MiMo→base) reproduce en servidor limpio: GSM8K 22/28 reward 0.760, MATH 10/16 reward 0.600, retención
1.00 — y el op nativo sobre el delta COMPLETO de MiMo (`mimo_r64`, delta_to_lora r64) confirma "no cabe": MATH
1/16 (0.000), GSM8K 0.213. Ambos veredictos del op siguen siendo ciertos dos días después
(`lab/runs/close_probe/distill/mimo_verify.log`); cadena endurecida con gate GPU por memoria+utilidad
(tras el crash de contención del 9-nov).
### 4.0sexto PRIORIDAD (decisión del driver, 2026-11-09 ~09:40): UN SOLO EXPERIMENTO — vector de tarea + SVD selectivo en el 0.8B

Cambio de dirección: no se abren ni retoman más líneas hasta veredicto (dspine, subespacios, Behavior Extraction y
demás quedan congelados; las cadenas en vuelo terminan y se anotan). Hipótesis y criterios preregistrados en
`lab/probes/taskvec_mult/PREREG.md`: entrenar el propio donante (multiplicaciones, full-FT bf16 sobre
`hf_cache/qwen35-08b-hf`), ΔW = B − A, y comprobar si UNA SELECCIÓN ESPECTRAL del ΔW recupera ≥90% de la mejora con
≤10% de los parámetros modificados (r ∈ {8,16,64,256} vía op `delta_to_lora` del runtime WSPLang 0.7.0
(`engine/wsplang.py` __version__ = 0.7.0; el doc WSP-LANG.md conserva la spec 0.1 como referencia)), sin romper general (gsm8k/math s10,
retención ≥0.90) y con placebo norm-matched fracasando (R3). Cadena automática reanudable:
`bash lab/probes/taskvec_mult/chain_taskvec.sh` (espera a que donor2 libere la GPU; un server a la vez).
Si falla, el resultado es la curva recovery(params_frac) + el espectro de energía: eso decide si la cirugía selectiva
sirve o la generación con gradientes es la única vía para capacidades.

**Escribir una capacidad vs escribir un dato (2026-11-09, results §43.9):** la propuesta externa "usar la escritura
de WSP para una mejora matemática y comprobarla en preguntas no usadas" ya está hecha (cf5: 6→17/36, 9→25/48,
significativo). Diferencias con el WSP original: el objetivo R sale de un profesor (MiMo), no de una respuesta
escrita; la conducta ocupa las 32 capas, no 5 tensores; down_proj solo tiene techo (≤ 20 % explicado desde la capa 9).

**Decisiones según resultado:** si la ronda 3 sube otra vez → la curva de datos manda; siguiente fuente de datos sería
generar con muestreo (varias respuestas por ítem) porque MATH-500 se agota. Si cf6 sube claramente sobre cf5 → probar
la forma cerrada en todas las matrices lineales (q/k/v, gate/up) con el mismo esquema secuencial; si no sube → el
techo no es de qué matriz se escribe sino del ajuste lineal capa a capa, y la vía de gradientes queda como la buena.

**Otras propuestas (no lanzadas):** exporte de mayor rango de cf; autodestilación con muestreo (varias respuestas por
ítem, quedarse con las cortas). Opcional: un editor en IWIBench (licencia de Gemma 3 1B y API key del driver).

**Disco (2026-11-09):** C: llegó a 157 MB libres; con OK del driver se borraron `own_q6k/mimo_a05|a025-Q6_K.gguf` y
los LoRA fallidos `close_lora/mimox_r512`, `mimox_mlp_r512`, `mimox_mlp_r256` (+ .gguf): 22 GB libres.

**Revisado 2026-11-09 (no se adopta):** `khordoo/dusty-wsp` (8M: nombre por edición de rango 2 sí, actitud por
contraste rango 1 no, 0/48; rigor bueno; aporta la idea del placebo y del término de protección); Jerry Liu / ActAdd
(ya probado: vector de control MiMo 6→15/36, por debajo de cf5); Cadence (`muellerberndt/cadence`, red recurrente por
equilibrio + recompensa, sin LLM: otro paradigma, sin relación con editar pesos de un LLM).

**Revisado 2026-11-09 (steering/control vectors — NO se adopta, fuera de la prioridad 4.0sexto):** la familia
EvilQwen (lyramakesmusic/neuron-explorer, dahara1/EvilQwen-control-vectors, metrovoc/neuron-steering,
occcat/qwen35-evil-neuron, shmuelamar/evil-qwen) y generadores genéricos (vgel/repeng + cvector-generator nativo de
llama.cpp con --control-vector-scaled, IBM/activation-steering, jukofyork/creative-writing-v3, aneoncore/gemma-cv).
Ya medido aquí: control vectors sobre MiMo (cvec_inc 0.107-0.267, cvec_mimo 0.000) por debajo o igual que cf5 y muy
por debajo del trasplante Jackrong (0.800); el steering por neuronas sueltas es "push" lineal por activación, no une
pesos, y su señal es de conducta/estilo (catalogables como los cvec). Si algún día se hace un reto de localización
fina de neuronas (tipo reto WSP-40 de "dosis-neurona con dose-response"), neuron-explorer + repeng son las piezas
RFC que ahorrarían scripts propios. Hoy úsalos solo como referencia; no se abren líneas.

**Revisado y descartado (2026-11-08):** `areu01or00/qwen0.8B-wsp` (MEMIT de hechos; útil solo la resolución en forma
cerrada; su resultado cae a 0/5 al comprobar con pesos bf16 guardados); thePM_001/AEP (promocional, sin código de
pesos); "MIT 90 % de pesos sobra" (lottery ticket 2018, no aplica a LLMs a ese nivel); AbridgeKV (comprime caché, no
acorta el razonamiento); Terminal-RSI de Tencent (iteración experta → origen de la cadena 4).

**Cerrado por el driver (2026-11-09 ~17:05): taskvec_mult SIN entrenamiento.** La producción queda cancelada: la GPU
12GB está ocupada el día entero por otra sesión de agente (chain_happy/chain_heretic, llama-server :8095, 7.5-9GB
VRAM, 93% util) — el full-FT iba a 45 min por 100 pasos (50× lento) y murió a las 16:53; y la regla nueva es
"pruebas ≤10 min". Datos ya conseguidos (quedan en `lab/runs/taskvec_mult/`): base 0.8B 0/200 en mult-test
(capacidad ausente; `fast/base_mult.json`), data sellada generada (7000/64/200, rng fijo). Lo que sobrevive si se
retoma: chain_taskvec.sh es reanudable por marcadores y el protocolo en dos fases (criba mult barata → batería solo
para el ganador) ya reduce cada prueba a ≤10 min; el bloqueo real es la GPU compartida, no el diseño. Sin entrenar
quedan los donantes EXISTENTES como vía del op (Jackrong 0.800 demostrado; Leo "unlikely" acertado).

**Forense 27B verificado con el driver (2026-11-09 ~20:15): concept27b blind test PASADO en estructura, FAILED en semántica.**
Sobre los pesos públicos de ConceptCountry/qwen-concept-27b (la edición sin gradiente de 9 down_prof alternadas
32-48 de Qwen3.8-27B: GPQA +4.3, LCB +13.0, tokens −27-54%, placebo norm-matched = 0 — paper + código Apache-2.0 +
pesos públicos): `step model_report` (rows=128, rangos HTTP, CPU) instinto, con predicción sellada previa
(`lab/runs/concept27b_forensic/sealed_prediction.md`), y el informe lo clavo: layers 32-48 (9 touched),
mlp.down_proj.weight único, rank1/tensor, method=directional_ablation → Jaccard 1.0 vs receta publicada. Falso
positivo declarado: el "usable" lo va de decensoring (la firma estructural de abliteración coincide; la dirección
aquí es de conducta) → lección J4: modelo_report orienta la estructura de la verdad, no las intenciones. Herramienta
reparada en la correrida: `hf_files` descubre checkpoints en subfolder-variante (bf16/) y `model_report` admite
`base=` sin `hf:` varado (401). Veredicto y tabla en `lab/runs/concept27b_forensic/verdict.md`. Este caso pasa a ser
el caso J4 de segunda familia (Qwen3.8-27B) con habrá znaka conocida.

**Revisado 2026-11-09 (mapa del campo): survey "A Survey of Weight Space Learning" (arXiv 2603.10090,
Han/Wang/.../Borth/Maron, mar-2026; awesome-list Zehong-Wang/Awesome-Weight-Space-Learning).** Taxonomía
WSU (geometría/simetrías) / WSR (embeddings de pesos) / WSG (generación). Nuestro programa ya vive en las
tres vías sin gap crítico: WSU = spectral delta/symmetries (ops `permute_align`, `rosetta_align`,
`vicreg_preserve`, `jepa_steer` ya llevan los nombres de la escuela Borth/Maron), WSR = `sig_*.pt` +
`model_report`/atlas (= su "model retrieval"), WSG = delta_to_lora/producto trasplante + imprint/NanoWSP
(= su "conditional generation"/"data-free reconstruction"). HUECO CONFIRMADO: su sección "Model Editing"
solo tiene hypernets de imagen (StyleGAN); el WSP de LLMs (rikiyat blog, Gribben, ConceptCountry 27B,
nathanrs LP) NO está indexado — oportunidad de PR al awesome-list cuando haya veredicto del experimento
único (outreach, no línea de investigación). Útil también como fuente de evaluaciones estándar
("Model Zoo" benchmark section) si algún día se compara con el resto del campo.
Outreach iniciado: respuesta de una línea al post del survey (2026-11-09) señalando el hueco "Model Editing"
para LLMs reales — pendiente de veredicto del experimento único para el PR con datos objetivos.

**Revisado 2026-11-09 (sin ejecutar; candidato a primitiva): nathanrs/weight-space-lp + blog (nathan.rs,
9-nov-2026).** Sobre la receta de Astra del paper CSAIL (rank-1 ΔW=u·vᵀ sobre down_proj L15/L19 del 0.8B,
v elegida por ~28 pases de prueba en ~8 h): demostrar que ELEGIR v ES UN PROGRAMA LINEAL (v·h_t ≤ −δ en
tokens de bucle, |v·h_t| ≤ ε en productivos, min ‖v‖₁ con holguras; solver PDHG ~1 min vs LP-HiGHS 20 min)
→ 8 columnas por capa, 8× menos pesos que Astra, resultados dentro del ruido con su u (GSM8K 69.6 vs 68.2)
y ~93% con u heurística sin agente. Dos hallazgos que CONFIRMAN lo nuestro de forma independiente:
(1) "un steering vector hace el mismo trabajo" — el empuje es casi constante por token (89% tokens activos,
ventana 0.5-2× estrecha): enlaza con la línea cvec/loop del repo; (2) "la edición quita obstáculos, no añade
habilidades" (Gemma 270M no mejora). Huecos: sin holdout/OOD explícito, no publica pesos, todo del 0.8B.
VERIFICACIÓN BARATA SUGERIDA (si se retoma): su PDHG contra nuestro harness exp8-replica 0.8B (30-45 min).
Candidato directo a primitiva WSPLang: `lp_select_v` (u + etiquetas de conducta → columnas/escala por LP,
determinista, sustituye el buscar-y-escalar) — familia forma-cerrada (cf_distill). Anotado; no adoptado.

**Revisado 2026-11-16 (sin ejecutar): AHA, Khamis / Tutunov / Bou Ammar (haithamb.github.io/aha, código
github.com/Eppy-EpHard/AHA, MIT, prerregistros en docs/).** Cierra el hueco de Barry: la u ya no viene del agente
sino de pares emparejados del propio modelo (rebobinar una traza en bucle 8 tokens antes del inicio del bucle,
muestrear 8 continuaciones, emparejar la que antes entra en bucle con la productiva más larga, diferencia de medias
del residual en tokens 64-224; 228 pares de 300 prefijos), v por el LP de Barry sin cambios (8 columnas por capa),
capas por tasa de acierto del LP en reserva (resultado: da igual qué capas, < 1,6 puntos). 0.8B a 32k: GSM8K 14,0 →
71,2, MATH-500 9,8 → 51,8, IFEval 19,6 → 62,7 (nunca visto, sin matemáticas); 2B: 75,8 → 88,4, 69,6 → 79,6, 61,4 →
77,1. Construcción 22 min en una 4090. Confirma de nuevo lo nuestro: (1) el empuje casi constante gana — hacerlo más
condicional (objetivos por token, ε 0,25, 10× el salto) empeora; (2) mejor separabilidad (Fisher, AUC 0,953) → peor
edición (21,9 vs 64,1): el oráculo es la conducta, no la métrica intermedia; (3) techo = tasa de corte de la base,
"quita un obstáculo, no añade nada". Huecos: sin placebo de misma norma propio (cita el de Barry), una familia, los
números del 0.8B vienen de la primera construcción (dirección mixta, capas del agente), no determinismo entre
máquinas (base 9,8 aquí / 7,0 en la de Barry). Relación con lo nuestro: misma primitiva que `compile_control_vector`
(rango 1 en `down_proj`, sin gradientes); nuestra v es ridge (empuje constante, G0) y la suya LP (condicional):
es la "intervención condicional" de la revisión externa del 15-nov, ya hecha fuera y con sus límites medidos. Su
receta de pares (rebobinar y remuestrear) es un segundo modo de leer la dirección, distinto de nuestro contraste por
posición dentro de la traza (últimos 48 tokens antes de `</think>`); comparar ambas u en el 9B sería un experimento
corto si se retoma la fila E. Anotado; no adoptado.

**Revisado 2026-11-16 (sin ejecutar): Alapan Chaudhuri, hilo en X del 14-nov ("A model's weights keep a record of its
own training"; sin paper ni código, "los problemas —embeddings atados, LoRA solo en atención— para otra vez").** Lectura,
no escritura: la huella de AdamW en la matriz de embeddings de entrada. Fila de token nunca visto: no se mueve (bit a
bit sin weight decay); token visto en un solo paso: la fila se mueve ≈ 31,8 × lr de ese paso en casi todas las
coordenadas (Adam sin historia normaliza el gradiente a su signo) → sello de tiempo; fila nunca tocada con weight
decay: encoge (1 − lr·wd) por paso, exacto en fp32 → la planificación se reproduce bit a bit. Afirma: lista de tokens
exacta (39 663 / 39 663; Qwen2.5-7B 50 180 / 50 180), tipo de planificación, pasos y calentamiento en 15/15
fine-tunes, lr pico al 0,01 %, 3 121 de 4 000 documentos en su paso exacto, 38/40 documentos intercambiados
detectados, un fine-tune público ajeno reproducido bit a bit en 25 463 296 pesos (un paso de desfase: solo coinciden
los 187 ceros), pertenencia 64 % con cero falsas alarmas (test estándar 0,5 %). Casos públicos: OLMo 2 SFT con 20 341
filas sin mover (el desajuste de tokenizador que AI2 corrigió), Qwen2.5-Instruct toca 4 de 22 tokens de control en
todos los tamaños, Pythia-1B entrenado a 2,5e-4 y no al 3,0e-4 de la tarjeta. **Comprobado por nosotros** (dos
fuentes): `pythia-1b.yml` dice `lr 0.00025, min_lr 0.000025, cosine`; la tabla de la tarjeta HF dice 3,0 × 10⁻⁴. El
resto no es comprobable sin código. Relación con lo nuestro: (1) es T7 por el otro lado — lo que se lee exacto de los
pesos es la aritmética del optimizador, no la conducta; nuestras escrituras en forma cerrada no dejan ninguna de esas
marcas, lo que las distingue de un fine-tune; (2) las filas que no pertenecen a ningún token son una referencia sin
base dentro del propio checkpoint, justo lo que le falta a `implant_detect` sin base (T8); (3) nuestro h5_plan.md
archivó las filas de embedding más cambiadas de MiMo como "tokens raros: ruido"; por este mecanismo son los sellos de
tiempo. Sonda barata posible (CPU, minutos, sin GPU): embeddings de Jackrong y MiMo menos la base — cuántas filas
exactamente cero, cuántas con |Δ| casi constante por fila (histograma de la desviación relativa por fila), y si las
constantes se agrupan en pocos valores (pasos). Predicción antes de correr. Anotado; no adoptado.

**Revisado 2026-11-16 (sin ejecutar): Kocabay (Poindexter Labs), "Weight-Space Reading", alphaXiv 13-nov, código
github.com/suayptalha/wsr (Apache 2.0), arXiv pendiente.** La mitad "leer" de WSP medida como debe: lectores LLM en
sandbox ven los pesos de un objetivo y una edición quirúrgica (escalar bloque, filas de vocabulario, quitar dirección,
ruido de norma igualada, ganancias de norma, controles no-op) y predicen arriba / abajo / igual en cinco conductas
(longitud de pensamiento, matemáticas, opción múltiple, adulación, rechazo); la verdad es el modelo editado frente a
cinco semillas de la base (Welch p < 0,01 + efecto mínimo). Tres rondas prerregistradas en Qwen3.8-27B, Qwen3.5-9B,
Muse-Glimmer-30B. Resultado: en ediciones sutiles, 27B leyendo sus propios pesos 0,730 de exactitud balanceada frente a
0,578 con descripción textual (+0,152, IC [+0,056, +0,256]; 10 ediciones con cambio, un par de cuatro significativo);
recall 0,278 → 0,667, especificidad 0,878 → 0,793. Lo que los autores ponen delante: (1) las ediciones destructivas
miden detección de daño (Muse lee las de 27B igual que 27B, 0,594 vs 0,593); (2) sin ventaja de autolectura (el
contraste cruzado incluye cero en las dos rondas); (3) en Muse-30B ninguna de 40 ediciones (6 no-op) cambió nada
(su RMSNorm tras el sub-bloque cancela el escalado uniforme) y los lectores predijeron cambio en 53-88 %, Muse sobre
sí mismo 85 %. Una corrida por celda, sin corrección múltiple, intervalos "optimistas" según ellos. Relación con lo
nuestro: es T6/T7 dicho desde fuera y con números — leer pesos añade algo medible solo frente a adivinar, ediciones
inertes y arquitectura; la conducta sigue siendo el oráculo (su protocolo la necesita para puntuar). Los falsos
positivos sobre ediciones inertes son el placebo de misma norma del lado del lector. El caso Muse es nuestra lección
de §45.3 (la fila de norma) a escala de arquitectura: antes de compilar en una familia nueva, comprobar dónde está la
norma respecto a `down_proj`. Nuestro forense ciego (§43.20: sitio exacto, rango y efecto no) encaja con su cuadro.
Su harness sirve para una cosa concreta si se retoma la lectura: pasar nuestras ediciones (vector compilado, placebo
compilado, trasplante) por un lector y ver si distingue el placebo del real sin correr nada. Anotado; no adoptado.

**Revisado y VERIFICADO 2026-11-09 (referencia externa, no se adopta por la prioridad única): HypaNet
(github.com/Hypabolic/HypaNet + 2 posts matthewgribben.com, mismo autor matt-gribben, repo creado 11-05,
último commit 11-09).** Fable(claude-fable-5.1) escribe pesos desde spec sin entrenar: detector de bucles de
agentes 2.1M par v0.3 macro-F1 0.957 sealed / 0.908 OOD vs el MISMO arqu entrenado con 223,930 labels
0.923/0.488 (34.5% falsas alarmas OOD vs 6.8%); v0.4 edición rank-1 de neuronas SwiGLU "silenciosas"
sobre Qwen3.5-0.8B (10.240/752M entradas): 0.419 (+0.196 sobre base), techo bajo = mismo veredicto que
nuestra serie E1-E5/cf6 (ganchos locales no traguen capacidades); v0.5 esc das 0.750 en 4 familias OOD
no vistas. Comprobación de procedencia: sin commits future-dated (alarma de fechas 10/11-nov descartada;
README sin fechas). Importable sin abrir líneas (salvaguardas de evaluación): (1) generador OOD escrito
por un agente INDEPENDIENTE como juez; (2) splits sellados con hash y evaluador que se niega a puntuar
dos veces; (3) CIRCUITS.md — documentación por parte del modelo escrito (nuestro decomp usa manifiestos
afines). Su ruta "C transferencia entre modelos" la cubre el nuestro `delta_to_lora` (0.867 Jackrong).

### 4.0quater ESTADO 2026-11-07 (sesión windows, Claude Code) — RESUMIR AQUÍ si se corta

Rama `feat/wsp-synthesis` = `main` = 8649b8e, todo subido (GitHub Pages publica desde `main:/docs`). Detalle y cifras en results.md §36-§38 y `lab/probes/delta_patterns/findings.md` (F1-F26).

**Punto de reanudación (2026-11-07, actualizado tras terminar el benchmark):**
1. **Nada en marcha.** El benchmark de la base Qwen3.5-9B Q6_K terminó: GSM8K 60/100 y MATH 24/50, frente a MiMo
   93 y 34.
2. **Informe MiMo vs base: hecho** (results.md §39). La ventaja de MiMo es sobre todo terminar dentro del tope de
   8192 tokens: cuando los dos terminan, 58 frente a 60 y 20 frente a 20. Siguiente prueba: los ítems cortados de
   la base con tope de 32k.
3. **Hecho 2026-11-06/07:**
   - lector local sin mmap (a719b01);
   - firma dsv4_heretic;
   - corrección del cast F32→BF16 (F26, 783b14a);
   - auditoría del README (e7e178a) y de docs/portal (8649b8e).
4. **Abierto:**
   - por qué cambia `A_log` en las capas 6 y 14 de mimo, fara, neohorse y tmax (F26);
   - 27B TURBO a ciegas — HECHO y verificado (ver §4.0quater, abajo);   - H4 causal;
   - borrar a mano `hf_cache/dp_keep_dsv4_distill`.

| # | Tarea | Estado |
|---|---|---|
| A | **Comparar TwIL-8B (Q4_K_M) con MiMo-9B (Q6_K)**: `lab/probes/model_compare/eval.py <name> <port>`, GSM8K 100 + MATH-500 50, greedy, tope 8192 tokens, llama-server CUDA (`C:\Users\Anto\llamacpp\bin`) sobre los blobs de ollama, `-c 24576 -np 2 -fa on --jinja` | HECHO: TwIL GSM8K 96 %, MATH 88 %; MiMo 93 %, 68 % (19 cortes por razonar largo, no bucles). results.md §37 |
| B | **`engine/weight_diff.py`**: diff tensor a tensor sin cargar modelos enteros; lector local (todos los shards) y lector por rangos HTTP (HF, sin disco); rel_delta, coseno, espectro de ΔW (energy_top1, stable_rank), filas del embedding, totales por familia y capa. Op `diff` de WSPLang usa esto (antes miraba solo el primer shard y cargaba todo en RAM). Tests `tests/test_weight_diff.py` (14); suite 291 OK | HECHO, sin commit |
| C | **Qué cambia un post-entrenamiento (informe riguroso).** Plan prerregistrado: `lab/probes/delta_patterns/plan.md` (H1 dónde, H2 forma, H3 dirección, H4 trasplante; controles: abliteración = control positivo del método, Nyx-RP = control negativo, nulo entre capas distintas, alineación con W). Modelos sobre Qwen3.5-9B: MiMo, NeoHorse, abliterated, tmax (RL), Fara, Nyx-RP; y Base→9B oficial. Pipeline `run.py pipeline` (log `lab/runs/delta_patterns_pipeline.log`): descarga a `hf_cache/_dp_*`, stats, check numpy, firma `sig_<name>.pt` (16 direcciones + count-sketch), borra la descarga. Reanudable (`sig_<name>.done`). Después: análisis de pares desde firmas + informe. Controles añadidos tras F15 (findings F16, marcados como posteriores al plan): `tencent/WeMM-Embedding-9B` (fine-tune completo, otro objetivo) y `axiomofmind/Angry-Claudius-9B` (degradación deliberada, LoRA en todas las lineales). Orden de cola: official_post → wemm_embed → angry_claudius → dsv4_distill (Jackrong, LoRA-like, se conserva en `hf_cache/dp_keep_dsv4_distill`, borrar a mano al final) → dsv4_heretic (ARA capas 9-24 documentadas: verdad conocida para el forense, F17) → 27B TURBO (espera `sig_dsv4_heretic.done`). Hallazgos F1-F16 en `lab/probes/delta_patterns/findings.md`. | EN CURSO (MiMo §38 hecho) |
| D | De diff a causa: trasplantes parciales (base + Δ de una familia/capas) y medir qué comportamiento trae cada parte | tras C |
| E | Réplica exp. 8 en Qwen3.5-0.8B con controles (edición aleatoria, decodificación). Diseño: GSM8K con tope 8192 (en los textos de Astra: base 12.5 %, p50c 31 %); MATH-500 no sirve con ese tope (p50c mediana 24k tokens). Bloqueo: HF transformers sin `fla` va <70 tok/s y llena los 12 GB; probar llama-server (presence penalty nativo) o batch menor | PAUSADO, sin criterio escrito aún |
| F | Auditoría punto 3: permute_align, jepa_steer, mimo_head.py | pendiente |
| G | `engine/comparative_drift.py`: `compute_architectural_drift` devuelve un JSON cacheado de otro par de modelos sin mirar los argumentos; `compute_spectral_delta` ignora el target si no es GGUF; `decode_tensor_weights` carga el shard entero por tensor. Pasarlo a `weight_diff` | pendiente |
| I | **`step model_report`**: informe rápido de qué cambia un modelo frente a su base y qué es aprovechable. Huella por **bloques de filas** (64 filas de cada matriz y capa por rangos HTTP, ~200-350 MB por modelo 9B) → método (completo / LoRA y módulos / abliteración-ARA y capas), perfil, familia del atlas; ficha HF y cabeceras. Código `engine/model_report.py`, tests `tests/test_model_report.py` con modelos sintéticos de receta exacta; validación con casos reales de receta documentada (abliterated, heretic ARA 9-24) y concordancia con las estadísticas completas (segundo método). | HECHO v1: op `step model_report`, 6/6 casos conocidos, 21-48 s por modelo 9B remoto (F18-F19). Siguiente: probar en modelos nuevos, añadir dirección compartida del atlas (H3) por tensor al apartado "aprovechable" |
| H | **Op `subspace_transfer` (WSPLang)**: W' = W + α·P_S(W_fuente − W_base) por tensor, con S = base de una firma (`sig:<ruta>`), el subespacio compartido de dos firmas (`shared:<a>,<b>`) o aleatorio (`random`, el control). Proyección por el lado pequeño (flujo residual). Write guard, presupuestos, tensores protegidos, procedencia `synthetic_transfer` con fuentes. Código `engine/subspace_ops.py`, tests `tests/test_subspace_transfer.py`. Uso previsto: H4 (base + ΔMiMo en el subespacio compartido con NeoHorse, frente a subespacio aleatorio de igual dimensión, frente a ΔMiMo completo). Falta para evaluar el 9B: conversión a GGUF (`convert_hf_to_gguf.py` de llama.cpp) | EN CURSO (tests escritos) |
| J | **Análisis de cualquier LLM, no solo Qwen** (pedido 2026-11-06). Hoy: las matemáticas del delta son genéricas, pero los nombres (`q_proj`/`o_proj`/`down_proj`/`layers.N`), `RESIDUAL_WRITERS`, `text_model_name` (multimodal de Qwen3.5) y los umbrales (H3 ×3, `classify`, atlas) son de la familia Llama/Qwen y están calibrados solo en Qwen3.5-9B. Pasos por valor: **J1** nombres canónicos por arquitectura (GPT-NeoX, Falcon, Phi-2/3 fusionados, Mixtral `w1/w2/w3`, multimodales `language_model.*` y torres de visión), para que `family`, `tensor_kind`, `layer_of` y `RESIDUAL_WRITERS` funcionen sin cambios. **J2** lectura FP8 (`F8_E4M3` con escalas por bloque) y GGUF. **J3** MoE con expertos fusionados en 3D (por experto, muestreado). **J4** calibrar en una segunda familia con verdad conocida (Llama-3 base frente a abliterado y frente a fine-tune) antes de fiarse de `model_report` fuera de Qwen | J1 HECHO (079bb52: nombres canónicos NeoX, Falcon, Phi-2, Mixtral, multimodales; tests en test_weight_diff/test_model_report). Siguiente J2 |

Ideas del driver (2026-11-06), por evaluar:
- **Atlas de Δ (dataset de mejoras):** muchos derivados de un mismo base (Qwen3.5-9B) con metadatos, comportamiento medido con un solo protocolo (`lab/probes/model_compare/eval.py`) y firma de pesos (`sig_<name>.pt`). Usos para WSPLang: priors de dónde/cuánto editar por tipo de mejora; base de direcciones de mejora repetidas (SVD de subespacios apilados, no medias de Δ: los Δ son casi ortogonales) → op tipo `apply_improvement_basis` con procedencia `synthetic_transfer`; relación rasgos del Δ ↔ ganancia. Condición: el piloto de 7 modelos (C) debe mostrar que las direcciones compartidas no las comparte también el control Nyx-RP; luego 15-20 modelos y trasplante H4 contra edición aleatoria de la misma norma.

- **Qwen3.8-27B TURBO — prueba forense ciega: CERRADA 2026-11-11 (P1 pass / P2 fail / P3 pass), verificado por segundo método con `turbo27b_verify2.py`: Jaccard 0.7895, energy_top1 0.338, k90 mediana 13 con 24/60>16 (exacto), Spearman por tipo 0.9286 — todo concuerda.** Predicción ciega commiteada en 98b3dfc ANTES de abrir sealed/ (predicción: rank-1 extra en escritores residuales desde capa 26, rango 26-63; rango medido 26-55 → pass con el final errado como se declaró; P2 fail: ARA reparte 90% de la energía en ~13 direcciones, no en 1). Plan y predicciones: `lab/probes/delta_patterns/plan_turbo27b.md`; verificación: `turbo27b/sealed/verify2.{md,json}`.
  - Modelos (BF16, 851 tensores de texto, mismas formas): base `Qwen/Qwen3.8-27B`; etapa 1 `trohrbaugh/Qwen3.8-27B-heretic-ara` (Heretic ARA, su ficha documenta capas 26-56 de 64, KL 0.0535, rechazos 99→0/100); final `DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NM-DAU` (fusión + Heretic + curación + razonamiento; receta no publicada; el GGUF popular `...-NEO-CODER-MAX-MTP-GGUF` es su cuantización).
  - Mejoras declaradas por el autor: ARC-C 0.591→0.735 (Nightmedia, modo instruct), "pensamiento 1/2-1/10 de tokens, mediana ~2/3 menos" (sin medición publicada).
  - Ejecución: `turbo27b.py` (una pasada por streaming, ~162 GB de red, sin disco; arranca solo cuando existe `lab/runs/delta_patterns/sig_dsv4_heretic.done`; log `lab/runs/delta_patterns_turbo27b.log`; reanudable).
  - Regla ciega: `lab/runs/delta_patterns/turbo27b/sealed/` (Δ heretic y Δ resto) NO se abre hasta escribir y subir la predicción hecha solo con `total/` (capas de la descensura, su rango, patrón del resto). Puntuación fijada en el plan (Jaccard ≥ 0.7 con 26-56, rango ±×2, Spearman ≥ 0.7).
  - Opcional, a decidir: prueba de tokens de pensamiento con los GGUF Q4_K_M (27B no cabe en 12 GB; 4-6 h).

- **Búsqueda con presupuesto para H4 (idea tomada de HKUDS/AgentPilot, 2026-11-06):** AgentPilot (MIT) usa un 9B como estratega que elige padre, dirección y cuándo parar, con KL-UCB o memoria de políticas, y mide en tareas no vistas (RSI Arena; declaran +22.2 pts AIME 24+25 y +24.5 pts Terminal-Bench 2.1 en 10 intentos, autoinformado; mejora programas/harness, no pesos; su 9B no es público). Para WSPLang: un `step search` que reparta las evaluaciones dev entre candidatos de `subspace_transfer` (familia, subespacio, k, α) con KL-UCB, y evalúe al final en test no visto, en lugar de una rejilla fija.

- **`step model_report` (petición del driver, 2026-11-06): WSPLang debe analizar un modelo muy rápido y dar un informe completo de lo usable y cómo.** Etapas: (1) ficha HF: base, licencia, método y mejoras declaradas; (2) compatibilidad por cabeceras con su base (segundos, sin descarga); (3) huella por muestreo HTTP de un tensor por tipo en pocas capas (1-3 min): método (fine-tune completo / LoRA y sus módulos y rango / abliteración-ARA y sus capas / merge), perfil dónde cambia, familia del atlas (agente / razonamiento / control); (4) qué es aprovechable con `subspace_transfer` (componentes con dirección compartida) y qué no (p. ej. β de DeltaNet), riesgos (descensura, licencia); (5) opcional, estadística y firma completas. Reglas de clasificación derivadas de F5, F9, F11, F15, F17 y **validadas con los modelos de receta conocida como casos etiquetados** (abliterated, Nyx-RP, MiMo, tmax, dsv4 distill/heretic); si clasifica mal un caso conocido, no se usa.

- **H4 causal: "identificar la cualidad de un subespacio, transferirlo y verificar que la rige" (driver, 2026-11-06).** Diseño: (1) cualidad nombrada antes de medir; (2) suficiencia (añadir P_S(Δ) a un modelo sin la cualidad → aparece) y necesidad (`project_out` del subespacio en el modelo que la tiene → desaparece); (3) controles: subespacio aleatorio de igual dimensión y norma, Δ completo como techo; (4) especificidad: doble disociación (subespacio A mueve la cualidad A y no la B, y viceversa); (5) dosis-respuesta α ∈ {0.25, 0.5, 1, 1.5}, monótona; (6) prerregistro y test no visto. **Primer caso propuesto: longitud de razonamiento con TwIL balanced vs verbose** (difieren en una sola etapa de RL que premia trazas cortas; cualidad benigna y medible: tokens de razonamiento, sin perder accuracy GSM8K/MATH). No usar la descensura como cualidad de prueba (produciría modelos sin salvaguardas). **Cofactores e interacciones (driver: "un subespacio puede estar relacionado con cosas fuera de él"):** diseño factorial 2×2 (base, +S, +C = resto del Δ fuera de S, +S+C; interacción si efecto(S+C) > efecto(S)+efecto(C)); lo mismo por capas (S en todas a la vez vs capa a capa); necesidad con redundancia (si la cualidad persiste al quitar S, quitar también S en capas vecinas antes de concluir); batería amplia de efectos secundarios (perplejidad general, otra tarea, formato/longitud, peticiones normales), todo lo que se mueva se registra; comprobación en activaciones (la proyección sobre S durante la tarea debe variar con la cualidad); conclusiones graduadas: suficiente / necesario / contribuye con C / sin efecto, nunca "S rige la cualidad" sin el factorial completo. Conversión a GGUF RESUELTA (2026-11-06, con permiso del driver): `C:\Users\Anto\llamacpp\convert-src` = checkout parcial de ggml-org/llama.cpp en el commit del build instalado (27b7a8a00: `convert_hf_to_gguf.py`, `conversion/`, `gguf-py/`); en Git Bash usar `MSYS_NO_PATHCONV=1` y rutas Windows. Prueba 0.8B → bf16: 28 s, tensores bit-exactos a safetensors (3 comprobados), llama-server responde. Pendiente para el 9B: bajar `config.json`/tokenizer a `hf_cache/qwen35-9b-hf` (la descarga solo trajo safetensors).

Notas de entorno (2026-11-06):
- **ollama no usa la GPU** desde al menos el 2026-11-02 (log: `inference compute ... library=cpu`), aunque existe `lib\ollama\cuda_v12`. Con ollama TwIL va a 7.5 tok/s; con llama-server CUDA a 47-55.
- **Disco C:** se borraron duplicados exactos (MiMo Q6_K de `llamacpp`, TwIL de `hf_cache/twil8b`) y los smoke tests `smoke_f32*`; después, con permiso, los 11 GGUF de `served/` (quedan sus `.manifest.json`), cachés HF de Qwen3.5-4B/TinyLlama/ggml-org, cachés pip/npm, instaladores y drivers de Descargas: 13 → 139.6 GB libres. `C:\Users\Anto\llamacpp\mimo-v2.6-distill-qwen-9b-Q6_K.gguf` (ruta por defecto en `engine/wsplang.py` y `engine/comparative_drift.py`) es ahora un **hardlink** al blob de ollama `sha256-ef96…`.
- No cargar dos modelos grandes a la vez: con ~32 GB de RAM Claude Code mata los trabajos en segundo plano.

### 4.0ter ESTADO CONSOLIDADO 2026-11-04 (sesión windows, opencode) — lo que cambió hoy

**Resultados soportados (commits bf42ecd, 32bc917, 5712402...):**
1. **exp8-replica (0.8B, Q6_K)**: control positivo replicado: dev 0/20→10/20, paired holdout 5%→70%, placebo norm-matched null. El edit del paper (down_proj δ = 64 vectores-per-neurona únicos, full-rank, 131,072 pesos) sobrevive la requant Q6_K. Op nueva `add-cols-vectors` en wsp.py.
2. **loop-fix del 9B (A/B con GPU RTX 3060)**: base vanilla 70% loops (14/20) → editado L01/L02 (**u honesto, p≤0.01**) 35% → placebo 65%. Señal causal; `keep` pendiente de holdout fresco + no-regresión.
3. **Auditoría anti-alucinación**: 5 claims sin soporte corregidos (L14 nulo → señal real L01/L02; u_critic_L16 es embedding-proxy sin activaciones; §15.3 sin run-artifact). WSPLang corregido: feasibility gate (ops no-implementadas RECHAZO antes "skipped" silencioso; backend GGUF guard para escritura; closure de artefactos; STUB_OPS marcados) + suite v8 (7 tests).
4. **Anatomía destilación v2**: la destilación retoca **GATES** (ssm_beta TODAS las GDN 14-19% + ffn_gate medios 15-17%; normas intactas 0.14%) y el drift es **ortogonal a los ejes semánticos** (share=baseline aleatoria en 12 tensores): la razón de ser no es direccional-estática sino comportamental — la ruta causal A/B es la válida (refuta E1).
5. **LAB M-0 (Training Trace → Surgery Compiler)**: cirugía ridge closed-form ≈ entrenamiento Adam (82% vs 86% holdout) con 1/8 de la norma de delta; placebo falla. Primer dato: tratamiento de capacidades lineales-changeable y compila sin gradiente.

**Objetivo del periodo (nuevo marco): "Training Trace → Weight Surgery Compiler"** — entrenar el paciente (NanoWSP-3 real re-iniciado, char-level TinyStories ~30-90min CPU), grabar traces (snapshots + exp_avg + loss), y compilar cirugías que reproduzcan el comportamiento sin gradientes (lab M-0→M-3). El pretraining es `pretrain_infra` (fuera de los experimentos, guard v7). Meta falsable de la semana: M-2 (mini-transformer + MEMIT: el hueco honesto entrenamiento-vs-cirugía).

**Pendiente inmediato (reordenado):**
| # | Tarea | Estado |
|---|---|---|
| A | holdout fresco (seed 1337) del loopfix-9B + no-regresión gsm8k-n20 | PENDIENTE (para keep formal) |
| B | `lab/train_nanowsp.py` (pretrain_infra char-level, trace completo) | EN PREPARACIÓN (hoy) |
| C | M-1 lab: 2-capas aprendibles + cirugía por influencia top-k, protocolo 3-brazos | HOY |
| D | WSPLang 0.7: op `compile_from_trace`, incorporar `add-cols-vectors`, provenance obligatorio, spec al 0.6/0.7 | después de C |
| E | M-2: mini-transformer + SENTIDO MEMIT-imprint → hueco entrenamiento-vs-cirugía | tras B |
| F | Retos WSP-40 10-17 + P5 fix + ExperimentRecord v1 | congelados hasta D/M-2 salvo demanda |

### 4.0 Cierre de fase E2–E5 (2026-11-03, sesión linux)
- **P4 CONFIRMACIÓN ejecutada (commit 5c372a0) y NEGATIVA**: en 20 prompts frescos (10 general + 10 code) E5 da **14/20 loops vs 11/20 del original** (subset code: 8/10 vs 5/10) → E5 DISCARDED por keep-if-better. Detalle en results.md §2quinquies.
- Consecuencia: **la serie E1–E5 de edición agéntica queda CERRADA sin keep**. Lecciones: (1) targeting por activaciones ayuda en dev pero no generaliza; (2) evaluar frescos ANTES de declarar señal; (3) placebo (E4) queda como estándar obligatorio del PROTOCOL.md.
- **NUEVO OBJETIVO (dirección del driver): aumentar la puntuación MATH de MiMo** (R0 había dado 8/8 GSM8K diag; el margen está en MATH-500/harder). Se reactiva PROTOCOL.md con el rigor E4 (placebo) y frescos.

### 4.1 Infra linux (nueva sesión 2026-11-03-b)
| # | Tarea | Estado (2026-11-03-d, linux) |
|---|---|---|
| 1 | Inferencia MiMo en linux: GGUF Q6_K + llama-server | **HECHO**: GGUF Q6_K bartowski descargado a `hf_cache/mimo-gguf/` (7.8GB); `/usr/local/lib/ollama/llama-server` (sin GPU: binario sin CUDA) sirviendo en `:8090` CPU (`-ngl 0 -c 8192 --jinja`); smoke "Say OK" OK (~0.33 tok/s — CPU compartida con sglang 27B: baseline viable en batches nocturnos, no en caliente) |
| 2 | Download MiMo HF 18GB | **BLOQUEADO/INNECESARIO**: el GGUF cubre la inferencia; HF solo si se necesita captura de residuos con torch |
| 3 | R0 math500-subset baseline (sample fija sellada) | **RE-LANZADA 2026-11-04 (nohup, cadena)**: `rig/math500.py --seed 42 --n 50 --sell --tag orig-linux --max-tokens 4000` tras terminar logic-120. Causa del fallo del nohup previo: nunca arrancó (sin logs). Ajustes CPU: REQ_TIMEOUT 600→1800s, logic timeout 180→900s, cap 4000 tok (2.3 tok/s medidos ×2) |
| 3b | Baseline logic_probe 120 Horn | **RUNNING 2026-11-04 (nohup pid 631009)**: `rig/logic_probe.py` (defaults 120, temp 0) → `rig_runs/nohup-logic.log` (buffered: sin output hasta flush/final; vigilar con ps y JSON final) → `rig_runs/logic-mimo-orig.json`; luego math500 (cadena). ETA total ~20-24h @ 2.3 tok/s CPU (4×A5000 ocupadas) |
| 4 | weightspace 0.3.0 upgrade (+openai extra) + ws_runner paridad de stop_reason | pendiente (no crítico: solo etapa A 0.8B) |
| 5 | MCP wsp-challenge en linux | **HECHO**: rutas portables (`__file__`), `creationflags` condicional, auto-detección de GGUF (`_buscar_gguf`: hf_cache→servidos→env→default); `mcp<2`+`gguf` vía `pip --user`; smoke stdio OK (10 tools; engine_status 12/43); `opencode.json` portable (`python3` + ruta relativa) — requiere reinicio de opencode |

## 4.1bis CHECKPOINT sesión 2026-11-03-c (linux, opencode por SSH — RESUMIR AQUÍ si se corta)

Estado al cutoff:
1. **Auth opencode→vLLM RESUELTO**: el 401 era porque vLLM (:8001, de charles) exige `--api-key` y `{env:VLLM_API_KEY}` de opencode solo se resuelve en shell interactivo. Fix: key puesta literal en `~/.config/opencode/opencode.json` (provider vllm, chmod 600). Verificado end-to-end con `opencode run --model vllm/qwen3.8-27b`.
2. **Runner math500 LISTO**: `rig/math500.py` (stdlib-only). CLI: `--endpoint :8090/v1/chat/completions --model mimo --n --seed 42 --sell --temperature 0.3 --max-tokens 8192 --tag --out`. Selftest 44 asserts OK (boxed balanceado con `\{`, `\frac` sin llaves tipo `\frac43`, miles `10,\!080`, subscripts, `^\circ`, `\text`, equivalencia numérica Fractions, reducción gcd). Sellado en `rig/sellados/` (lock global-estricto: mismo seed+n reusa índices y verifica hash del dataset; otro seed/n → error, nunca sobrescribe). Determinismo via sha256 propio estable.
3. **Descargas en curso** (background, reanudables): GGUF Q6_K bartowski en `hf_cache/mimo-gguf` (~7.3GB, parece estancado / verify al retomar: `du -sh hf_cache/mimo-gguf` y `pgrep -af 'hf download'`); HF distill en `hf_cache/mimo-distill-hf` (~4.7GB de 18GB).
4. **Servir MiMo**: plan A = `/opt/local/lib/ollama/llama-server -m <gguf>` (verificar soporte arch `qwen3_5` multimodal, Windows usó llama.cpp b11962); plan B = compilar llama.cpp actual (10–15 min). Port sugerido :8090.
5. **Decisión GPU tomada (opus.2 del roadmap §5)**: pedir liberación de 1 A5000 → GGUF Q6 en llama.cpp full-GPU (~30 min para 50 prompts, ~5–6 h math500 completo) o HF bf16 vLLM batched (~1 h el 500). Fallback si niegan: subset-50 en CPU (~4–5 h, noche).
6. **Próximos pasos inmediatos**: (a) al terminar download GGUF → smoke serve + rig `--selftest` + rig smoke `--n 3` (sin sell) sobre MiMo; (b) asignar GPU dedicada; (c) R0: `rig/math500.py --seed 42 --n 50 --sell --tag orig` (baseline sellado); (d) experimento principal PROTOCOL.md con placebo E4 + frescos.

## 4.1ter Referencia externa: github.com/csinva/weight-space-programming-autoresearch (review 2026-11-03)

Repo autónomo de escritura de pesos en transformers pequeños (tareas aritmética/NLP); modelo NUNCA entrenado, pesos escritos en forma cerrada. NO es edición de LLM reales (es stage-A puro), pero ideas útiles a importar para la gen-2 (WSP-Researcher):
- `evolve/program.md`: instrucción "LOOP FOREVER, no pausar a humano, ≥20 iteraciones aunque dé 100%" + ideas guiadas por papers de mech-interp. Importable como sección del skill.
- Ledger plano `results/overall_results.csv` (task,accuracy,status,n_params,description) tras CADA intento: mejor memoria cross-run que nuestro journal JSON (añadir export CSV al journal).
- Snapshot lib (`interpretable_transformers_lib/<nombre>.py` por intento): equivalente a nuestro `ediciones/` — ya lo cumplimos.
- Run-folder aislado con src/ de solo-lectura (symlinks): pattern para rig y retos (evita self-grading).

| # | Tarea (histórico, pendiente) | Depende de |
|---|---|---|
| 5 | Fix P5 batería blog (prompt más directo + parser tolerante del bloque edits) | nada |
| 6 | WSP-40: jueces 10-17 + bajar HumanEval/MBPP/IFEval + runners | nada |
| 7 | Etapa A (Qwen3.5-0.8B): download HF (~1.6GB) + parque de retos 01-22 con `ws_runner` | #6 parcial |
| 8 | Experimento principal PROTOCOL.md (math) con placebo, triple holdout y seed multiset | #3 + #4.0 |
| 9 | Extractores de "principio" (knowledge transfer) desde expedientes → gen-2 WSP-Researcher | #8/#6 |
| 10 | Editar opencode MCP para la máquina linux (config + reinicio) | reinicio |
| 11 | **wsp decompile** → traductor semántico de piezas de MiMo a C/pseudo-C. Idea (derivación 2026-11-03): neurona ReLU → cláusula de matching (`if x>θ: W·x`), head de atención → matcher estilo copying (`match prev-token; copy C[t-1]`), MLP entera → lookup de 12288 entradas; juez tipo P1: tests automáticos contra el fragmento traducido. Usos: (a) retos WSP-40 nuevos de "traduce y verifica"; (b) hacer legibles los efectos de una edición (qué circuito/cambio de programa provoca el `subt`); (c) vía de interpretability para la gen-2. Límite conocido (exp 1–3 del paper): viable por PIEZAS (17k–1.5M pesos), no para la red de 9B entera — los pesos son millones de programas superpuestos, sin módulos separables | nada (paralelo; útil para gen-2) |
| 12 | **WSP-Lang 0.1: parser + ejecutor mínimo en el MCP**. Spec completa en `WSP-LANG.md` (2026-11-03): lenguaje declarativo de experimentos sobre pesos (modelo M=(A,W,τ), 10 tipos, 8 primitivas inspect/observe/compare/hypothesize/localize/intervene/evaluate/rollback, ops matemáticas proyección/escalado/activaciones/composición-ordenada, validación de seguridad en runtime, criterio de aceptación ΔB>0 + sin regresiones + budget + set fresco, ExperimentRecord SUPPORTED/REJECTED/INCONCLUSIVE con aprendizaje de fallos). Mapeo actual: inspect/observe/compare/intervene/evaluate OK en wsp.py/rig; hypothesize/localize formalización; rollback/compose ops nuevas. 0.2 previsto: descubrimiento de primitivas, composición automática, meta-programación (RSI con mejora validada externamente, no self-reportada) | retos (jueces), rig y PROTOCOL.md |
| 12bis | **ExperimentRecord v1 (JSON-schema validado)** — decisión 2026-11-03: ADELANTE ahora; parser WSP-Lang completo DIFERIDO post-PROTOCOL. Rationale: (a) el driver no necesita DSL para operar (wsp.py+CLI con budget-barrera ya funciona); (b) el valor real del lenguaje es control/reproducibilidad, no capacidad — el ExperimentRecord validado captura el 80% (memoria ejecutable para gen-2 #9) con el 5% del costo; (c) el parser se diseña data-driven contra los formats reales que PROTOCOL.md genere (lección P5: no construir infra contra formatos hipotéticos). Alcance v1: schema de `{hypothesis, evidence, target, intervention, model_hash, benchmark_version, baseline, candidate, placebo, holdout, conclusion∈{SUPPORTED,REJECTED,INCONCLUSIVE}}` + validador en `engine/record.py` + migración de journal/ existente + entrada automática al final de cada rig | schema configurado y PROTOCOL.md en ejecución |

## 4.1quater WSP-Lang a modo de capa de programación (nota de diseño)

DECISIÓN (2026-11-03, ver #12bis): WSP-Lang queda como **spec de referencia** (`WSP-LANG.md`) + implementación parcial: ExperimentRecord v1 validado AHORA, parser de programas dif ERIDO hasta post-PROTOCOL. El concepto queda: el agente propone intención experimental; el runtime valida y ejecuta (el agente nunca opera pesos directamente ni se auto-evalúa). Las salvaguardas en producción (FORBIDDEN_TENSORS, budget como barrera, sellado de holdouts) son hoy el "sistema de tipos" de facto; el parser formal los unificaria cuando haya evidencia empírica de qué formatos de programa hacen falta.

## 4.2 Ejecutado: wsp decompile (mini #11) — 2026-11-04, sesión windows

Header: `decomp\mimo_head.py` (dims / scan / decompile / judge). Arquitectura de head qwen35 verificada contra llama.cpp `src/models/qwen35.cpp` (master):
- `attn_q` [4096, 8192] = 16 heads × **512d = Q(256) + GATE(256, sigmoid multiplicativo sobre la salida de atención)** → `out *= sigmoid(x@Wgate)` antes de `wo`. GQA 16→4, k/v 256d con RMS-norm per-head + RoPE (64/256 dims, MRoPE multimodal, base 1e7).
- `gguf.dequantize` de gguf-py devuelve shape invertida (orden C): `_tens` con reshape restaurado — trampa documentada.
- **scan offset-aware de los 128 heads (8 capas × 16)**: c1 estática máx 0.044, y con RoPE por offsets δ∈{1..32} máx **c1=0.04 (L23 q8, δ2)** → ~2.5× azar (0.0156 en N=256) pero **NINGÚN matcher rank-1 singleton**: los heads del MiMo son multi-eje. El análisis máximo-rank (paper exp 8, blog P1) NO describe la atención destilada de MiMo como "match prev-token" — consistente con la serie E1–E5 (el valor WSP de este modelo no está en estructuras de atención triviales). Datos: `decomp\scan.json`.
- **Head decompilado L23 q8**: `decomp\head_L23_q8.{npz,c,manifest.json}` con IR ejecutable + juez **PASS** (T1 shapes, T2 IR==ref numpy cos 0.9999999, T3 null-test 1.7e-5 con edición de columna -10%, T4 diag: c1 0.0506, gate_ratio 0.996 — el gate es tan denso como el Q). Sirope a juez con column-scaled en vez de elemento único (1 flip = 1e-6, bajo el ruido).
- Pendiente de la línea de compile: (a) interpretar gate (¿selector de canal residual? probar align de filas Wgate con regions semánticas de semantic-map), (b) capturar activaciones reales por fwd (rig) para verificación funcional del pseudo-C, (c) reto WSP-40 nuevo tipo "traduces una pieza y el juez la veriﬁca".

## 5. Riesgos / trampas activos
- **linux**: 4× A5000 OCUPADAS por vllm Qwen3.8-27b (22.4/24.5GB c/u) — no lanzar MiMo en GPU sin revisar memoria.
- Git: si el remoto se adelanta (la otra máquina también empuja), `git pull --rebase` con stash antes de push.
- millones de GB: un solo server a la vez en 12GB (stop antes de arrancar otro) [regla de la máquina windows].
- antml formato del agentic harness |tool-call: si cambia el modelo, revisar parser.
- no borramos gold-holdouts hasta la primera evaluación sellada final (protocolo).
- Q6_K requant detail: siempre regenerar play a concluyentes.
- opencode MCP exige reinicio después de editar configuración MCP.

## 6. Referencias de archivos del estudio
- Decompiler mini (#11): `decomp\mimo_head.py` + `decomp\head_L23_q8.{npz,c,manifest.json}` + `decomp\scan.json` (semántica verificada vs llama.cpp qwen35.cpp).
- Paper + logs WSP método (paper baseline): rikiyat.github.io/blog/weight-space-programming/; github.com/RikiyaT/lm_understand-logs (exp8_math/code/apply_edit.py + manifest).
- Protocolo del 1er experimento matemático: `PROTOCOL.md`.
- Pension: `ediciones\e1.json` (descartado) + `ediciones\e1-smoke.json`; manifiestos en `servidos\*.manifest.json`.
- Toolkit (motor WSP): `wsp.py`; engine retos: `engine\challenge.py` + `engine\wsp_mcp_server.py` + `retos\wsp40.json`.
- Skill: `~/.config/opencode/skills/weight-space-programming/SKILL.md`.

# WSP-Lang 0.1 � lenguaje experimental para programar el espacio de pesos (propuesta Antonio, 2026-11-03)

Hip�tesis central: un LLM contiene un programa computacional impl�cito en sus pesos; descubrimos primitivas y las combinamos para producir cambios verificables. Especificaci�n completa en WSP-Lang 0.1 (texto de Antonio; resumen operativo en `retos/gramatica_wsp.json`).

Modelo: M=(A,W,t); programa P=(o1..on); W'=P(W). 8 primitivas ya IMPLEMENTADAS en el runtime:
inspect (wsp info/stats), observe (capture_residual/heads/activaciones), compare (delta vs rig), hypothesize (expedientes, agente), localize (delta/markers/activation score), intervene (subtract-direction/scale/cols_mask: **project** de la gram�tica), evaluate (rig+eval_math+sellar: **test**), rollback (servidos)}

Sistemas de tipos: Model/Tensor/Activation/Direction/Behavior/Hypothesis/Intervention/Benchmark/Experiment/Result.
Matem�tica: escala W' = W+ad; proyecci�n W' = W - a�W�ddT (normalizada); intervenci�n de ACTIVACIONES h' = h - a�ddT�h (comprobar hip�tesis sin editar); composici�n P2�P1 NO conmutativa (registrar orden).
Seguridad (runtime, no prompt): identidad inmutable (sha256), target whitelist, dimensiones/tipos/limites de magnitud, budget, reversibilidad, confirmaci�n ciega (P4).
Criterio de aceptaci�n: ?B>0 Y ?R_i = -e_i para cada regresi�n i Y modified_parameters = B_max Y evaluaci�n independiente separada (diagn�stico valida, confirmaci�n sella).

Registro de experimentos: ExperimentRecord{hypothesis, evidence, target, intervention, model_hash, benchmark_version, baseline_result, candidate_result, placebo_result, holdout_result, conclusion?{SUPPORTED, REJECTED, INCONCLUSIVE}} � un experimento fallido ES conocimiento (ya 5 REJECTED con lecciones).

WSP-Lang 0.2 (futura): descubrimiento de primitivas por el agente, composici�n autom�tica de ops compatibles, meta-programaci�n del proceso investigador (RSI-shaped).

SIGUIENTE PIEZA A CONSTRUIR: parser + ejecutor m�nimo de WSP-Lang en el MCP: interprete peque�o de programas tipo E2 que validan cada op, generan manifiesto y resultados autom�ticamente.



---

## 7. Proyecto NanoWSP: Pequeño LLM Sintetizado y Programado desde Cero vía WSPLang

**Fecha de inicio:** 2026-11-04  
**Motivación:** En lugar de limitarnos a la cirugía sobre checkpoints preexistentes entrenados con SGD masivo (MiMo-9B, Qwen3.5-0.8B), ¿es posible construir, compilar e imprimir un modelo autoregresivo pequeño (=64$, =2$, =96$) **directamente en el espacio de pesos** usando primitivas de WSPLang y Fast Weight Programming (Schmidhuber & Irie, ICML 2021) sin backpropagation?

### 7.1 Preguntas Fundamentales
1. **Expresividad Gramatical:** ¿Permite la gramática declarativa de WSPLang especificar no solo intervenciones post-hoc, sino arquitecturas completas, contratos de inicialización espectral y presupuestos tensoriales?
2. **Capacidad Asociativa en Espacio de Pesos:** ¿Cuántas reglas factuales o transiciones de n-gramas pueden imprimirse en matrices MLP mediante productos exteriores de rango 1 ($\\Delta W = \\eta \\cdot v \\otimes k^T$) antes de que el ruido de interferencia (cross-talk de Hopfield  \\approx 0.14 d$) destruya las memorias previas?
3. **Desacoplo de la Atención Bilineal:** En capas de atención (Q K^T / \\sqrt{d}) V$, la interacción es bilineal. Modificar $ sin coordinar $ dispersa la atención. ¿Qué operadores de orden superior necesita WSPLang para manipular circuitos de atención?
4. **Propagación Jerárquica sin Gradiente:** Cuando se modifica la Capa 0, la distribución de entrada a la Capa 1 cambia ('representation drift'). ¿Cómo compensa WSPLang esta distorsión sin retropropagación?

### 7.2 Arquitectura y Componentes
- **Configuración de NanoWSP:**
  -  = 96$ (tokens ASCII imprimibles,  \\dots 126$, <unk>, <pad>, \\n).
  - {model} = 64$, {max} = 32$.
  -  = 2$ capas Transformer (RMSNorm + Multi-Head Attention =2, d_k=32$ + MLP GELU {ff}=128$).
  - LM Head  \\times 64$ desenrollado.
  - Parámetros totales: $\\approx 77.000$ floats ($\\approx 300$ KB en SafeTensors).
- **Entregables:**
  - programs/nanowsp_architecture.wspl: Declaración de arquitectura y programa de programación de pesos.
  - engine/nanowsp_runtime.py: Runtime puro en Python/NumPy/PyTorch para inferencia, introspección e impresión asociativa.
  - 	ests/test_nanowsp.py: Suite de verificación de inicialización, inferencia determinista, impresión de memoria y desaprendizaje ortogonal.
  - docs/nanowsp_findings.md: Informe científico formal de limitaciones y propuestas para WSPLang 0.5.


---

## 8. MiMo-WSP — Modelo superior mediante WSPLang (2026-11-30)

**Objetivo estratégico:** construir una variante de MiMo-V2.6-Distill-Qwen-9B que supere al checkpoint original de forma amplia y reproducible, manteniendo aproximadamente 9B parámetros y sin entrenamiento convencional adicional. Es un objetivo de investigación, no un resultado demostrado. Esta línea complementa WSPLang 0.9 (PR #13) y es independiente de NanoWSP-LM.

### Etapas
1. Fijar checkpoint, hashes, tokenizer, plantilla, cuantización, semillas y presupuestos de inferencia. Reutilizar los resultados y protocolos existentes de conclude/cc_weights; reproducir el mejor candidato persistente antes de diseñar otro.
2. Reducir razonamiento redundante y truncamientos sin sacrificar precisión con presupuesto amplio.
3. Mejorar matemáticas y lógica mediante cirugía algebraica donor-free; evaluar por separado cualquier transferencia desde donantes entrenados.
4. Investigar autocorrección y detección de contradicciones; preservar lenguaje, conocimiento y habilidades anteriores mediante compilación con restricciones y composición verificada.
5. Acumular únicamente parches aceptados, con rollback, manifiestos, hashes y evaluación tras recarga; exportar GGUF Q6_K y verificar supervivencia de las mejoras.

### Metas aspiracionales (no resultados)
| Métrica | Objetivo frente a MiMo original |
|---|---|
| Matemáticas y lógica | +10–20 puntos porcentuales por dominio, si el margen disponible lo permite |
| Tokens de razonamiento | −40 % |
| Respuestas truncadas | −80 % relativo |
| Capacidades generales | Sin regresión material; margen pre-registrado |
| Parámetros | Mantener arquitectura 9B |
| Backpropagation adicional | Cero para la vía donor-free |

### Criterios de aceptación
Comparar base, candidato persistente, placebo de magnitud comparable y, cuando corresponda, control vector y placebo fusionado. Usar conjuntos de descubrimiento y confirmación separados, problemas no vistos, presupuestos iguales y amplios, métricas de precisión, truncamiento y tokens, incertidumbre estadística y evaluadores reproducibles. Fijar tamaños de muestra y umbrales antes de abrir el conjunto sellado. No seleccionar parches usando resultados sellados; cada nueva iteración requiere confirmación independiente. No confundir reducción de tokens con aumento de capacidad matemática intrínseca ni mejora de dominios específicos con inteligencia general. Publicar resultados negativos también.

**Entregable:** checkpoint/adaptador y GGUF verificables, programas WSPLang, manifiesto de modificaciones y comparación reproducible. Rama propuesta: `experiment/mimo-wsp` (no creada por esta anotación). Prioridad inicial: aprovechar la evidencia existente sobre conclude y resolver interferencias A+B y A+Neral en PR #13 antes de acumular habilidades en MiMo. Cada nueva primitiva de WSPLang debe justificar su utilidad mediante mejoras medibles o una capacidad técnica necesaria para verificarlas.


---

## 9. Inkling-WSP — Programación de expertos y razonamiento recurrente (2026-11-30)

**Objetivo estratégico:** investigar si WSPLang puede construir una variante de Inkling 2 Mini significativamente superior al original, mediante cirugía persistente de pesos y sin backpropagation adicional. Segunda línea estratégica junto a MiMo-WSP, no sustituto de esta. No existe todavía una mejora demostrada.

La arquitectura MoE con núcleo recurrente compartido ofrece dos ejes de intervención: especialización y selección de expertos, y refinamiento del cálculo entre pasadas. Antes de editar, verificar configuración, revisión, licencia, formato, número de parámetros, topología y soporte real del backend contra los artefactos oficiales.

### Etapas
1. Fijar checkpoint y revisión; inventariar expertos, router, tensores compartidos y compuertas recurrentes. Verificar inferencia reproducible y memoria real en RTX 3060 12 GB / RAM 32 GB mediante cuantización y offloading; no asumir compatibilidad GGUF.
2. Adaptar lectura, protección de tensores y escritura por bloques a MoE y pesos compartidos. Proponer primitivas `inspect_experts`, `probe_expert`, `inspect_router`, `probe_loop` y `compile_recurrent`; son propuestas, no operaciones implementadas.
3. Medir contribuciones causales de expertos y pasadas; comparar 1, 2 y 3 pasadas únicamente en variantes que soporten ese cambio. Separar efectos de mayor cómputo de mejoras debidas a pesos.
4. Investigar modificaciones localizadas de expertos, router, núcleo recurrente y compuertas; usar compilación con preservación (PR #13), controles de magnitud comparable y ablaciones. Medir interferencia entre pasadas y distribución de carga de expertos.
5. Acumular exclusivamente parches verificados; exportar checkpoint persistente y formato cuantizado compatible, con hashes, manifiesto, rollback y evaluación tras recarga.

### Criterios de aceptación
Comparar original, candidato, placebo y ablación en matemáticas, lógica, lenguaje general y razonamiento; usar ejemplos no vistos, semillas y presupuestos equivalentes, además de curvas precisión/cómputo, latencia, memoria y truncamiento. Pre-registrar umbrales, tamaño muestral y margen de preservación antes de abrir confirmación sellada. No confundir más pasadas o cambios de inferencia con mejoras persistentes de pesos. No afirmar superioridad general a partir de una sola tarea. Registrar resultados negativos.

**Entregable:** adaptador de arquitectura WSPLang, programas reproducibles, checkpoint Inkling 2 Mini-WSP y comparación independiente. Rama propuesta: `experiment/inkling-wsp` (pendiente de creación). Prioridad: verificar arquitectura y viabilidad local antes de implementar nuevas primitivas; mantener MiMo-WSP como objetivo práctico inmediato.

Referencias iniciales: https://huggingface.co/thinkingmachines/Inkling-2-Mini ; https://huggingface.co/blog/inkling2mini ; https://huggingface.co/docs/transformers/model_doc/inkling2_loop . Verificar revisiones y disponibilidad antes de ejecutar.


---

## 10. Plato's Imprint / WSPLang — transferencia geométrica y escritura Woodbury (2026-12-01)

**Objetivo:** investigar trasplante persistente de conocimientos entre familias de LLM mediante alineación de trayectorias y escritura algebraica en matrices MLP, sin backpropagation adicional. Complementa la compilación donor-free y el enlazador acumulativo. Referencia: Nick Vernij, Plato's Imprint (30 nov 2026), https://divergentlabs.xyz/blog/platos-imprint ; código indicado: https://github.com/divergentlabsxyz/platos-imprint (código revisado; ver §10.1). El autor comunica 39% de recuperación sobre 100 hechos y 95% de preservación; no son resultados de WSPLang ni una demostración de transferencia de razonamiento.

### Etapas y puertas
1. W0: implementar solución dual/Woodbury de min ||D K-R||² + lambda ||D B||² + mu ||D||². Comparar con solución directa, verificar rango, residuo, regularización, entradas inválidas y escalabilidad; conservar factores de bajo rango. La penalización de preservación es blanda, no una garantía de nulidad.
2. W1: prueba donor-free sobre Qwen2.5-0.5B (VESK), una capa, solo down_proj, comparar edición con/sin penalización, placebo de norma comparable y base. Targets construidos con direcciones de salida, no con donante; no confundir con reproducción de Plato's Imprint.
3. W2: alineación Procrustes centrada/escala, dimensiones distintas vía SVD y whitening; anclas compartidas disjuntas de hechos objetivo. Controlar BOS/attention sink (newline, posición del sujeto), tokenización y sujetos multi-token; medir CKA/rango efectivo y efecto causal en activaciones.
4. W3: transferencia de trayectorias alineadas a lo largo de capas 20–80%; recalcular claves y residual gap tras cada edición; comparar capa única, trayectoria, donante desconectado, targets barajados y edición donor-free. Verificar persistencia tras guardar/recargar sin hooks.
5. W4: transferir 100 hechos diferenciales (donante acierta, receptor falla), con anclas y pruebas de preservación disjuntas, vecinos de la misma relación y paráfrasis. Reportar recuperación, pérdida absoluta y relativa de aciertos previos, intervalos y coste/memoria. Separar hechos de un token, multitoken y razonamiento.
6. W5: integrar primitivas propuestas align_spaces, extract_trajectory, imprint y verify_imprint solo cuando tengan evidencia; adaptar el enlazador a deltas de bajo rango, conflictos funcionales, presupuesto real de coordenadas y rollback. Comparar contra A+B+NERAL y las cinco capacidades, luego MiMo-WSP. Probar primero modelos pequeños en CPU/RTX 3060 y no asumir que dos modelos 7B/9B caben juntos en VRAM.

**Criterio:** plan previo, splits semánticos y de prompts, artefactos con hashes, reporte de resultados negativos, sin seleccionar sobre confirmación. Reproducción del artículo exige donante real y objetivos residuales alineados sin etiquetas objetivo; W1 solo investiga la escritura algebraica. No anunciar mejora de inteligencia general por recuperación factual. Rama de investigación: experiment/platos-imprint.


### 10.1 Evidence update and next gates (2026-12-01)

- Plato's Imprint original code inspected: https://github.com/divergentlabsxyz/platos-imprint/blob/main/scripts/run_h60.py ; raw results: https://github.com/divergentlabsxyz/platos-imprint/blob/main/results/h60_consolidation.json . Recomputed published counts (not independent GPU reproduction): Mistral→Qwen 39/100 vs 10/100 shuffled, 190/200 preserved, 77/85 neighbors, paraphrases 42/200 vs 39/200 base. Reverse 26/100 vs 15/100 shuffled, 194/200 preserved, 77/83 neighbors, paraphrases 44/200 vs 54/200 base. McNemar p=1.0844e-6 vs shuffled in first direction, p=.0963 vs single layer. Hyperparameters compared on same target set; require independent confirmation. Rank >10 is not proof of absent knowledge. No reasoning transfer demonstrated.
- W0: PR #25, 19 specific tests passed. W1 **REJECTED**, https://github.com/FiveTechSoft/weights/actions/runs/46545422976 : Qwen2.5-0.5B VESK 0/150 with both lambda=0 and 10; 108 original correct controls out of 512, retained 0/108 and 82/108 respectively (loss 21.09375 and 5.078125 percentage points over all controls); 4,262,134 and 4,313,706 coordinates changed. Background drift norm 2988.989→17.843. CI success is execution, not acceptance. Do not export accepted candidate or tune on final rows. Study residual targets, RMSNorm, key separability, scaling and distributed trajectories. Low-rank factors do not imply sparse weights.
- W2/W3 PR #26 (stacked on #25): spectral Procrustes, token-offset capture, sequential normalized-background Woodbury with rollback. https://github.com/FiveTechSoft/weights/actions/runs/46547209600 : 27 tests; https://github.com/FiveTechSoft/weights/actions/runs/46547209592 : 1044 tests, 214 subtests, 28 skips, 79.60% coverage. Software/synthetic verification only. Pending review/merge.
- Next: preregister SmolLM2-1.7B→Qwen2.5-0.5B on pinned CounterFact, 300–600 shared anchors and 20 differential facts if sufficient; split entities/relations and separate anchors, background, targets, preservation, paraphrases and neighbors. Fix thresholds/seeds/fallback before running; report inadequate sample rather than relaxing gates. Compare BOS/newline/no-prefix, CKA, effective rank, anisotropy, online aligned vs shuffled. Freeze maps; compare single-layer vs sequential 20–80%, recalculate keys and gaps per layer. No answer labels in donor-derived write; reload without donor/hooks; report hashes, memory, coordinates, cost. Compare matched donor-free arm. Scale to 100 facts only after independent acceptance; then multi-token and reasoning. Study AlphaEdit/MEMIT/ROME, Plato's Key and Neural Networks are Already Clean; do not assume monosemanticity.

---

## 11. Organism, Not Harness — architecture designed for WSP and intrinsic RSI (2026-12-01)

David Tom Foss, *Organism, Not Harness*, working draft v0.1, 18 Nov 2026 (user-supplied PDF). Prior work DOI https://doi.org/10.13140/RG.2.2.13092.85125 ; https://github.com/DT-Foss/o1_1 ; https://github.com/DT-Foss/o1-state ; https://github.com/DT-Foss/immer ; https://huggingface.co/davidfoss/o1_1 . Declared PolyForm-Noncommercial-1.0.0: audit each artifact before reuse; independent implementation preferred to avoid incompatible licensing with MIT project.

Goal: NanoWSP with reserved functional subspaces, exact isolation, algebraic plasticity and verified continual improvement. Complement, not replace, MiMo-WSP, Inkling-WSP and Plato's Imprint.

### 11.1 Audit notes
- Reported: 510.29 GB donor, selective read 8.049 GB, 3.36 MB atlas, 6,243,681 host parameters, 60,232 coordinates changed (0.965%), 8/84 tensors changed, zero additional parameters. Selective projections are not whole-model compression or proof of intelligence transfer. Audit paths from each O1–O7 (Markov/confidence, Birkhoff, shared experts, MoE, MLA, Engram, vision), including all external atlas/state/runtime resources.
- Table 6, base→graft→55k: German 5.0090→4.6647→4.6638 BPB; English 2.0388→2.0396→2.0425; MBPP 3.0972→3.0961→3.1029; ARC-E .2517→.2483→.2450; ARC-C .2367→.2333→.2317; HellaSwag .3100→.3100→.3067; MMLU .2650→.2650→.2633. No broad reasoning gain or exact zero regression. BPB on code is not pass@1. Require uncertainty and n-gram/domain-routing controls.
- Theorem 1: sigmoid(+30) may round to 1 in float32; sigmoid(-30)=9.3576e-14 is NOT zero. rho0=0, v=.5 yields rho1≈5.14e-14, contradicting general bit-exact passive invariance. Use exact zero masks and test all residual paths/dtypes; tiny drift does not itself imply meaningful language regression.
- Theorem 3: verify double stochasticity (reported max error .0511), projected norms and contraction with forced input and coupling. Theorem 4: prove digit, int8 and acc32 bounds, signs, zero-points and overflow; distinguish effective TOPS from physical MACs, integer correctness from LM quality, batched throughput from sequential decode. No automatic extrapolation XDNA/ANE→RTX 3060.
- Constant recurrent state is not constant total memory if cortex/logs grow. LSTD r=.731 is not proof of general RSI; distinguish internal weights/state from controller and external resources. Reproduce prospectively.

### 11.2 Research gates
| ID | Investigation | Acceptance |
|---|---|---|
| O0 | Audit paper, licenses, code, hashes, small checkpoints | Byte diffs, full resource accounting, independent reproduction |
| O1 | Exact reserved registers and masks in NanoWSP | Passive states and protected backbone bit-identical, including zero and long horizons; fp32/bf16/fp16 |
| O2 | reserve_subspace, isolate_subspace, extract_operator, fold_operator | No overwrite or hidden interference; compare disjoint vs approximate orthogonality; rollback |
| O3 | Accumulate 3→5→10 skills and functional composition | Unseen values/templates, multi-step logic, causal ablations, preservation |
| O4 | Extract small donor operator, tokenizer bridge and functional projection | Independent task gain vs n-gram, random and donor-free controls |
| O5 | solve_readout, LSTD(lambda), surprise, consolidate | Prospective learning on novel tasks; report drift/cost and restore failed edits |
| O6 | Replay, pruning, bounded memory, error ledger and repeated RSI | Fixed model vs external/internal controllers at equal compute; independent holdouts |
| O7 | Sub-byte Kronecker/ternary reference CPU then CUDA | Exact integer edge cases, reject overflow; end-to-end speed and quality |
| O8 | Assess MiMo/Inkling compatibility | Only port mechanisms with evidence; no unsupported architecture assumptions |

Proposed primitives are not implemented. Reuse existing rollback and manifest machinery. Maintain traditional-training baselines; no RSI claim without sustained measurable improvements.

---

## 12. PRISM — reusable geometry and NanoWSP initialization (2026-12-01)

https://github.com/timepointai/PRISM ; inspected revision cffd2f9266f0dfddb0361578b68fa4bb039e65d0 (2026-10-22). Read src/prism_extract.py, src/prism_init.py, src/prism_anchor.py, src/prism_prior.py, RESULTS.md and selected raw JSON. Current Business Source License allows research/non-production uses subject to terms; conversion to Apache 2.0 scheduled 2030-08-11. Verify LICENSE/NOTICE for chosen revision; do not incorporate restricted code into MIT project.

Goal: understand which trained geometric properties accelerate learning, and whether they can become a WSPLang intermediate representation. PRISM trains recipient with gradients; not donor-free compilation, and singular vectors can encode content. Do not assume structure/content separation.

### 12.1 Evidence and limits
- 10.65M nanoGPT, enwik8, three seeds. Baseline 1500 steps: 1.9315 BPB /414s; PRISM 600: 1.9031 /172s; PRISM 1500: 1.7796 /403s. 42% GPU time to exceed baseline, 7.9% lower BPB at similar time. Donor training/extraction/storage excluded. Raw artifacts dirs_only_20260728T054705Z.json and dirs_only_20260728T085214Z.json show git_dirty=true; demand exact reproduction. No general large-model claim.
- W=U diag(S) V^T; mix trained and fresh directions and reorthogonalize; group spectra normalized and DCT-compressed to 5×8 coefficients. ~160 B is spectrum only, not U/V. Reported spectrum-only, random and DCT directions fail to match trained directions. Cross-corpus results do not prove universal transfer across architecture/size or absence of content leakage.
- Mod Wheel anchor W←(1-s)W+sW0 after optimizer steps: reported up to ~10× less forgetting with adaptation trade-off; s=.01 blocks factual learning, s=.0025 less restrictive. Compare L2-SP/EWC, LR, LoRA at equal adaptation. GRPO Qwen0.5B single-seed low drift inconclusive for retention. N-gram hybrid 30× is a single-seed result, with additional prior; not standalone PRISM.
 
### 12.2 Research gates
| ID | Investigation | Acceptance |
|---|---|---|
| G0 | Recalculate JSON, reproduce nanoGPT; audit provenance, corpus and cost | Pinned code and data, full accounting |
| G1 | Mine NanoWSP-LM checkpoints throughout training; SVD, spectra, principal angles, CKA, drift | Manifests, factor sizes, SVD sign/degeneracy and permutation controls |
| G2 | Random/Xavier/orthogonal vs spectrum-only vs random/DCT vs trained directions vs both vs direct-copy control | ≥3 seeds, matched tokens/optimizer/LR/model/compute, fixed test |
| G3 | Cross-corpus and cross-size projections | Disjoint datasets, content leakage probes, cost and uncertainty |
| G4 | Global vs directional anchor and varying strength/schedule; compare Woodbury and linker | Adaptation–retention Pareto, exact recall/paraphrases and logic, not loss alone |
| G5 | N-gram prior + residual neural LM | Prior-only, neural-only, hybrid, shuffled controls; account for inference memory/lookup |
| G6 | From trained geometry to WSP primitives (extract_geometry, initialize_geometry, protect_geometry) | Integrate only after measured benefit; separate gradient-free and gradient-trained tracks |

---

## 13. Research queue and priorities (2026-12-01)

P0: close PR #24 five-skill experiment with actual behavioral evidence, fresh corpus controls and exact replay; do not count pending CI as success. Record #23's failed algebraic fit and W1 rejection. Review #25/#26 without confusing software passes with behavioral success.
P1: first real cross-family aligned trajectory transfer (W2/W3), with preregistered controls. Continue MiMo-WSP as the practical target, using accepted mechanisms.
P2: PRISM G0–G2 on small NanoWSP-LM checkpoints; O0/O1 exact-isolation work in parallel only when resources permit. Then test compositional rather than just additive skills, with cross-family fact transfer and preservation.
P3: O4–O7, geometry across sizes, intrinsic learning and bounded RSI; Inkling expert/recurrent compatibility and ternary deployment after behavioral acceptance. Use CPU CI for unit tests and RTX 3060 12GB/32GB RAM for small GPU experiments. Record peak RAM/VRAM, runtime, total cost, all failures.
Reference intake: README References holds Plato's Key/Imprint, Foss, PRISM and prior user links. Pending content: https://x.com/bhkmie/status/2127514729669329063 ; https://x.com/PromptLLM/status/2119909505618280749 ; https://youtu.be/hBiUAOpkDNY . Do not infer technical claims from unavailable posts. Review llama-modchip and DSpine for deployment only; ttf-home, HypaNet and earlier WSP references remain in README. Every new experiment needs a specific hypothesis, falsification condition, preregistered split, baseline/placebo, artifact hash, and measured outcome before promotion. No speculative percentage-complete metrics.

> Nota (2026-12-10): esta cola se escribió el 2026-12-01 y sus PRs de referencia (#23–#26) están mergeados desde entonces. El estado actual y los veredictos por familia de experimento están en §19; tratar §19 como fuente de verdad y esta sección como histórico de prioridades.


---

## 14. Data manifolds and a common neuronal IR (2026-12-01)

Sources: Patel & Leech, The Scaling Era (Stripe Press, 2025), chapter 1 https://press.stripe.com/scaling ; Sharma & Kaplan, Scaling Laws from the Data Manifold Dimension (JMLR 2022) https://jmlr.org/papers/v23/20-1111.html ; Bahri et al., Explaining neural scaling laws (PNAS 2024) https://doi.org/10.1073/pnas.2311878121 . User's short URL https://t.co/1Bn1Snb3iL identified by user as the book; redirect itself not verified.

Hypothesis: some task-relevant representation geometry can be extracted, measured and compiled into weights. Keep four distinct quantities: ambient activation width; intrinsic dimension of a local data manifold; global linear effective rank of activation covariance; rank of weight delta. None is automatically equal to the others. Low dimension does not imply linearity, monosemantic neurons, cross-family alignment or universal compiler. Scaling relation alpha proportional to 1/d is regime- and smoothness-dependent; no claim that surgery defeats scaling.

Convergence path: existing WSPLang contracts and coordinate patch/replay machinery remain authoritative for writes; experimental trajectory packets carry model fingerprints, prompt/subject-token identities, layer pair, basis or target states and fit provenance. They are model-bound artifacts, not portable executable abilities. A future common IR must declare semantic task contract, representation type, scope, model bindings, protected behavior, constraints, lowering backend and independently measured evidence. Geometry initialization (PRISM), donor trajectories (Plato), isolated operators (Foss) and donor-free native rules are separate typed inputs, not interchangeable tensor formats.

M0: measure singular spectrum, participation ratio, variance rank, local nearest-neighbor dimension (with sample-size/scale/noise sensitivity), and random/subspace controls on generated data with known dimension. Report effective ranks explicitly as proxies, never equate to intrinsic dimension.
M1: use same semantic anchors in cross-family pilot W2; hold out entities/relations; record ranks and alignment error on disjoint shared-correct anchors, shuffled control, CKA, and compare rank choices only on dev. Test whether compression predicts alignment on novel states, then whether alignment predicts actual transfer; distinguish geometric similarity from causal sufficiency.
M2: W3 compile aligned states to existing down_proj via sequential Woodbury, compare online alignment and shuffled controls, base/recipient-only, single vs multi-layer; preserve previous tasks and unrelated facts, report actual changed weights and reload. No acceptance on geometry alone.
M3: NanoWSP-LM train-size sweep with fixed data splits and budgets; compare geometry from multiple checkpoints/teacher stages vs random and analytic bases. Measure loss curve, intrinsic/effective dimension, transfer and sample efficiency; fit scaling curves including possible nonzero loss floor and uncertainty. Compare learning with/without reserved isolated subspaces.
M4: only if behavioral evidence supports, unify typed representation records with existing repair_bundle/native_linker and wsplang contracts; no competing patch format. Test 3→5→10 and composition on novel inputs, then MiMo and Inkling. Do not expand speculative language opcodes ahead of measured effects.

Immediate priority remains the cross-family pilot and pending five-skill run; manifold measurement is a diagnostic within that program, not another parallel project.


### 14.1 Non-neural reference geometry / synthetic donor (2026-12-01)

User supplied the substance of a comment attributed to @whyarethis: reconstruct a shared ("Platonic") geometry without neural networks and use it to steer LLMs. Original comment URL/content not independently verified. Related hypothesis: https://arxiv.org/abs/2405.07987 (The Platonic Representation Hypothesis); not a theorem that all models share one globally rotated map.

Investigate explicit relational graphs, metric embeddings (classical MDS), graph Laplacian eigenmaps, logical/algebraic task structures as typed sources of WSPLang IR. Different from PRISM's trained singular vectors and Plato's donor activations. No donor neural network is needed for constructing such a reference; paired recipient activations are still necessary for fitting an alignment. Fitting is statistical estimation, not zero-data learning.

N0: implement classical MDS on anchor distances with out-of-sample projection from distances to anchors; reject invalid distances, expose non-Euclidean residual, numerical rank and truncation; recover known synthetic Euclidean structure and align across unequal widths, with independent unseen points and shuffled controls.
N1: use explicit symbolic facts/relations (e.g. cyclic groups, arithmetic, semantic relations), compare graph/metric embedding vs one-hot, random, shuffled and neural-donor geometries with matched rank and anchor count. Test entity- and relation-disjoint splits, record geometry fit and causal interventions separately; no held-out labels fed into an ostensibly predictive representation.
N2: map reference states to actual LLM activations using shared anchors. First test activation steering with matched-norm and shuffled controls; compare recipient-only semantic directions. Then compile successful targets via existing Woodbury/coordinate patch pipeline, verify original knowledge, novel prompts and reload without hooks. Do not equate steering with weight writing or factual recovery with reasoning.
N3: test generalization across architectures, tokenizers, and tasks; compare graph embedding costs and external symbolic information, distinguish manually encoded knowledge from discovered knowledge. Promote only successful typed sources into common WSPLang IR. Keep N0/N1 small; real donor trajectory pilot W2/W3 remains P1.


### 14.2 Evidence update — N0 (2026-12-01)
PR #27, head 36b50bf248de3aee34041101a04f3ca180327cf2: classical metric MDS with fixed out-of-sample projection, non-Euclidean diagnostics and held-out alignment. CI https://github.com/FiveTechSoft/weights/actions/runs/46549486526 : 8 tests passed; runtime https://github.com/FiveTechSoft/weights/actions/runs/46549486463 : 1052 passed, 28 skipped, 214 subtests, 79.65% coverage. Synthetic geometry only; no actual LLM steering or universal manifold demonstrated. PR #27 stacked on #26 on #25; review chain before merging. PR #24 remains in download step at check time; investigate transport separately, retain preregistered data and hashes, do not claim five skills.

---

## 15. MIR-1 — interoperable intervention records and exchange (2026-12-01)

Sources: https://github.com/MIR-1-WSP/model-intervention-records at f239c740a84803c760e0db0fe5d2f23555af6707 ; https://doi.org/10.5281/zenodo.24342471 . MIR-1 v1.0, Patch v1.1 (wpp 0.1), Qualifiers v1.2, suite 1.7.0. Code Apache-2.0; text and records CC BY 4.0. Study license/attribution before reuse. Reference implementation inspected, not independently executed.

Goal: external compatibility layer for WSPLang records and interventions, not a replacement for engine/record.py, engine/wsp_causal_contract.py, engine/repair_patch.py, engine/repair_bundle.py or native_linker/native_link_replay. MIR conformance is a property of evidence format; WSPLang acceptance requires measured behavior and exact native replay. Separate these two verdicts in every report. A conformant record may describe an unsuccessful or harmful intervention only if claim/status/evidence honestly match; never present it as accepted capability.

| Gate | Implementation / experiment | Required evidence |
|---|---|---|
| R0 | Pin MIR release and run reference Python validator on bundled fixtures, including intentional failures; audit Go differential suite | Expected individual C-01–C-11 and P-01–P-05 outcomes, toolchain and hashes; no aggregate invented score |
| R1 | Draft export adapter from A+B+NERAL accepted native-link artifact and original checkpoint | Canonical MIR IDs, resolvable artifacts, actual evaluation inputs, run provenance, baseline and falsifier, invariants outside scoring metrics, wall time and honestly disclosed cost |
| R2 | Cross-format patch mapping: sparse set/add/scale and ordered dependencies, then native BF16/F16/GGUF cases | wpp-array-0.1 float32 test with P-05, separate native byte-identical replay and inverse tests; reject lossy or unsupported conversions |
| R3 | Import adapter with explicit trust boundary and private-copy writes | Hash/shape/dtype/coordinate/budget checks, lineage closure, protected tensors, path traversal/size/invalid number tests; never auto-execute external falsifiers; sandbox and opt-in for code execution |
| R4 | Exchange approved records and native payloads between local instances; registry export/import | Same base hash and ordered lineage, exact checkpoint hash after replay, independent behavior verification, full offline export without external service |
| R5 | External reproduction | Honest operator/funding disclosure, matched populations and exact dataset IDs, actual time/cost; only declare replicated when MIR criteria and real measurements support it |

MIR limitations to address explicitly: declared invariants are not evaluated by the validator; equal sample counts do not guarantee same samples; hash locators are weaker than bytes; independent funding/operator declarations are not verified; conflict detection is partial and is not semantic compatibility. P-05 is NOT RUN for native checkpoints outside the defined array container, not a pass. Add explicit placebo/ablation checks and independent held-out metrics on our side. Never invent retrospective cost, data or lineage. If historical information missing, retain draft or nonconforming report with reasons and prospectively rerun. Construction from scratch has no MIR v1 base; use a distinct WSPLang construction record rather than fake base. Proposed adapters mir_export, mir_import, mir_validate, mir_replay, mir_compose, mir_registry are names for future interfaces, not current opcodes. Do not fork another patch engine.

---

## 16. Disk-backed knowledge and dual-GPU research station (2026-12-01)

User confirms 2× RTX 3060 12 GB, 32 GB system RAM, Windows 11. 24 GB distributed VRAM, not unified memory; no claim of doubled throughput or sufficient memory for two full BF16 7B models. PCIe topology, peer access, storage type/capacity, drivers and PyTorch availability not yet measured. Use per-device placement, CPU-staged transfer if needed; avoid assuming NCCL/P2P works on native Windows. Measure rather than assume. CI remains CPU unit/probe platform. Full local GPU execution requires actual workstation access or user-run scripts and returned artifacts.

Hypothesis supplied in a text fragment (original source unavailable): keep thinking core resident and pull knowledge from a disk matrix; exchange knowledge across instances. Separate four experimental mechanisms:
- D0 ordinary mmap/offload of unchanged weights; same behavior, measure SSD random/sequential throughput, cold/warm decode, host RAM, VRAM and transfer overhead. No claim that storage offload separates knowledge and reasoning.
- D1 content-addressed local capability store: native coordinate patches and verified evidence, apply on compatible checkpoint only, replay/rollback privately. Index by capability contract, source/destination hashes, dependencies and measured scope. MIR-1 as external metadata, not trusted executable. Atomic install, bounded cache, no arbitrary code or network writes; validate imported artifacts.
- D2 fixed small NanoWSP core plus indexed external latent/operator matrix: compare core only, text RAG, n-gram/associative memory, weight offload, random memory and operator retrieval. Equal total storage, retrieval budget and inference compute where feasible. Test unseen prompts, reasoning tasks with newly supplied facts and composition, stale/missing entries and cache misses. Count all external storage/state; distinguish runtime retrieval from persistent weight acquisition.
- D3 two-process exchange via local filesystem/loopback first, then optional network with authenticated manifests and explicit user approval; verify compatible base, signature/provenance, content hashes, dependency closure and rollback. Different architectures require actual W2/W3 alignment and behavioral acceptance, not raw patch reuse. Transfer size, latency and independent results before/after; no uncontrolled automatic weight updates.
- D4 scale to MiMo/Inkling and constrained memory; compare quantized/sparse/ternary payloads, with post-quantization behavioral re-evaluation. Only pursue after useful evidence from D1/D2.

Hardware H0: capture nvidia-smi, torch.cuda.device_count and per-device properties, driver/torch versions, PCIe link info, free VRAM and RAM; benchmark small allocation/forward on each device, disk throughput and copy cost. Record commands and measured peak resources.
H1: small donor SmolLM2-1.7B on cuda:0, Qwen2.5-0.5B on cuda:1 for W2/W3; load sequentially if host RAM pressure, use bounded batches and CPU artifact staging. Run base and candidate independently; compare exact same inference settings.
H2: consider Mistral-7B and Qwen2.5-7B only after pilot and measured memory budget. Each 7B BF16 weight set alone is ~14 GB decimal, beyond a single 12 GB GPU before runtime overhead; use staged loading, validated quantized inference with native writable target or split/offload. No implicit equivalence between quantized activations and BF16 edits; report dtype, cast error and post-reload quality.
H3: use GPUs in parallel for matched PRISM seeds/baselines, NanoWSP trials and evaluation, or split larger checkpoint where backend actually supports it. Keep GPU 0/1 roles configurable. No extra GPU experiment until current pilot has evidence or explicit blocker.

---

## 17. Unified WSPLang execution plan — priority and stop gates (2026-12-01)

This plan supersedes the ordering in §13, not its evidence or historical protocols. One compiler, multiple typed sources; only one accepted native patch path, one causal acceptance mechanism, one evidence ledger. No claim that a universal neuronal IR already exists. The IR must initially be a versioned *contract plus model-bound payload*: semantic objective, scope, source type (rule / donor trajectory / reference geometry / trained spectral prior / isolated operator), hashes, tokenizer/anchor/layer bindings, shape/dtype, fit provenance, permitted writes and resource budget, protection requirements, lowering backend and results. A training prior is not an executable weight delta. Separate proposal, candidate, rejected, accepted and independent reproduction. MIR-1 is the export layer, not the semantic IR.

| Order | Work package | Dependencies / concrete deliverable | Promotion gate |
|---|---|---|---|
| 0 | Stabilize and close existing experiments | #24 result or documented download failure, #23/W1 negative results, #25–27 review and CI; H0 dual-GPU check | No pending/failed experiment labeled accepted; preserve sealed data and exact replay |
| 1 | Prove durable cumulative skills | Existing native linker: A+B+NERAL→5→10, with unchanged accepted checkpoints; independent semantic and prompt splits, causal ablations, joint controls | Existing 5-skill preregistered criteria unchanged; for 10 pre-register separate coordinate budget; distinguish coexistence from composition |
| 2 | First real geometric transfer | W2/W3 and M0/M1 + H1: small donor→recipient, 300–600 anchors / 20 differential facts if available, fixed maps and layer order | Pilot plan before inference; nonzero meaningful recovery above shuffled/recipient-only controls, preservation and separate paraphrase results; native saved/reloaded behavior. Fix numerical thresholds and sample sizes prospectively, do not tune sealed rows |
| 3 | Evidence interoperability | R0–R2 in parallel on CPU using already accepted A+B+NERAL, not waiting for new large-model result | Exact native replay plus actual MIR check report; honest missing fields and NOT RUN labels |
| 4 | Non-neural geometry on real model | N1/N2 with same recipient, capture and writer as step 2; symbolic cyclic/relational task with withheld entities/relations; one-hot/random/shuffled and donor-derived controls | First steering effect, then persistent improvement, independent generalization and preservation; no new writer |
| 5 | PRISM + reserved subspaces | G0–G2 and O0–O3 in NanoWSP, M3 diagnostics; compare conventional training, spectral and directional priors, exact reserved masks | >=3 seeds; matched tokens/compute, account for donor and external resources, nonzero-state/zero-state isolation, measured benefit not merely rank |
| 6 | Compose skills into operations | Test F(G(x)), G(F(x)) with unseen inputs and both constituent skills; no external calculator or retrieval in weights-only arm | Joint exact answers, causal ablations/order controls, no regression; register reusable typed input only with evidence |
| 7 | Persistent library and exchange | R3/R4 + D0–D3, store approved compatible patches, compare latent retrieval; local two-instance proof | Identical compatible checkpoint replay, measured quality/latency/bytes, explicit trust boundary; no claim of architecture-independent portability |
| 8 | Practical model improvement | MiMo-WSP (conclude, math/logic, independent benchmarks) and Inkling feasibility; H2/H3 after pilot, W4 up to 100 facts; O4–O7 algebraic continual learning later | Original/candidate/placebo and held-out general ability, actual GPU resources; GGUF reload and quantization survival; bounded RSI over successive novel tasks |

Next implementation is the pinned real cross-family pilot, not another speculative opcode. First complete existing download-dependent experiment or record its infrastructure failure; no relaxed acceptance. In parallel use CPU to run MIR reference fixtures and build a draft exporter. Every milestone has one hypothesis, falsifier, exact inputs, matched controls, measured output and stop/rollback condition. If pilot fails, diagnose representation/target quality on a separate development split, compare online alignment vs permanent write, record failure before redesign; stop after a preregistered attempt budget rather than unbounded parameter search. Larger experiments require new confirmation sets and measured memory. No calendar promise or percentage-complete estimate.

Operational rule: run a maximum of one primary behavior experiment and one lightweight infrastructure task per available compute budget; independent GPU arms only if resources confirmed. New links enter README and map to an existing gate or remain research backlog. Do not create isolated subprojects for each paper. Deliverables: reproducible programs, actual measurements, native checkpoints/patches, validated evidence and a single consolidated report per gate.


### 17.1 Corrected evidence inventory (2026-12-01)
- PR #15 (experiment/native-link-scale-5, head 9774e9aba8a65278c2368dc43aac2541b5d7ab23) **accepted within original canonical task protocol**: https://github.com/FiveTechSoft/weights/actions/runs/46540047744 . A 32/32, B 32/32, NERAL 150/150 (30 heldout, 120 familiar), DORAN 32/32, SOREL 54/54 (18 heldout, 36 familiar); base, placebo, own ablations all 0/300. Preservation loss 5/512=.9765625 pp. Exact replay https://github.com/FiveTechSoft/weights/actions/runs/46540047685 of artifact 15375189552 with ZIP SHA256 bbc33d1709d938687f69d86e846c4e3dabd1d5d0bc8e425aa71536ae73c7c7f1 : 99,427 coordinates, final fingerprint 6348c602f0daf38bfbef821d4f749385868c20c1677aa7d8b2235e4476ac0c2c. Not merged to main. Scope is coexistence of task-specific formats, not functional composition.
- PR #17 independent format audit https://github.com/FiveTechSoft/weights/actions/runs/46420341930 : A 32/32 all 3 formats; B canonical/question 32/32, reordered 0/32; DORAN canonical 32/32, reordered/question 0/32; NERAL canonical 150/150, single 137/150, question 0/150; SOREL canonical 54/54, single 1/54, question 12/54. Austen 1024 windows baseline 385 correct, candidate 362, 27 lost old hits and 4 gained (loss 2.64 pp of all windows, net 2.25 pp; NLL +0.7530). Ordinary addition 14/55 unchanged, subtraction 4/55 unchanged. Generalization and stronger independent preservation NOT certified. Do not equate original 300/300 with general semantic ability. Prioritize format/semantic generalization over adding counts; require fresh templates, unseen semantic values and broad controls.
- PR #16 ten-skill run https://github.com/FiveTechSoft/weights/actions/runs/46527952925 cancelled after starting compile, partial artifact 15443001100; no final acceptance verified. PR #24 alternative five-skill VESK/C run https://github.com/FiveTechSoft/weights/actions/runs/46542357401 cancelled in download (HTTP 503 from corpus fetch, no report). No change to protocol, no behavioral rejection implied. These are distinct from #15.
- Correct previous queue wording: canonical 5-skill milestone has evidence in #15; robust five-skill milestone remains open. Use the exact #15 artifact for later MIR export and audit, not a purported accepted #24 result. Continue W2/W3 real transfer with explicit held-out relation/subject and paraphrase evaluation. Investigate existing #18–22 before designing another format compiler; keep all old sealed datasets out of tuning.

- Real W2/W3 pilot preregistered and implemented in PR #28 https://github.com/FiveTechSoft/weights/pull/28 (stacked on #26, separate from #27), head e4ed8855dc602aa2c73b80caf12596e7e8296202. Plan lab/probes/pretrained_edits/IMPRINT_REAL_PILOT_PLAN.md; runner lab/probes/pretrained_edits/imprint_real_pilot.py. Pinned SmolLM2-1.7B, Qwen2.5-0.5B and CounterFact file hash; fixed 6000-row pool, relation split, 300 anchors/50 alignment holdout/200 background/20 targets/200 preservation, exact-token paraphrases; all arms and stop gates fixed before inference. Includes online aligned/shuffled, sequential donor-derived, single layer, shuffled, recipient-only label-guided and norm-matched random; no automatic publication unless behavioral screen and exact native checkpoint reload pass. Local command uses cuda:0 and cuda:1; bounded hosted CPU run after integration tests. No real transfer or local dual GPU execution claimed; pending actual report. MIR-1 exporter remains pending, no second primary experiment launched.

### 17.2 W2/W3 real-model pilot V1 selection outcome and fixed-gate V2 (2026-12-01)
PR #28 V1, head e4ed8855dc602aa2c73b80caf12596e7e8296202, run https://github.com/FiveTechSoft/weights/actions/runs/46562255621 : integration 32 passed; runtime https://github.com/FiveTechSoft/weights/actions/runs/46562255535 : 1049 passed, 28 skipped, 214 subtests, 79.60% coverage (separate branch from #27; counts not additive). Actual CPU pilot downloaded pinned checkpoints and dataset, scored 6000 cases in 234.253s total. Downloaded evidence ZIP 15447340691 verified sha256 65cc547513ece4ea14c09226540ce7eda7e7d8d00e4a07da55484665080e9276; report.json and pool.json examined. Donor 923/6000, recipient 678/6000, both 537/6000. Fixed selection yielded 238/300 fit anchors, 0/50 holdout, 200/200 background, 74/100 anchor-relation preservation, 20/20 targets, 100/100 target-relation preservation. Status INCONCLUSIVE, no arms or diagnostics, no weight writes or checkpoint. Not a behavioral rejection. 
V2 plan committed before edits cbca7d590102b7064e8a27ff56bfb138ed31c77c: expand to all eligible unique-subject cases in same pinned data, freeze V1's 22 anchor and 12 target relations, retain identical selection minima, writer and acceptance thresholds. Reuses screened V1 cases (no candidate ever evaluated); not independent confirmation. Head 8ae96eaaab044b27704c29b9b37b66d0c1a0e58c runs V2 on hosted CPU, adds selection regression tests and log verdict. Stop if full pool still insufficient; consider separately preregistered dataset/model pair rather than lowering sample requirements. No dual-GPU run or transfer success yet.

### 17.3 R0/R1 MIR-1 draft bridge (2026-12-01)
PR #29 https://github.com/FiveTechSoft/weights/pull/29, branch experiment/mir1-native-export, head a0e2a1d63f4b3141d9154727205b9f85235fcc2c. Plan lab/probes/pretrained_edits/MIR1_EXPORT_PLAN.md, engine/mir1_export.py, tests and CI. Uses upstream MIR-1 suite 1.7.0 pinned f239c740a84803c760e0db0fe5d2f23555af6707; reference positive/negative fixtures, native exact replay and finite BF16/F16/F32 sparse WPP set conversion. Historical source archive 15436522097 (SHA256 6182d52e6aeac47ce1c0201fef92b04870964ca0a7bfc5627b9372c48b9a57ea) from run 46540047744. Draft only: per-arm historical wall time and cost unknown, raw per-example predictions and full final-input archive missing; do not invent, C-07 expected fail, P-05 NOT RUN on safetensors, aggregate falsifier is not per-row independent reproduction. Preserve native ZIP and byte-exact replay; no untrusted import or automatic falsifier execution. Pending CI evidence; no merge or new behavioral result. V2 pilot smoke 34 passed, runtime 1051 passed, 28 skips, 214 subtests; real full-pool pilot still running at check time.

### 17.4 MIR-1 actual export results and independent parity audit (2026-12-01)
PR #29 run https://github.com/FiveTechSoft/weights/actions/runs/46566455051 : upstream positive/negative fixture checks as expected, 8 focused tests passed, native exact replay with 99,427 coordinates, historical aggregate falsifier true. Draft record sha256 b0eaf364cd8d9a0d094fc72852a5069782f1914cdfe996310c19866b00591dbe, WPP id c69c1e424bd07254a8233c0c4a6ee00fac7890a2bfdf50ef359f4abc5485c47b. C-01–C-06, C-08–C-11 pass; C-07 fails (undisclosed per-arm cost and time); P-01–P-04 pass; P-05 NOT RUN (base bytes not held in MIR store, native safetensors outside reference array execution). C-03 includes unverified remote locators; native checkpoint bytes were independently loaded and fingerprint checked in replay. No overall conformance claim. No new behavior measurement. Artifact https://github.com/FiveTechSoft/weights/actions/runs/46566455051/artifacts/15448091850, 2,388,322 bytes, ZIP SHA256 033ec790ec606e6048a9da7fb37ec2ba9a02d4f62285bdf71f690a2aecb121af. WPP JSON 4,681,824 bytes vs native ZIP 461,408 bytes (different packaging); retain efficient native payload. Local read-only audit of downloaded artifact verified all content-addressed blobs, compared 15 native descriptors against WPP, 99,427 forward + 99,427 inverse BF16 values exact, no negative-zero/nonfinite. This is data parity, not WPP application to a checkpoint. Run https://github.com/FiveTechSoft/weights/actions/runs/46566715476 repeated identical record and patch IDs after lint fix e2d10f4a3873ce61f2e2d3f1079abe5b1fe5196c (3 unused test imports; original runtime lint failed). Separate read-only auditor lab/probes/pretrained_edits/audit_mir1_archive.py and lightweight CI added to #29; pending its own run. No merge. Next R2/R3: prospective per-row and resource telemetry, robust native import trust boundary, exact apply/undo on private copies. Prioritize actual W2/W3 V2 result before expanding scope; real full-pool pilot still running at last check.

### 17.5 R2 WPP-only apply/undo gate (2026-12-01)
Independent CI parity audit https://github.com/FiveTechSoft/weights/actions/runs/46567033290 completed: 6 content blobs, 15 native descriptors, 99,427 forward + 99,427 inverse coordinates numerically identical; no checkpoint applied or behavior remeasured. Runtime after lint fix https://github.com/FiveTechSoft/weights/actions/runs/46566715481 : 1025 tests and 214 subtests passed (main-based MIR branch).
R2 implemented in PR #29, head cf4cfdac335471c02fce67255c74ce9a25639e76 (engine/mir1_roundtrip.py, tests/test_mir1_roundtrip.py, .github/workflows/wsplang-mir1-roundtrip.yml). Independently pinned payload SHA256 d7707712e7bee4f244da4218e7f0a7310a5e314b28ed528cf8a28487e01fe082, base and candidate directory fingerprints from #15. Accept only standalone sparse absolute set with exact prior, no dependencies, one safetensors file, exact representability, guarded tensor/coordinate budget, strictly ordered indices, source byte verification, independently supplied target fingerprint. Reuse repair_patch.export/PatchSession, never execute embedded code. Workflow supplies patch.json alone (original archive discarded), applies into private candidate, applies inverse into private restoration, checks source, target and restored byte fingerprints; no release until both exact gates. Tests include 13 rejection cases and duplicate JSON key. CI pending; no claim of actual WPP application, full MIR conformance, network trust, or new behavior. V2 real transfer still running. Continue that primary experiment; no new model experiments launched.


### 17.6 R2 verified and public documentation (2026-12-01)
PR #29 tested head cf4cfdac335471c02fce67255c74ce9a25639e76: https://github.com/FiveTechSoft/weights/actions/runs/46567520433 reports 23 focused tests passed, exact_apply=True, exact_undo=True, source_unchanged=True, native_archive_used=False, behavior_remeasured=False; 99,427 forward and inverse coordinates, 8.692818046 s CPU (excluding downloads). Original/restored safetensors SHA256 88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342; target 6b409a3f53bea82054698e6c0aef4700cf5e632ca2ba4c74ee941792ce46314b. Runtime https://github.com/FiveTechSoft/weights/actions/runs/46567520410 : 1040 tests passed, 28 skipped, 214 subtests, 79.00% coverage. Historical draft C-07 still fails and P-05 not run. Exact same-base interchange only, not cross-model portability. Code integrated into main via PR #29. Public guide docs/mir1_interoperability.md and docs/mir1.html explain export/import/undo, trusted hashes, commands and scope.
V2 run 46564027808 cancelled at 90 min after downloads/load; no selection or arms in partial report. Artifact paths were wrong; instrumentation and corrected paths implemented in PR #28 at bb9acef279de8ddc5bf91c3cc0c06d222e38c951, pending verified retry. No behavior result claimed.


### 17.7 MIR-1 integration into main (2026-12-01)
PR #29 merged at 76863dc8af5c59002c822e54d86c51e18b8e0115 after all four tested-head workflows succeeded: 46567520470 (draft export), 46567520410 (runtime), 46567520327 (parity), 46567520433 (WPP-only roundtrip). Nine added files; no overlap with main documentation changes. Restricted experimental Python tools only; identical source checkpoint, explicit target and payload hashes, no arbitrary external execution. Historical draft C-07 remains failed, P-05 not run by MIR reference validator; native apply/undo exact. No cross-architecture claim. No other PR merged. Post-merge CI and Pages deployment require separate confirmation.


### 17.8 V2 actual alignment and exact-batch correction (2026-12-01)
Post-merge main runtime https://github.com/FiveTechSoft/weights/actions/runs/46591550510 : 1040 passed, 28 skipped, 214 subtests, 79.00% coverage. Pages build/deployment https://github.com/FiveTechSoft/weights/actions/runs/46591549662 succeeded; separate custom deployment 46591542890 failed historical Git provenance test (not MIR regression). 
Instrumented V2 https://github.com/FiveTechSoft/weights/actions/runs/46589842737 : 36 focused tests passed. Downloaded evidence ZIP 15459720965, verified SHA256 e07d9f5c152040dbe9f555b8b706436cb36625d6ea457f368eac7b7ffb8039fe. Actual CPU BF16 full screen 18,080 cases: donor 2852, recipient 2179, both 1694; anchor partition 731 both-correct, target 963. All fixed sample counts met (300/50/200/20/100/100). Fourteen paired layers 5–18 aligned; 50 independent anchor RMSE lower than shuffled in all 14, relative reduction range 21.8913–36.5023%, mean 29.7435%; CKA .70807–.88961. Geometry is real but behavior unverified. Stopped before online steering and writes: one of 220 primary baseline top1 predictions differed when subset was rebatched (case 14382, pool row 1184, preservation: screening 6747 vs subset 279). Possible batch-dependent BF16 arithmetic; not proven. Base paraphrases 4/40. No candidate measured, no weights published.
PR #28 amendment ae6994318156ad53126d985cf36bdc4037c370db; implementation 8ed23940c9e08dd07f714fe39d8bd36a91cbf11e and focused tests 12d74a73e0085b73c35d44f56a1e6e714564abe5: reuse original screening batches in identical member order for primary evaluation and online steering; only selected rows count, sparse hooks touch only target rows. Archive batch membership and check tensor hashes around capture/online. All 220 baseline predictions still must match fresh full screening before writes; keep all old gates, data, model revisions and writer unchanged. No reuse of stale predictions or removal of the discrepant case. Pending CI retry, no transfer claim. 


### 17.9 V2 frozen selection — remove repeated full-pool screening (2026-12-01)
Exact-batch retry https://github.com/FiveTechSoft/weights/actions/runs/46594186833: 38 focused tests passed; the hosted CPU step timed out after 25 minutes, with only 976/18,080 donor predictions completed (1468.71 s reported). Partial artifact 15461852601, no completed selection or behavior arms. Resource failure, not a rejected transfer.
The earlier complete screen artifact 15459720965, ZIP SHA256 e07d9f5c152040dbe9f555b8b706436cb36625d6ea457f368eac7b7ffb8039fe, was re-opened and verified: 770 selected rows (300 fit, 50 alignment holdout, 200 background, 20 targets, 200 preservation). Freeze those cases and their historical screening provenance. PR #28 preregistration 60c0708d2f6c584b0357357687f486ea37667879, implementation 46aa4285468b35a715a667f0414937ae42be492d, tests 39523be75ff2da5e9ea65e81544c094d1d378f6a, CI ad728903fed587724a6d2cefbf0163b072c96eaa. No fresh full-pool screen required; regenerate and compare every tokenizer row, require pinned model/dataset hashes and complete archived predictions, rederive and verify selection exactly. Fresh donor target (20) and recipient primary (220) eligibility on original batch schedules; fresh baseline and paraphrases must match after capture. Historical anchor eligibility is explicitly not re-screened; all activations, geometry and intervention outcomes recomputed. Record old/new predictions without selecting a new cohort. Same writer, rank, controls and thresholds, no behavioral result claimed. One bounded CPU retry; if infrastructure prevents completion again, use the local dual-GPU runner rather than repeating hosted CPU jobs. No changes to main implementation and no merge of experimental PRs.

#### Diagnostic decision tree (no new trial or parameter change yet)
Independent inspection of the pinned V2 pool: 300 fit anchors cover 14 relations; three (P103=100, P176=52, P364=47) account for 199/300. The 50 alignment holdout cover 10 relations within the anchor partition; the 20 target cases span 8 disjoint target relations. Thus held-out alignment RMSE is not evidence of relation-level generalization. For all 20 targets, the chosen last-subject token precedes the final prompt token in both tokenizers. Under causal attention it cannot see the subsequent relation suffix; subject representations may carry entity knowledge but are not necessarily conditioned on the requested relation. This is a plausible limitation, not an observed cause of behavioral failure.
Use the frozen trial to distinguish alignment (held-out map vs shuffled), readout (online desired vs shuffled at unchanged weights), and consolidation (persistent candidate vs controls). If online fails, do not optimize Woodbury hyperparameters against these 20 facts: design a new preregistered development cohort comparing subject-only vs relation-conditioned final-token or multi-position trajectories, measure true-token rank/margin as diagnostics, and keep fresh confirmation facts disjoint. If online works but consolidation fails, investigate actual cast-applied residual error, key conditioning and preservation, not another alignment sweep. If primary behavior improves but paraphrases fail, evaluate relation/format invariance on fresh data before expanding target count. All are conditional research directions; no behavioral conclusion until actual arms execute.


### 17.10 D1 causal diagnosis: transfer the aligned component without erasing the recipient complement (2026-12-01)
Prepared while primary V2-Frozen run https://github.com/FiveTechSoft/weights/actions/runs/46599732027 was still in progress (40 focused tests passed, real-model outcome not yet available). Review its outcome before D1 actual inference. PR #30 https://github.com/FiveTechSoft/weights/pull/30 stacked on #28, initial diagnostic head 201ce3828f14ebedb9fe2f444161a736f74d7f4c; workflow guard c4d6f649883b1530c1668498b24fabb7b79d8940 to skip inherited full pilot for stacked PR (initial automatic trigger observed). No new heavy diagnostic job launched, focused CI pending.
The centered Procrustes map has rank <=128, so full activation replacement can remove recipient information outside its image. Define Q as an orthonormal basis for span(Alignment.right) and use h_new = h_current + ((h_donor_mapped - h_current) @ Q) @ Q.T, preserving the orthogonal complement before dtype cast; use current state at each hook, not the pre-intervention recipient state. In an executed local NumPy synthetic check (seed 20261201, 20x896 states, 128-dimensional random orthonormal image), full replacement orthogonal drift 124.77123819114837 vs projected drift 4.622820519875528e-14, mapped image residual 5.108431917235237e-14. This is algebraic evidence only, not a result on real LLMs. BF16 cast and downstream dynamics may still introduce interference.
Preregistered plan lab/probes/pretrained_edits/IMPRINT_CAUSAL_DIAGNOSTICS_PLAN.md, engine/imprint_subspace.py, diagnostic runner imprint_causal_diagnostics.py. Use a separate fixed development cohort of 20 historically differential facts round-robin across target relations, excluding all 770 V2 selected rows; recheck current eligibility with original screening batches; same 300 fit/50 holdout anchors, same layer band and rank. Compare subject vs final prompt token, full vs projected steering, each vs cyclically shuffled target-state control (8 online arms). Record full-vocabulary greedy, true-token strict rank and margin, per-row data, held-out alignment geometry and exact restored baseline/source tensor hashes. No gradient, no persistent edits, no release, no generalization claim. Real diagnostic invocation is local/manual after V2; CI currently runs software tests only. If V2 online already works but writer fails, investigate consolidation/cast residual instead. Future confirmation must use new data, preservation and paraphrases; do not tune on V2 targets.


### 17.11 Frozen V2 numerical reproducibility blocker; D1 same-session calibration (2026-12-01)
Actual V2-Frozen https://github.com/FiveTechSoft/weights/actions/runs/46599732027 stopped before capture/steering/weight writes. Verified artifact 15464801128 ZIP SHA256 a943ccdd72a4c3f23a5b13f4d92ebf72a57623e61f4d63f9073c580e3835cb24. Same checkpoint/dataset hashes, original batches, BF16 CPU, two reported torch threads and pinned software; donor 19/20 (changed pool row 328, case 13282), recipient targets 0/20, preservation 98/100 and 99/100 (changed rows 889,2931,1184), paraphrases 4/40. Cross-run numeric cause unresolved; not a transfer failure. V2 gates unchanged. No more repeated hosted CPU pilot.
PR #30 focused https://github.com/FiveTechSoft/weights/actions/runs/46601363956 : 46 tests passed. Runtime 46601363945 failed unused torch import, fixed 25d2c80c21c06c9cf11e69bd98d16ad1293d9b2c. Inherited full pilot skipped in 46601363991. Before any D1 real-model evaluation, preregistered amendment c10d2e3a41cab26d0674f6b28caed4483dc53a8b, implementation 6e3fa57d5b973a181ff50ae9b5e0f5e52d8ab4ed, paired tests 8e9a2b6e00f95f16599b8cb9d72a3f1397b6f8cf, local instructions 99b46c2b3e2ca7033ca1dc785a7686fe83b578dc. D1 is distinct online diagnostic, FP32 deterministic default with full matmul precision; fix cohort, repeat donor/recipient baseline twice in same session, record historical changes. Fixed eligibility mask (at least18/20) prior to any arm; no removal/replacement, all rows reported. Promising only >=4 more eligible hits than shuffled and positive median paired margin delta, no behavioral certification. Offline executed inspection of archive: 529 additional historically differential rows, 10 relations, 20 fixed development cases exactly two per relation, unique subjects, no V2 overlap. Local accelerator invocation documented. Latest tests pending, no actual D1 steering or GPU access. Do not equate historical differential labels with current FP32 eligibility. 


### 17.12 D1 compact real-model diagnostic (2026-12-01)
D1 same-session calibration software verified: focused run https://github.com/FiveTechSoft/weights/actions/runs/46604948900 : 47 passed; general run https://github.com/FiveTechSoft/weights/actions/runs/46604948954 : 1064 passed, 28 skipped, 214 subtests, 79.61% coverage. Inherited V2 full pilot skipped. No transfer measured yet.
Offline inspection of pinned screen ZIP (SHA256 confirmed locally) and fixed 20 D1 cases found original batch schedule processes 18 batches / 288 rows per model (268 unrelated companions). Because D1 uses fresh same-session baselines rather than historical exact BF16 scores, compact mode can evaluate only the 20 selected rows, grouped by exact input length and fixed order: 9 donor batches, 7 recipient batches. 93.06% fewer rows per target evaluation; not a measured runtime speedup. Capture subject and final-token states jointly in each forward (same fixed 300 fit + 50 holdout + 20 development rows) rather than twice.
PR #30 amendment f98b9fdad1a9d159ba27aa060935bb78b9e1c12e, implementation dac8da414df3f93e58032578c75591c90977b567, tests bba6b007fef3c5573af40f0568559d2c869f79c9, CI 3f63124ba4383bdca896f5ef67c446e2e1e60133. Single bounded hosted CPU D1 diagnostic (20-minute inference step, partial reports uploaded); this is not a repeat of full V2 selection/writer. FP32 deterministic, identical compact plan for all arms, same 20 cases/eligibility mask >=18/20, eight online controls/arms, no persistent edits. Local GPU still not accessible from assistant environment. Do not retry hosted CPU automatically after resource failure, do not claim independent confirmation or modify acceptance gates. New tests and actual run pending.


### 17.13 D1 completed: final-token signal, D2 local confirmation (2026-12-01)
Actual D1 compact CPU FP32 https://github.com/FiveTechSoft/weights/actions/runs/46609331516 : 50 software tests passed; diagnostic completed in 178.440157 s. Downloaded evidence 15466784639, SHA256 031cf5db2dc8b7f89e2467a2234b03d18240566a7aef7de42bc8c22ff5558173 verified. All 20 reported, 18 fresh eligible. Base eligible 0/18, subject full aligned 0 vs shuffled 1, subject projected 0 vs shuffled 0, last full aligned 3 vs shuffled 0, last projected 3 vs shuffled 0. Last projected paired median margin +0.4762773514, last full +0.4181375504. All-cohort base 2/20, last full 4/20, last projected 5/20. Exact restored baseline and source unchanged. No promising arm under D1 preregistered gate >=4 net over control; no persistence. Last-token alignment heldout RMSE reduction vs shuffled 44.4–74.4% (14 layers), subject 21.8–36.5%; geometry is not proof of knowledge transfer. 
User offered local two RTX3060 test. D2 preregistered on PR #30 (794a544013c49abedf0c9e19627b9dcecff4e033), 100 fixed fresh cases from same archived pool, 10 per relation, exclude 770 V2 and 20 D1 rows. Offline selection computed, case IDs SHA256 c8278ef75a70f20f767730fe5be918d497321997bc470ec23ed523bf030a4e0b; global shift 1 has 0 same answer collisions, within-relation shift 10 has 17 (conservative, kept). Last-token projected aligned primary, global and within-relation projected shuffle, full aligned diagnostic. Fixed FP32 compact schedule, repeated fresh baseline, >=85 eligible, >=15 recovered, >=10 net hits above each control, exact paired p<=.025 for both, positive median paired margin; no model write or release. D2 code 0a2e0e3fbb59749f937b757ac2a2dd9bacfe1615, CUDA bookkeeping fix 9b581436fcdde1486e8077c0218f22db2c41d292, tests c54a8fe01aa067fe464e07aab85b235259ec85fd, Windows launcher scripts/run_imprint_d2_local.ps1 b176327a62521400ee48f7a47577246a82a01743, instructions dddd2de7673d8f75e69bb18041ccf6ca893d5ac4. Disable automatic D1 repeats 4d04aaa6ecb0ba805104d354f31798e6d1d33c43. User can run from experimental branch, not main. Local GPU access and Windows launcher execution not verified; actual D2 report pending, new CI pending. No new hosted heavy trial. Only if D2 passes proceed to separate permanent write confirmation; if relation-matched control closes gap, investigate representation of relation vs entity.


### 17.14 D2 local dual-GPU evidence audit (2026-12-01)
Actual user-supplied D2 evidence ZIP SHA256 e65ecce5f5c65bdad6fc0125346d6060096de3e87d4de746f20d12bb26da8a7d, report/evaluation/log inspected without executing archived content. Runtime 227.484 s including download; RTX3060 x2, Windows, torch 2.14.1+cu130, FP32 deterministic, allocator peak 6.432 GiB donor / 1.891 GiB recipient (not total board usage). Archived full screen ZIP SHA256 independently rechecked. All 100 selected rows exactly equal frozen pool rows; unique, no overlap with 770 V2 or 20 D1; deterministic D2 selection independently reconstructed, case hash c8278ef75a70f20f767730fe5be918d497321997bc470ec23ed523bf030a4e0b; fit/holdout rows exact. Fresh 96 eligible; 3 recipient already correct, 1 donor changed. Repeated and restored base reports exactly equal; donor repeat equal; report states source/donor unchanged, no weight edit. These are checks on reported evidence, not independent rerun.
All 100 base 3, projected aligned 37, full aligned 35, global shuffled 0, same-relation shuffled 28, restored 3. Eligible 96: base 0, projected 35, full 33, global 0, relation 26. Projected median paired margin +1.0561285; relation control +0.3862886. Global paired wins/losses 35/0, exact McNemar p=5.820766e-11; relation 12/3, net +9, p=.03515625. D2_NOT_SUPPORTED correctly: misses >=10 net and p<=.025 vs relation control. Do not relax gates. Projected vs full 5/3 discordant, no clear superiority. 23 both correct vs relation control, 12 aligned only, 3 control only, 58 neither. 17 same-answer collisions in eligible same-relation control (aligned 6, control 5); exploratory noncollision subset 79: aligned 29, control 21, 9/1 discordant, exact p=.021484375, post hoc and not a new acceptance. Control predicted the swapped item's different correct label in 5/79; global control in 9/96. High matched-control recovery cannot be uniquely attributed to relation knowledge; original recipient latent knowledge, shared answer distributions, and other features confound it.
Baseline rank strata eligible: 2–5: 64 rows, 29 aligned recovered, 23 matched-control; 6–10: 13 rows, 5/3; 11–50: 15 rows, 1/0; >50: 4 rows, 0/0. 34/35 aligned recoveries were originally top10. Stronger evidence for eliciting existing knowledge than adding absent knowledge. Mean heldout RMSE reduction vs shuffled anchors 67.94% across 14 final-token maps. Not persistence or generalization. Examples aligned only with different-answer matched control include Le Figaro / French, Mayo Clinic / Rochester, GIC Private Limited / Singapore. 
Proposed D3 (not yet implemented or executed): fresh same-pool 70 differential facts, 10 each in P37,P27,P937,P108,P178,P30,P159, exclude V2/D1/D2, deterministic cap 5 per recipient answer token within each relation, skip strata unable to supply 10. Offline feasibility verified on remaining candidates, case-ID array SHA256 1703f356eb9985e3dc92501985fd6c294c31c64afda8337cf51b7bfd45df7eee, within-relation permutation (sort by recipient label then pool index, rotate by 5) SHA256 c799f0bf82f42a368c2418e7fcdb875c2120716dd9a0d395d35c8fe5236d6cd4, zero same-label collisions. This changes evaluation cohort and must be preregistered as a new trial, not D2 retry. Compare donor-specific centered residuals vs uncentered aligned, same-relation different-answer permutation, and recipient-only relation control using separate calibration anchors. Define contrasts and fresh rank strata before inference. No persistent writer until entity-specific gain and preservation are sufficiently supported. No new local execution requested until plan/code are ready.


### 17.15 D3 implemented — relation-calibrated entity-specific diagnostic (2026-12-01)
Preregistered on PR #30 in 92fe7d6e78f360ca54340e31270e9a80d89dd6b2. Independent offline recomputation from verified screen ZIP confirms 70 D3 cases, 7 relations with 10 cases each, no overlap with V2/D1/D2, zero same-label collisions in fixed same-relation swap, and 49 separate historically both-correct calibration cases (7 per relation). Case SHA256 1703f356eb9985e3dc92501985fd6c294c31c64afda8337cf51b7bfd45df7eee, permutation c799f0bf82f42a368c2418e7fcdb875c2120716dd9a0d395d35c8fe5236d6cd4, calibration fe361f0f93be5d04e4ecf70d7db7986bf2a7f76a2dd07297619193a39f9fa1fb. All fixed before inference. Same 300 fit/50 holdout, FP32 deterministic compact batches, final token, rank128. Primary maps donor residual relative to its separate relation calibration mean onto recipient calibration mean and replaces only the aligned subspace. Matched centered different-answer shuffle and recipient-only relation mean controls; uncentered aligned and shuffled diagnostic arms. >=60 eligible, >=14 recovered, >=8 net above each primary control, exact paired p<=.025 for both, positive median paired margin and exact restored base/source unchanged. All rank strata and per-row results archived; D2 remains NOT_SUPPORTED, no inference about new knowledge from rank alone. Code 7db94b4d8dd3215fed2afa004ffb9936f6b76037 and 39907a5b09bfe93c3d2cc3f3bb3083868374e7c4, tests 301f0d010686b662365ae352645f533ad2233f7c, launcher protocol switch e476ed8f2fb6958e30b6119b52a48cf80327e3c6 and preflight hash correction 951872fdc82cfea7fae9655d6146c419c99bec04. User can pull existing branch and run `powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_imprint_d2_local.ps1 -Protocol d3` in existing CUDA venv. Prior D2 Windows execution verified; D3 not yet run on models. Focused CI pending; no merge or persistent weight editing.


### 17.16 D3 evidence audit and D4 recipient-only test (2026-12-01)
Actual local D3 ZIP SHA256 1b169c4a7b4ab674028fb12f9d98c5b01b3e38ff637929eebdfbb02d71c32b98 (88884 bytes), report/evaluation/log inspected. All 70 targets, 300 fit anchors, 50 holdout and 49 calibration rows exactly match pinned historical archive; 469 unique cases; all three preregistered case/permutation/calibration hashes reproduced, zero equal-answer or cross-relation control collisions. Recomputed eligibility, all arm correctness flags, paired counts/p-values; repeated and restored base exactly equal, donor repeat equal; source/donor unchanged as reported, not independently rerun. Windows RTX3060 x2, torch2.14.1+cu130, FP32 deterministic; 158.781 s, allocator peaks 6.434 GiB donor/1.887 GiB recipient.
All70 base1, centered22, centered shuffle13, recipient mean20, uncentered26, uncentered shuffle16, restored1. Eligible66 base0, centered21, centered shuffle12, recipient mean17, uncentered24, uncentered shuffle15. Primary paired median margin +1.0050268; centered vs shuffle 13/4 discordance, net+9, exact p=.049041748; vs recipient mean 9/5, net+4, p=.423950195. D3_NOT_SUPPORTED correct. Uncentered vs recipient mean exploratory 14/7 discordance, p=.189247; vs uncentered shuffle 14/5, p=.063568. No demonstrated superiority after centering. Recipient mean recovered 17 cases, all originally rank2–5; uncentered recovered 18 rank2–5 and 6 rank11–50, none above50. Centered recovered 15 rank2–5, 2 rank6–10, 4 rank11–50, none above50. Recipient mean uses donor-derived alignment basis, so not fully donor-free. Strong reason to test recipient-only retrieval, not proof of new knowledge or permanent editing. D3 focused software run 46641248278: 56 passed, heavy job skipped.
D4 preregistered 960559925614d3d8233165da897695ac0e3ee1d3; code 8d0a01b9e002fa8edea8126aeb0f19335308272f, synthetic tests 8e612c505c93a84bf79be572af6bf674de2e8f06 and d77cbf2ba02fd31c21b5816715da5f1e37a1ecb7, local launcher 0664b604b3c8045b7f7cca661dd9680653be3808, archive cohort CI 66e6947dd3287caff914e83c52a4097bacf4daa1, per-relation report 1f115e4ff3e6e048d110a8c26101c88c9d2c3832. Fixed 60 historically recipient-wrong and 60 recipient-correct cases from six relations (P108 omitted because only one remaining eligible preservation example), disjoint from all 1009 prior selected/calibration rows; 300 new recipient-only PCA fit rows, 42 reused D3 calibration rows. Verified feasibility and four hashes offline before implementation. No donor runtime, historical donor predictions used only to exclude old cohorts; historical joint-tokenization filtering remains a limitation. Explicit oracle relation metadata. Compare relation centroid projected to recipient-only PCA rank128 against pooled centroid, wrong-relation centroid, and direct calibration-derived logit bias. Fixed FP32, layers5–18, fresh same-session masks >=54 targets and >=54 preserve, primary >=12 recoveries, >=8 net and p<=.025 vs global and logit controls, positive median paired margin, >=95% preservation. No model writes or certification. New software CI pending; no actual D4 inference. Windows command `powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_imprint_d4_local.ps1` from existing .venv-d2 on the experimental branch; only one GPU. Do not equate oracle-routed retrieval with general reasoning or persistent learning.


### 17.17 D4 audit and D5 bounded residual calibration (2026-12-01)
Actual D4 evidence ZIP SHA256 d7b192e59cb3376c9fb0e29e05e65b2228b5c9f92f71dc39e43d41523dddc125, 91930 bytes. All 462 case IDs unique; four cohort hashes reproduced; every stored evaluation/fit/calibration row exactly matches pinned screen archive; all correctness flags checked against recipient labels, repeated/restored base exact. Reported source/state unchanged, not independently rerun. Windows RTX3060, torch2.14.1+cu130, FP32 deterministic; 57.312s, 2031482880 bytes peak allocated (1.892 GiB). No donor loaded, explicit oracle relation routing; historical joint-screen provenance retained. Target eligibility59/60, preserve54/60. PCA16/59 recovered,51/54 retained, net+13; direct logits15/59,47/54, net+8; global3/59,14/54 net-37; wrong relation0/59,0/54 net-54. All120 accuracy base55, PCA70, logit65, global17, wrong0, restored55. PCA vs global target paired wins/losses14/1, p=.0009765625; PCA vs logits6/5 p=1, net+1; preservation PCA vs logits6/2 discordance. Primary median paired target margin +2.0444, logits +1.8371. D4_NOT_SUPPORTED correct (94.44% retention below 95%, no target superiority vs direct logits). PCA target recovery by base rank 2–5:11/18,6–10:1/9,11–50:4/17,>50:0/15. PCA explained energy 98.42–99.16% of calibration-fit anchor variance. No permanent weights changed. Focused software run46647588970: 59 tests passed, actual D4 cohort verified, heavy D1 skipped.
D5 preregistered 76f445e07c72ac019bce8266e351fe2af08589ad. Fit/centroids unchanged; use old D4 120 cases only for development. Fresh disjoint 240 heldout cases (120 historical wrong,120 historical right,20 of each in six fixed relations, cap10 per answer); 1429 old distinct indices excluded. Independent offline selection from archive confirmed hashes a8ed0cb1b6762be1b67f6d26663d67c80e660cbb653862d8a1e70679ef551eea and 825b461111218c5067056bea3b52f6f4c4f018f2a64e1a37f926b7bbfaaff131. Same fixed grid for PCA and logits: zero, constant alpha .25/.5/.75/1, confidence-scaled alpha/(1+base top1-top2 gap). Select independently on D4 development with >=95% retention, maximize net gain, deterministic tie rules; freeze before measuring any holdout baseline. Holdout >=100 eligible each class, >=24 recoveries, >=95% preservation, >=10 net gain, positive target median margin, joint >=10 net above tuned logits and p<=.025, joint positive vs base p<=.025. Report full-strength diagnostics, all development policies and holdout rows, exact restored state. If fails, stop centroid family (no additional tuning on holdout); if supported, investigate oracle-free routing/paraphrases and separate persistent writer. Code 0be3daff1093caf5e2434f28c0b772a04c6541c4, 0fa8330d0a47f19ad793f553a553349e8b5c25b3, 5f3a66157e171162c80ba6580bf61a038e695217; tests 7cc417d08b1ef48ab4cd790ec3c98bbbfae3a8f0, Windows launcher fdbf1902155b588cd4e6a33825d75536fa008b6f, CI 4d2702bea959367356d879d720f0aa4ec536b95a. D5 code pending CI; no actual model inference, no merge. Local command `powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_imprint_d5_local.ps1` from existing .venv-d2 and PR30 branch.


### 17.18 D5 verified and D6 cross-task validation (2026-12-01)
Actual D5 ZIP SHA256 68bdafcec50c5d400c62545022f383d315ec5341edb98f8436b4f66b21d2fdac, 702 unique stored rows exactly match pinned archive, both holdout hashes reproduced, all development/holdout arm correctness flags checked against labels. Selected constant .25 for both PCA/logit on D4 development, tie rules favor earlier constant .25 for PCA. Holdout 120 wrong/117 right eligible, PCA37 recovered/115 retained/net35, logits14/115/net12, full PCA40/106/net29, full logits37/101/net21. All240 base117, PCA155, logit130, full PCA148, full logits139, restored117. Joint eligible PCA vs tuned logits 27/4 discordance, p=3.39532271027565e-5, vs base37/2 p=2.841261448338628e-9; median paired target margin +2.0656223. 98/120 ranks improved, 12 unchanged, 10 worsened; median 10.5->3, MRR .1627366->.4567302; top1 0->37, top3 27->65, top5 42->72, top10 60->91, top50 96->110. Examples Perm Russian 228->11, Getlink Paris38->7, Helmut Kohl Berlin7->2, Combatant Clergy Association Tehran181->545. Reported source/state unchanged, repeated/restored base exact; 74.031s, 1.895 GiB peak allocation. D5_ONLINE_SUPPORTED in same corpus with oracle relation routing, not permanent model improvement or general reasoning. Focused CI46650879572 62 tests passed and actual D5 cohort hashes verified.
D6 preregistered 30cba2ffd19cbe8b571bbcd21d9bb24f605967e8; implementation ced313cdddbdbaecf4782566c498ff6bc22795bc, tests 3dbce1df4b946cdf6672f5042b8cfac81f65d03e, launcher b3d7ce987126b4bbe4e5aee5b20bd88b6448a1a8, CI 98e6981d0e734ce2946170abe8d6d6bc28b3ff9e. Pre-inference correction a395e1be6d2cfa9509506920ef121f03830b8f65 / 504d0a47dda2f1ba441aa9eca5b5f27c77236f27 eliminates fixed numerical answer-rank shortcut in arithmetic distractors, adds option-only baseline, recaptures fit+factual calibration jointly as in D5. Fixed alpha .25, rank128, same layer band. One valid distinct paraphrase per D5 fact (up to240), six factual centroids unchanged in data/method; synthetic arithmetic and order-deduction 96 calibration and120 heldout each, fixed seeds, no shared underlying problems between splits, choose first16 correct calibration cases per task. Task-specific centroids, global centroid PCA diagnostic, fixed logit bias control, all ranks and both full-vocabulary and constrained choice correctness. Separate exploratory domain gates >=100 valid, >=20 each baseline wrong/right, >=10 net vs base, >=8 vs logits, >=95% retention and paired p<=.025 for both contrasts; no retuning. Synthetic choice tasks do not establish free-form reasoning, factual paraphrases reuse entities/corpus, explicit oracle routing remains. D6 actual model run and new software CI pending. Local command `powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_imprint_d6_local.ps1` from existing .venv-d2 on PR30 branch, one GPU. No weight modifications or merge.


### 17.19 C2W — Context to Weights: consolidate transient context into persistent parameters (2026-12-01)

New priority research direction proposed by the project owner. Instead of transferring another model's knowledge or moving the recipient toward a relation centroid, let the frozen recipient process genuinely new information in context and use its own context-conditioned representations as a teacher for a reversible closed-form weight edit. The goal is ordinary inference on a cold-loaded checkpoint without the original context, external KV cache, runtime hooks, retrieval, oracle routing or gradient training. KV replay alone is not learning; cache entries cannot generally be copied into parameter matrices because of softmax attention, query dependence, layer interactions and positional encoding.

Detailed experimental protocol: [CONTEXT_TO_WEIGHTS_PLAN.md](lab/probes/pretrained_edits/CONTEXT_TO_WEIGHTS_PLAN.md) (initial plan committed in 17c9ba55df171e11890d5ac905905a3306aeb04f). Status: PLANNED, not implemented or executed; thresholds are proposed prospective gates, exact manifests/hyperparameters to be frozen before inference. Same pinned Qwen2.5-0.5B recipient and existing one-RTX3060 local FP32 environment. Ten balanced randomized fictional facts with two counterfactual assignments, separate learning and held-out paraphrases, unrelated preservation and language NLL, all fixed before inference. 
- C2W-0: bare, relevant, neutral, wrong-world and unrelated contexts; demonstrate actual assignment-sensitive use of new context.
- C2W-1: capture prefill K/V, positions/masks, attention outputs and residual/down_proj states; verify prefix-cache replay reproduces ordinary context inference.
- C2W-2: causal matched prefix-cache swaps by fixed layer bands, K-only/V-only diagnostic, sham and wrong-entity controls; distinguish causal cache signal from correlation.
- C2W-3: compare cache-mediated attention deltas and full teacher residual contrasts on bare questions; oracle replay only an upper bound; select bounded intervention on development only, compare random/permuted/logit controls.
- C2W-4: compile with existing dual ridge/Woodbury trajectory primitives and background preservation, sequential remeasurement, exact source/patch provenance, fixed budgets and separate explicit-answer closed-form baseline. Do not equate successful residual-only consolidation with direct KV compilation.
- C2W-5: save standalone checkpoint, terminate writer, cold-load standard model without context/cache/hooks/sidecars, score independently and demonstrate exact inverse rollback.
- C2W-6: pilot >=8/10 facts recalled on >=3/4 held-out paraphrases per fact, >=6 net facts vs base, >=4 vs sham/permuted; >=95% preservation, limited spillover, language NLL <=+0.10 nats/token. Independent confirmation on 40 new facts x3 fixed seeds, fact-level statistics, no retuning on held-out data; compare cache-specific benefit against residual-only and explicit-answer writer. 
- C2W-7: only after confirmation, 10->20->50 cumulative facts and conflicting-update/rollback tests. Later documents/rules and larger MiMo/Inkling models, not initial proof.
First implementation limited to C2W-0/1 and replay software tests; then proceed conditionally. Do not divert into endless centroid-strength tuning or interpret D6's factual gains as evidence of new knowledge consolidation. Keep D1–D6 records unchanged and separate. No large-model run, persistent writer, release or merge justified by this plan alone.


### 17.20 C2W execution matrix — A1/A2 first (2026-12-01)
Concrete pilot design: [C2W_EXPERIMENT_MATRIX.md](lab/probes/pretrained_edits/C2W_EXPERIMENT_MATRIX.md), committed in be3c56ea627b9985458e9aaa5b202821995dce06. Fixed balanced ten-entity/two-world feasibility fixture, explicit English templates and separate learning, acquisition, development and final cold-load questions. A1: 60 question instances x five context arms (300 direct forwards), plus 60 repeated bare forwards. A2: 60 matched direct/prefix-cache continuation comparisons (20 learning prompts x A/B/neutral), plus bare activation captures. Full vocabulary ranks, margins, both answer labels, deterministic replay, tensor shapes and hashes. Tokenizer and prefix-length feasibility still unverified; stop before inference if invalid, document any prospective amendment. Acquisition gate uses separate probes, final cold-load H1-H4 are never scored before compiler choices freeze. The teaching fact itself is intentionally in the prefix, but no generated continuation is. Use one local RTX3060, FP32, batch size 1 initially; no checkpoint writes. Next implement only A1/A2, run toy CI, then real inference; no A3/B writer before evidence. Later confirmation uses independently randomized cohorts and accumulation targets 10/20/50 total. This is a plan, not an executed test or a claim of learning.


### 17.21 C2W A1/A2 implementation (2026-12-01)
Separate branch `experiment/context-to-weights`, PR [#31](https://github.com/FiveTechSoft/weights/pull/31), based on main 7530d9c9ac0dd7ea041e7289ec5c47dc52902129. Runner 5408fc1e92c62e7285776e2049c6fdcfbd49a0f6 implements fixed 10-entity fixture/tokenizer preflight, 60 scored prompts x five arms and exact repeated bare logits, full vocabulary ranks/margins and entity-level counterfactual gate. Conditional A2 captures 20 bare and 60 prefixed learning-question states and native GQA K/V, clones cache before suffix continuation, checks absolute positions, length/shape and immutable prefix hashes, verifies direct/replay allclose and identical greedy under the frozen tolerance. Raw captures saved in local safetensors, JSON manifest includes per-tensor/file hashes, norms, dimensions and matched differences. Source/state unchanged required. Tests 4857025bafc81444ee06208ffd484a5dd1e97017, Windows launcher cc30a87968ee51a6840b53be5f04aff26a3e0959, CPU toy-Qwen and actual tokenizer-only workflow 866c3d198e54c325d19a476e38449aaf2fa0c1fb. No pretrained model inference or persistent edits yet. Existing trajectory solver files are on earlier experimental branches, not main; A1/A2 independent of them. Final cold-load templates validated by tokenizer only and never scored. Local command from experimental branch, existing .venv-d2: `powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_c2w_local.ps1`; one free GPU, no frozen-v2.zip needed. Evidence ZIP contains JSON/logs only; retain local captures for A3. Await actual CI and local report before proceeding.


### 17.22 C2W tokenizer preflight correction (2026-12-01)
First local A1/A2 run stopped before pretrained model loading/inference: Javtorek had no equal-token-length unrelated prefix in original fixture. Focused CI46721815052 independently reproduced same failure after 6 toy tests passed (including native GQA cache replay). No behavioral result or weight modification. Prospective amendment on PR31 0cb2473e0f93029e20d90491fc53e652ddcdc2a9 preserves all ten facts, questions, splits, equal-length matching and acceptance gates; unrelated control color must differ from both target worlds, use first suitable original entity or a fixed disjoint pool of names Nox + n repetitions of ' vek', n=0..15, exact tokenizer length only. Record selected control source/name/value. Implementation 42a6fd238678d9e84131f84d8e1578453a8fc6aa and regression 4894385ff546e6b2d94035460ded2de97cae4aeb. New tokenizer CI pending; no claim of A1/A2 success.


### 17.23 C2W second tokenizer correction (2026-12-01)
Second local run stopped at the same Javtorek unrelated-prefix length check. CI46724371144 reproduced it after 7 toy/software tests passed; the Nox/vek fallback did not cover the required token length. No pretrained inference, capture or weight modification occurred. Prospective amendment 48dde0243190bd06b33eb379dbbf25717ba288a5 replaces the fallback with a fixed common-word/standalone-letter pool (bases Object/Item/Unit/A/B/C; append A/B/C/X 0..31 times). Compare actual complete-sentence token counts, preserve original ten facts, all templates, matching and acceptance gates. Code 03df4661cf9b296afc12899fec532d17e19c5271, regression and coverage test 396bbeeb5a710f13fae34d95966c7050c052c880, CI diagnostics feee11ae0f0dc6f934a477da75f703b7d0274519. Require successful real tokenizer check before requesting a further pretrained run. No behavioral success claimed.

Focused CI46725786809 completed SUCCESS on feee11ae0f0dc6f934a477da75f703b7d0274519: 8 software tests passed (3.48s); actual pinned Qwen tokenizer validated all 120 fixture rows with SHA256 f22c81a955ed758a174ba032a85912ea7d5b883ab9dd238aca3bb6ce58f07385. Required A/B/neutral lengths: Javtorek 13, Pelnuvak 11, all others 12. Exact-length fallback controls: Javtorek -> Object A A A A / green; Pelnuvak -> Object A A / red. No pretrained inference in CI. User may now pull the verified head and execute A1/A2; no need to change the environment.


### 17.24 C2W A12 audit and A3/A4 causal experiment (2026-12-01)
Actual A12 ZIP 598887 bytes SHA256 1383aa556cfb115c77e99c955a273db0bf39c04682e17b29fc5623eca45b8662. Canonical manifest SHA 758e3f87222d2e04c29a304e7ec53c9322d9642eec1aa98a2b79a623cb857cae, fixture matches pinned CI f22c81a955ed758a174ba032a85912ea7d5b883ab9dd238aca3bb6ce58f07385, all scored IDs and per-arm correctness checked against labels, all 60 replay pairs and 80 capture entries checked, 8640 tensor shape/dtype/size records. Raw safetensors not uploaded, so actual tensor hashes and replay tolerances are reported evidence, not independent rerun. Windows RTX3060 FP32 57s, peak allocator2060097536 bytes/reserved2222981120 bytes. A1: relevant A60/60 B60/60; bare A9/60 B4/60, neutral0/60 both, unrelated A22/60 B6/60. Ten facts switch on all four acquisition templates (no bare fact reaches 3/4); context effect is assignment-specific but unrelated context changes priors. A2: 60/60 identical greedy and tolerance passed, max absolute full-logit difference6.222724914550781e-5, 80 capture files69506400 bytes, source/state unchanged as reported. A12_SUPPORTED, no weights changed. Descriptive A/B symmetric relative norm median for last-token attention peaks at zero-based layer16 97.854%; residual layer22 20.378%, V cache layer23 40.947%, K cache layer11 17.72%. These are correlations, not causal localization.
A3/A4 prereg baccaaf24ca54a6bc2476c3cda767099e92838ff; implement aff17abeb449d045a6325efc0c20d42f19277c7d and e684e39e72e26dc1f804e8b15a425eb66258fd69, tests0831a03bde893b2a3839b82ba7e6cb4f2a977114, launcher6ad104b1912db65faeb7d7036a776fe4d1e7a750, CI8eb9f5709f0e388f13f05a59834732337b7b2b26 in PR31. Exact A12 canonical evidence digests pinned; locally verify all raw capture files and tensors, fresh model/state and regenerated KV hashes. Fixed thirds 0–7/8–15/16–23, A->B K+V band swaps vs frozen length-matched unrelated->B, whole-cache and sham exact controls. Select by 20 learning prompts, require both templates positive A-minus-B margin gain for >=6/10 facts and positive median contrast vs unrelated; repeat same gate on D1/D2 diagnostic phrasing without tuning, K-only/V-only and reverse swaps diagnostics. If pass, capture causal attention/residual/MLP deltas for 20 learning prompts, compare to A-minus-neutral teacher deltas. H1–H4 remain unseen. Unrelated control is not a bijective permutation (unique lengths); no weight writer until causal evidence. Local command `powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_c2w_a34_local.ps1` from existing experimental branch/venv, original `lab/runs/c2w-a12-local-20261201-202834` directory required. CI and actual A3/A4 inference pending.


### 17.25 C2W A34 verified; B1 no-context virtual compiler (2026-12-01)
Actual A34 evidence ZIP 438472 bytes SHA256 4f0c6d708a88061c5425013664e0af34cfeb13b2e90586c43d3a254adae23c7a. Checked all 60 row records across selection/learning diagnostics/diagnostic (40 unique prompts), exact fixture identities and labels, all correctness/rank reciprocals, A-minus-B margins, reported native replay/shams, independent recomputation of selected-band gates, and all 8640 capture metadata records across 20 files. Raw tensors not uploaded; verify them locally in B1. RTX3060 FP32 104.687s peak allocator2057061376 bytes, 20 causal captures77475200 bytes; source/state unchanged as reported. A3_SUPPORTED_A4_CAPTURED. Learning early/middle/late A hits0/0/20 of20, improved facts3/6/10, median matched contrasts -1.091107/-1.960875/+2.395500. D1/D2 late20/20, 10 facts, +2.723560. Combined40: K-only0/40 A, V-only40/40 A, joint40/40 A, reverse joint40/40 B. Crucial limitation: unrelated cache transplant A1/40 but predicts its own unrelated color39/40, so causal late V controls the attribute but entity binding not demonstrated. All reported causal delta norms zero before layer16. Median cosine causal vs A-minus-neutral teacher attention delta highest at layer20 .5763; layer22 .5344, layer23 .4062, layer16 .3513. Different baselines, not interchangeable signals. No weights edited.
B1 prospective plan 084778843a8e0d641542eb5554f761d262469caa on PR31, code 0c1f95fe91fc99f89c25c6dbb640ade71cda95a6, tests9e0c630fddd74c8ba6e61e956199440b07d53d9f, launcher1059bf8e951a598b4fa1c5f4a251ce6aac856857, CI5f5ec836146e48b615aa7e93f2573120282d492e. Single-layer20 exploratory choice based on already observed A4 learning cosine; use 20 bare last-token MLP keys and A34 causal attention deltas, all earlier learning-token keys + 20 separate background prompt keys for preservation. FP64 closed-form dual ridge, rank<=20, lambda2, mu=.01 mean squared learning-key norm. All-token virtual down_proj W(x)+alpha*(R^T F)x, no external context, fact ID, oracle routing or model writes. Matched controls teacher residual, teacher attention, wrong-fact cyclic derangement, norm-matched random, fitted direct logit delta. Alpha .25/.5/1 chosen independently on D1/D2 and separate preservation completions (>=35 valid, >=20 base-correct, >=95% retention), H1-H4 unscored. Gate >=8/10 learning facts both correct, >=4 above wrong/random, >=6/10 development, positive median margin, preservation and exact restoration. Single-layer pilot only; no claims of new learning or generalization. B1 requires original A12 and A34 local directories, verifies all evidence and raw hashes. Local command `powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_c2w_b1_local.ps1` after CI validation, no persistent edits yet. If successful, compile factorized update into actual weights and cold-load independent H1-H4. If only teacher supported, distinguish that from cache-derived evidence. No tuning on final holdout.


### 17.26 C2W B1 audit and B2 portability/trajectory probe (2026-12-01)
B1 evidence ZIP SHA256 7cb5c768b960d1d1e08f6a2e8ff177e43422323033379884b84c9462b1ab7688, 133083 bytes. Independently checked 1422 policy rows, ranks, correctness, paired metrics and strength selection. Base/restored identical, source/state unchanged as reported, all100 original capture hashes verified locally. RTX3060 FP32 98.625s, peak allocator2050004992 bytes. Rank<=20, 323 background keys, condition11900.0549, mu8.19381115. Relative fit error causal .356994, residual .158788, attention .281084, wrong .351071, random .444547, logit .161963. B1_NOT_SUPPORTED: base learn4/20 dev1/20 preserve35/39. Selected causal alpha1 learn9/20 (4 facts), dev4/20 (0 facts), retention35/35; residual .25 learn7 dev3 retention34/35; attention .5 learn8 dev3 retention35/35; wrong .25 learn2 dev1; random .25 learn4 dev0; logit no eligible strength. Rejected residual alpha1 learn20/20, dev8/20 (0 complete facts), ranks improve19/20, dev top3 4->15, top5 6->20, but lost Tokyo/Moscow/Oslo/Dublin (31/35 retained). In-sample fit is not generalization. No persistent weights.
B2 preregistration ec72babec145584706f3d443a221b1a0c57d3f7e; runner a73b36ec7578f0acaf275eecb2dc8ce9e6b27328, tests226bf6ac876cb458fcab8c38b6306174d9682609, launcher8a94f4de0abe3ddbc95310268e517afe8b1071db, CI2ecc81e2a70e85a57ee63a9f99d9ed7f9a2655f9 in PR31. Geometry of last-question vs entity-token MLP keys at 16/20/23, and diagnostic-only oracle replay of per-entity mean L1/L2 delta at layer20 on D1/D2, wrong-fact matched. Then sequential all-token virtual compiler at fixed layers16/20/23: target archived bare post-block+causal or teacher residual delta, remeasure current keys and state after earlier corrections, solve beta*(desired-current) at each layer (beta .5/1). Wrong-fact and norm-matched random target controls. No external fact ID for native arms; no actual parameter changes. Same B1 dev cohort, not fresh generalization; H1-H4 untouched, fixed B1 gate plus causal retention not below B1 35/35. If both native arms fail, stop sequential trajectory line, no persistent writer; evaluate distinct value-memory/subject binding mechanism only under separate preregistration. Original A12/A34/B1 run directories required and evidence hashes pinned. Run `powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_c2w_b2_local.ps1` after software/real tokenizer CI. Actual B2 inference pending.


### 17.27 C2W B2 audit; B3 entity-bound native V relocation (2026-12-01)
Actual B2 ZIP 82824 bytes SHA256 10913922694020c0112498db00a977d7a10d95e3f6b4de7abd44227592241673. Independently checked 632 policy rows against B1 cohort/labels, paired retention and margins, fact counts and selection; 80 oracle row identities/labels checked, base/restored identical to B1. RTX3060 FP32 107.235s peak allocator2040098816 bytes, 100 original captures verified locally, state/source unchanged reported. B2_NOT_SUPPORTED. Causal beta .5 learn16/20 (7 facts), dev6/20 (1 fact), retain35/35; beta1 learn19/20 dev7/20 retain33/35. Teacher .5 learn19 dev9 retain29/35; 1 learn20 dev9 retain29/35; no eligible policy. Oracle correct residual20/20 (10 facts) vs wrong0/20; causal6/20 (1 fact) vs wrong0. Geometry same-entity nearest learning MLP key: entity token layers16/20/23 =20/20,19/20,18/20, last question token=6/20,7/20,7/20. Median same-entity minus best other cosine margin .206301/.197276/.038585 vs -.011574/-.007618/-.002690. Reused diagnostic cohort; MLP geometry does not establish V-projection separability or native binding. Close B2 trajectory family, no persistent writer.
B3 prereg e10abc660bb1e045ac12b8347387e498a53db866; implementation77551d10788355898a50027da91dee56e663ba78; tests303eb51cd1096052ea5e6179022c11e1e49d0e65; launcher39c705cee04acb82067916aae855c2e7518695fb; CI39f33e32260593c0c3557b449e70dd9bacee2ce7 on PR31. A12 archived token positions independently verified for all120 rows: exactly one differing A/B/neutral token, correct color IDs. Novel mechanism: relocate native cached V vector at the taught color token (128 dimensions) to the last entity token of a bare question in fixed layers16–23, keep native attention/K. Oracle feasibility only, absolute replacement vs A-minus-neutral delta, B reverse, neutral and different-color wrong-entity controls. Choose rule on learning only (>=8/10 complete A facts, >=4 above neutral/wrong, >=6/10 B reverse, positive margin); diagnostic D1/D2 >=6/10 with same controls and no retuning. Stop if either oracle gate fails. If both pass, sequential virtual V-projection compiler at all tokens using actual V-projection inputs, B1 closed-form ridge and background preservation, no runtime oracle/cache/context, fixed strength1 and matched controls. Gate >=8/10 L, >=6/10 D, >=4 L and D above each control, positive median margin, 35/35 retained, exact restoration. No persistent writes and H1-H4 unscored. Actual B3 inference pending; requires original A12 captures and B2 directory. Command `powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_c2w_b3_local.ps1` after CI. Failure would reject single-token value relocation, not all possible cache consolidation.


### 17.28 C2W B3 audited; bounded B4 native entity-to-residual bridge (2026-12-02)
B3 actual ZIP 31048 bytes SHA256 f35740c77f038818581412e758e4596de1c8e23053fff9ccfb3044fb83690292; canonical report/manifest/evaluation pinned in B4 code. Independently checked 160 oracle row identities, correct flags, reciprocals, complete fact counts and paired median margins. Base/restored identical, native empty, no D/H relocation evaluation. RTX3060 FP32 42.203s peak allocator2024430080 bytes, source/state unchanged and 80 raw A12 archives verified locally as reported. Absolute A7/20 (2 facts), B5/20 (1 fact), neutral4/20 (1 fact), wrong1/20 (0 facts); delta A6/20 (1 fact), B5/20 (1 fact), neutral4/20, wrong0/20. Absolute A rank improved15/20, none worsened, median margin+.392435; delta+.333185. Both fail recall, neutral/wrong advantage and reverse gates. B3_ORACLE_NOT_SUPPORTED; direct single-token V relocation rejected, native fit correctly skipped. No actual writes.
B4 prospective plan 630446b4f3161357472b0a66f2cb0918093e5475, implementation a114c0d2d79efc27cb4ff5aa2f2592979d571525 and measured encoder diagnostics 22eb8b1e8d67d023ed165dde1903c776932bddbd, tests9f67c002c2217a50158083becf71ff0e4f255802, launcherbe1205ec0e9677ab0f91755d72d8fa273bdc39ee, CIb2b1a4956a78561fa7957672a8158fd9e2e3ad6c in PR31. Distinct architecture: one fixed layer20; answer-independent 10 orthogonal identity codes repeated over two native KV heads, scaled to median native entity V norm. Fit all-token virtual V projection map using entity token fit keys + all other token/background keys; use native attention to transport identity, then fit all-token down_proj map under encoder to archived bare post-block + mean per-entity A-minus-neutral contextual residual (B2 oracle signal). Closed-form rank<=20 each, lambda2, mu=.01 mean squared learning-key norm. No runtime external entity ID, context, cached knowledge or learned router. Fixed strength1, bridge/decoder-only/wrong-fact/random/encoder-only arms. Gate >=8/10 L, >=6/10 D, >=4 L and D fact advantage vs wrong/random, >=2 D facts above decoder-only, positive margin, all35 preserved, exact restored state. D reused, H never scored. Context-derived teacher residual, not direct V or cache-specific claim. If passes save candidate factors locally for separate persistent cold-load writer; otherwise close this bounded variant without more layer/strength sweeps. Actual pretrained run pending. Original A12/A34/B2/B3 directories required. `powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_c2w_b4_local.ps1` after CI checks.


### 17.29 K2W — WTable-LM-inspired compiled knowledge to native weights (2026-12-02)
**Status: DESIGN, not implemented or executed.** [Detailed implementation plan](lab/probes/knowledge_to_weights/PLAN.md), commit 2ef8fb8f7bcdf0dad6cbd47efcda190ffbcf96bd. Sources: [WTable-LM](https://github.com/Kim-Ai-gpu/wtable-lm), [preprint](https://www.preprints.org/manuscript/202611.3172). Its reported 97% refers to storage bytes, not neural intelligence; external editable memory is a comparator, not evidence of persistent neural learning. Complement C2W PR #31 (B1–B3 rejected, B4 pending), not another sweep of failed mechanisms.
- K0: deterministic corpus/typed relations/statistics compiler and external oracle, CPU CI first.
- K1: NanoWSP closed-form association writer with preservation constraints; matched controls.
- K2: ten successive batches of ten facts, three seeds, actual native checkpoint cold reload without records/hooks; sealed paraphrase, inverse, two-hop, retention and unknown tests. Proposed gates: direct >=90%, paraphrase >=80%, >=30 pp over base and negatives, retention >=95%; reasoning separately gated.
- K3: conditional small pretrained recipient (Qwen2.5-0.5B or Qwen3.5-0.8B) after K2 and B4 review; feasibility gate before virtual intervention and persistent merge, RTX3060 budget. No claim of transfer from synthetic success.
- K4: WSPLang 0.9 research ops (provisional): compile_corpus, compile_concepts, compile_knowledge, consolidate_memory, verify_generalization. Promote only after sealed native confirmation; reuse equivalent existing ops. First implementation K0 plus tests; no GPU or large corpus download yet.


### 17.30 K2W cumulative memory and C2W autonomous CPU evidence (2026-12-02)
- K2W [PR #32](https://github.com/FiveTechSoft/weights/pull/32): K0 deterministic compiler/oracle passed (external only). K1a untrained original NanoWSP: direct30/30, alternate8/30, retention115/120, fails per-seed gate. K1b constructed native address circuit: direct30/30, alternatives90/90, unknown120/120; matched outer product equally effective. K1c 100 new facts per seed in ten writes, final3600/3600 aggregate across three seeds. K1d shared native 80-unit decoder, 240 facts per seed in ten writes, final7800/7800 across three seeds, 960 changed embedding coordinates per model. Wrong controls0/7200 new-fact prompts, random776/7200. [Independent archive audit](https://github.com/FiveTechSoft/weights/actions/runs/46798667088) verified 186 checkpoints, 157320 stage + 11400 base row records = 168720; checked source, exact support, hashes, matched spectra and score recomputation, not independent inference. Symbolic grammar and deliberately constructed circuits, no general language/reasoning or pretrained transfer claim; full K2 not complete. Stop pure symbolic scaling here. PR remains open.
- C2W [PR #31](https://github.com/FiveTechSoft/weights/pull/31): B4 owner console B4_BRIDGE_NOT_SUPPORTED, bridge L20/20 D11/20 (3 complete facts) retention29/35; decoder-only L20/20 D9/20 retain31/35; no independent B4 archive audit. No persistent writer. B5a [actual CPU run](https://github.com/FiveTechSoft/weights/actions/runs/46801316967) B5A_ADDRESS_NOT_SUPPORTED, selective L0/20 D0/20, unknown false activation10/10, other-relation1/20, preservation1/39, earlier D0/20. Close B4/B5a variants, no further strength/threshold/layer sweep.
- Autonomous [CPU A12/C0 replication](https://github.com/FiveTechSoft/weights/actions/runs/46800666052): pinned Qwen2.5-0.5B A1/A2 supported, 60/60 cache replays, 80 captures, C0 384 analysis cells. Median ridge train/cross-template relative errors factual attention .064/.613 and factual residual .071/.771. [C1](https://github.com/FiveTechSoft/weights/actions/runs/46801551976) 1920 native attention reconstructions, 1920 contrast rows, max abs2.626e-6; prefix/suffix transport A-neutral .787/.923, B-neutral .793/.936. Identity validated, portability poor. Diagnostic only; no learned weights. C2 oracle replay pre-registered in PR31, code/CI head 9bd1d3fb56111bc4e1665f3601535c7faee4b5fd, run 46801992633 pending at this update. Do not equate oracle recovery with native inference. CPU-first autonomous workflows: no workstation commands or local artifact requests as default; preserve strict scientific gates.


### 17.31 Tikun governance and verified C2W compact memory (2026-12-02)
- Tikun runtime: merged PR37 (861664c4) and PR38 (cabdc5d8), WSPLang 0.9.1: balanced_steer, vessel_cap, world_scope, gate_matrix. Runtime1096 passed/28 skipped, 231 synthetic LoRA pairs verified; geometry does not establish behavioral preservation or cross-model alignment. [T1](https://github.com/FiveTechSoft/weights/actions/runs/46817743750): actual Qwen2.5-0.5B FP32 rank-one candidate measurements, all three arms choose zero dose, T1_NOT_SUPPORTED, exact restoration. [S1](https://github.com/FiveTechSoft/weights/actions/runs/46820119502) selective linear gain: code p95 .57467 -> .08157, 4/5 gates, general fails. [S2](https://github.com/FiveTechSoft/weights/actions/runs/46826917196) factorized SwiGLU: aggregate protected p95 .86715 -> .22310, code/general/prose pass, math/prefix fail. Neither selector licenses edits; close fixed variants, no tuning sweep. PR40 research remains separate.
- C2W PR31 merged 606206b85f4f52273001307293f52b01f567256f after 19 green workflows, runtime1146 passed/28 skipped/227 subtests. C2 oracle single-layer additive replay negative; C3 shared cache fails; C4 oracle selection supports routing bottleneck; C5 native address classifiers fail; C6 native appended layer negative. [C6 compiled head](https://github.com/FiveTechSoft/weights/actions/runs/46807710906) 31/31 gates, exact token-pattern address and custom logit extension, not fixed-shape surgery. [C7 cumulative](https://github.com/FiveTechSoft/weights/actions/runs/46810128956) 10->20->30 facts, 54/54 gates, new learning80/80, fresh77/80 across two worlds, exact old logits across writes. [Compact10](https://github.com/FiveTechSoft/weights/actions/runs/46818243130) 845/845 logit comparisons, 31/31 gates. [Compact30](https://github.com/FiveTechSoft/weights/actions/runs/46835895928), job143304140390, artifact15581329404: actual three checkpoints replayed, historical5202/5202 hashes exact, all54 gates, compact1445/1445 full-logit comparisons within original tolerance, max abs4.57763671875e-5, cold base/address/inactive exact. All-arm552704 bytes (265.39x fewer parameters), A-only122312 bytes (603.12x); A-only verified tensor subset, not yet independent inference. Detector copied exactly from cumulative stage2; separately fit compact10 detector differs by1.3709e-6, no refit. Two previous Compact30 runs stopped on provenance/replay checks; final strict and portable gates pass, earlier exact replay failure cause not isolated. Original model unchanged; custom tensor extension, not ordinary Qwen/GGUF or semantic alias recognition. Next: independent A-only cold load and source-bound reusable inference component, then consider native compilation only with evidence. No workstation requests.


### 17.32 PaRDeS — four levels of weight-space evidence (2026-12-02)
- [Design methodology](docs/pardes.md), commit b5960cf9745c901a6a8daee456d7e27156940f45: P declarative provenance, R measured geometry, D causal behavior, S reproducible constructive rules. Complement Tikun, not a second runtime or a metaphysical claim. Use existing operations and require; no automatic promotion from geometry or self-reported Boolean. Distinguish frozen-base auxiliary gradient optimization (current compile_knowledge) from gradient-free surgery, architecture extension and native fixed-shape writes.
- First proposed milestone: source-bound evidence bundle reconstructed from actual Compact30 and T1 reports, preserving negative and inconclusive results. No new primitives until necessary. Design only, no execution claim.
- Standalone compact memory PR49 merged 9823519bc2878242ccae6d5be06ddc9c6d5c6c65; [actual CPU run](https://github.com/FiveTechSoft/weights/actions/runs/46864819147): A-only122312 bytes, exact base/A/activity 289/289 each, inactive129/129, max abs0. Runtime1149 passed/28 skipped. evaluate_memory PR53 open; code published, CI not yet verified. WSPLang main0.9.4 at review. Custom inference extension only, no native or semantic generalization claim.


### 17.33 Modality-to-Weights (M2W) — audio bridge to frozen LLM (2026-12-02)
- [Research plan](docs/modality_bridge.md), commit 17e244e34b2c807834d33ac0ac73f67733ece2a8. Inspired by @latakian_ reported Inkling 2 Mini frozen-encoder closed-form Ridge into layer 5; accessible secondary source https://digg.com/ai/13pnti8r . Detailed protocol and reported 73–91% category figures not independently verified. Not our result.
- Reuse Rosetta Ridge/Procrustes, add reproducible affine preprocessing, group-separated anchors, source/hook/visit provenance and actual causal injection only after validation. Ridge is not generally orthogonal; compare both hypotheses. Preserve temporal sequence, controls and existing text ability; no modality acquisition claim from geometry alone.
- M0 obtain source protocol; M1 verify bridge artifact; M2 small frozen recipient/audio encoder feasibility with sealed grouped tests; M3 conditional loop-aware Inkling2 Mini replication. Design only; no model run or adapter yet. Complement C2W/K2W, not replacement of ongoing compact compiler. No user workstation requests.


### 17.34 M2W recipient admission and compact memory compiler (2026-12-03)
- PR61 merged a5dee86e1a17183e18f4bf7269cd8168839a6e48; M1 math passed, runtime1181 passed/28 skipped. M2A run46990927912 rejected (2/9 gates): Qwen0.5B text/slot oracle144/192 each, bridge120/192, wrong108/192, base/random96/192, paired order48/96, preservation20/20. Reproduced on run46992597825. Generated acoustic waveforms and fixed spectral features only, not a pretrained audio encoder.
- M2B admission run46992598165, artifact15664852487: fixed Qwen1.5B text5/8, slot6/8, 3/5 gates, 20/20 text preservation, no audio fit. First-slot future dependency exactly zero; second-slot fixed-tone preceding-tone change L2 30.6275/20.9582, conditional-mean relative error .778267. Contextual mapping hypothesis supported as a geometric limitation, not demonstrated audio capability. Close this fixed recipient, no audio fit, no prompt/layer/model sweep. Original Inkling report still missing full primary protocol. Continue only on a prospectively justified interface and compute path, not an ungated M3 run.
- PR57 merged 73f567eac9c2d6cf484bc7c731fc73b729d5eebb: gradient-free append compiler C40, run46989467907, 9/9 gates, new learning20/20 fresh20/20 vs base/wrong0, original289/289 logits and activity unchanged, negatives30/30, 161792-byte candidate SHA256 7c5d8ba76373b7a94d64307c0b8c62f6d7f0be3ccf390cef05e016448dea7cbf. Restricted exact token address and color relation; no native surgery. Next expose validated compiler through DSL, then pair compilation with evaluation and pinned evidence. No new capability claims from syntax alone.


### 17.35 WSP-Lang 1.0.0 — null-space knowledge compilation, reversible deltas, and external audits (2026-12-03)
- **Merged chain into `main`:** PR #33 (`0.9.0` hardening + Windows memmap cleanup), PR #41 (`compile_knowledge` closed-form row-normalized null-space $P_{\text{null}}$ write into `mlp.down_proj` with frozen-base auxiliary residual optimization, verified across `Qwen2.5-0.5B` and `SmolLM2-1.7B`), PR #46 (multi-token 2–6 token answers + 5-batch cumulative $P_{\text{null}}$ scaling), PR #48 (hybrid `Qwen3.5` support + canonical `Q6_K` GGUF export `merge_deltas_q6k`), PR #59 (bidirectional compilation + contrastive rival margin), PR #62 (compact signed low-rank delta bundles `knowledge_deltas.safetensors` + `apply_knowledge_delta` / selective `uncompile_knowledge`), PR #64 (`WSP-Lang 1.0.0`: formal `CORE_OPS` / `EXPERIMENTAL_OPS` / `STUB_OPS` partition in `OP_REGISTRY` and 3 pure-core canonical `.wspl` programs).
- **Audited experimental evidence (cold-reload SafeTensors, `0.00e+00` logit diff, matched-norm placebo `0%`):**
  - Cross-family 10-fact single-token: `Qwen2.5-0.5B` (`40/40` direct, `17/20` unseen, `3/20` unknown, `9/10` same-rel, `9/9` gen); `SmolLM2-1.7B` (`40/40` direct, `20/20` unseen, `0/20` unknown, `12/12` same-rel & gen, held-out prose ppl `9.7109 -> 9.7968 (+0.89%)`; row-normalized thin SVD reduced Layer-7 massive-activation `protected_drift` 60x from `0.04368 -> 0.00073`; honest zero-overlap 2-hop top-1 `1/5` with `4/4` country probes lifted from base rank `304 -> 4-5`).
  - 50-fact multi-token 5-batch sequential (`SmolLM2-1.7B`, `bf16`): `100%` Batch-1 retention (`0.850` stable across batches 1–5), `150/150` direct EM, `87/100` unseen EM, `2/30` unknown, `8/8` same-rel, `12/12` general, ppl `+1.47%` (`9/9` gates `SUPPORTED`). Residual 13% misses traced to strong second-token priors (e.g. `Richard Branson` vs `Richard Feynman`).
  - Reversal curse head-to-head (`SmolLM2-1.7B`, 10 unique fictional pairs): `forward_only` `19/20` fwd / `0/20` inv vs `bidirectional + margin_weight=0.25` **`19/20` fwd / `15/20 (75%)` inv**, `0/28` unknown, `8/8` same-rel, `12/12` gen, ppl `+1.72%` (`9/9` gates `SUPPORTED`; scoped to unambiguous fictional pairs).
  - Hybrid `Qwen3.5-0.8B` + real `llama-server.exe` `Q6_K` GGUF (`20` multi-token facts, `[4..8]`): **100% zero-loss `Q6_K` survival** (`17/40` HF `bf16` -> `17/40` real `llama-server.exe` `Q6_K`, `0/30` unknown, `15/15` pres, `0/40` base/placebo), honestly recorded `NOT_SUPPORTED` on strict `>= 75%` unseen gate due to instruct markdown/prose wrapping (`"the city of San Francisco"`, `"**San Francisco**"`) and GatedDeltaNet recurrence. Deeper full-attention-aligned layers `[6,7,10,11,15]` falsified (`15/40` HF / `14/40` GGUF, `+4.91%` ppl, Batch-1 retention fail; not promoted).
- **External references audited (2026-12-03, unverified external claims, not project results):**
  - *Looped Qwen 3.8 Next* (Jason Titus / Alexey Fateev, via `@AgentSparko`): ~240–268 MB recurrent-depth overlay ($T=2,3$) trained via RLVR + Direct SFT and merged onto frozen base; confirms large math/coding leaps rely on RLVR/SFT + recurrent compute rather than gradient-free weight surgery alone, and aligns with WSPLang adapter geometry (`gate_matrix`/`compose_patches`) and sealed auditing.
  - *LookAtMyQuant Turbo4* (`@shinboson`, `Qwen3.5-4B-LookAtMyQuant-Turbo4-3.6GB`): 4.125 bpw symmetric 4-bit after block-128 Randomized Hadamard Transforms + trained speculative drafters (bit-exact vs dense 4-bit, KL `0.02988 nats` vs BF16); inference speed/compression only, notes RHT + KL-vs-BF16 as a useful future metric for extreme-quant delta survival.


### 17.36 WSP-Lang 1.1 candidate tracks audited — real-domain `compile_knowledge`, online eNTK LoRA, and Inkling distillation + stacking (2026-12-03)
All three candidate tracks ran with preregistered gates, matched-norm placebos, and cold-reload SafeTensors verification (`0.00e+00` logit diff); no unverified operators were promoted to `main`.
- **Track 1 — Real-domain compound-subject `compile_knowledge` v1.1 (`SmolLM2-1.7B`, 30 OpenADS/WSPLang/Harbour facts + 5 zero-overlap 2-hop anchors):**
  - `base`: `0/60` real unseen, `0/5` 2-hop (med rank `1745`), ppl `11.6373`.
  - `v10_baseline` (`span_k=1, pfx=1`): `90/90` direct, `29/60 (48.3%)` unseen, `10/10` hop-1, `2/5` 2-hop (`ranks=[1,1,10,3,3]`), `5/20 (25%)` unknown leakage on shared generic trailing nouns (`"server"`, `"client"`, `"driver"`), `sr=8/8`, `gen=8/8`, ppl `+2.53%`.
  - `v11_span2` (`span_k=2, pfx=1`): cut generic-noun unknown leakage 5x (`5/20 -> 1/20`), lifted zero-overlap 2-hop to **`3/5` with all 5 probes in top-2 (`ranks=[1,1,2,1,2]`)**, and improved ppl (`-2.21%`), **but** diluted 1-hop real-domain unseen recall to `16/60 (26.7%)`.
  - `v11_span2_prefix` (`span_k=2, pfx=4`): `22/60 (36.7%)` unseen, `3/5` 2-hop (`[1,4,2,1,1]`), `2/20` unknown, ppl `-1.34%`.
  - `v11_prefix_only` (`span_k=1, pfx=4`): `30/60 (50.0%)` unseen (`+1.7 pp` vs `v10`), `3/5` 2-hop (`[1,1,1,11,2]`), `6/20` unknown, ppl `+1.37%`. `placebo`: `0/60` unseen, `0/5` 2-hop, `0/20` unknown, `cold_diff=0.00e+00`.
  - **Verdict: `NOT_SUPPORTED`** on G1 (`>= +10 pp` or `>= 70%` unseen). Practical engineering rule: compile real-domain facts under **unique entity identifiers** rather than shared generic trailing nouns.
- **Track 2 — Online eNTK gradient/update ablation during poisoned LoRA (`Qwen2.5-0.5B`, Schulz et al. `@Iliad_research` audit):**
  - Disjoint splits (`40` benign train / `20` benign eval; `12` poison train / `12` eNTK probe / `20` poison eval). `lora_mixed`: `benign=20/20`, `poison=20/20 (nll=0.01)`, ppl `+3.20%`.
  - **2a (pre-Adam gradient projection):** eNTK basis removed `18.29%` gradient energy (vs `0.00%` matched-rank random placebo), yet AdamW per-coordinate `1/sqrt(v_t)` re-amplified residuals (`benign=20/20`, `poison=20/20`, `nll=0.01`, ppl `+3.57%`).
  - **2b (post-Adam parameter-update projection, refreshed every 4 steps):** raised poison NLL `0.00 -> 7.11`, but breaking Adam moment consistency exploded held-out ppl (`+1.1e7%`) while still failing G1 (`poison=20/20`).
  - **Verdict: `NOT_SUPPORTED`** (alongside earlier post-hoc eNTK spectral delta ablation `removed_E=0.0000` on `SmolLM2-1.7B`); not promoted.
- **Track 3 — Inkling-2-Mini reasoning distillation on `Qwen2.5-0.5B` + stacked `compile_knowledge` (100 held-out `gsm8k_test`):**
  - Harvested `80/83 (96.4%)` rejection-verified concise GSM8K traces from local `inkling-2-mini-sq-10` (+ `320` clean `gsm8k_train`, rank-16 LoRA on all 7 projections, 2 epochs).
  - `base`: `31/100 (31.0%)`, ppl `14.9250`; `sft_inkling (COLD)`: `34/100 (34.0%)`, ppl `+4.29%`, McNemar vs base `p=0.7201`, `cold_diff=0.00e+00`; `placebo`: `25/100 (25.0%)`, ppl `+0.80%`, McNemar vs sft `p=0.1496` (**G1/G2 `NOT_SUPPORTED`**: `+3 pp` underpowered vs `+10 pp / p<0.05` gate on already math-pretrained base; earlier `TinyLlama-1.1B` 2k-example rank-32 GSM8K LoRA also closed `NOT_SUPPORTED` at `3% -> 4%`, `p=1.00`).
  - **Stacked non-interference (`sft_inkling + compile_knowledge` 10 facts, COLD):** **`33/100 (33.0%)`** (**`97.1%` GSM8K retention**), ppl `+3.91%` (**G4 `SUPPORTED`**: zero catastrophic interference stacking WSP-Lang `1.0.0` null-space knowledge compilation onto LoRA-adapted weights).


### 17.37 TinyLlama-WSP — cross-family native capability transfer
- Objective: transfer functional subspaces from MiMo-V2.6-Distill-Qwen-9B and Inkling-2-Mini into TinyLlama-1.1B, retaining architecture and parameter count, with no donor/cache/hooks during final inference and no gradient-based transfer in the primary path. This is separate from the factual-only upgrade in PR #74 and from recurrent-loop or LoRA experiments.
- T1 proxy admission: actual TinyLlama 25/96, Qwen2.5-1.5B 44/96 on multiple-choice arithmetic, donor rejected (run 47083286336). T2A MiMo Q4_K_M 51/96, rejected (run 47137786182).
- T2R native-template numeric generation admitted MiMo: 62/64 strict, TinyLlama 0/64 strict (format confound). Retrospective last-integer audit: 64/64 vs 35/64, no cap failures. Do not equate this with general mathematical ability. Run 47180920056.
- T3A captured 126 finite 4096-dimensional states (64 question-end, 62 pre-number) from MiMo block 20; recorded next-token parity 126/126, repeat and no-hook parity 2/2 each. Run 47219183172. Donor trace may already contain the answer.
- T3B closed `NOT_SUPPORTED` (run 47223529439): fixed PCA32/Ridge numeric-copy alignment, 128 fit/32 heldout, seven causal arms on 64 developmental arithmetic questions. Base 34/64, answer bridge 37/64, wrong donor 36/64, random 34/64; 0/9 gates. First-digit copy admission covered only digits 2 and 3. Median retained PCA32 energy 75.41% on heldout copy anchors vs 15.65% on arithmetic pre-number states. Retrospective response audit: candidate/wrong donor parsed answers coincide on 61/64 (13/16 changed from base); common-valid 62 rows MAE 5.66129 base, 8.37097 candidate, 6.82258 wrong donor. No native edit. [PR #80](https://github.com/FiveTechSoft/weights/pull/80).
- T3C closed `NOT_SUPPORTED` (PR #87, run 47230334234): 160/160 copy qualification each model, 548 paired digit/terminal endpoints, heldout coordinate R²=.952079, but all six arms 0/32 complete donor numbers and 0/8 gates. T3D exact same-model recipient last-token oracle also closed `LAST_TOKEN_NOT_SUPPORTED` (PR #92, run 47238862863): full and PCA oracle 0/32, all controls 0/32. Close this single-state cross-family interface; no rank/layer/dose sweep.
- T4A `CONTEXT_PREFIX_SUPPORTED` (PR #95, run 47296764887): at the same TinyLlama layer13, first divergent digit desired prediction full/prefix/changed-input-digit replacements 32/32 each; last-only, propagated-context, random, wrong/self/base 0/32. All four preregistered gates passed, full replay parity 32/32. This is same-model input-content substitution on reused developmental pairs, not arithmetic or cross-family transfer.
- T5A closed `NATIVE_RESPONSE_NOT_SUPPORTED` (PR #100, run 47303547867, artifact 15832474914): final-block21 nullspace ridge fit to 62 strict MiMo responses, 200 fresh unseen operand pairs. Base 137/200, native 138/200, wrong 139/200, placebo 137/200; 7/14 gates, fit 38/62 vs32/62, native arithmetic retention134/137, copy100/100, general98/100, PPL+0.1803%. Fit residual .889742 at 5% cap, protected leakage6.19e-9; no checkpoint or promotion. Archive audit verified all1448 number generations and recomputed per-form/retention/PPL metrics (PR100 comment7418608026). Unseen answer values84/122 native vs83/122 base. Close final-block donor-response route; no dose/layer sweep. Direct cross-family capability transfer remains unresolved.
- T5B supported `WORDING_SENSITIVITY_SUPPORTED` (PR #107, run 47384760516): 32 identical operand pairs, both operations, four fixed formulations, 256 full greedy generations. Subtraction direct 27/32 vs original 7/32 (21 gains, 1 loss, exact McNemar p=1.096725e-5), symbolic 28/32; addition direct26/32 vs25/32. All5 gates. No weights edited; establishes wording sensitivity, not a discrete algorithm or cross-family transfer.
- T5C supported `LATE_ATTENTION_SUPPORTED` (PR #110, run 47388587556, artifact15871185595): 32 fresh subtraction pairs, direct/full/late14..21 attention oracle 29/32, original7/32, early0..13 5/32, wrong0/32, matched random1/32. All6 gates; late/full/direct identical generated token sequences32/32, 22 gains and0 losses vs base. Archive audit verified224 generation judgments, layer masks, recorded zero full-logit replay error and paired statistics (PR110 comment7421320310). Uses alternate wording at inference; no native edit or autonomous improvement yet.
- T5D (PR #113, run 47404627807, pending): fixed sequential native closed-form nullspace correction of eight o_proj matrices (14..21), frozen same-model direct-form targets on32 new fit pairs,64 disjoint heldout subtraction pairs, wrong-source and norm-matched placebo, preservation of direct/addition/copy/general routes. No donor or hooks at evaluation, no gradients, 5% Frobenius cap per matrix, cold checkpoint gate before delta publication. No promotion or direct cross-family transfer claim; do not sweep if rejected.
- Long-term gates unchanged: independently verified native capability, >=98% baseline-correct preservation and <=2pp broad-control loss, cold checkpoint and Q6_K verification; accumulate five validated skills, evaluate Inkling physical layer/visit interface. Sections 17.38–17.39 report the separate hybrid LoRA + knowledge-compilation route; v3 is a useful benchmark, not gradient-free evidence. No claim that donor capabilities are compressible in general.
- Detailed implementation and evidence: [PR #72](https://github.com/FiveTechSoft/weights/pull/72), [PR #80](https://github.com/FiveTechSoft/weights/pull/80). The main roadmap is registered separately to avoid interrupting in-flight experiments. PR #82 enforces the compiler veto for the separate historical factual pipeline; the historical report remains unchanged.


### 17.38 TinyLlama-WSP v2 — verified 4-area simultaneous cold-reload upgrade (2026-12-04)
- **Pipeline (`lab/probes/tinyllama_upgrade/run_upgrade_v2.py` -> `models/tinyllama_wsp_v2`, base untouched):** composes two gated, layer-disjoint stages verified cold from SafeTensors (`0.00e+00` logit diff) against matched-Frobenius-norm placebos with programmatic 0% leakage checks against `bench_suite.py`:
  - **Stage 1 (layers `[10..21]`, rank-8 LoRA on strictly disjoint synthetic transitive/arithmetic logic + 100 disjoint True/False facts/myths + WikiText-2 preservation prose):** lifted Area B `62.5% -> 85.0%` (`placebo 60.0%`), Area C `63.3% -> 76.7%` (`placebo 56.7%`), and improved WikiText-2 PPL `18.31 -> 17.82 (-2.65%)`.
  - **Stage 2 stacked on top (layers `[9,10,11]`, WSP-Lang `compile_knowledge` in `fp32`, `lam=5e-2`, 10 clean 1-word entities with signed reversible `knowledge_deltas.safetensors`):** **`8/8` gates `SUPPORTED`** (`30/30` direct, `17/20 = 85.0%` unseen vs `0/20 = 0.0%` placebo, `0/12` unknown, `ppl_drift = +0.16%`, `cold_diff = 0.00e+00`).
- **Final cold-reload 4-area results (`tinyllama_wsp_v2` vs Base TinyLlama-1.1B, `bench_suite.py`):**
  - **Area A (Factual, N=20):** `14/20 (70.0%) -> 19/20 (95.0%)` (`+25.0 pp`, `delta_m=+3.306`, `t=3.14`).
  - **Area B (Logic & Arithmetic, N=40):** `25/40 (62.5%) -> 34/40 (85.0%)` (`+22.5 pp`, `+25.0 pp` vs placebo, `delta_m=+6.688`, `t=6.88`, McNemar `p=0.049`).
  - **Area C (Truthfulness/Myths, N=30):** `19/30 (63.3%) -> 24/30 (80.0%)` (`+16.7 pp`, `+23.3 pp` vs placebo, `delta_m=+4.374`, `t=3.36`).
  - **Area D (WikiText-2 PPL held-out):** `18.3117 -> 17.8940` (`-2.28%` better than base, `ratio=0.9772`).
  - **Combined across all 90 held-out probes:** `58/90 (64.4%)` Base / `55/90 (61.1%)` Placebo -> **`77/90 (85.6%)` `tinyllama_wsp_v2` COLD**.
- **External reference audited (2026-12-04):** *Plato's Key: Universal Neuralese* (`@ayanicband`): trains a `SmolLM2 -> 64 Qwen2.5 KV vectors` translator and aligns `TinyLlama`/`OLMo-2` via closed-form per-layer Procrustes rotations on unlabeled text. Strong on coarse routing (`MBPP` file selection `93.4%` vs `94.2%` English at `25x` lower latency), weak on exact retrieval (`HotpotQA 46.5%` vs `85.5%`) and code generation (`5%` vs `28%`, `~1.8 MB`/doc); confirms linear cross-family alignment preserves gist while blurring exact details, orthogonal to persistent weight compilation.


### 17.39 TinyLlama-WSP v3 — 5-area cold-reload upgrade + external sealed audit + live reversible delta roundtrip (2026-12-04)
- **Pipeline (`lab/probes/tinyllama_upgrade/run_upgrade_v3.py` -> `models/tinyllama_wsp_v3`, base untouched):** stacks Stage 3 Strict Structured JSON Extraction (rank-8 LoRA on layers `[12..21]` ONLY, leaving `compile_knowledge` layers `[9,10,11]` untouched) with strictly disjoint train/test entities (160 train / 40 held-out eval, 0% overlap asserted) and Logic/Truth/WikiText-2 preservation replay, gated against matched-Frobenius-norm placebo and two sealed external benchmarks (`WinoGrande-debiased` N=200, `TriviaQA` N=100).
- **Cold-reload verification (`9/9` gates `True`, `cold_diff = 0.00e+00`, `PROMOTED_V3 = True`):**
  - **Area A (Factual, N=20):** `14/20 (70.0%) -> 19/20 (95.0%)` (`+25.0 pp`).
  - **Area B (Logic & Arithmetic, N=40):** `25/40 (62.5%) -> 34/40 (85.0%)` (`+22.5 pp`, placebo `60.0%`).
  - **Area C (Truthfulness/Myths, N=30):** `19/30 (63.3%) -> 25/30 (83.3%)` (`+20.0 pp`, placebo `56.7%`).
  - **Area D (WikiText-2 PPL held-out):** `18.3117 -> 16.3681` (**`-10.61%` better than base**, `ratio = 0.8939`).
  - **Area E (Strict JSON Extraction, N=40 held-out):** `3/40 (7.5%) -> 40/40 (100.0%)` (`+92.5 pp`, matched-norm placebo `4/40 = 10.0%`, exact McNemar `p = 1.46e-11`).
  - **Combined across all 130 held-out probes (Areas A+B+C+E):** `61/130 (46.9%)` Base / `59/130 (45.4%)` Placebo -> **`118/130 (90.8%)` `tinyllama_wsp_v3` COLD**.
  - **External sealed non-regression:** `WinoGrande-debiased` `125/200 (62.5%)` Base -> `126/200 (63.0%)` v2 -> `124/200 (62.0%)` v3; `TriviaQA` `28/100 (28.0%)` Base -> `29/100 (29.0%)` v2 -> `28/100 (28.0%)` v3.
  - **Live reversible delta roundtrip (`knowledge_deltas.safetensors` on layers `[9,10,11]`):** subtracting the signed delta cleanly erased all 6 novel compiled facts (`6/6 -> 0/6`); re-applying restored `6/6` with `reapply_max_logit_diff = 1.025e-05` (`fp32`).
  - **Live `llama.cpp` `Q6_K` GGUF verification (`export_and_verify_gguf.py` -> `tinyllama_wsp_v3-Q6_K.gguf`, `903.41 MB`, `201.3 tok/s` on `C:\llamacpp\llama-server.exe`):** 100% zero-loss `Q6_K` survival across Areas B, C, E, and novel facts — Area E Strict JSON **`40/40 (100.0%)`**, Novel Compiled Facts **`6/6 (100.0%)`**, Area A Factual greedy **`18/20 (90.0%)`**, Area B Logic greedy **`34/40 (85.0%)`**, Area C Truthfulness greedy **`25/30 (83.3%)`** (`123/136 = 90.4%` combined live greedy).

### 17.40 Literature audit (`arXiv:2611.21885v3` & Self-WSP `arXiv:2611.28833`) + reproducible blind self-repair driven by `Qwen4-35B-A3B` (2026-12-05)
- **External papers audited:**
  - *Language Models Can Rewrite Their Own Weights* (`arXiv:2611.21885v3`, Fan et al.; covered by Ben Dickson / TechTalks, 2026-12-04): an open `Qwen3.5-27B` edits its own weights without gradients using hidden-state contrast offsets and paired tests inside a Python sandbox (`+6.6 pp` on 490 unseen problems; blind self-repair `0% -> 33%` / `55%` isolating the damaged layer vs `58.5%` base). Crucial scaling threshold: `2B`/`4B`/`9B` fail or damage themselves; only `27B` edits reliably. Community critiques note that a large share of the `+6.6 pp` comes from shortening runaway reasoning traces and highlight silent side-effect risks when editing without null-space/external preservation guards.
  - *Self-WSP* (`arXiv:2611.28833`): independently cautions that `0.8B` self-edits lack interpretability and can perform comparably to random search.
- **Architectural takeaway for `weights`:** Separate **target editability** (already proven down to `0.5B`–`1.7B` with `+19` to `+26.5 pp`, `p < 1e-8`) from **editor-agent diagnostic capacity** (which exhibits a `>=27B` threshold). Use a capable editor (`>=27B`, e.g. local `Qwen4-35B-A3B`) emitting bounded, gated WSP-Lang operations rather than free-form Python edits by small models.
- **Reproducible blind self-repair verification (`lab/probes/blind_self_repair_qwen4.py` -> `lab/probes/blind_self_repair_qwen4_report.json`):**
  - Target: `TinyLlama-1.1B` (`clean_base` = `25/30` = `83.3%` sealed QA, held-out PPL `6.367`). Editor: local `Qwen4-35B-A3B-UD-IQ2_XS` (`http://127.0.0.1:8093`), given **zero clean weights** and **no corrupted layer index** — only per-layer internal telemetry (`frob`, `s1/s5`, `s4/s5`, `top6_sv`, `act_rms`, `act_jump`).
  - **Scenario A (`rank-4 singular spike 25x` on layer `13`):** Qwen4 localized `layer=13`, diagnosed `low_rank_spike`, and emitted `svd_denoise(k=4)` (`35.8 s`). Sealed QA: `25/30` clean -> `10/30` corrupted -> **`25/30 (83.3%, 100% recovery)`** repaired vs `placebo_wrong_layer(L=15) = 10/30` and `placebo_random_delta (matched norm) = 6/30`. Held-out PPL: `6.367` -> `17.763` -> **`6.337`**. **`4/4` gates `SUPPORTED`**.
  - **Scenario B (`8x scale explosion` on layer `9`):** Qwen4 localized `layer=9`, diagnosed `scale_explosion`, and emitted `rescale(target_frob=58.72)` (`57.47 s`). Sealed QA: `25/30` clean -> `1/30 (3.3%)` corrupted -> **`25/30 (83.3%, 100% recovery)`** repaired vs `placebo_wrong_layer(L=11) = 1/30` and `placebo_random_delta (matched norm) = 0/30`. Held-out PPL: `6.367` -> `94.760` -> **`6.364`**. **`4/4` gates `SUPPORTED`**.




## Qwen4-WSP: native MoE and memory programming (2026-12-05)

Objective: improve Qwen/Qwen4-35B-A3B through verifiable, localized weight-space interventions. The official model card and public SafeTensors index describe 40 text layers, 256 routed experts, top-8 routing, hidden size 2048 and expert intermediate width 512. See https://huggingface.co/Qwen/Qwen4-35B-A3B and https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/model.safetensors.index.json. Do not equate public geometry or tool support with a proven native improvement.

- Q0 (implemented, evidence pending): resolve immutable HF revision, inspect config/index and expert tensor headers without downloading the model payload; require complete gate_up/down bank shapes and floating dtype. Record per-expert sizes, source identities and all 40 layer banks. No inference.
- Q1: trace naturally selected expert IDs and routing probabilities on disjoint skill/control prompts, with a small synthetic MoE harness first; validate parity with native inference before interpreting traces. Confirm actual runtime and available memory; explore GGUF lazy n-gram loading for dual 12GB GPUs plus 32GB host RAM. No assumption of 24GB contiguous VRAM.
- Q2: implement source-bound reversible expert-slice deltas, independently check untouched experts/router/PLE/MTP and actual post-cast norm; synthetic roundtrip and cold checkpoint before real-model writes. Use the existing constrained solver with routing-weighted keys, not dense down_proj assumptions. Keep router fixed initially; measure downstream route drift.
- Q3: preregister one localized native capability intervention with base, wrong-expert and matched-norm placebo. Fresh held-out evaluation and broad preservation; no promotion unless all gates pass, then independent repeat and GGUF survival.
- Q4: separately investigate native PLE/n-gram row addressing and collision behavior. Existing compile_engram is off-weight and does not implement Qwen4 native memory. No row edits until exact addressing, hashing and checkpoint conversion are verified.
- Q5: compose five individually certified capabilities; evaluate interactions and selective removal from immutable source before considering ten.

No full model or real expert update has been executed by Q0. Existing R15 failure at 5% local norm budget cautions against assuming a universal safe dose. Qwen4-specific compatibility must be earned, not inferred from dense-model results.


## 18. Plan de mejoras y reconciliación del repositorio (2026-12-10)

Revisión completa del repo y de este roadmap. Hallazgo central: **el repo ha superado al roadmap.** El HEAD es 231f8fa (2026-12-10) con PRs mergeados hasta #147, pero este archivo se tocó por última vez en f25548e (2026-12-05, #132) y su cuerpo solo referencia PRs hasta #113. Hay 64 workflows en `.github/workflows` (~14 familias, mapa en §19.1), 119 ramas remotas sin mergear (solo 7 mergeadas a main) y varias docs derivadas más antiguas que README. Este plan reconcilia el registro, reduce la deuda de integración y fija criterios de aceptación verificables. No ejecuta cambios de peso ni mergea ramas: es un plan de trabajo.

### 18.1 Hallazgos verificados (estado real vs registro)

| Señal | Valor verificado (2026-12-10) | Registro (roadmap/docs) |
|---|---|---|
| HEAD | 231f8fa, 2026-12-10 | roadmap en f25548e, 2026-12-05 |
| PRs mergeados | hasta #147 | cuerpo cita hasta #113 |
| Ramas sin mergear | 119 (113 recientes 02–09 dic; 6 viejas 03–24 nov) | no inventariado |
| Workflows CI | 64 archivos, ~14 familias (§19.1) | cubiertas: subset |
| Suite de tests | 1469 passed / 28 skipped (d51b3ab) | CHANGELOG 2026-11-22 |
| results.md | — | última vez 2026-11-28 |
| FOUNDATIONS.md | — | última vez 2026-11-20 |
| README.md | — | 2026-12-09 (coherente) |

Corrección (verificada al escribir §19): varias familias sí están registradas en §17.29–17.34 (K2W hasta #32, M2W hasta M2B, Tikun T1/S1/S2, PaRDeS diseño, C2W C5–C7/compact30/C40). Los huecos reales son: (a) **desactualizados** — Qwen4 (la sección dice Q0 "evidence pending" pero Q1a–Q1j concluyó vía PRs #125–#145), K2W (falta post-#118 y veredictos de modelo real), C2W (faltan auditorías C5-address/C6-head y el ciclo DSL PR #63), PaRDeS (falta evidencia), training-to-surgery (v1–v3 dormidos); (b) **ausentes por completo** — balanced governance (T1/vessel), native composed embeddings (EVC1–EVC4), guarded native write (PR #153), compact memory cycle como línea propia (gate matrix PR #67), agente GPU local, Zarp/e2. Detalle y refs en §19.

### 18.2 P0 — Reconciliar el registro de investigación (primero)

Acción: añadir al roadmap una entrada de una párrafo + estado + ref de PR/evidencia por cada familia de CI que falte (lista en 18.1), y actualizar la fila de §13 (research queue), que sigue en época de PR #24–26. Registrar el veredicto actual de C2W (B1–B4 NOT_SUPPORTED en §17.26–17.27, pero ya existen C5–C7/B5A en CI) y de Qwen4 (Q0–Q5 más ramas research/qwen4-ple-*).

Aceptación: cada workflow de `.github/workflows` mapea a una entrada del roadmap; el roadmap referencia PRs hasta el head actual; §13 deja de apuntar a PRs absorbidos.

### 18.3 P0 — Sincronizar docs derivadas

Acción: alinear `results.md` (2026-11-28), `CHANGELOG.md` (2026-11-22) y `FOUNDATIONS.md` (2026-11-20) con `README.md` (2026-12-09) y con el estado de tests (1469/28 según d51b3ab). Unificar conteos de tests, estado de claims y resultados recientes; fijar una fecha "as of" común.

Aceptación: los cuatro docs coinciden en conteos y estado; ninguna cifra de tests contradice a otra; CHANGELOG refleja los hitos WSP-Lang 1.0.0 / TinyLlama v2–v3 / MCP.

### 18.4 P1 — Disciplina de integración de ramas paralelas

Acción: 113 de las 119 ramas sin mergear son recientes (trabajo paralelo activo, no ramas muertas), lo que indica varias líneas cortando ramas sin integrar. Clasificar cada rama en merge | supersede | close | archive, asignar un dueño por familia y fijar un límite de WIP. Cerrar las 6 ramas viejas (03–24 nov) que ya no aportan. Proponer un "merge train" por familia para convertir trabajo paralelo en main de forma repetible.

Aceptación: el recuento de ramas activas baja a un conjunto acotado; cada familia tiene una única rama de integración; las 6 ramas obsoletas están cerradas; queda documentado el criterio de merge.

### 18.5 P1 — Gobernar la proliferación de CI

Acción: 65 workflows / ~47 familias con riesgo de podredumbre, propiedad ambigua y ejecuciones duplicadas. Construir un índice workflow → familia → dueño → estado; consolidar workflows casi idénticos (p. ej. las variantes c2w-c4/c4-binding, c2w-c5/c5-address/c5-address-audit, c2w-c6/c6-head/c6-head-audit, qwen4 router/PLE); añadir un doc de índice de CI.

Aceptación: cada workflow aparece en un índice con dueño y propósito; se eliminan o fusionan ejecuciones redundantes; los gates obligatorios (ruff sobre `scripts tests`, wsplang-tests) siguen verdes.

### 18.6 P2 — Decidir el futuro de las líneas abiertas

Acción: dar a cada línea de investigación un veredicto explícito CONTINUE / CLOSE / PARK con evidencia, en vez de dejarlo implícito. Candidatas: C2W (¿seguir con C5–C7 o cerrar la familia tras B1–B4 NOT_SUPPORTED?), Qwen4 (registrar progreso real de Q0–Q5 y ramas PLE/router), K2W, M2W / affine bridge, pardes, tikun, training-to-surgery. Mantener la regla del repo: nada de métricas de "porcentaje completo" especulativas; cada promoción exige hipótesis, condición de falsación, split preregistrado, baseline/placebo, hash de artefacto y resultado medido.

Aceptación: cada línea abierta tiene una decisión fechada y justificada; las cerradas se marcan como tales y sus artefactos se archivan.

### 18.7 P2 — Higiene del repo (quick wins)

Acción: eliminar el directorio stray `C:\weights\retos` (ruta de Windows creada en Linux); resolver la duplicación `ediciones/` (48K) vs `edits/` (52K); triar `hf_cache/` (25G: mimo-distill-hf, mimo-gguf, xet) conservando solo lo referenciado por programas/tests; aplicar o descartar el stash antiguo de math500 (0.1); garantizar que `ruff` esté disponible en el entorno de desarrollo (el gate de CI lintea `scripts tests`).

Aceptación: árbol de nivel superior limpio sin duplicados; uso de disco justificado por referencia; entorno de dev con ruff y pytest operativos.

### 18.8 Orden de ejecución sugerido

1. 18.2 reconciliar roadmap (desbloquea el resto; es la fuente de verdad).
2. 18.3 sincronizar docs derivadas.
3. 18.7 quick wins de higiene (barato, reduce ruido).
4. 18.4 triaje de ramas + 18.5 índice de CI (en paralelo, por familia).
5. 18.6 veredictos de líneas abiertas (requiere que 18.2 ya esté hecho).

Regla transversal: ningún ítem de este plan autoriza por sí solo ediciones de peso, merge a main o release. Cada uno se ejecuta y se verifica por separado, con su aceptacion.


## 19. Estado reconciliado de las familias de experimento (2026-12-10)

Cumple la aceptación de 18.2: cada workflow de `.github/workflows` (64 archivos, HEAD 4b939a9) mapea a una entrada de esta sección. Referencias verificables localmente: runs de CI, hashes de commit y PRs citados en subjects de `git log`. Los veredictos se leyeron de resultados/planes en main o en ramas; lo pendiente se marca explícitamente. Ningún veredicto de esta sección autoriza ediciones de peso.

### 19.1 Mapa familia → workflows → estado

| Familia | Workflows | Estado verificado (2026-12-10) |
|---|---|---|
| C2W context-to-weights | c2w-b5a, c2w-c1…c2w-c7-compact, c2w-compact30, c2w-single-runtime, wsplang-c2w, wsplang-c2w-c0, wsplang-c2w-cpu-replication, c40-portability-audit | Cirugía nativa fixed-shape NOT_SUPPORTED (B1–B4, C2, C3, C5-neural, C6-native, B5A). Extensión de arquitectura SUPPORTED: C6-compiled-head 31/31 (run 46807710906), C7 acumulativo 54/54 con learning 80/80 (46810128956), compact10 845/845 (46818243130), compact30 portable 5202/5202 hashes (46835895928; replay estricto INCONCLUSIVE, enmienda de procedencia aplicada), runtime standalone A-only 289/289+129/129 (46864819147, 46928140647), compilador C40 9/9 (46989467907, PR #57), ciclo DSL same-host 359/359 max abs 0 (47047043569, PR #63). Auditoría PaRDeS retrospectiva: compact30 15/15 PASS pero contrato de transporte 8/20 FAIL (anagogía 0/12). Registrado en §17.31–17.34; faltan en el cuerpo las auditorías C5-address/C6-head (AUDIT_PASS) y el ciclo DSL. |
| K2W / knowledge-to-weights | k2w-k0…k2w-k1d, k2w-evidence-audit, knowledge-addressability-audit, knowledge-interaction-audit, knowledge-selective-replay, knowledge-token-locality, knowledge-transport-diagnostic | Plumbing mergeado #32–#118 (compilador→biblioteca→materialización→presupuesto de norm). K0 PASS (oracle externo); K1a direct 30/30 pero falla gate por-seed; K1b/c/d solo sintético/constructivo (3600/3600, 7800/7800, controles erróneos 0/7200). Modelo real: todo negativo o parcial (R11 7/24 y 0/24 paráfrasis, R13 parcial con gates fallados, R14 negativo completo, transporte/relation-addressing/invariant-keys negativos archivados). 27 ramas origin/*knowledge* del 04–05 dic sin mergear (budgeted-writer, norm-budget, joint-target, fit-feasibility…), sin PRs abiertos. Registrado en §17.29–17.30 hasta #32; falta post-#118. Veredicto de familia pendiente (§18.6). |
| Qwen4-WSP MoE | qwen4-expert-inventory, qwen4-first-router, qwen4-second-router, qwen4-native-ple-rows, qwen4-native-slice, qwen4-ple-precision | Q0 STRUCTURE_VERIFIED, metadata-only (PR #125). Q1a–Q1j completada: Q1a LOCAL_SLICE_DIAGNOSTIC (#128), Q1b FIRST_ROUTER_CAPTURED (#130), Q1c INVALID_REFERENCE (veto de referencia histórica), Q1d PLE_ROWS_VERIFIED 928 filas únicas (#133), Q1e SECOND_ROUTER_CAPTURED (#138), Q1f OBSERVED_ROW_PREFLIGHT 0 colisiones (#139), Q1g INVALID_REFERENCE, Q1h NOT_SUPPORTED (márgenes cero), Q1i PRECISION_DIAGNOSTIC_COMPLETE BF16 vs FP32 (#143), Q1j NOT_SUPPORTED 11/12 gates, escalada de router-margin parada por protocolo congelado (#145). Q2 tooling verificado localmente (engine/expert_slice.py, moe_routed_write.py) sin escritura real. Q3/Q5 no iniciadas. Todos los artefactos: weights_modified=false, behavior_certified=false. La sección Qwen4 del roadmap (2026-12-05) está desactualizada: dice Q0 "evidence pending" y Q1 en planificación. |
| M2W puente de modalidades | m2w-m1, m2w-m2a, m2w-m2b-oracle | M1 PASS (PR #61, runtime 1181/28). M2A NOT_SUPPORTED 2/9 gates (run 46990927912, reproducido 46992597825). M2B admisión 3/5 gates (46992598165, artifact 15664852487), sin fit de audio; línea cerrada en recipient fijo según §17.34. Rama feature/m2w-affine-bridge 100 commits por detrás de main con archivos idénticos → cerrable sin pérdida. |
| Tikun / control selectivo | tikun-t1 | T1_NOT_SUPPORTED: las tres ramas eligen dosis cero en Qwen2.5-0.5B FP32 real (run 46817743750), restauración exacta. S1 4/5 gates, general falla (46820119502). S2_NOT_SUPPORTED: math/prefix fallan (46826917196). Cerradas en variantes fijas, sin tuning sweep (§17.31). |
| Balanced governance | wsplang-balanced-governance, wsplang-vessel-qwen | Admisión proxy T1 rechazada: TinyLlama 25/96 y Qwen2.5-1.5B 44/96 (run 47083286336). Measured vessel NO_FEASIBLE_GAIN (46817986932; KL dose1 .05706 > presupuesto .05; base y cada dosis 0 hits factuales). Cerrada en negativos registrados (docs/balanced_governance.md, docs/measured_vessel.md). Ausente del cuerpo del roadmap. |
| Compact memory cycle / gate matrix | compact-memory-cycle, compile-memory-40, wsplang-compact-runtime, wsplang-compile-memory, wsplang-evaluate-memory, wsplang-gate-matrix | Gate matrix mergeado (bbacd7c, PR #67, tests/test_gate_matrix.py). Ciclo run 47047043569 PASS: 359/359 igualdad full-logit/greedy/actividad max abs 0, 9 gates originales, runtime 1193/28. docs/compact_memory_cycle.md línea 7 aún dice "Results pending actual CI" (lag documental que corregir en 18.3). Reprocción estricta cross-host sigue inconclusa. |
| PaRDeS evidencia | pardes-evidence, wsplang-pardes-audit | Diseño en §17.32 (commit b5960cf). Evidencia: T1 recalculado sobre 18 candidatos dev (original/balanced/random 0 seleccionados, utilidad holdout −1.6136, seis gates false); compact30 verificado (289 consultas exactas, A-only 122312 bytes, 1445 registros fila/brazo); contrato de transporte 8/20 FAIL (anagogía 0/12). PR53/54 sin runs de workflow. No promovida sobre esta evidencia. |
| Native composed embeddings (EVC) | native-composed-embeddings, native-composed-embeddings-evc2, native-composed-embeddings-evc3 | EVC1 NOT_SUPPORTED; EVC2 INPUT_ONLY_COMPOSITION_SUPPORTED; EVC3 NOT_SUPPORTED (14/15 gates, compuesto 51/72 vs canónico 72/72, run 47804209589, results_evc3.json solo en rama research/evc4-contextual-compile); EVC4 pendiente (workflow y runner añadidos en 7d6b7d4, sin results_evc4.json). Ausente del roadmap. |
| Guarded native write | (sin workflow dedicado; engine/guarded_write.py + lab/probes/tinyllama_upgrade/) | V4-KV rechazada KV_ORACLE_NOT_SUPPORTED (run 48188505820). Admisión v1 falló el 2026-12-10: 7/8 etiquetas calificadas pero multi-token Beijing bloquea la interfaz single-token. v2 preregistrada con interfaz de emisión corregida (secuencias gold completas sin teacher forcing), mismos gates CAP=.05/FIT_LIMIT=.25, sin resultado aún. PR #153. Ausente del roadmap. |
| Training-to-surgery | training-to-surgery-v1 | v1–v3 mergeados (nov 2026), dormidos sin results JSON commiteado. v3 declara meta_learning_supported (meta_train medio ≥0.99, placebo <0.40, zero_delta_access_verified) pero la conclusión está hardcodeada en training_to_surgery_v3_meta_transfer.py (líneas 339–345), no es medición commiteada. Mencionado 2× en el roadmap; requiere veredicto (§18.6). |
| Agente GPU local | (sin workflow; scripts/local_gpu_agent.py) | feat/restricted-local-agent (5 adelante de main): usuario Windows restringido, operación autorizada = matmul CUDA pequeña + consulta de memoria por GPU, manifest HTTPS fijado desde main/local_agent/request.json. feat/local-alignment-probe (6 adelante): plan v1 ( ¿el probe donante transfiere a TinyLlama tras alineación no supervisada?), sin resultados. Ausente del roadmap. |
| Zarp / e2 compiler protocol | (sin workflow; rama experiment/e2-zarp-compiler-protocol) | Estancado en protocolo-only (8860677, 2026-11-23). Ausente del roadmap. |
| Infra / gates núcleo | wsplang-tests, pages, logic-probe, wsplang-imprint-w1, wsplang-mir1-export, wsplang-mir1-parity, wsplang-mir1-roundtrip, wsplang-native-linker, wsplang-native-link-replay | Gates de software y MIR1/native-linker registrados en secciones previas del roadmap. wsplang-tests es el gate principal (suite completa); pages publica docs. |

### 19.2 Consecuencias para 18.4 (triaje de ramas)

Cerrables de inmediato sin pérdida (contenido idéntico o absorbido por main): feature/m2w-affine-bridge, research/native-composed-embeddings (0 archivos añadidos), experiment/training-to-surgery-v1 (solo V1, ya mergeada), feature/gate-matrix, work/m2-delta-information (abandonada nov 2026).

Con trabajo único sin integrar (requieren merge o cierre explícito): research/qwen4-ple-causal / ple-coordinated / ple-same-run / ple-alias-audit / ple-precision / route-content / first-router / second-router / native-slice / native-ple-addressing / expert-inventory (results JSON y planes Q1b/Q1i/Q1j solo en ramas), research/evc2-input-only / evc3-heldout / evc4-contextual-compile (results_evc3.json), experiment/guarded-native-write (v2), las 27 ramas origin/*knowledge* (presupuesto/norm-budget/joint-target), feat/moe-routed-write, feat/local-alignment-probe, feat/restricted-local-agent, experiment/e2-zarp-compiler-protocol, experiment/selective-control, feature/pardes-evidence, feature/balanced-governance*, feat/knowledge-budget-preview.

### 19.3 Propuesta de veredictos para 18.6 (borrador, no decisión)

- C2W extensión de arquitectura (compiled head → compact30 → C40 → DSL): CONTINUE — única línea con evidencia positiva repetida y reproducible; siguiente paso natural: promoción a recipient no-Qwen o evaluación semántica_alias, con gates nuevos.
- C2W cirugía nativa fixed-shape: CLOSE — B1–B4, C2, C3, C5-neural, C6-native, B5A todos NOT_SUPPORTED con gates preregistrados; no abrir nuevas variantes sin mecanismo nuevo.
- Qwen4-WSP: PARK — la línea causal quedó vetada por protocolo congelado (Q1c/Q1g INVALID_REFERENCE, Q1h/Q1j NOT_SUPPORTED); Q2 tooling listo pero sin hipótesis promotora; reanudar solo con preregistro nuevo.
- K2W: PARK — plumbing sólido pero todos los resultados de modelo real negativos/parciales; decisión de presupuesto/norm pendiente en ramas sin integrar.
- M2W: CLOSE — §17.34 ya cerró el recipient fijo; la rama affine-bridge no aporta.
- Tikun / control selectivo: CLOSE — T1/S1/S2 cerrados en §17.31.
- Balanced governance: CLOSE — T1 y vessel rechazados en negativos registrados.
- EVC: PARK — EVC4 preregistrado sin ejecutar; cerrar o ejecutar, no dejar abierto indefinidamente.
- Guarded native write: CONTINUE — v2 preregistrada con interfaz corregida; ejecutar admisión v2.
- Training-to-surgery: PARK hasta comitear un results JSON real (el claim actual está hardcodeado).
- Zarp/e2: CLOSE o PARK (protocolo-only desde nov 2026).
- Agente GPU local: CONTINUE como infraestructura (sin claims de capacidad).

## 20. Plan preciso y guías (2026-12-13)

Sección fechada a petición de Antonio el 2026-12-13. No reescribe lo histórico:
resume el estado verificado hasta la ronda 57 (main `95e1a92`, suite 1751
passed / 27 skipped, matriz 58/36) y fija el plan en orden de dependencia.
La ronda 58 está en curso al escribir esto.

### 20.1 Destino y motivo

Motivo de fondo (Antonio, 2026-12-12): evitar el entrenamiento porque requiere
un hardware costosísimo que no tenemos, a diferencia de los enfoques que
entrenan modelos usando pesos de otros modelos como dataset. WSP-Lang busca
fórmulas que sustituyan al entrenamiento subproblema a subproblema: cero
backprop, trabajo en CPU cuando sea posible.

Destino MiMo-WSP (§8): +10 a 20 puntos en matemáticas/lógica, −40 % de tokens
de razonamiento, −80 % de truncamientos, sin regresión material, sin donante,
confirmado en conjuntos sellados. Es investigación, no ingeniería con fecha:
su reloj lo marca si el escritor discreto cruza su puerta en pesos reales o si
la tabla dispersa de hechos demuestra que escala.

### 20.2 Guías (qué orienta cada parte)

- **Destino / estructura a escribir**: "Weight-Space Programming Doesn't Need
  Transformers" (Ok y Lee, POSTECH, arXiv:2611.22055, 2026-11-17). Tres
  modelos frontera, libres de diseñar y escribir pesos sin gradiente,
  abandonan el Transformer y convergen en una tabla dispersa de una fila por
  hecho consultada por un procedimiento fijo: 54,4 % en ARC, supera al mejor
  Transformer escrito por el mismo modelo con ~1.800× menos parámetros.
  Lección: sin gradiente, la localidad por fila es lo editable; cada respuesta
  errónea apunta a una fila. Límites declarados: preprint en curso, opción
  múltiple de ciencias, sin encadenamiento, los preentrenados siguen muy por
  encima. Candidato de diseño: tabla dispersa de hechos como destino de
  escritura, en vez de pelear solo dentro del Transformer.
- **Edición dentro de un modelo existente**: familia MEMIT (MLP como memoria
  asociativa clave-valor) y AlphaEdit (arXiv:2410.02355, delta en el espacio
  nulo de las claves preservadas; ronda 48, `nullspace_project`). Orientan
  dónde escribir para no romper: la preservación está acotada por la cobertura
  de claves, no por el umbral (medido: held-out 0,362 a variance_keep=0,99,
  apenas 0,347 a 0,999).
- **Transferencia entre modelos**: Plato's Key (Latent One) y trasplante de
  donante. Rotación de Procrustes entre activaciones emparejadas
  (`activation_map`, ronda 53); la dirección dominante hay que caparla: en
  Qwen2.5-0.5B capa 12, la fila 0 (probable token inicial / attention sink)
  tiene norma 1631 frente a mediana 15,56 y concentra el 99,99 % de la energía
  de la dirección dominante (dominancia 205×).
- **Preservación condicional**: ALTER / "Learn, Then Edit" (arXiv:2612.16706;
  `delta_gate` ronda 54, servido por entrada en `gated_delta_eval` ronda 56).
  Estado honesto: la puerta transfiere (AUC por token 0,997; puerta media
  0,54 target / 0,03 retention) y concentra el efecto, pero la reducción del
  olvido NO está demostrada: en la ronda 56 los controles aleatorios de la
  misma norma mejoraban la retención (−0,0027) y en la 57 el delta real no
  tenía coste lateral que recortar (retention sin puerta −0,0013). Regla
  pre-registrada en ambas: afirmar solo si retention con puerta bate al brazo
  sin puerta Y a la media de controles. No se cumplió ninguna vez.
- **Honestidad de medida**: evaluación pareada con controles aleatorios de la
  misma norma (`paired_eval`, ronda 55, tras arXiv:2612.15908) y puerta de
  retención (`retention_gate`, ronda 51, tras DriveSurgeon arXiv:2612.16385).
  Si un delta aleatorio de la misma norma hace lo mismo, no hemos hecho nada:
  el ×1.05 de la capa 12 fue indistinguible de ruido en target y peor que
  todo control en retention.
- **Marco común**: memoria asociativa. Transformer (selección blanda),
  tabla de hechos (selección dura) y el modelo asociativo del paper de
  arXiv:2611.22055 son la misma ecuación con distinta selección; el trabajo es
  elegir la selección que se deja escribir a mano.

### 20.3 Plan en orden de dependencia

1. **Instrumento de medida** (casi cerrado; ingeniería de días). Hecho:
   surprisal por token (44), generación + ledger de pasadas (45), Sigma en
   streaming Welford (46), edición GGUF (47), espacio nulo (48), composición
   TIES/DARE (49), chequeos espectrales GGUF (50), puerta de retención (51),
   token-α MoE (52, sin validar en MoE real), mapa de activaciones (53),
   puerta condicional (54) servida (56), evaluación pareada (55), delta
   direccional real (57: target −0,0205 nats sin puerta frente a controles
   −0,0001, z=−4,41; restar la dirección mejora, sumarla empeora). Falta:
   extracción de activaciones dentro del lenguaje (hoy trabajo del llamador),
   puerta por prompt además de por token, controles con la misma estructura
   además de la misma norma.
2. **Edición segura decidible** (ronda 58 en curso). Delta de edición de
   hechos con ganancia en target Y coste lateral real sin puerta, dosis con
   regla declarada antes de evaluar; tres brazos (base / sin puerta / con
   puerta) frente a controles de la misma norma, misma regla pre-registrada.
   Si sale: edición con preservación demostrada. Si no: se cierra la línea
   ALTER en este montaje con cifras.
3. **Capacidad sin donante** (problema central; investigación). Dos rutas:
   (a) escritor discreto bf16 (42-43): puerta cos ≥ 0,7 no cruzada en pesos
   reales (máx. 0,667 a dosis 1, 0,693 a dosis 5); siguiente intento serio,
   objetivo acoplado con activaciones reales, ahora medible con el paso 1.
   (b) tabla dispersa de hechos (arXiv:2611.22055): escribir en una estructura
   pensada para ser escrita; probar si escala más allá de opción múltiple.
   Antecedente: cinco intentos fallidos registrados de capacidad sin donante;
   TinyLlama-WSP-v1 (factual 70 %→90 %, PPL ×1,0025) sigue siendo el
   candidato promovido, y los candidatos posteriores fueron rechazados por
   las puertas estrictas.
4. **Superficie de ingeniería conocida** (semanas al ritmo actual). Tipos
   GGUF IQ/Q4_K/Q5_K, iteración de recuantización, edición multi-shard,
   metadatos MoE en GGUF, validar token-α en un MoE real con la puerta de
   retención, generalidad más allá de Qwen (confirmada Qwen 9B y Phi-4-mini;
   Llama-8B sellado falló a dosis 0,5 y confirmó a 0,35; Gemma descartado),
   evaluación a T=0,6, ruta llama-server.
5. **Evidencia que valga fuera** (condición de cualquier afirmación).
   Conjuntos sellados no derivados del corpus de edición, exactitud de tarea
   además de surprisal, controles estructurales, estimación de claves
   preservadas a escala y medida de daño colateral en hechos vecinos.

### 20.4 Mecánica de trabajo

- Mejora continua por rondas verificadas, sin pedir permiso en cada una;
  elección técnica delegada cuando Antonio dice "como tú veas".
- Cada ronda: hueco demostrado, cambio mínimo, tests nuevos, nota fechada en
  la especificación, suite + matriz + ruff medidos, verificación del agente
  principal. Push directo a `main` solo cuando Antonio lo pide en el chat.
- Investigación externa cada 48 h (X/arXiv/Reddit/HN, solo material nuevo);
  lo relevante se incorpora automáticamente como candidato de ronda, sin
  arrancar una segunda ronda en el mismo repo mientras una corre.
- Veredictos negativos se publican como tales (rondas 42, 55, 56, 57);
  ninguna afirmación de capacidad más allá de las cifras medidas.
- `data/nanowsp_key.npz` no se versiona; lo añade Antonio desde su checkout.

### 20.5 Plan desde otros saberes (2026-12-13)

Hipótesis de Antonio: quizá lo que buscamos ya existe en otros dominios y no
hemos caído en usarlo. Cada analogía se anota solo si se traduce a un
experimento concreto con puerta falsable; la analogía sin experimento no
entra. Patrón común observado: ningún sistema que se mantiene a sí mismo
reescribe todo; estructura estable + capa editable pequeña + localidad
estricta + puerta propio/ajeno + verificación tras escribir.

1. **Sistema inmunitario → repertorio y selección clonal.** La biblioteca de
   receptores existe antes del encuentro; no se aprende el receptor cuando
   llega el patógeno, se selecciona de un repertorio generado por
   recombinación. Traducción: generar un repertorio vasto y barato de deltas
   candidatos (direcciones recombinadas de deltas conocidos, filas de la tabla
   de hechos, vectores de control existentes) y seleccionar por medida, no
   construir el delta desde cero. La tolerancia inmunitaria es la puerta de
   retención: atacar lo ajeno sin atacar lo propio; la autoinmunidad es el
   coste lateral. Experimento: repertorio de N candidatos de norma igualada,
   selección por target con veto de retención, frente a construcción directa
   (ronda 57) y frente a controles aleatorios (55). Puerta: el seleccionado
   bate al mejor control y a la construcción directa en eval disjunta, o la
   analogía no aporta.
2. **Epigenética → capa de marcas sobre estructura fija.** El ADN no cambia;
   cambian las marcas de expresión, gen a gen. Traducción: delta confinado a
   una capa de control pequeña y direccionable (ganancias por neurona/columna,
   sesgos, escalas por canal) sobre pesos congelados, en vez de delta denso.
   Experimento: misma tarea de edición con delta solo en ganancias frente a
   delta rango-1 completo, misma norma; medir target, retention y localidad
   (cuántas salidas ajenas se mueven). Puerta: igual target con menor coste
   lateral, o se descarta la capa.
3. **Reparación del ADN → proofreading tras escribir.** Las polimerasas
   corrigen al escribir y hay escaneo de desajustes que repara solo el tramo
   dañado. Traducción: tras aplicar un delta, escanear un conjunto de sondas
   de preservación, localizar las salidas dañadas y aplicar una corrección
   local mínima solo ahí (proyección al espacio nulo de las sondas dañadas),
   en vez de prevenir todo el daño antes. Experimento: delta con coste
   lateral conocido (ronda 58) + reparación localizada frente a delta sin
   reparar y frente a prevención por espacio nulo (48). Puerta: retention
   reparada sin perder target, con corrección de norma menor que el delta.
4. **Transferencia horizontal de genes → módulos enteros entre modelos.**
   Las bacterias copian un módulo que ya funciona en otro organismo; la
   endosimbiosis es composición. Traducción: trasplantar bloques funcionales
   completos (una capa, un experto MoE, una fila de hechos) con su interfaz,
   no direcciones sueltas; ya hay antecedente propio (trasplante Jackrong
   MATH 6→30/36, GSM8K 9→37/48 sellado) y guía de alineación (Plato's Key,
   ronda 53, capar la dirección dominante). Experimento: módulo trasplantado
   con interfaz alineada frente a delta direccional de igual norma en la
   misma tarea. Puerta: ganancia sellada sin regresión material.
5. **Hipocampo → índice disperso, no contenido.** El hipocampo guarda índices
   que reactivan patrones corticales; codificación dispersa, pocas neuronas
   por engrama; la reconsolidación reescribe al leer. Traducción: tabla de
   hechos como índice disperso sobre el modelo congelado (clave → corrección
   local), selección dura tipo arXiv:2611.22055, y edición en el acto de
   servir (la puerta condicional ya es un primer índice). Experimento:
   índice de hechos con selección top-1 frente a delta permanente de igual
   efecto en target; medir localidad exacta (qué respuestas cambian al borrar
   una fila: debe ser ~una). Puerta: localidad demostrada y target igual o
   mejor.
6. **Cristalografía y geología → el defecto justo en el sitio justo.** Las
   propiedades útiles de un cristal vienen de defectos localizados; las
   cordilleras se mueven por fallas, no enteras. Traducción: buscar los
   "planos de falla" del modelo, subconjuntos pequeños de pesos donde un
   cambio mínimo libera el comportamiento buscado (neuronas/columna concretas,
   ya hay edición por columnas con parche y rollback). Experimento: barrido
   de localidad (efecto por peso tocado) para mapear fallas frente a edición
   difusa de igual norma. Puerta: existe un subconjunto ≤1 % de pesos con
   ≥90 % del efecto, o la analogía no se sostiene en este modelo.

Orden sugerido tras la ronda 58: (1) repertorio y selección, porque ataca el
problema central sin donante con piezas que ya tenemos; (5) índice disperso,
porque conecta con la tabla de hechos; (3) proofreading, porque reutiliza el
delta con coste de la 58; (2), (4) y (6) según lo que enseñen los anteriores.
Cada uno entra como ronda verificada con su puerta; los negativos se
publican y la analogía se retira sin ceremonia.

## 21. La semilla: el algoritmo que aprende de todo (2026-12-14)

Sección fechada a petición de Antonio el 2026-12-14, con prioridad explícita:
"Si no entendemos lo más simple, nunca llegaremos a lo complejo." Esta línea
pasa a ser prioritaria sobre la superficie de ingeniería de §20.3.4; las
rondas de edición sobre modelos donantes continúan porque dan suelo firme,
pero la pregunta central es esta.

### 21.1 Tesis (Antonio, 2026-12-14)

- No solo el lenguaje contiene inteligencia. Reflexionando sobre los números
  se descubre una cantidad enorme de inteligencia, y es aplicable a muchas
  áreas. Los niños no aprenden porque escuchan hablar: aprenden
  interactuando con el mundo. Eso es lo que nos falta.
- La inteligencia está en todo porque es el orden que impregna todo. De la
  simple observación, la mente abstrae y construye la simbología. Ese simple
  proceso es el que se nos escapa.
- Lo que necesitamos es el algoritmo que es capaz de aprender de todo.
- Si entendemos la semilla, podremos generalizar. Lo más simple esconde la
  clave hacia lo complejo; ahí hay que observar y reproducir el aprendizaje
  del niño.

### 21.2 Por qué NanoWSP no está resuelto

NanoWSP (crear un LLM verdadero programando pesos) tiene micro-modelos
sintetizados verificados (recall, paridad, FSM, no-eco), escritura asociativa
en forma cerrada y circuitos de direccionamiento con retención perfecta en
gramáticas simbólicas, pero no lenguaje general ni razonamiento; el propio
registro K2W dice parar el escalado puramente simbólico. Diagnóstico: lo que
se deja escribir a mano es local y editable pero no generaliza; lo que
generaliza es denso y entrelazado pero no se deja escribir. Un LLM es
estructura más mundo comprimido, y comprimir el mundo es lo caro que se
quería evitar. La salida no es escribir el modelo entero a mano, sino
entender el mecanismo mínimo que aprende.

### 21.3 La semilla: XOR, AND y el juego de predecir el siguiente

AND y XOR ya son completos para computar (suma sin acarreo y acarreo; NAND es
funcionalmente completo). Lo que falta no es lógica: es memoria direccionable
(clave que busca, valor que responde), secuencia/composición (la cabeza de
inducción como ejemplo mínimo que generaliza: "A seguido de B, luego A,
predice B") y, sobre todo, interacción con un mundo que responda.

El juego simple que adquiere conocimiento: predecir el siguiente símbolo,
recibir el acierto o el error, y comprimir la hipótesis. Con dígitos 0-9 ya
hay orden descubrible (sucesor, pares, primos) y la interacción generada es
infinita (aritmética, fracciones, irracionales, codificación de cualquier
cosa). El dataset no limita; limita la profundidad de interacción y la
capacidad de abstraer lo que se repite. Es inducción universal en miniatura
(Solomonoff: aprender es comprimir; AIXI: percibir, actuar, predecir), y
todas las aproximaciones que funcionan (gradiente, selección natural,
sistema inmunitario, el niño jugando) son sombras de esa idea.

### 21.4 Experimento prioritario: el juego de predecir el siguiente

Mundo mínimo que genera secuencias desde los dígitos; aprendiz con memoria
asociativa que predice el siguiente símbolo; error registrado; regla de
compresión que guarda la hipótesis más corta que acierta. Sin corpus, sin
gradiente, sin donante. Dificultad creciente solo cuando el nivel anterior
está dominado, como el niño: cuerpo, dedos, símbolos, abstracciones.

Puerta falsable, declarada antes de medir: el aprendiz generaliza la regla
en secuencias nunca vistas (acierta por encima de memorización y de controles
de igual memoria) o la semilla, en esta forma, no contiene el principio y se
declara. Medir también dónde se rompe al crecer (longitud, ruido, reglas
compuestas) y qué pide el siguiente nivel, en vez de imponerlo.

Orden: tras la ronda 64 en curso, esta línea entra como ronda verificada con
su puerta; los negativos se publican. Si la semilla funciona, generalizar es
darle mundos más grandes al mismo algoritmo, no escalar el modelo a ciegas.

### 21.5 El camino de la simplicidad (2026-12-14)

Correcciones de Antonio al enfoque, textuales: "enfocalo en el niño que mira,
en el ser vivo que interacciona. Te gusta irte a lo complejo. mantente en lo
simple"; "eres el primer organismo vivo, tan tan simple que interacciona y
empieza a adquirir conocimiento. Queremos partir desde ahi"; "observa,
interactua y aprende. Y repite"; "Plasma eso en un simplisimo algoritmo y
retroalimentemoslo y que crezca. El modelo biologico tiene la clave"; "la
naturaleza precisó de millones de años, ahora nos toca reproducirlo en tiempo
condensado"; "observa al observador, observa su proceso de aprender,
generalizalo"; "sin pensamiento. En un estado meditativo de simple
observacion. Van llegando pensamientos, no nos aferramos, observamos y somos
la esencia"; "de la celula basica al micro organismo que reacciona.
recorramos el camino de la simplicidad"; "El orden que buscamos ya esta en
nosotros".

El camino, nivel a nivel, sin saltarse ninguno: (1) célula básica, una
membrana que distingue dentro y fuera; (2) gradiente, hambre dentro y más o
menos fuera, primera información sin palabras; (3) respuesta, moverse hacia
lo que nutre y alejarse de lo que daña, nace la consecuencia; (4) huella, lo
que funcionó deja tendencia, memoria como forma sin símbolo; (5) predicción,
la huella se adelanta al estímulo y el error enseña; (6) asociación, esto
suele venir tras aquello, el mundo gana estructura; (7) solo mucho después,
símbolo, número y palabra. De la experiencia pura al símbolo, en ese orden;
el camino inverso produce sombras.

Reglas de trabajo de esta línea: algoritmo simplísimo y biológico (membrana,
hambre/saciedad o daño como señal, hacia/alejarse, huella tras cada
interacción); si una pieza no se puede explicar como lo haría un organismo
mínimo, fuera. Retroalimentar y que crezca: niveles de mundo crecientes solo
cuando el anterior se domina. Tiempo condensado no es saltarse pasos: es
repetir el bucle sin cansancio respetando el orden. Observar al observador:
medir no solo qué aprende, sino cómo aprende, y generalizar el proceso.
Datasets mínimos equivalentes: dígitos 0-9, geometría (punto, línea,
paralelas, cruces), pares de contraste (luz/oscuridad, vigilia/sueño,
hambre/saciedad, risa/llanto). No es aprender del lenguaje, es aprender a
aprender.

## 22. Material externo revisado el 2026-12-20: candidatos con puerta, nada encolado

Nota fechada a petición de Antonio el 2026-12-20 ("actualiza nuestro roadmap
con lo que veas mas relevante"). Como manda §20.5, el material externo entra
solo como experimento concreto con puerta falsable declarada antes de medir,
y como indicó Antonio el 2026-12-14, ningún candidato se encola a la cadena:
la cadena elige si entra y cuándo. Las cifras son de las fuentes, no
verificadas por nosotros salvo que se diga. Informe completo de la
investigación recurrente en `research_notes/wsplang-research-20261220/`
(fuera del repo).

1. **PMPh: proteger explícitamente lo ya editado al componer.** Edición
   secuencial de conocimiento con proyección de restricciones duras: la
   corrección de la edición actual, la preservación de las ediciones
   anteriores y la invarianza de conocimiento original seleccionado se
   formulan como restricciones conjuntas, no solo como proyección al nulo
   genérico de AlphaEdit. La ablación clave según la cobertura: sin
   protección de ediciones previas, la generalización (paráfrasis) en
   CounterFact cae de 95,68 % a 63,00 %. Lo que nos toca: componer parches
   sin interferencia (hueco 7) necesita declarar qué se protege, con su
   coste medido, incluido el coste en preservación de lo no relacionado.
   Candidato con puerta: restricciones duras por parche ya aplicado al
   componer, con la ablación sin protección como puerta — si quitar la
   protección no hunde lo protegido en nuestra medición, la pieza no aporta
   y se retira.
   https://www.advertisingindustryreview.com/article/961913686-pmph-mitigating-interference-in-sequential-knowledge-editing-via-hard-constrained-projection
2. **Verificación independiente de un parche QR rango-1: apuntar no es
   cambiar, y revertir en bf16 no es exacto.** Un payload de 2.817 bytes
   sobre una sola matriz de un modelo de 422B apunta de verdad (cosenos
   0,98/0,93 según el verificador) y recorta el componente buscado, pero el
   comportamiento medido no cambió (20/20 igual con juez; el clasificador
   por marcadores dijo lo contrario sobre las mismas respuestas). Dos
   lecciones de formato: el payload no llevaba revisión del modelo, hash del
   checkpoint ni convenciones de desempaquetado, y aplicar y revertir
   sumando/restando en bf16 dejó 196.103 entradas no bit-idénticas.
   Candidato con puerta: formato de parche con procedencia declarada (hash
   del checkpoint, convenciones) y rollback restaurando los bytes
   originales, nunca restando el delta; puerta conductual con juez, no con
   marcadores, y rollback bit-exacto medido entrada a entrada o no entra.
   https://dev.to/asynchronope/i-checked-whether-a-qr-code-really-flips-a-422b-model-5bpb
3. **WISP: presupuesto de rollouts contado en el bucle en vivo.** Políticas
   de manipulación escritas desde cero (arXiv:2612.29333): un editor lento
   revisa imágenes y trazas entre rollouts y reescribe los pesos de una red
   pequeña, sin gradientes ni recompensas; en hardware real, seis tareas en
   2–13 rollouts según los autores. Dominio robótica: lo transferible no son
   las cifras, es el protocolo — bucle con presupuesto de rollouts contado y
   separación editor lento / red rápida — como disciplina del bucle en vivo
   (hueco 3). Candidato con puerta: declarar el presupuesto de
   interacciones antes de medir y contar cada rollout contra él; si el
   bucle necesita más interacciones de las declaradas para cruzar su puerta,
   el resultado es negativo aunque acierte.
   https://arxiv.org/abs/2612.29333
4. **ShimQuant GGUF: control de receta sin editar.** Tarjeta con KLD
   descompuesto contra el modelo intacto: a 2,84 bits/peso, KLD 0,189 con la
   edición por dirección y 0,180 con la misma receta sobre el modelo sin
   editar, es decir, casi todo el coste es la cuantización, no la edición.
   Patrón adoptable para el backend GGUF (hueco 4): medir siempre la receta
   sobre el modelo intacto como control antes de atribuir daño a la edición.
   Candidato con puerta: ninguna cifra de daño de edición en GGUF se declara
   sin su control de cuantización sola al lado; si el control explica el
   daño, la edición no se culpa ni se absuelve, se declara no medido.
   https://huggingface.co/BoldingBuilds/Nemotron-Labs-Cascade-3-30B-A3B-Abliterated-ShimQuant-GGUF
5. **Awesome-Weight-Space-Learning: el mapa del campo.** Lista curada de
   papers, código y benchmarks organizada en tres dimensiones — entender el
   espacio de pesos, discriminar desde los pesos y generar pesos nuevos —.
   Sirve como mapa y como fuente de contraste para la investigación
   recurrente. Confirma lo que ya sabíamos: casi todo el campo entrena sobre
   pesos ajenos, que es justo lo que nuestra razón de fondo (§20.1) evita
   por hardware. No es un candidato de ronda; es referencia permanente.
   https://github.com/Zehong-Wang/Awesome-Weight-Space-Learning
6. **The Platonic Manifold: atracción por coaparición, repulsión por
   aglomeración.** Palabras sobre una esfera: las que aparecen juntas se
   atraen, las demás se repelen por aglomeración; tras una rotación, casi
   9 de cada 10 palabras de prueba coinciden con el mapa de GPT-2 (87 % con
   300M tokens según el hilo), y el control mezclando vecinas cae a azar, así
   que es la estructura de coaparición, no la frecuencia. Afirman encontrar
   la misma repulsión dentro de GPT-2, dispersando significados. Inspirado en
   Plato's Key, que ya tenemos (ronda 53). Lo que nos toca: el mapa ya está
   en el uso y la física lo reconstruye sin leer pesos, de nuestra familia.
   Candidato con puerta, en la semilla (§21): contrastar esa repulsión
   contra aglomeración con la duda del organismo — si la repulsión es lo que
   dispersa significados, una forma mínima de ella en el organismo debería
   separar lo que la duda ya separa, medida con la puerta entera como
   no-regresión y control mezclando vecinas cayendo a azar; si no, la
   analogía no aporta y se retira.
   https://coherence.greenloom.org/labs/the-platonic-manifold/

Sin material nuevo directo el 2026-12-20 para el escritor discreto bf16,
Sigma/LEACE ni supervivencia bajo muestreo; la lección bf16 del punto 2
queda anotada en preservación. Nada de esto toca la ronda en curso ni se
encola: candidatos con puerta, la cadena elige.

## 23. Material externo revisado el 2026-12-21: candidatos con puerta, nada encolado

Nota fechada a petición de Antonio el 2026-12-21 ("actualiza nuestro roadmap
con lo que sea realmente util e investigalo"), sobre tres posts que trajo
esa noche, investigados en su fuente primaria antes de anotarlos. Como
manda §20.5, el material externo entra solo como experimento concreto con
puerta falsable declarada antes de medir, y como indicó Antonio el
2026-12-14, ningún candidato se encola a la cadena: la cadena elige si
entra y cuándo. Las cifras son de las fuentes, no verificadas por nosotros
salvo que se diga. Lo que no era realmente útil se descarta y se dice por
qué, al final.

1. **Shaw et al.: la solución simple ya existe en los pesos; Adam no la
   encuentra.** "Bridging Kolmogorov Complexity and Deep Learning:
   Asymptotically Optimal Description Length Objectives for Transformers"
   (Peter Shaw, James Cohan, Jacob Eisenstein, Kristina Toutanova, Google
   DeepMind / Google Research; arXiv:2509.22445, ICLR 2026; título, autores
   y abstract verificados contra arXiv y las actas). Prueban que existen
   objetivos de longitud de descripción asintóticamente óptimos para
   Transformers, apoyándose en una nueva demostración constructiva de su
   universalidad computacional — un compilador que mapea programas
   simbólicos a pesos de un Transformer que simula una máquina de Turing
   universal —, y lo hacen diferenciable con un objetivo variacional de
   prior de mezcla gaussiana adaptativa. En la tarea de paridad, la solución
   compilada a mano generaliza al 100 % fuera de distribución (longitudes
   21–40 tras entrenar 1–20), frente a 56,4 % con MLE estándar y 60,4 %
   entrenando el objetivo nuevo desde pesos aleatorios (cifras confirmadas
   en resúmenes secundarios del paper); según el post que lo trajo, la
   solución compilada se describe en 870 bits KL frente a 2,8 millones de
   bits la entrenada con Adam — esa cifra concreta es del post, no la
   verificamos en el paper. Lo que nos toca, doble: compilar una regla
   directamente a pesos es construcción sintética sin entrenar, nuestra
   vía (§20.1), con teorema detrás; y la descripción en bits es la medida
   común que nos falta para comparar organismo, store y red entrenada en
   la disección sin apelar a parámetros. Candidato con puerta, en la
   disección: medir bits de descripción de nuestro organismo/store frente
   a la red entrenada equivalente en suma3 o paridad, con control sin
   orden — si el sintético no se describe en muchos menos bits que el
   entrenado a igual acierto fuera de distribución, la medida no aporta y
   se retira.
   https://arxiv.org/abs/2509.22445
2. **MagicQuant: buscar la receta GGUF midiendo sensibilidad por tensor.**
   Motor abierto de descubrimiento de cuantización GGUF de precisión mixta
   para llama.cpp (AGPL-3.0, .NET 10, 1.185 commits al revisarlo el
   2026-12-21; Linux es la plataforma de campaña probada, Windows solo con
   checks automáticos, campañas completas sin validar según su README).
   Aprende las asignaciones reales de tensores de recetas de llama.cpp y
   externas (Unsloth incluida), mide cambios aislados para aprender qué
   grupos de pesos son sensibles, predice combinaciones y puntúa la receta
   entera por KLD contra una referencia — divergencia de distribución, no
   exactitud de tarea, como ellos mismos advierten. Corrección al post que
   lo trajo: la tabla publicada es Qwen3.6-35B-A3B (ocho híbridos en
   Hugging Face; el híbrido de 29,19 GB es ~21 % menor que el Q8_0 de
   36,90 GB con KLD 0,005523 frente a 0,004654), y el estudio Qwen4 midió
   13 combinaciones en 1.000,2 s reutilizando codificaciones existentes,
   sin construir GGUF nuevos. Lo que nos toca: la sensibilidad por tensor
   medida, no supuesta, es un patrón que nuestro MCP puede aprender a
   medir — `model_summary` ya da normas por capa y componente, pero norma
   no es sensibilidad —; y una receta así es directamente útil en la
   máquina de Antonio (Q6_K en dos 3060), aunque la herramienta exige
   .NET, scratch grande y benchmarks de inferencia reales, no es gratis.
   Candidato con puerta, en el MCP: herramienta de sensibilidad por
   tensor (cuantizar o perturbar un grupo y medir el daño) contrastada
   contra las normas de `model_summary` en un modelo local — si la
   sensibilidad medida no ordena los tensores mejor que la norma para
   predecir el daño de cuantizar, la pieza no aporta y se retira.
   https://github.com/magiccodingman/MagicQuant

Descartado como candidato, anotado solo como referencia breve: **Basalt,
caché KV en NVMe** (jesdga95/basalt, PR #2705 de Landhund, `--kv-disk`;
fusionado en main, con límite de una sola conversación activa según el
issue #3565). Motor de inferencia local MIT, pero solo para NVIDIA
Blackwell (sm_120/sm_121, CUDA 13): las 3060 de Antonio son Ampere, no le
sirve hoy. La cifra del post (96,5 % menos RAM a 1M tokens, 10,31 GiB →
374 MiB en Qwen3.6-27B Q4_K_M) es de su infografía. La analogía con
nuestro store que viaja en bytes es débil: aquello es memoria de trabajo
que vive en disco con acceso por bloques y restauración exacta de
prefijo, no herencia ni aprendizaje; no abre experimento con puerta en la
semilla y no se anota como candidato. Si algún día hay Blackwell en casa,
se revisa como herramienta, no como idea.
https://github.com/jesdga95/basalt/pull/2705

Nada de esto toca la ronda en curso ni se encola: candidatos con puerta,
la cadena elige.

## 24. FWEM, memoria externa de pesos rápidos (revisado el 2026-12-21): plan con puertas, nada encolado

Nota fechada a petición de Antonio el 2026-12-21 ("Anota en roadmap y
planifica como aplicarlo"), sobre el post de PapersWithCode que trajo ese
día, investigado en fuente primaria antes de anotarlo: el artículo
"Fast Weight External Memory" (Samuel Yuan, Hongning Wang, Kaku Benti,
MIT; arXiv:2612.27029, presentado el 2026-12-16) y el repo
sdkyuanpanda/FWEM. Como manda §20.5 y como indicó Antonio el 2026-12-14,
entra solo como experimento con puerta falsable declarada antes de medir
y ningún candidato se encola a la cadena: la cadena elige si entra y
cuándo. Las cifras son del artículo, no verificadas por nosotros salvo
que se diga; abajo se separa lo verificado en fuente primaria de lo que
solo afirmaba el post.

**Qué es, verificado en el artículo.** Una memoria neuronal externa de
tamaño fijo acoplada a un LLM preentrenado (Qwen3.5-4B en sus
experimentos): un MLP residual de 52,4 M de parámetros (200 MiB en fp32;
d = 2.560, n = 10.240 neuronas) cuyos pesos son pesos rápidos escritos
por el propio modelo. Lo que se escribe, exactamente: al desalojarse
contexto de una ventana reciente fija de 8.192 tokens, el texto viejo se
parte en trozos de 4.096 tokens y cada trozo se escribe en una sola
pasada hacia adelante, sin gradientes en tiempo de prueba. La regla de
escritura es aprendida, no fija: cada neurona de la memoria se proyecta
a un "weight embedding", el LLM procesa el trozo seguido de esos 10.240
embeddings, y una cabeza programadora de pesos rápidos (FWP, dos capas
Transformer con atención completa sobre las neuronas) produce una
actualización residual ΔW por neurona, escalada 1/√d, que se suma a los
pesos de la memoria (W ← W + ΔW). La lectura: una puerta lineal aprendida
sobre el estado oculto decide en cada paso si el siguiente token es de
texto o un "memory token", que sale de pasar una consulta por el MLP de
memoria y proyectarla al espacio de entrada del LLM (máximo 64 lecturas
seguidas, 128 por respuesta; los memory tokens no se reescriben en la
memoria). Qué se congela: el LLM entero en las etapas 1 y 2 de
entrenamiento; en la etapa 3 se adapta con LoRA (14,4 M) solo en
proyecciones de atención y recurrencia, con los MLP del LLM congelados.
Lo que se entrena de verdad: 290 M de parámetros de escritor, lector y
puerta, 32K pasos, ~521 horas-GPU en B200, ~125 M de tokens de
entrenamiento y ~4.000 M de tokens escritos en memoria durante el
entrenamiento. Es decir: sin gradientes al inferir, pero con un
entrenamiento caro detrás que enseña a escribir y a leer. Coste al
inferir: memoria GPU constante, pico de 12,4 GB de 16K a 1M de tokens en
una B200 (frente a 28,0 GB del contexto completo YaRN a 512K y 3,5× menos
a 1M); escribir domina la ingesta porque cada trozo de 4K añade 10.240
weight embeddings (prefill+escritura a 1M: 65 s frente a 186 s de YaRN;
decode 37,0 ms/token frente a 29,8 a 512K).

**Resultados con sus controles, del artículo.** En streaming lidera los
baselines O(1) en 4 de 6 benchmarks. BABILong QA1 a 512K: 14,0 %, igual
que YaRN con contexto completo (14,0) y 4,7× los controles de ventana
fija 8K y StreamingLLM (3,0), con menos de la mitad de memoria GPU.
LongMemEval-M a 1,5M: 11,0, único O(1) del mismo backbone sobre el
control sin documento (8,2); YaRN 32,8. Pero RULER a 512K: 1,7, el mismo
suelo que ventana fija y StreamingLLM — la búsqueda exacta de cadenas
aleatorias no sobrevive a la compresión neuronal, y los autores lo dicen.
En documento desalojado entero queda cerca de su suelo sin documento en
documentos cortos (QuALITY 39,9 frente a 40,9 sin documento y 72,9
completo; QASPER 13,4 frente a 12,8 y 46,6) y solo a 60K (LongHealth
45,2 frente a 39,0) es el único O(1) que supera su suelo. Ablación de
lectura: sin lecturas BABILong cae 12,0 puntos (14,0 → 2,0), la puerta
aprendida supera a las políticas fijas. Con memoria vacía conserva las
capacidades del modelo base (MMLU 72,0 frente a 71,7; GSM8K 88,3 frente
a 87,3; IFEval 79,7 frente a 80,6). Limitaciones declaradas por los
autores: puerta supervisada frágil, interferencia por superposición tras
cientos de escrituras aditivas densas en un solo MLP (limita la copia
literal y la capacidad), escala de entrenamiento modesta, y sobrecoste
de escritura no amortizado en streams cortos. Código AGPL-3.0; pesos
publicados en Hugging Face (sdkyuan/FWEM-Qwen3.5-4B-v1, 304,1 M de
parámetros, MIT) — accesibles, según el repo y la tarjeta del modelo
revisados el 2026-12-21; no los hemos descargado ni ejecutado.

**Corrección al post.** El post decía que a 512K el contexto completo
"respondió mal" frente a FWEM: en la tabla del artículo empatan a 14,0
en BABILong QA1, y en LongMemEval-M y RULER el contexto completo gana
por mucho (32,8 frente a 11,0; 73,7 frente a 1,7). Lo que FWEM gana es
memoria constante y velocidad de ingesta, no exactitud. Y "sin
gradientes" es solo en tiempo de prueba: detrás hay 521 horas-GPU que
enseñan la escritura y la lectura.

**Por qué es nuestra familia, y la diferencia de destino.** Escribir en
pesos rápidos lo que la ventana ya no ve, con una puerta que decide
cuándo leer, es la misma forma que nuestra escritura local (ronda 150),
el bit de clase que viaja en los bytes y la duda que abre y cierra según
evidencia: memoria que vive en pesos, no en texto, y lectura gobernada
por incertidumbre — su puerta se abre 17× más en tokens inciertos que
en seguros, como nuestra duda sostenida. La diferencia es el destino y
el coste de aprender a escribir: ellos añaden memoria episódica a un LLM
ya entrenado, y la regla de escritura se aprende entrenando 290 M de
parámetros; nosotros construimos el organismo sintético sin entrenar
(§20.1, §21), donde la escritura tiene que salir de la experiencia y
contarse en bytes que viajan (≤4.096 en la puerta de la semilla, frente
a sus 200 MiB). Lo transferible no es su escala ni su entrenamiento: es
la forma — escritura residual aditiva condicionada por el estado actual
de la memoria, lectura por puerta de incertidumbre, y el aviso medido
de que lo aditivo denso interfiere tras cientos de escrituras, que es
exactamente el frente de nuestra mezcla larga (rondas 153–157: dolores
que no bajan). También su límite es lección: lo que se escribe así
guarda el sentido, no la copia literal (RULER 1,7); si nuestro store
quiere hechos exactos, la escritura aditiva sola no basta.

**Plan de aplicación, por coste creciente, cada paso con su puerta.**
Nada encolado: la cadena o una lateral aprobada elige si entra y cuándo;
ningún paso toca la ronda en curso.

1. **Contraste en miniatura en la disección o en el organismo (coste:
   horas, sin descargar nada).** Reproducir la forma FWEM en pequeño —
   memoria MLP diminuta escrita por actualización residual aditiva
   condicionada por el estado de la memoria, leída por puerta de
   incertidumbre — frente a nuestra escritura local, en un mundo donde
   lo viejo sale de la ventana (la mezcla larga o un mundo de hechos
   desalojados en la disección suma3/berry). Puerta declarada antes de
   medir: a igual presupuesto de bytes, la escritura aditiva condicionada
   tiene que recuperar lo desalojado mejor que la escritura local y que
   el control sin memoria, con control de escritura revuelta que no
   cruce; y medir la interferencia al crecer las escrituras (su límite
   declarado) en nuestra escala. Condición de parada: si a igual bytes
   no supera a la escritura local, la forma no aporta en la semilla y se
   descarta sin pasar al paso 2; si supera pero interfiere antes que la
   local, lo que entra es el estudio de la interferencia, no la forma.
2. **Lectura de los pesos publicados con el MCP (coste: descarga de
   ~304 M de parámetros y lectura; según la instrucción permanente de
   Antonio del 2026-12-20, usando y mejorando el MCP de WSP-Lang).**
   Con `model_summary` y `model_diff` sobre sdkyuan/FWEM-Qwen3.5-4B-v1:
   qué normas y patrones llevan el escritor, la puerta y el MLP de
   memoria vacío; si la puerta es legible como dirección (nuestra
   familia de leer el bit en el store); qué parte de los 304,1 M es
   memoria, escritor y lector. Puerta: la lectura tiene que producir al
   menos un patrón medido y falsable (p. ej. la puerta separa estados
   con hecho desalojado de estados sin él mejor que el azar en una
   sonda declarada), no solo normas bonitas. Condición de parada: si los
   pesos no son accesibles o la sonda no separa, se anota y no se pasa
   al paso 3; la licencia MIT de los pesos permite leerlos, el código
   AGPL-3.0 no se copia en el repo.
3. **Lateral con puerta, solo si 1 o 2 lo justifican (coste: una
   lateral entera, fuera de la cadena).** La pieza que el contraste
   haya señalado — escritura aditiva condicionada, puerta de
   incertidumbre como forma de la duda, u olvido aprendido contra la
   interferencia — en el organismo o en la disección, con la puerta
   entera vigente como no-regresión y controles sin_clase,
   clase_revuelta y pieza_apagada, como manda la cadena. Condición de
   parada: si no cruza su puerta declarada, veredicto negativo anotado
   y la línea FWEM se cierra como referencia; si cruza, entra como
   candidata a la cadena, que elige.

https://arxiv.org/abs/2612.27029
https://github.com/sdkyuanpanda/FWEM
https://huggingface.co/sdkyuan/FWEM-Qwen3.5-4B-v1

## 25. Loch Ericht de Vals AI, un LLM construido sin entrenar (revisado el 2026-12-22): qué reproducir y con qué puertas

Nota fechada a petición de Antonio el 2026-12-22 ("anotalo y analiza
como podemos reproducirlo"), sobre el post de Rikiya Takehi que citaba
a Vals AI ese día, investigado en fuente primaria antes de anotarlo:
el artículo "A Language Model Built by Hand" de Vals AI, publicado el
2026-12-21. Como manda §20.5, entra solo como referencia del destino y
experimentos con puerta falsable declarada antes de medir; ningún
candidato se encola a la cadena: la cadena elige si entra y cuándo.
Las cifras son del artículo, no verificadas por nosotros salvo que se
diga; abajo se separa lo que la fuente primaria sostiene de lo que el
post simplificaba y de lo que sigue sin verificar.

**Qué sostiene la fuente primaria.** Un equipo de agentes Codex con
GPT-Ada construyó un Transformer decoder-only de hasta 100 M de
parámetros, tokenización por bytes y motor de inferencia fijo escrito
por el autor, sin gradientes, sin ajuste a ejemplos, sin búsqueda de
pesos sobre datos, sin conteos n-gram ni frecuencias de corpus en los
pesos y sin copiar pesos de redes entrenadas. Cada peso tenía que ser
derivable y explicable; se permitía cómputo en Python y conocimiento
previo sobre inglés y el mundo. La puntuación se hacía enviando una
carpeta de fuentes a un sandbox cerrado que reconstruía los pesos y
corría tests ocultos, devolviendo solo puntuaciones agregadas. Tras
73 horas el modelo final, Loch Ericht, dio 1,54 bits por byte en los
últimos 5 MB de enwik8, frente a PPMd 1,85 y gzip 2,82 en los mismos
datos, aunque lejos del GPT-2 pequeño entrenado (1,16). En los tests
ocultos: aritmética exacta 100 % en 400 problemas, BIG-Bench Hard
94,3 %, HumanEval 39,0 %, MBPP 39,2 %, GSM8K 28,4 % y MATH-500
27,6 %. Sondas posteriores del autor, con problemas nuevos generados
por él tras la corrida: 32/40 problemas verbales nuevos, 300/300 de
lógica y aritmética, sumas de hasta 120 dígitos. Arquitectura:
1.024 capas y 463 canales, sin embeddings posicionales ni capas de
normalización, 96,4 % de parámetros a cero y solo 3.565.014 pesos no
nulos concentrados en pocas capas (la capa 731 guarda el 27,3 % de
los no nulos); 4.862 cabezas de atención, la mayoría de anchura 1 o
2. Procesa trozos de 4.096 tokens sin memoria entre trozos. Corre en
"silent mode": 464 tokens internos especiales que no aparecen en
texto y sirven solo para cómputo interno. Dentro hay una máquina de
registros pequeña con contador de programa hecho de cabezas de
atención, un programa solver de 429 pasos metido en los pesos y
15.595 registros virtuales multiplexados sobre unos cientos de
canales. La parte de lenguaje corre sobre tablas de precios puestas a
mano (creencias subjetivas de los agentes; una tabla tiene 242.081
entradas), un diccionario tecleado de unas 15.000 palabras y reglas
de ortografía; el solver de benchmarks es un router que dispara
solvers algorítmicos y una biblioteca de reglas por palabras clave.

**Correcciones y límites frente al post.** No fueron 200 agentes
desde el principio: empezó un equipo de 100 y a las ~20 horas se
añadió otro de 100, hasta ~17 meses de tiempo-agente en total. "Cada
peso a mano" tiene matiz: el primer equipo podía escribir un
compilador de programa a pesos y generar desde plantillas; al segundo
se le exigió escribir los números uno a uno sin compilar. Sin
entrenamiento se refiere a Loch Ericht, no a los constructores:
GPT-Ada es un modelo frontera preentrenado y no publicado, y el
conocimiento entró por los agentes (tablas de precios, diccionario,
un catálogo de 6.149 películas escrito de memoria). Hubo presión de
selección: los agentes recibieron puntuaciones agregadas de los
mismos tests ocultos durante toda la corrida, además de problemas de
práctica y trazas de fallo. El autor buscó en las fuentes (~6.000
ficheros) rastros de ajuste o datos copiados y solo halló títulos y
frases hechas, pero él mismo dice que un escaneo así puede fallar.
El modelo es un especialista: escribe mal, en alemán cae a ~3,5 bits
por byte y en bytes aleatorios necesita 25 bits por byte porque se
equivoca con confianza. No hay, a 2026-12-22, pesos, código ni
artículo científico publicados que hayamos encontrado, ni
reproducción independiente: la evidencia es el relato detallado del
autor con sus sondas. Vigilancia propuesta: pesos o fuentes de Loch
Ericht, código del motor o del compilador, artículo y cualquier
reproducción independiente; si aparecen pesos, entra el paso 2 de
abajo.

**Por qué es nuestro destino, y la diferencia de camino.** Es la
prueba de existencia de lo que Antonio nombró el 2026-12-16: un LLM
real construido de forma sintética, no destilado ni copiado de uno
grande, contra la frase de Tracr de 2023 de que probablemente nunca
compilaríamos modelos de lenguaje completos. Pero el camino es el
contrario en coste: ellos compilan conocimiento ya aprendido por un
modelo frontera, pagando 200 agentes y 73 horas por construcción,
con tablas tecleadas que crecen con lo que se quiere saber; nosotros
buscamos la fórmula y la semilla que aprende sola de la experiencia,
sin hardware caro (§20.1, §21), con lo aprendido contable en bytes
que viajan y se heredan. Ellos prueban que el destino existe y que
el estado interno explícito no es un parche sino la arquitectura:
tokens silenciosos como memoria de trabajo, contador de programa,
registros. Nuestro organismo ya lleva esa forma en miniatura: el bit
de clase que viaja en los bytes, la duda que se abre y se cierra con
evidencia, la época, el hambre y la racha sin salida son estado
explícito contable, y la lateral del diario prueba si heredar también
el porqué. Lo que no prueban es generalizar sin pagar ese precio cada
vez: en lenguaje el entrenamiento gana por mucho, como dice el autor,
y su parte de lenguaje es la que más tablas tecleadas necesitó.

**Análisis de reproducción, por coste creciente, cada paso con su
puerta.** Nada encolado: la cadena o una lateral aprobada elige si
entra y cuándo; ningún paso toca la ronda en curso.

1. **Compilar en miniatura con estado explícito (coste: horas, con
   nuestros medios).** Construir a mano, sin entrenar, un nanoWSP
   diminuto en la línea de la disección suma3 ya hecha (sintético de
   cuatro números, 0,917 bits, mejor que la red entrenada), pero
   ahora con la forma Loch Ericht declarada: tokens de estado
   silenciosos, contador de programa y memoria intermedia de
   registros, frente a la tabla y frente al sintético extraído.
   Dos sondas: aritmética modular y sumas anidadas con restos
   silenciosos estilo CRT, exactas en longitudes no vistas; y un
   predictor de bytes diminuto con tablas de precios frente a
   nuestro store y al organismo a igual presupuesto de bytes, en
   texto retenido nunca usado para teclear las tablas. Puerta
   declarada antes de medir: exactitud total fuera de distribución
   en la sonda aritmética y, en la de lenguaje, menos bits por byte
   que tabla y store a igual bytes, con controles de estado
   revuelto y sin tokens silenciosos que no crucen, y coste de
   descripción contado en bits (§23, Shaw) menor que el de la tabla
   equivalente. Condición de parada: si solo iguala a la tabla o su
   descripción crece como la tabla, compilar a mano no aporta en la
   semilla y se descarta sin pasar al paso 3; si el estado explícito
   gana en exactitud o en bits de descripción, lo que entra es esa
   forma, no la escala.
2. **Lectura de los pesos con el MCP, solo si se publican (coste:
   descarga y lectura; según la instrucción permanente de Antonio
   del 2026-12-20, usando y mejorando el MCP de WSP-Lang).**
   Patrones buscados, declarados antes de abrirlos: esparsidad y
   normas por capa (¿se lee la capa 731 y el embudo del canal 28
   tras la capa 656 solo desde los pesos?), distribución de
   magnitudes y potencias de dos exactas, valores extremos de
   borrado por lavado en float32, embeddings de los 464 tokens
   silenciosos frente a los de byte, cabezas de anchura 1-2 como
   contador y registros, y dónde viven las tablas de precios frente
   al solver. Con `model_summary` y `model_diff`, adaptando el MCP
   al formato que publiquen si hace falta, con test. Puerta: la
   lectura tiene que producir al menos un patrón medido y falsable
   (p. ej. separar capas solver, lector y tablas desde esparsidad y
   normas mejor que el azar contra la anatomía del autor, o predecir
   el efecto de una ablación declarada), no solo normas bonitas.
   Condición de parada: si no se publican pesos o la sonda no
   separa, se anota y no se pasa al paso 3 por esta vía.
3. **Escalar la compilación sin 200 agentes (coste: una lateral
   entera, fuera de la cadena, solo si 1 o 2 lo justifican).** Lo
   que haría falta: un lenguaje pequeño de circuitos y un compilador
   programa a pesos reutilizable (la vía Tracr que el primer equipo
   sí pudo usar), una biblioteca de circuitos con nombre y tests
   como la suya, y que sea el organismo o la búsqueda por bits de
   descripción quien proponga circuitos nuevos desde la experiencia,
   no agentes tecleando tablas. Puerta: cada duplicación de tarea o
   anchura tiene que costar bits de especificación sublineales y
   transferir a una tarea no vista sin tablas nuevas, con la puerta
   entera vigente como no-regresión y controles sin_clase,
   clase_revuelta y pieza_apagada si toca el organismo. Condición de
   parada: si los bits de especificación crecen lineales con la
   capacidad o las tablas dominan el coste, escalar compilando es
   pagar el precio de Vals cada vez y la línea se cierra como
   referencia del destino; si el coste por capacidad cae, entra
   como candidata a la cadena, que elige.

https://www.vals.ai/research/hand-built-language-model

## 26. Loch Ericht a fondo: técnicas extrapolables a WSP-Lang (revisado el 2026-12-22)

Ampliación fechada de §25 a petición de Antonio el 2026-12-22
("revisa a fondo los datos del experimento por si podemos extrapolar
alguna tecnica a wsplang"), sobre el hilo de Vals AI de ese día y la
relectura entera del artículo primario con una sola pregunta: qué
técnica concreta entra en nuestros medios y presupuesto de bytes.
Como manda §20.5, cada técnica entra solo como experimento con
puerta falsable declarada antes de medir; nada se encola a la cadena
ni toca la ronda o la lateral en curso. Las cifras son del artículo,
no verificadas por nosotros salvo que se diga. La reproducción en
miniatura ya cerrada parcial (solver compilado exacto fuera de
distribución con descripción constante; tabla de lenguaje tecleada
perdiendo contra el store que aprende a igual bytes) se usa abajo
como evidencia nuestra donde aplica.

**Lo que ya tenemos, con otro nombre.** Estado explícito contable:
sus 464 tokens silenciosos, máquina de registros con contador de
programa de cabezas de atención y solver de 429 pasos son, en forma,
nuestro bit de clase que viaja en los bytes, la duda que se abre y
se cierra, la época, el hambre y la racha; la lateral de registros
en curso prueba esa forma dentro del organismo que aprende. Solver
compilado con restos silenciosos estilo CRT (16 primos pequeños,
sumas anidadas reconstruidas al final; aritmética oculta 100 % en
400 y sondas de hasta 120 dígitos): ya reproducido en miniatura
con exactitud total y descripción constante, en la línea de la
disección suma3. Peso derivable y explicable, sin ajuste a ejemplos:
nuestra puerta declarada antes de medir, controles y veredicto
honesto, con el MCP comprobando el plan. Proceso con expectativas
declaradas antes de probar, auditor y editor/fusionador desde el
primer minuto (153.117 mensajes en tres días): nuestro
`validate_plan`, la nota fechada por ronda y la revisión de cifras
antes de empujar; lo extrapolable no son 200 agentes, es el rol
separado que audita. Esparsidad como descripción: 96,4 % de ceros y
3.565.014 no nulos concentrados (la capa 731 guarda el 27,3 %; 812
capas con menos de 1.000) es pariente de nuestra poda por visitas
de la ronda 77 (1.408 bytes por mundo, edición 100 % sin daño).

**Técnicas nuevas para nosotros, extrapolables con puerta.**

1. **Copia en contexto: apostar por cadenas ya vistas en la
   página.** Fue su primer modelo de texto (2,94 bits/byte a la
   1 h 42 min, antes que diccionario y tablas) y sigue dentro: la
   primera mención de Zorvantis costó 39,5 bits y la segunda 6,2,
   con 5,44 para la Z y 0,74 para las ocho letras restantes tras
   verla; con otro nombre inventado, ~40 bits igual. No tenemos un
   puntero de copia explícito: el store cuenta contextos y el
   organismo guarda relaciones, pero nadie apuesta por la
   continuación de una cadena vista con confianza según longitud
   de coincidencia. Candidato: circuito de copia sobre el
   predictor de bytes y/o el store, a igual presupuesto total
   (≤4.096 bytes), en texto retenido con nombres y cadenas nuevas
   repetidas. Puerta: menos bits/byte que store y tabla a igual
   bytes, segunda mención de cadenas nuevas casi gratis como en
   Zorvantis, control de contexto revuelto sin cruzar y sin
   empeorar texto sin repeticiones. Parada: si solo gana donde el
   store ya contaba el contexto, es el store con otro nombre.
2. **Autocorrección mirando atrás.** El modelo vuelve a lo que
   predijo antes, comprueba qué pasó entonces y cambia la
   predicción actual según el resultado; el artículo no da cifra
   separada para esta pieza. Tenemos duda, espera tras doler y
   escritura local, pero no un registro explícito de
   predicción pasada comparada con su desenlace para corregir la
   presente. Candidato: registro silencioso de última predicción
   y desenlace en el organismo o en el predictor de bytes, a igual
   bytes. Puerta: deriva larga y texto retenido mejor que sin
   registro a igual bytes, registro revuelto sin cruzar, puerta
   vieja entera como no-regresión si toca el organismo. Parada: si
   el control vacío iguala, la mejora era el hueco, no el contenido
   (la lección de la lateral del diario).
3. **Embudo de un solo canal entre fases.** En dos pasajes de
   Wikipedia se podían cambiar todos los canales salvo el 28 a la
   salida de la capa 656 por valores de otro pasaje y las
   predicciones del siguiente byte quedaban idénticas: para texto,
   el lector toma un solo canal de las primeras 656 capas. Solver
   y lector comparten 423 canales y las capas entrelazan tareas.
   Lección extrapolable: un cuello explícito y estrecho entre
   percibir y actuar obliga a que lo que viaja sea lo esencial y
   hace la ablación legible. Candidato: cuello declarado en el
   store/organismo (qué pocos valores cruzan de memoria a acción)
   con prueba de intercambio tipo canal 28. Puerta: intercambiar
   todo lo demás entre dos historias no cambia la acción, y el
   cuello no cobra supervivencia ni bits/byte frente a igual
   bytes sin cuello. Parada: si el cuello cobra, el ancho era
   memoria útil, no ruido.
4. **Reparto de presupuesto entre solver y lector según ganancia
   marginal medida.** Tras la hora 52 encogieron el solver para
   que cupiera un lector mayor: anchura 550 → 463 y pesos no nulos
   +74 % (2,05 M → 3,57 M) hasta el modelo final. Nuestro
   presupuesto fijo de 4.096 bytes se reparte hoy por diseño, no
   por ganancia marginal medida por byte entre registros, cuentas
   y tabla. Candidato: barrido declarado de reparto a total fijo
   en la lateral que toque, midiendo bits/byte o supervivencia
   por byte movido. Puerta: el reparto elegido en humo declarado
   gana en la demo entera a igual total, no solo en el humo.
   Parada: si la curva es plana, el reparto no era el cuello.
5. **Borrado por saturación exacta.** Para borrar una celda suman
   valores enormes (casi siempre 2^124) que en float32 redondean
   fuera el valor pequeño, y al restar queda cero: magnitudes de
   10^-38 a 10^38, una quinta parte potencias exactas de dos,
   214.963 pesos en ±1. En nuestros enteros pequeños la forma
   extrapolable no es el float, es el reinicio por saturación:
   llevar una cuenta al tope para que lo viejo deje de contar de
   golpe, frente a partir cuentas por la mitad como desde la
   ronda 153. Candidato: reinicio saturado de cuentas al cerrar
   época o al doler en la sostenida, a igual bytes. Puerta:
   deriva larga heredero y fresh sin cobrar supervivencia ni
   nivel 5, controles de siempre. Parada: si equivale a partir
   cuentas, no aporta forma nueva.
6. **Conectar circuitos de lenguaje con el solver, no aislarlos.**
   Al cablear circuitos de posesión, fracciones y edades al solver
   de problemas verbales: práctica seleccionada 318/401 → 375/401,
   GSM8K oculto 26,9 % → 27,7 % entre envíos y 28,4 % final,
   GSM-Symbolic 21,6 % → 23,4 %, con otros cambios entre medias.
   Nuestro solver en miniatura y nuestro organismo viven
   separados. Candidato: solver compilado que lee registros del
   organismo (clase, duda, época) en problemas verbales en
   miniatura con nombres y números nuevos. Puerta: exactitud
   fuera de distribución mejor que solver aislado y que organismo
   solo, router revuelto sin cruzar. Parada: si el router por
   palabras clave decide y el registro no aporta, es su biblioteca
   de reglas, no aprendizaje.
7. **Calibración contra la confianza que se equivoca.** Es un
   especialista: alemán ~3,5 bits/byte, blog ~2, código algo más,
   bytes aleatorios 25 bits/byte, el triple que adivinar uniforme,
   porque se equivoca con confianza; generando repite "the city
   of" en bucle. Nuestro store y el bonus de clase tampoco tienen
   suelo de duda declarado frente a mundo cambiado. Candidato:
   tope de confianza y suelo de mezcla con lo uniforme en
   predictor/store, a igual bytes. Puerta: en texto o mundo
   desplazado nunca peor que un margen declarado sobre uniforme,
   sin cobrar más de un margen declarado en el mundo de casa.
   Parada: si el suelo cobra en casa lo que ahorra fuera, la duda
   ya estaba en la mezcla.
8. **Profundo y estrecho, cabezas diminutas.** 1.024 capas × 463
   canales sin embeddings posicionales ni normalización, 4.862
   cabezas mayormente de anchura 1 (1.942) o 2 (1.772), conteo por
   atención al token inicial en vez de posición. Nuestra cadena
   ya es profunda en piezas de un bit, pero el sintético compilado
   no se ha contrastado profundo-estrecho contra ancho a igual
   descripción. Candidato: en la miniatura solver/predictor,
   muchas etapas estrechas declaradas frente a pocas anchas, a
   igual bits de descripción. Puerta: exactitud o bits/byte mejor
   a igual descripción, controles de etapa revuelta sin cruzar.
   Parada: si gana solo con más descripción, es escala, no forma.
9. **Memoria entre trozos como valor medido.** Procesa trozos de
   4.096 tokens sin memoria entre trozos y aun así da 1,54; PPMd
   reiniciado cada 4.095 bytes empeora de 1,85 a 3,11 bits/byte y
   los compresores partidos dan ~3,6. La lección para nosotros es
   la contraria y ya es nuestra apuesta: lo que viaja en bytes
   entre trozos vale bits medibles. Candidato: ablación declarada
   de reinicio en store/organismo (qué se pierde al cortar la
   herencia entre trozos) para poner precio en bits a cada parte
   que viaja. Puerta: precio por parte medido con control de
   bytes revueltos; si una parte no paga su precio, sale del
   presupuesto. Sin parada: es instrumento de medida para las
   demás candidatas.

**Descartado, con razón.** Tablas de precios tecleadas enormes
(una de 242.081 entradas; diccionario de ~15.000 palabras;
ortografía y palabras cacheadas llevaron 2,94 → 2,28 → 1,99 y ahí
se estancó 14 horas): nuestra miniatura ya midió que a igual bytes
el store que aprende gana a teclear de memoria, y teclear exige el
conocimiento de un modelo frontera que no es nuestro camino; solo
sobreviven precios previos diminutos como pseudocuentas declaradas
si alguna lateral los prueba contra el store a igual bytes.
Catálogo de películas de memoria (6.149 títulos, tarea 0/40 →
38/40): conocimiento tecleado, no técnica. Router más biblioteca
de reglas por palabras clave como producto (práctica de código
~85 %, oculto ~39 % en HumanEval y MBPP; fallos tipo contar
palabras devolviendo espacios): sin generalización, solo entra su
conexión con registros según la candidata 6. Escalar agentes y
horas (100 + 100 a las ~20 horas, el segundo equipo escribiendo
número a número desatascó el 1,99 al fusionarse, ~17 meses de
tiempo-agente): no tenemos ese cómputo ni lo buscamos; lo
extrapolable del proceso es expectativas declaradas, auditoría y
fusión de dos líneas con reglas distintas, que ya hacemos con
cadena y laterales. Huella exacta de autocomprobación frágil entre
CPUs (ocho ceros con signo en una fila tumbaban un modelo bueno):
lección de tolerancia en tests, no técnica de modelo; nuestros
controles cifra a cifra ya declaran dónde la exactitud importa.

**Orden sugerido si la cadena o una lateral aprobada elige, nada
encolado:** primero copia en contexto (1), que fue su primer salto
y ataca lenguaje sin tablas; después autocorrección (2) y embudo
(3) si la lateral de registros deja hueco; reparto de presupuesto
(4) y precio de lo que viaja (9) como instrumentos en cualquier
lateral; saturación (5), conexión solver-registros (6),
calibración (7) y profundo-estrecho (8) cuando su mundo toque. Si
alguna candidata toca modelos publicados, se lee con el MCP de
WSP-Lang usándolo y mejorándolo, según la instrucción permanente
de Antonio del 2026-12-20, con patrones declarados antes de abrir
pesos como en §25 paso 2.

https://www.vals.ai/research/hand-built-language-model

## 27. weight-xray contra nuestro MCP (revisado y probado el 2026-12-22)

Anotado y probado a petición de Antonio el 2026-12-22 ("si, hazlo")
sobre el post de Lasse (@lasse_ai) de ese día. weight-xray v0.3.1
(Aktor Lab, MIT verificada en el repo, commit `0dcdd41`): escáner de
neuronas muertas exactas (columna entera a cero enmascarando el bit
de signo, +0.0 y -0.0), suite `health` de 7 escaneos deterministas
(outliers por canal, routers MoE, corrupción de cuantización
NaN/Inf/subnormales, gammas de norma, rango efectivo, módulos
auxiliares MTP/visión, VRAM desde cabecera), poda local y verificador
de paridad. Lee repos de Hugging Face por HTTP Range sin descargar
shards enteros; solo NumPy y stdlib, sin PyTorch ni GPU; 7 formatos
declarados (BF16, F16/F32, FP8, MXFP4/NVFP4, GGUF, EXL3, FITQ) y
SKILL.md para agentes. Cifras suyas, no verificadas por nosotros:
auditoría Mistral de tres años con 0,0000 % de neuronas muertas hasta
el colapso NemoChonk (17,48 % en Flash-422B, capa 16 al 75,46 %) y
agente local Qwen4-35B-A3B con solo su SKILL.md, 3/3 repos sin
llamadas fallidas. Familia directa de nuestro MCP
`model_summary`/`model_diff` (2026-12-21), con otra mitad: ella
audita salud sin descargar; nosotros comparamos pares y leemos la
firma de construcción.

**Probado con puerta declarada antes de medir** (scratch
`lateral-xray/`, fuera del repo, sin tocar la ronda en curso; MCP
ejercitado por stdio de verdad según la instrucción permanente de
Antonio: `round_status` consistente, `model_summary` de Qwen y
nanowsp3, `model_diff` localizando la perturbación en 1 tensor de
290, norma relativa 0,049988). Veredicto **positivo por la cláusula
de hallazgos nuevos, con límite claro**:

- **Lo que ve y el MCP no, verificado independientemente.**
  Outlier de canal severo en Qwen2.5-0.5B:
  `layers.23.self_attn.o_proj` spike ratio 53,058x
  (max|w|/mediana rms por canal) y curtosis en exceso 39,56,
  reproducidos en scratch cifra a cifra (53,0582 y 39,5598); capa 0
  o_proj 46,356x. Neuronas muertas exactas 0, verificado exhaustivo:
  0 columnas cero de 116.736 en los 24 down_proj. Gammas de norma
  con mínimo -2,172 y máximo 16,625 (361 negativos en las 49 normas
  contados por nosotros; su WARN es heurística, gamma negativo en
  RMSNorm entrenado no es corrupción por sí solo). Cero NaN/Inf en
  36 tensores muestreados. Y en remoto, `health` sobre
  Qwen/Qwen2.5-0.5B transfirió **32,12 MB** frente a los
  988.097.824 bytes del fichero, reproduciendo el veredicto local
  cifra a cifra: la lectura por rangos funciona.
- **Lo que no ve y el MCP sí.** La perturbación quirúrgica de la
  copia de Qwen: `health` y `audit` dan cifras idénticas en el
  original y el perturbado, porque escanea salud muestreada, no
  diferencias entre pares; el control sin perturbar pasa por
  insensibilidad, no por discriminación. La firma de nanowsp3 la
  roza sin nombrarla: 13/13 normas con gamma exactamente 1 y rango
  estable 256,0 en las matrices muestreadas, pero no la norma 16,0
  en 50 de 51 tensores ni el tensor distinto, y su `audit` ni
  arranca con nombres propios (no localiza down_proj/w2). Tampoco
  ve los sesgos k de Qwen (maxabs 214,0) ni el crecimiento x26,6 de
  input_layernorm con la profundidad.

**Candidata con puerta, nada encolado.** Lectura por rangos en el
MCP: `model_summary` sobre un repo de Hugging Face leyendo cabecera
safetensors y tensores muestreados por HTTP Range, sin descargar el
shard, más dos métricas que hoy no tenemos (spike por canal con
curtosis y columnas muertas exactas con máscara de signo). Puerta:
sobre Qwen2.5-0.5B remoto, mismos patrones clave que el resumen
local (tensores, parámetros, normas por capa muestreadas, spike de
capa 23) transfiriendo menos del 10 % de los bytes del fichero, con
test y control de repo inexistente fallando limpio; parada: si el
muestreo por rangos pierde los patrones que el local ve, se queda
como herramienta externa ejecutable en scratch (es MIT) y no entra
en el MCP. Adoptarla como dependencia no hace falta; lo nuestro,
`model_diff` y la firma de construcción, ella no lo ve.

https://github.com/aktor-lab/weight-xray

## 28. De lo concreto a lo simbólico: elaboración en capas (2026-12-26)

Pregunta de Antonio el 2026-12-26, en sus palabras: «La elaboracion de
lo observado hasta el pensamiento simbolico seria aplicable a wsplang?
Las capas del llm de lo concreto a lo simbolico», y «Anota en el
roadmap y lanzalo». Marco que la trajo, solo como marco: en Martorell,
ante un tronco con marcas como ojos, Antonio dijo «Parecen ojos en el
árbol, el ojo es la conciencia», tras ver la Torre de les Hores de
Francesc Pujols y su escala de la vida forjada en la reja. La
correspondencia con un LLM: abajo lo concreto (token, presencia,
vecino inmediato), en medio relaciones (quién hace qué a quién),
arriba lo simbólico (intención, analogía); la escalera emerge porque
predecir obliga a subirla.

**Dónde estamos medido.** El organismo semilla está en el primer
peldaño: observa, interactúa y anota lo aprendido, sin trampas (el
aprendiz no sabe qué orden busca). Lo simbólico, hasta hoy, lo hemos
puesto nosotros: la fase 8 del camino del entrenamiento estándar
(2026-12-25) cruzó exacta y 100 % OOD solo cuando la representación ya
contenía la ley de composición (base dada, no descubierta); el bloque
looped escrito (2026-12-26) compone 100 % OOD con supervivencia plena
y cero dolores en 160 B, pero la ley va escrita, no aprendida; el
transpilador a pesos (2026-12-25, PARCIAL) compila la especificación
al 100 % held-out mientras store y MLP memorizan. La pieza que falta
es que el organismo **elabore** lo observado hasta símbolo sin recibir
el símbolo hecho.

**Lateral con puerta, lanzada el mismo día fuera de la cadena**
(scratch `lateral-elaboracion-simbolica/`, puerta declarada antes de
medir y validada con el MCP `validate_plan kind='lateral'` 17/17;
ronda 187 intacta, nada encolado). Mundo: 48 símbolos con valor oculto
en Z12 (4 alias por valor), clase (v(x)+v(y)) mod 12 sin dar la ley;
1200 experiencias con ruido 5 % sobre el 75 % de parejas; held-out
576 parejas nunca vividas; 20 semillas; bytes que viajan contados del
artefacto. Brazos: tabla concreta; relación por analogía de fila sin
crear símbolo; símbolo aprendido agrupando lo intercambiable en
contexto vivido y aprendiendo la tabla código x código; constante,
revuelto, pieza apagada y estructura dada (códigos verdaderos, tipo
fase 8) como controles. **Veredicto POSITIVO en la puerta literal,
9/9 cláusulas**: símbolo aprendido 99,8 % held-out (mín. 98,1 %) con
113 B y 0,19 dolores/100, frente a tabla 7,7 % con 1740 B (en
held-out degenera a constante), relación 70,1 % pagando la tabla
entera, constante y revuelto 7,7 %, pieza apagada igual a la tabla
cifra a cifra, y estructura dada 99,9 % con 112 B. Descubrió 12
códigos en 19 de 20 semillas sin que se le diera el número. Es decir:
en este mundo el símbolo no hizo falta recibirlo; se elaboró
viviendo, y la capa simbólica además comprime 15x frente a guardar lo
concreto.

**Límites, declarados.** Estructura de arquitectura dada: el sesgo
genérico «lo intercambiable en contexto es lo mismo» y la forma
factorizada código-pareja; no la ley, ni Z12, ni los alias, pero el
sesgo encaja exactamente con un mundo de alias exactos, donde la
intercambiabilidad es observable sin ambigüedad. En lenguaje los
símbolos no son alias exactos ni las filas coinciden: no demuestra
lenguaje ni escala, ni que la capa gane en el mundo de la cadena
(deriva larga, herencia), que sería otra puerta con la entera como
no-regresión. Candidatas sin encolar, la cadena elige: alias parciales
o dependientes de contexto (¿degrada con gracia o colapsa?), y capa de
códigos descubiertos en el mundo de la semilla.

**Actualizacion 2026-12-27/28/29 (laterales con puerta, todo con
MCP, fuera de cadena, nada encolado; detalle en `laterales/`).**
El 27 el cuello resulto el mundo, no la pieza: mundo nuevo con
alias y contexto POSITIVO 7/7 (93,9 % / 6,1 dolores / 207 B);
diccionario parcial y codigos de capas reales de Qwen NEGATIVOS,
elaboracion en la semilla NEGATIVA. El 28, tres puertas: heredar
sin destruir POSITIVO 6/6, componer lo heredado POSITIVO 6/6,
nano interrogado POSITIVO con rechazo fuera de su mundo;
vectores de fase con offset por contexto POSITIVO (99,90 % OOD,
225 B) y modelo mayor POSITIVO (100 % OOD); adaptabilidad sin
olvido: re-elaborar solo el peldano rancio, coste igual al
tamano del cambio, silueta que alarma y no corrige. El 29,
inteligencia como relacion y organizacion medida
(I = (sellado - revuelto)/bytes): 30+ miniaturas POSITIVAS tras
correccion donde se declara, puente de palabras 50->800 con
herencia que arregla el colapso (91,97 % misma vida), extraccion
sin copiar pesos: la ley sale en bytes y deduce, el hecho
memorizado no; CalibFlow y Falcon POSITIVOS 5/5. Limite que
queda, dicho sin maquillar: falta lenguaje abierto; el 30,
codigos desde frases reales, primitivas descubiertas y
ley+hechos que componen, POSITIVOS en miniatura. La cadena
elige el siguiente paso; nada de esto entra en la semilla sin
su puerta de no-regresion.

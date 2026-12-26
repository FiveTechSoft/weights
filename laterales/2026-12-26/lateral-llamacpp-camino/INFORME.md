# El camino de lo concreto a lo simbólico en el código de llama.cpp

Lateral fuera de la cadena, 2026-12-26. Pregunta de Antonio: «Si revisas el
codigo fuente de llama.cpp no veriamos el camino concreto de lo concreto a lo
simbolico y viceversa?» Cadena y ronda 187 intactas, sin commit ni push, repo
weights intacto. Licencia: llama.cpp es MIT (Copyright ggml authors); solo
lectura y análisis, ningún código copiado a repo nuestro. Clon superficial en
`src/` de este scratch, commit `9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe`
(2026-12-26). No se compiló ni ejecutó nada de ese árbol; solo lectura de
texto. Arquitectura de referencia: Llama (`src/models/llama.cpp`), que es el
molde que las demás repiten con variaciones.

## Veredicto en una frase

**Parcial, y la parte que falta es la importante.** En el código se ve entero
el camino de cómputo: cada paso de lo concreto a lo simbólico y de vuelta está
escrito, con fichero y función. Lo que no se ve es el camino de significado:
el código es el cauce, la forma; los pesos son el agua y la erosión, el
contenido. El símbolo no está en ninguna línea: vive en los números que el
código multiplica. Revisar llama.cpp enseña dónde puede vivir lo simbólico y
qué forma tiene el río; no enseña qué aprendió el río.

## 1. Entrada: de lo concreto a vector

- **Tokenización.** `src/llama-vocab.cpp`: el vocabulario y sus tokenizadores
  (`llm_tokenizer_spm` línea 110, `llm_tokenizer_bpe` línea 927, más
  WordPiece y variantes según arquitectura). Texto concreto → ids enteros.
  Aquí ya hay una primera elaboración escrita en el artefacto, no en el
  código: el vocabulario BPE/SPM es una tabla aprendida del corpus (qué
  trozos merecen ser un token). El código solo aplica las fusiones; qué
  fusiones existen lo decidió el entrenamiento del tokenizador. Es nuestro
  «diccionario»: compilarlo no ahorra vida, como medimos hoy en la
  especificación parcial (NEGATIVO: lo caro era la forma, no el diccionario).
- **Embedding.** `build_inp_embd(model.tok_embd)` en
  `src/models/llama.cpp:108`, implementado en `src/llama-graph.cpp:2859`:
  cada id selecciona su fila de `tok_embd` (`{n_embd, n_vocab}`,
  `llama.cpp:38`). Lo concreto se anota como vector: presencia sin símbolo
  aún, el ojo que mira. Qué vector tiene cada token está solo en los pesos.
- **Posición.** `build_inp_pos()` y `build_rope(Qcur/Kcur, inp_pos, il)`
  (`llama.cpp:110,143-144`; `llama-graph.cpp:1870-1890`): RoPE rota Q y K
  según la posición. Esto sí es forma escrita en código: el «dónde» no se
  aprende, se impone como geometría. Es compilar la forma, justo lo que la
  lateral de especificación parcial señaló como lo que pagaría compilar.
- **Normalización.** `build_norm(..., LLM_NORM_RMS, il)` antes de atención y
  de FFN (`llama.cpp:132,172,186,215`; `llama-graph.cpp:2046`). Forma pura:
  reescalar para que la elaboración no explote. Los pesos de la norma
  (`attn_norm`, `ffn_norm`) son contenido aprendido dentro de esa forma.

## 2. Elaboración por capas: dónde lo concreto se pierde a propósito

El bucle entero cabe en `src/models/llama.cpp:125-212`, y se repite
`n_layer` veces sin cambiar una línea. Cada capa:

- **Atención.** `build_qkv` proyecta el vector normalizado a Q, K, V con los
  pesos de la capa; RoPE sobre Q y K; `build_attn` (`llama.cpp:157`;
  `llama-graph.cpp:3559`) con máscara causal `kq_mask`
  (`llama-graph.cpp:33-48`) y KV cache (`build_attn_inp_kv`,
  `llama.cpp:119`); el núcleo es `build_attn_mha` (`llama-graph.cpp:3354`):
  producto Q·K escalado, softmax, mezcla ponderada de V, proyección de
  salida `wo`. En código esto es álgebra de mezcla: cada token se deja
  transformar por los demás en contexto. Es nuestro brazo de relación
  (70,1% hoy) y el que rescató la polisemia con contexto observable
  (96,4%/85,6% en alias parciales). Pero qué mira cada cabeza, qué es
  intercambiable con qué, no está en el código: está en `wq/wk/wv/wo`.
- **Residual.** `ffn_inp = ggml_add(cur, inpSA)` (`llama.cpp:167`) y
  `cur = ggml_add(cur, ffn_inp)` (`llama.cpp:204`). La anotación anterior no
  se borra: se suma. Lo concreto no desaparece de golpe; cada capa escribe
  encima de la anotación, como nuestro organismo anota lo aprendido sin
  tirar el diario. La pérdida de lo concreto es gradual y está en los
  pesos: cuánto suma cada capa y en qué direcciones.
- **MLP/FFN.** `build_ffn` con `LLM_FFN_SILU, LLM_FFN_PAR`
  (`llama.cpp:177-183`; `llama-graph.cpp:2218`): `gate` y `up` proyectan a
  `n_ff`, SiLU sobre la puerta, producto, `down` de vuelta a `n_embd`.
  En código: expandir, filtrar, comprimir. Es el peldaño donde la escalera
  de hoy (POSITIVO 6/6, 99,8% con 185 B) tiene su equivalente: reducir lo
  elaborado a código y operar código×código. Qué códigos, otra vez, solo en
  `ffn_gate/ffn_up/ffn_down`.
- **Lo que el código no dice.** Ninguna línea nombra un símbolo, un concepto
  o una clase. `res->t_layer_inp[il] = inpL` (`llama.cpp:127`) guarda la
  entrada de cada capa para inspección, y ahí se podría medir la
  convergencia de alias capa a capa, pero el código no la interpreta. El
  camino de cómputo es idéntico para un modelo entrenado y para uno con
  pesos aleatorios: mismo cauce, agua distinta. Esa es la prueba limpia de
  que el significado no está en el código.

## 3. Viceversa: de lo simbólico a lo concreto, y el bucle

- **Logits.** Norma final (`llama.cpp:215`) y cabeza de salida
  `build_lora_mm(model.output, cur)` (`llama.cpp:224`): el vector elaborado
  se proyecta contra `output` (`{n_embd, n_vocab}`, a menudo la misma
  `tok_embd` reutilizada, `llama.cpp:42-46`). Lo simbólico se vuelve a
  medir contra el diccionario concreto: un número por token posible. Que
  entrada y salida compartan tabla cuando `output` falta es forma escrita
  con significado profundo: el mismo código que anota lo concreto sirve
  para volver a él.
- **Muestreo.** `llama_sampler_sample` (`src/llama-sampler.cpp:896`) toma
  los logits (`llama_get_logits_ith`), aplica la cadena de samplers
  (`llama_sampler_apply`, línea 383: temperatura, top-k/top-p, penalizaciones)
  y elige un id. Aquí la distribución —la duda anotada— se colapsa a un
  token concreto. Es decidir tarde, como proponía «anotar la duda»: el
  modelo guarda probabilidad hasta el último paso y el código decide.
- **Detokenización.** `llama_token_to_piece` / `llama_detokenize`
  (`src/llama-vocab.cpp:5186,5196`): id → trozo de texto. Lo simbólico
  vuelve a ser concreto y legible.
- **El bucle.** La aplicación vuelve a meter ese token como entrada
  (`llama_decode` con batch de un token; ejemplo de uso en
  `include/llama.h:1419` y el flujo de `common/`). La salida se relee como
  contexto: anotación que se relee a sí misma, token a token. El KV cache
  es la memoria de lo ya anotado para no re-elaborarlo. En nuestro idioma:
  el ser vivo actúa, el mundo (él mismo) le devuelve lo actuado como nueva
  observación, y repite.

## 4. Qué se ve y qué no se ve

| parte del camino | en el código (forma) | solo en los pesos (contenido) |
|---|---|---|
| tokenización | algoritmo BPE/SPM | vocabulario y fusiones aprendidas |
| embedding | selección de fila | qué vector es cada token |
| posición | RoPE, geometría impuesta | — (casi todo forma) |
| atención | mezcla Q·K, softmax, máscara, KV cache | qué mira cada cabeza, intercambiabilidad |
| residual | suma de anotaciones | cuánto y en qué dirección escribe cada capa |
| MLP | expandir-filtrar-comprimir SiLU | qué códigos existen |
| salida | proyección a vocabulario, muestreo, detokenizar | qué token merece probabilidad |

Conexión con lo medido hoy: compilar la forma (RoPE, residual, mezcla,
expandir-comprimir) es lo que llama.cpp trae escrito y lo que nuestro bloque
looped escrito demostró que paga (100% OOD, 160 B). Compilar el diccionario
(vocabulario, embeddings dados) es lo que la especificación parcial demostró
que no ahorra vida. El símbolo elaborado viviendo (99,8%, 113 B) es lo que
en llama.cpp solo puede estar en los pesos, porque el código ni siquiera
tiene dónde escribirlo. Y el transpilador a pesos es, en este mapa, escribir
directamente el contenido que llama.cpp espera encontrar en el GGUF.

## 5. Candidatos para wsplang, con puerta, ninguno lanzado ni encolado

1. **Códigos elaborados por capas en un modelo real pequeño.** Leer con
   nuestro MCP (`model_summary`/`model_diff`) y activaciones por capa
   (`t_layer_inp`) un modelo pequeño ya en la máquina (Qwen2.5-0.5B),
   medir intercambiabilidad/convergencia de alias por capa. Puerta: accuracy
   de vecino alias ≥90% en capa alta y ≥20 puntos sobre capa baja en
   parejas held-out no usadas para definir alias; constante ≤10%; revuelto
   (permutar filas de embedding) no cruza; pieza apagada reproduce base
   cifra a cifra; bytes del código destilado ≤4096. Si la convergencia no
   crece por capas, la equivalencia elaboración↔capas se debilita donde
   importa.
2. **Bloque mínimo estilo llama.cpp con pesos sintéticos elaborados.**
   Escribir la forma (embedding, RoPE o posición simple, atención, residual,
   MLP SiLU, cabeza compartida) en miniatura y rellenar los pesos con lo que
   nuestro organismo elabora viviendo, sin entrenamiento clásico. Puerta:
   mundo composicional de la escalera, held-out nivel 2 ≥90%, bytes ≤4096,
   controles constante/revuelto/pieza apagada, y comparación contra símbolo
   elaborado sin forma transformer a igual bytes. Mide si la forma de
   llama.cpp compra algo sobre nuestra elaboración desnuda.
3. **Muestreo como anotar la duda.** En el mundo de alias parciales con
   ambigüedad invisible, decidir tarde con distribución guardada estilo
   sampler (temperatura declarada) frente a decidir pronto. Puerta: acercarse
   a ≤5 puntos del techo oráculo en q=0,10 a igual experiencias y bytes,
   controles limpios. Conecta el colapso medido hoy con la pieza de
   llama.cpp que colapsa la duda al final.

## 6. MCP

Uso real por stdio: `validate_plan kind='lateral'` sobre el candidato 1
(`mcp_validate.py` en este scratch). Resultado: 10/17 comprobaciones
presentes; faltan puerta declarada antes de medir, riesgos, parada,
veredicto, sin push, nada encolado y sin tocar la cadena — es decir, el
plan-candidato tal como se redactó para el informe no es aún un plan de
lateral ejecutable, y el MCP lo dice sin ambigüedad. Lo que reveló: las
comprobaciones de contenido (brazos, controles, constante, revuelto, OOD,
umbral numérico, métrica secundaria, bytes, checkpoint) ya se exigen; lo que
no se exige y este análisis sugiere es declarar, en laterales sobre modelos
reales, qué parte es forma dada y qué parte es contenido leído, y si el
modelo se ejecuta o solo se leen pesos. Propuesta en `MCP-PROPUESTA.md`,
servidor no tocado.

## Límites

Lectura de una arquitectura (Llama) en un commit; otras arquitecturas en
`src/models/` varían la forma (MoE, SSM, MLA) sin cambiar la conclusión
forma/contenido. No se ejecutó llama.cpp ni se midió ningún modelo: todo lo
de significado es inferencia desde la estructura del código más lo medido
hoy en nuestras laterales, no medición sobre pesos reales. El candidato 1 es
exactamente la medición que falta.

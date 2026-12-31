# wspx-anime: ¿podemos tener esto con WSP-Lang? (2026-12-31)

**Veredicto: NEGATIVO en la miniatura; SÍ en principio con WSP-Lang,
pero no hoy de serie.** Todo con MCP (`validate_plan` 17/17 antes de
medir, y en cada corrección; `server_info`, `round_status`,
`check_program`). Lateral fuera de cadena, ronda 187 intacta, nada
encolado, sin push. No se copió código ni se descargaron pesos de
terceros: lectura de fuentes y reimplementación propia.

Fácil: imagina que Wan es un pintor con gafas. No tocaron al pintor
(los dos transformers de vídeo de 14B, el codificador de texto y el
decodificador quedaron originales): cambiaron las gafas, seis
filtros del codificador de imagen del VAE, para que una foto le
llegue al pintor ya parecida a un dibujo. WSP-Lang sabe escribir
pesos por fórmula cerrada y medir con placebo sellado, que es el
corazón del truco; le falta la op genérica de ajuste de tensores
convolucionales, la captura de activaciones de un modelo de
difusión y el arnés de render/evaluación en GPU.

## Fuentes verificadas

- Blog: https://ritik.io/blog/art-of-weight-space-programming/
  (publicado 2026-12-14, actualizado 2026-12-18). Vídeos base vs
  editado sincronizados, misma foto/prompt/semilla.
- Repo: https://github.com/RITIK-12/wspx-anime — Apache-2.0,
  trazas de 5 sesiones, datos y código.
- Pesos: https://huggingface.co/ritik12/wspx-anime-wan2.2-i2v —
  Apache-2.0; solo difiere `vae/diffusion_pytorch_model.safetensors`
  del upstream, resto byte-idéntico verificado por SHA-256.
- Arnés: https://github.com/RITIK-12/wspx — Apache-2.0, pip,
  vLLM/vLLM-Omni, edición en vivo, VCS de pesos, evals pareadas.
- Las fotos de evaluación conservan licencias CC propias
  (CC BY-SA 4.0, CC BY 3.0, CC BY 2.0); no son Apache.

## Qué hicieron, con cifras de la fuente

- Una foto, un prompt anime, sin referencia anime externa, sin
  gradiente, sin dataset, sin modelo maestro. Agente GPT-6.2/6.3
  Astra sobre wspx, 1 H100 en Modal: 5 sesiones, 844 llamadas,
  23 commits de pesos, 32 clips de desarrollo, 16,6 h de H100 y
  150,62 $ de API; evaluación posterior +8,47 h de H100. Cada
  render de 5 s tardaba ~15 min.
- La idea clave no fue el primer intento (60 matrices de
  cross-attention: la cara siguió fotográfica), sino rescatar un
  frame bueno de un render rechazado, alinearlo con la foto y
  usarlo como maestro: ajustar por mínimos cuadrados regularizados
  `min_D ||W^½(XD−R)||² + λ||D||²`, capa a capa en secuencia, para
  que los rasgos de la foto se acerquen a los del dibujo.
- Edición final `fe9dbfa`: seis tensores de convolución del encoder
  VAE (`down_blocks.7/9/10.conv2`, `mid_block.resnets.0/1.conv2`,
  `conv_out`), solo la rebanada temporal del presente de cada
  kernel causal 3×3×3: 6,75 M valores, ~0,02 % del pipeline,
  en un encoder de 53,6 M parámetros.
- Controles de la fuente: correspondencia alineada y revuelta
  local (97 % de posiciones movidas) dieron ilustración suave;
  solo estadística global, con magnitud casi igual, dejó la cara
  fotográfica. La correspondencia local importa.
- Transferencia parcial y honesta: en foto nueva de Kyoto dibuja
  ojos/pelo al frame 6; pero 0/10 casos convirtieron la escena
  entera a anime, el primer frame pierde contraste en 18/18 pares,
  fondos borrosos, algo de movimiento se pierde (ramas quietas:
  0/118 frente a 73/120 en base) y el efecto consistente es un
  look pintado tipo óleo con o sin pedir anime; el prompt añade
  líneas sobre la pintura. Evaluación de 1 semilla, sin cegar, y
  las 5 fotos reales se eligieron tras ver malos resultados en 8
  imágenes generadas. Artefacto de investigación, no producto.

## Qué tiene ya WSP-Lang y qué falta

Ya tiene, verificado en el repo local:

- Lectura/escritura safetensors y ops de escritura con guardas y
  presupuestos; `imprint_batch` es escritura cerrada tipo
  Moore-Penrose sin backpropagation, el mismo espíritu algebraico.
- `state_bridge`: puente geométrico cerrado ridge/Procrustes con
  placebo de misma norma Frobenius en retenido (solo lectura).
- `edit_column`/`edit_neurons`: edición de matriz con placebo
  estructural de misma norma y parche con procedencia.
- `bench_compare`: base/edición/placebo sellado con banda de ruido.
- MCP real: `validate_plan`, `check_program`, `compile_program`,
  `run_program`, `model_summary`/`model_diff` sobre safetensors.

Falta, comprobado con el MCP: el programa propuesto
`programa-propuesto.wspl` con la op que haría falta devuelve
`operacion de paso no permitida: fit_tensor_closed_form`
(`mcp_check_programa.json`). Es decir, hoy WSP-Lang no expresa de
serie:

1. Ajuste cerrado genérico de una rebanada de tensor convolucional
   (parches de activación -> residual objetivo, secuencial).
2. Captura de activaciones de un modelo HF/difusión arbitrario
   (VAE de Wan) y registro foto/dibujo.
3. Arnés de render pareado base/editado/placebo en GPU
   (vLLM-Omni o Diffusers) con métricas de estilo/contenido/
   movimiento y juicio ciego.
4. VCS de pesos tipo wspx (commit/rama/bisect/merge) y bucle de
   agente que mira frames y decide; nuestro MCP no sirve modelos
   de difusión en vivo.

Y falta el hardware: la fuente usó H100; esta VM es CPU sin GPU.
Con una RTX 3060 local, Wan2.2-A14B completo no es viable tal cual;
sí un modelo de difusión pequeño o solo el VAE.

## Miniatura propia con puerta (negativa honesta)

Encoder visual sintético de seis tensores, foto suave -> dibujo
posterizado con contorno, ajuste secuencial cerrado, decodificador
intacto, sellado OOD de 40 escenas (formas nuevas en sellado),
controles global/revuelto/placebo misma norma/constante misma
norma, lambda elegida solo en dev. Puerta declarada antes:
reducción de distancia de rasgos ≥50 %, superar global/placebo/
constante en ≥20 puntos, centroide ≤1 px, solo seis tensores y
rebanada actual, bytes ≤4096.

| Brazo sellado | Principal | Corrección 1 residual | Corrección 2 conv2 residual |
|---|---:|---:|---:|
| Alineado | **3,28 %** | **1,44 %** | **2,21 %** |
| Global | −58,99 % | −39,52 % | −24,73 % |
| Revuelto local | −4,79 % | −8,55 % | −2,09 % |
| Placebo misma norma | −64,55 % | −2,60 % | −42,08 % |
| Constante misma norma | −807,68 % | −62,42 % | −1043,70 % |
| Centroide alineado | 1,88 px | 3,00 px | 4,08 px |
| Bytes editados fp16 | 3564 | 3564 | 3888 |

Retorno y corrección aplicado dos veces, un cambio cada vez,
puerta sin mover, semillas nuevas: residuales (1,44 %) y editar
la conv2 residual como en Wan (2,21 %). En los tres intentos el
brazo alineado es el único positivo y todos los controles pierden:
la dirección del mecanismo es real, pero en un encoder aleatorio
sin semántica aprendida el efecto es minúsculo frente al 50 %.
Esa es la lección: en Wan lo hace un encoder entrenado donde
«dibujo» ya es una dirección alcanzable; la fórmula sola, sin
esa estructura, no basta. Miniatura NEGATIVA, no maquillada.

## Candidato con puerta, sin encolar

Implementar `fit_tensor_closed_form` (rebanada de tensor, parches,
ridge hacia base, placebo misma norma obligatorio, manifiesto con
hashes) y probarla primero en un VAE/difusión pequeño entrenado
que quepa en CPU/3060: puerta sellada pareada base/editado/
placebo/global, prompt con y sin estilo, juicio ciego, métricas
de contenido y movimiento, coste en bytes y tiempo declarado.
Solo después, Wan real con GPU prestada. Nada encolado: la cadena
elige.

## Límites

Cifras de Wan son de la fuente, no replicadas aquí (sin GPU ni
pesos descargados). La miniatura es un mundo sintético dado por
mí: posterizado y contorno son estructura regalada, declarada.
No demuestra que WSP-Lang reproduzca el efecto anime; demuestra
qué pieza falta y que el control de igual norma separa señal de
ruido incluso cuando el efecto es pequeño.

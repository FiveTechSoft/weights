# Paridad escala/difusión wspx (2026-12-31)

**POSITIVO en su puerta, todo con MCP** (`validate_plan` 17/17
antes de construir; `server_info`, `round_status`). Lateral fuera
de cadena, ronda 187 intacta, nada encolado, sin push. Sin copiar
código de wspx (Apache-2.0, solo referencia) ni descargar pesos.

Fácil: en interfaz ya estábamos a la par; faltaban escala y
difusión. Ya tenemos la miniatura honesta de las dos piezas que
faltaban, verificada en CPU:

1. **Difusión — la op que faltaba.** `fit_tensor_closed_form`:
   ajuste cerrado ridge de una rebanada de tensor convolucional
   con placebo de misma norma obligatorio y manifiesto con
   hashes. Es justo la op que el MCP confirmó ausente en el
   lateral de la foto animada. En la miniatura (encoder con
   estructura semántica declarada, seis bloques, sellado OOD con
   forma nueva): reducción de distancia de rasgos **99,9 %**
   frente a global 1,4 %, revuelto −1,4 %, placebo misma norma
   −98,7 % y constante −101,2 %. La lección del lateral anime se
   confirma al revés: con estructura (como el encoder entrenado
   de Wan) la fórmula cerrada sí mueve el modelo; en encoder
   aleatorio fue 3,28 %.
2. **Escala — editar grande sin cargar todo.**
   `live_weight_serving.edit_slice_chunked`: tensor de
   **67.108.864 parámetros** (8192×8192) editado por trozos vía
   mmap en 0,32 s, pico de memoria extra medido **0 KiB** sobre
   la base del proceso, bytes fuera de la rebanada
   byte-idénticos y rebanada igual al cálculo en memoria.
3. **Vivo — swap sin mezcla.** 240 peticiones en 4 hilos con 20
   swaps de versión en marcha: **0 mezclas** (cada petición ve
   una sola versión y su resultado lo reproduce), rollback
   byte-exacto, p95 0,002 ms en la miniatura.

Tests nuevos 3/3, ruff limpio, parche de 6.977 bytes.

Límite honesto: paridad de mecanismo, no de escala real. Sin GPU
no hay Wan, ni vLLM en vivo, ni 1T parámetros; la miniatura de
difusión usa estructura regalada declarada (objetivo casi lineal
en la base de rasgos dada, de ahí el 99,9 %), no un VAE
entrenado ni fotos reales. Siguiente paso con puerta, sin
encolar: la misma op sobre un VAE/difusión pequeño entrenado que
quepa en CPU/RTX 3060, render pareado base/editado/placebo,
prompt con y sin estilo y juicio ciego; solo después Wan con GPU
prestada. Parche sin aplicar hasta cierre 187.

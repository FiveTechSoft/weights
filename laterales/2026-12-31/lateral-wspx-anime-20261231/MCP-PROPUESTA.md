# Propuesta MCP/WSP-Lang desde wspx-anime (2026-12-31)

Uso real en este lateral: `validate_plan` 17/17 en plan y dos
correcciones, `server_info`, `round_status` y `check_program`
sobre `programa-propuesto.wspl`, que devolvió el hueco exacto:
`operacion de paso no permitida: fit_tensor_closed_form`.

## Op propuesta: `fit_tensor_closed_form`

Ajuste cerrado secuencial de rebanadas de tensores arbitrarios
(convolucionales incluidos) hacia rasgos objetivo, sin gradiente:

- Entradas: modelo safetensors, lista de tensores, rebanada
  (p. ej. `current_time` en kernel causal), fuente y objetivo
  (activaciones capturadas o imágenes + encoder), lambda, semilla
  de placebo, presupuesto de valores/norma.
- Salida: parche con procedencia (hash base, tensores, rebanada,
  norma del delta), placebo de misma norma obligatorio y
  manifiesto; nunca escribe sobre el modelo de entrada.
- Guardas: rechazar si el delta supera presupuesto, si la
  rebanada no existe o si fuente/objetivo no alinean en forma.

## Herramientas MCP propuestas

- `tensor_slice_summary(path, tensor, slice)`: forma, norma,
  espectro y hash de una rebanada, sin cargar el modelo entero.
- `capture_activations(model, inputs, tensors)`: activaciones de
  un modelo HF/difusión en CPU/GPU declarada, con coste y límite
  de bytes; error honesto si el backend no está disponible.
- `paired_render_compare(base, edit, placebo, prompts, seeds)`:
  render pareado con métricas y juicio ciego, o declaración de
  no disponible sin GPU. Nunca inventar el resultado.

Todo candidato con puerta, nada encolado; aplicar solo si la
cadena o Antonio lo lanzan, con tests y placebo sellado.

# Parche: op `fit_tensor_closed_form` (sin aplicar, ronda 187 intacta)

Pieza que faltaba para expresar wspx-anime en WSP-Lang. Aplicar al
cierre de la 187, trasplantando sobre el main de entonces.

## Ficheros
- `engine/fit_tensor_closed_form.py` — op completa y probada:
  ridge cerrado hacia la base sobre parches de activación,
  placebo de misma norma obligatorio, manifiesto con hashes,
  artefacto nuevo al lado (nunca sobre la entrada), solo cambian
  los tensores declarados.
- `tests/test_fit_tensor_closed_form.py` — tests de la op.

## Registro en el repo (3 puntos + dispatch)
1. `engine/wsplang.py` OPS_ALLOWED, junto a edit_column:
   `"fit_tensor_closed_form",  # closed-form conv-slice fit toward paired-teacher activations + same-norm placebo (engine/fit_tensor_closed_form.py)`
2. `engine/wsplang.py` STEP_ARG_SCHEMAS:
   `"fit_tensor_closed_form": {"required": {"model", "tensors", "activations", "out"}, "allowed": {"model", "tensors", "activations", "out", "lambda", "placebo_seed", "slice"}},`
3. `engine/wsplang.py` IMPLEMENTED_OPS: añadir `"fit_tensor_closed_form"`.
   Y en el diccionario de descripciones:
   `"fit_tensor_closed_form": "closed-form ridge fit of a conv tensor slice toward paired-teacher activations, same-norm placebo + manifest",`
4. `engine/wsplang_ops.py`: handler `_op_fit_tensor_closed_form`
   (patrón edit_column: dry_run simulado, check_report_path) que
   llama a `run_fit_tensor_closed_form(model, tensors, activations,
   out, lam=float(named.get('lambda', 1.0)), placebo_seed=...,
   slice_name=named.get('slice', 'all'))` y registrarlo en el
   diccionario de dispatch.

Con eso, `programa.wspl` de este lateral pasa check_program
(hoy el MCP devuelve «operacion de paso no permitida:
fit_tensor_closed_form», verificado en el lateral anterior).

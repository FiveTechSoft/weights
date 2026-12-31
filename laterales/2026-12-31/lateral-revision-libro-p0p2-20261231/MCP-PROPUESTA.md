# Propuesta MCP (revision libro P0-P2, 2026-12-31)

Uso real en esta pieza: validate_plan kind='lateral'
17/17 antes de medir en PLAN, PLAN-CORRECCION y
PLAN-CORRECCION2; server_info y round_status de solo
lectura; check_program, compile_program y run_program
ok sobre principal.wspl (900 pares, condition 1011,49).
Evidencia en mcp_evidence.json.

Fricciones y propuestas, sin encolar:
1. compile_program describe imprint_batch como
   «Moore-Penrose closed-form...» cuando es minimos
   cuadrados regularizados; corregir la descripcion en
   el registro de ops junto al parche dual.
2. run_program imprime «Condition Number» sin rango
   efectivo, error de reconstruccion ni margen; la
   revision pide esas metricas y esta pieza las midio
   fuera. Propuesta: imprint_batch devuelve tambien
   effective_rank, reconstruction_error y margin cuando
   haya pares de validacion declarados.
3. validate_plan no detecta solape entre selladas e
   impresion (la fuga C1 de 17 prompts la cazo la
   medicion, no el plan); propuesta: campo declarado
   overlap_check en planes laterales.

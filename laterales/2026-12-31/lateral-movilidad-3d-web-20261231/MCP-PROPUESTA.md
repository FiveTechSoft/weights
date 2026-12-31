# MCP — fricción y propuesta (movilidad 3D, 2026-12-31)

Uso real: `validate_plan` kind='lateral' por stdio con el venv
del workspace antes de construir; 16/17 a la primera (faltaba
la cláusula de bytes), 17/17 tras declararla. `server_info` y
`round_status` de solo lectura sin fricción.

Propuesta: que `validate_plan` acepte «a igual coste de bytes
(14 B)» como presupuesto de bytes; hoy exige la fórmula
«presupuesto de bytes a igual coste» casi literal y un plan
correcto en fondo puede fallar por redacción. Sin encolar:
lo decide la cadena o Antonio.

# Propuesta MCP (sin encolar, para cierre 187)

1. Puerta fluidez/transferencia en validate_plan o en el
   informe de edicion: toda edicion que declare ganancia en
   su dominio debe declarar dominio ajeno sellado y
   retencion; sin transferencia no se certifica capacidad.
2. Vista previa antes de escribir como herramienta:
   trial_edit que aplica en copia, mide piloto declarado,
   restaura siempre byte-exacto y solo compromete con
   validacion sellada; coste piloto en el recibo.
3. Composicion jerarquica: merge jerarquico
   proyeccion->componente->bloque contra activaciones de
   referencia, con retencion general declarada y referencia
   revuelta como control.
4. Falso fallo imprint_batch: fallback reg_condition y
   guarda None al imprimir (falso-fallo-mcp.patch).
   Probado en clon scratch autorizado 2026-12-30:
   crash antes, ok=true despues 2/2, tests dirigidos
   12 verdes, ruff limpio, suite 3028 verdes con
   1 fallo declarado por historia ausente en clon
   somero. Aplicar al cierre 187 trasplantado.

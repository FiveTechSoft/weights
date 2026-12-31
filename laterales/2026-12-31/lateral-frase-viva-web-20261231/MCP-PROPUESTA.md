# Propuesta MCP (desde el uso, 2026-12-31)

`validate_plan` exigió umbral numérico explícito (≥/≤): el
primer plan, con conteos «= 0 / = 1», no validó; añadiendo
«h1 nuevo ≥ 1 y frase antigua ≤ 0» validó 17/17 sin mover
la puerta. `server_info`/`round_status` consistentes (187
última, siguiente 188). Fricción: ninguna herramienta MCP
audita una frase exacta en la portada ni prueba identidad
byte a byte salvo esa sustitución; se hizo con script
propio. Candidato sin encolar: `audit_mentions` que cuente
un término en docs/ y páginas generadas.
